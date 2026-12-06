import type { ComputeBackend } from "@partitiongraph/compute";
import type {
  BackendCapabilities,
  BubbleFieldInput,
  BubbleFieldOutput,
  CollisionCandidatesInput,
  CollisionCandidatesOutput,
  ConstraintProjectionInput,
  ConstraintProjectionOutput,
  DispatchOptions,
  DispatchResult,
  ForceSimulationInput,
  ForceSimulationOutput,
  KernelName,
  MarchingSquaresInput,
  MarchingSquaresOutput,
  PolygonDistanceBatchInput,
  PolygonDistanceBatchOutput,
  PolygonIntersectionBatchInput,
  PolygonIntersectionBatchOutput,
  PolygonOffsetBatchInput,
  PolygonOffsetBatchOutput,
  SpatialHashBuildInput,
  SpatialHashBuildOutput,
  QuadtreeBuildInput,
  QuadtreeBuildOutput,
  SplineBatchInput,
  SplineBatchOutput,
  VectorOpsBatchInput,
  VectorOpsBatchOutput,
} from "@partitiongraph/compute";
import { STATUS, WasmArena, loadWasm, type WasmExports } from "./wasm-runtime.js";

/**
 * Rust/WASM compute backend.
 *
 * All six kernels are implemented in Rust and exported as plain C functions. The
 * TypeScript side owns an arena in linear memory and writes inputs through typed
 * array views, so no per-call marshalling glue is involved.
 *
 * ## Why this backend can beat TypeScript
 *
 * The kernels are branch-light inner loops over flat arrays -- exactly what LLVM
 * compiles better than a JS JIT, and better still with SIMD. Where the kernel is
 * dominated by transcendental calls (exp) or irregular control flow (marching
 * squares), the win shrinks or disappears, and that is reported rather than assumed.
 *
 * ## Determinism
 *
 * A scalar WASM build evaluates the same operations in the same order as the
 * TypeScript reference, so its output is bit-identical. The SIMD build reassociates
 * float additions and is therefore NOT bit-identical; it is validated against the
 * reference with a declared tolerance instead.
 */
export class WasmBackend implements ComputeBackend {
  readonly capabilities: BackendCapabilities;
  private exports: WasmExports | null = null;
  private arena: WasmArena | null = null;
  private readonly simdRequested: boolean;
  private readonly kernelList: readonly KernelName[];
  private lastUploadBytes = 0;
  private lastReadbackBytes = 0;
  private lastUploadMs = 0;
  private lastReadbackMs = 0;

  private readonly artifactOverride?: string | URL;

  constructor(options: { readonly simd?: boolean; readonly wasmPath?: string | URL } = {}) {
    this.simdRequested = options.simd === true;
    this.artifactOverride = options.wasmPath;
    // quadtree-build is intentionally absent: its data-dependent node count does not
    // fit the bump-arena "reserve up front" contract, and the pointer-chasing build is
    // not a WASM win. It runs on the TypeScript backend (see extra.rs header).
    this.kernelList = [
      "force-simulation",
      "collision-candidates",
      "polygon-distance-batch",
      "polygon-intersection-batch",
      "polygon-offset-batch",
      "bubble-field",
      "marching-squares",
      "constraint-projection",
      "spatial-hash-build",
      "spline-batch",
      "vector-ops-batch",
    ];
    this.capabilities = {
      kind: this.simdRequested ? "wasm-simd" : "wasm",
      // Optimistically available; init() corrects this with the real reason.
      available: true,
      parallelism: 1,
      // wasm memories are addressed with u32 and the kernels take u32 counts, so a
      // >2^32-element buffer is not representable. Claiming true would be a lie.
      supportsLargeBuffers: false,
      // One memcpy in, one slice out per dispatch: real, measurable, and small
      // relative to a GPU round trip (which is what this flag distinguishes).
      transferCostly: false,
      deterministic: !this.simdRequested,
      kernels: this.kernelList,
    };
  }

  supports(kernel: KernelName): boolean {
    return this.kernelList.includes(kernel);
  }

  /** Milliseconds spent copying inputs into linear memory during the last call. */
  uploadMs(): number {
    return this.lastUploadMs;
  }

  /** Milliseconds spent copying results back out during the last call. */
  readbackMs(): number {
    return this.lastReadbackMs;
  }

  /** Bytes copied in/out during the last call (for the report's transfer columns). */
  transferBytes(): { upload: number; readback: number } {
    return { upload: this.lastUploadBytes, readback: this.lastReadbackBytes };
  }

  async init(): Promise<DispatchResult<void>> {
    const started = now();
    const load = await loadWasm({ simd: this.simdRequested, wasmPath: this.artifactOverride });
    if (!load.ok || !load.exports) {
      setUnavailable(this.capabilities, load.reason ?? "WASM unavailable");
      return {
        ok: false,
        error: { code: "unavailable", message: load.reason ?? "WASM unavailable" },
        elapsedMs: now() - started,
        backend: this.capabilities.kind,
      };
    }
    if (this.simdRequested && !load.simd) {
      // Asked for SIMD but the artifact is scalar: refuse rather than silently
      // running a different implementation than the caller selected.
      const message = "SIMD backend requested but the built artifact is scalar; rebuild with the simd feature";
      setUnavailable(this.capabilities, message);
      return { ok: false, error: { code: "unavailable", message }, elapsedMs: now() - started, backend: this.capabilities.kind };
    }
    this.exports = load.exports;
    this.arena = new WasmArena(load.exports);
    return { ok: true, value: undefined, elapsedMs: now() - started, backend: this.capabilities.kind };
  }

  private ready(): { exports: WasmExports; arena: WasmArena } | null {
    if (!this.exports || !this.arena) return null;
    return { exports: this.exports, arena: this.arena };
  }

  private unavailable<T>(): DispatchResult<T> {
    return {
      ok: false,
      error: { code: "unavailable", message: this.capabilities.reason ?? "WASM backend not initialised" },
      elapsedMs: 0,
      backend: this.capabilities.kind,
    };
  }

  private statusToResult<T>(status: number, startedAt: number): DispatchResult<T> | null {
    if (status === STATUS.OK) return null;
    const message =
      status === STATUS.BAD_ARGUMENT
        ? "kernel rejected an argument"
        : status === STATUS.BAD_LENGTH
          ? "kernel rejected a buffer length"
          : status === STATUS.BAD_POINTER
            ? "kernel rejected a buffer pointer"
            : status === STATUS.OUTPUT_TOO_SMALL
              ? "output buffer too small for the result"
              : "unknown kernel status " + status;
    return { ok: false, error: { code: "invalid-input", message }, elapsedMs: now() - startedAt, backend: this.capabilities.kind };
  }

  // -- kernels ---------------------------------------------------------------

  async forceSimulation(
    input: ForceSimulationInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<ForceSimulationOutput>> {
    const started = now();
    const r = this.ready();
    if (!r) return this.unavailable();
    void options;
    const n = input.count;
    const edgeCount = input.edgeEndpoints.length / 2;
    const bytes = n * 7 * 4 + n + n * 4 + edgeCount * 12 + 96;
    r.arena.begin();
    r.arena.reserve(bytes * 2);

    const pX = r.arena.alloc(n * 4);
    const pY = r.arena.alloc(n * 4);
    const pVx = r.arena.alloc(n * 4);
    const pVy = r.arena.alloc(n * 4);
    const pRad = r.arena.alloc(n * 4);
    const pMass = r.arena.alloc(n * 4);
    const pFixed = r.arena.alloc(n);
    const pCluster = r.arena.alloc(n * 4);
    const pEdges = r.arena.alloc(edgeCount * 8);
    const pWeights = r.arena.alloc(edgeCount * 4);
    // 10 f64 slots (must match PARAM_SLOTS in src/forces.rs). f64 on purpose:
    // the params are JS numbers and narrowing damping=0.86 to f32 breaks bit-equality.
    const pParams = r.arena.alloc(10 * 8);

    const upStart = now();
    r.arena.f32(pX, n).set(input.x);
    r.arena.f32(pY, n).set(input.y);
    r.arena.f32(pVx, n).set(input.vx);
    r.arena.f32(pVy, n).set(input.vy);
    r.arena.f32(pRad, n).set(input.radius);
    r.arena.f32(pMass, n).set(input.mass);
    r.arena.u8(pFixed, n).set(input.fixed);
    r.arena.i32(pCluster, n).set(input.cluster);
    r.arena.i32(pEdges, edgeCount * 2).set(input.edgeEndpoints);
    r.arena.f32(pWeights, edgeCount).set(input.edgeWeight);
    const params = r.arena.f64(pParams, 10);
    params[0] = input.params.edgeStrength;
    params[1] = input.params.edgeLength;
    params[2] = input.params.repulsionStrength;
    params[3] = input.params.repulsionMinDistance;
    params[4] = input.params.clusterStrength;
    params[5] = input.params.centeringStrength;
    params[6] = input.params.damping;
    params[7] = input.params.maxVelocity;
    params[8] = input.params.timeStep;
    params[9] = input.params.repulseRadius;
    this.lastUploadMs = now() - upStart;
    this.lastUploadBytes = bytes;

    const status = r.exports.pg_force_simulation(
      n, pX, pY, pVx, pVy, pRad, pMass, pFixed, pCluster, pEdges, edgeCount, pWeights, pParams
    );
    const failed = this.statusToResult<ForceSimulationOutput>(status, started);
    if (failed) return failed;

    const rbStart = now();
    const x = r.arena.f32(pX, n).slice();
    const y = r.arena.f32(pY, n).slice();
    const vx = r.arena.f32(pVx, n).slice();
    const vy = r.arena.f32(pVy, n).slice();
    this.lastReadbackMs = now() - rbStart;
    this.lastReadbackBytes = n * 16;

    return { ok: true, value: { x, y, vx, vy }, elapsedMs: now() - started, backend: this.capabilities.kind };
  }

  async collisionCandidates(
    input: CollisionCandidatesInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<CollisionCandidatesOutput>> {
    const started = now();
    const r = this.ready();
    if (!r) return this.unavailable();
    void options;
    const n = input.count;
    r.arena.begin();
    r.arena.reserve(n * 12 + n * 4 + 64);

    const pX = r.arena.alloc(n * 4);
    const pY = r.arena.alloc(n * 4);
    const pRad = r.arena.alloc(n * 4);
    const upStart = now();
    r.arena.f32(pX, n).set(input.x);
    r.arena.f32(pY, n).set(input.y);
    r.arena.f32(pRad, n).set(input.radius);
    this.lastUploadMs = now() - upStart;
    this.lastUploadBytes = n * 12;

    // Size the output buffer from the kernel's own upper bound, so there is no
    // retry loop and no silent truncation.
    const bound = r.exports.pg_collision_pair_bound(n, pX, pY, pRad, input.padding);
    const maxPairs = Math.max(1, bound);
    const pPairs = r.arena.alloc(maxPairs * 8);

    // NOTE the ABI asymmetry (documented in docs/wasm-backend.md): this kernel
    // returns the PAIR COUNT on success, not STATUS_OK, because the count is the
    // thing the caller needs. Only negative values are status codes.
    const status = r.exports.pg_collision_candidates(n, pX, pY, pRad, input.cellSize, input.padding, pPairs, maxPairs);
    if (status < 0) {
      const failed = this.statusToResult<CollisionCandidatesOutput>(status, started);
      if (failed) return failed;
    }

    const rbStart = now();
    const pairs = r.arena.i32(pPairs, status * 2).slice();
    this.lastReadbackMs = now() - rbStart;
    this.lastReadbackBytes = status * 8;

    return { ok: true, value: { pairs, pairCount: status }, elapsedMs: now() - started, backend: this.capabilities.kind };
  }

  async polygonDistanceBatch(
    input: PolygonDistanceBatchInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<PolygonDistanceBatchOutput>> {
    const started = now();
    const r = this.ready();
    if (!r) return this.unavailable();
    void options;
    const vertexCount = input.vertices.length / 2;
    const ringCount = input.ringSizes.length;
    const pairCount = input.pairs.length / 2;
    r.arena.begin();
    r.arena.reserve(vertexCount * 8 + ringCount * 4 + pairCount * 12 + 64);

    const pVerts = r.arena.alloc(vertexCount * 8);
    const pSizes = r.arena.alloc(ringCount * 4);
    const pPairs = r.arena.alloc(pairCount * 8);
    const pOut = r.arena.alloc(pairCount * 4);
    const upStart = now();
    r.arena.f32(pVerts, vertexCount * 2).set(input.vertices);
    r.arena.i32(pSizes, ringCount).set(input.ringSizes);
    r.arena.i32(pPairs, pairCount * 2).set(input.pairs);
    this.lastUploadMs = now() - upStart;
    this.lastUploadBytes = vertexCount * 8 + ringCount * 4 + pairCount * 8;

    const useSimd = this.simdRequested ? 1 : 0;
    const status = r.exports.pg_polygon_distance_batch(
      pVerts, vertexCount, pSizes, ringCount, pPairs, pairCount, pOut, useSimd
    );
    const failed = this.statusToResult<PolygonDistanceBatchOutput>(status, started);
    if (failed) return failed;

    const rbStart = now();
    const distances = r.arena.f32(pOut, pairCount).slice();
    this.lastReadbackMs = now() - rbStart;
    this.lastReadbackBytes = pairCount * 4;

    return { ok: true, value: { distances }, elapsedMs: now() - started, backend: this.capabilities.kind };
  }

  async bubbleField(input: BubbleFieldInput, options?: DispatchOptions): Promise<DispatchResult<BubbleFieldOutput>> {
    const started = now();
    const r = this.ready();
    if (!r) return this.unavailable();
    void options;
    const cells = input.cols * input.rows;
    const n = input.nodeCount;
    r.arena.begin();
    r.arena.reserve(n * 12 + cells * 4 + 16);

    const pX = r.arena.alloc(n * 4);
    const pY = r.arena.alloc(n * 4);
    const pW = r.arena.alloc(n * 4);
    const pOut = r.arena.alloc(cells * 4);
    const pPeak = r.arena.alloc(8);

    // The Rust kernel ACCUMULATES into values_out; it does not clear it. The arena
    // is recycled between dispatches, so a previous call's field would be added to
    // this one's. Clear it first - this is a correctness requirement, not an
    // optimisation.
    r.arena.f32(pOut, cells).fill(0);
    r.arena.f32(pPeak, 1)[0] = 0;

    const upStart = now();
    r.arena.f32(pX, n).set(input.nodeX);
    r.arena.f32(pY, n).set(input.nodeY);
    r.arena.f32(pW, n).set(input.nodeWeight);
    this.lastUploadMs = now() - upStart;
    this.lastUploadBytes = n * 12;

    const status = r.exports.pg_bubble_field(
      n, pX, pY, pW, input.cols, input.rows,
      input.originX, input.originY, input.stepX, input.stepY, input.sigma, input.cutoff,
      pOut, pPeak, this.simdRequested ? 1 : 0
    );
    const failed = this.statusToResult<BubbleFieldOutput>(status, started);
    if (failed) return failed;

    const rbStart = now();
    const values = r.arena.f32(pOut, cells).slice();
    const peak = r.arena.f32(pPeak, 1)[0];
    this.lastReadbackMs = now() - rbStart;
    this.lastReadbackBytes = cells * 4 + 4;

    return { ok: true, value: { values, peak }, elapsedMs: now() - started, backend: this.capabilities.kind };
  }

  async marchingSquares(
    input: MarchingSquaresInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<MarchingSquaresOutput>> {
    const started = now();
    const r = this.ready();
    if (!r) return this.unavailable();
    void options;
    const cells = input.cols * input.rows;
    r.arena.begin();
    // Worst case is 2 segments per cell, 4 floats each.
    const maxSegments = (input.cols - 1) * (input.rows - 1) * 2;
    r.arena.reserve(cells * 4 + maxSegments * 16 + 32);

    const pVals = r.arena.alloc(cells * 4);
    const pSegs = r.arena.alloc(maxSegments * 16);
    const pStats = r.arena.alloc(2 * 4);
    const upStart = now();
    r.arena.f32(pVals, cells).set(input.values);
    this.lastUploadMs = now() - upStart;
    this.lastUploadBytes = cells * 4;

    const status = r.exports.pg_marching_squares(
      input.cols, input.rows, pVals, input.isoLevel, input.insideAbove ? 1 : 0,
      input.originX, input.originY, input.stepX, input.stepY,
      pSegs, maxSegments, pStats
    );
    // ABI asymmetry again: unlike collision, this kernel returns STATUS_OK and
    // reports its results through stats_out as [segmentCount, ambiguousCells].
    // They are written as f32 words, so they are read back with f32(), not i32().
    const failed = this.statusToResult<MarchingSquaresOutput>(status, started);
    if (failed) return failed;

    const rbStart = now();
    const stats = r.arena.f32(pStats, 2);
    const segmentCount = stats[0];
    const ambiguousCells = stats[1];
    const segments = r.arena.f32(pSegs, segmentCount * 4).slice();
    this.lastReadbackMs = now() - rbStart;
    this.lastReadbackBytes = segmentCount * 16 + 8;

    return {
      ok: true,
      value: { segments, segmentCount, ambiguousCells },
      elapsedMs: now() - started,
      backend: this.capabilities.kind,
    };
  }

  async constraintProjection(
    input: ConstraintProjectionInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<ConstraintProjectionOutput>> {
    const started = now();
    const r = this.ready();
    if (!r) return this.unavailable();
    void options;
    const n = input.regionCount;
    r.arena.begin();
    r.arena.reserve(n * 12 + 8);

    const pCx = r.arena.alloc(n * 4);
    const pCy = r.arena.alloc(n * 4);
    const pRad = r.arena.alloc(n * 4);
    const pCorr = r.arena.alloc(4);
    const upStart = now();
    r.arena.f32(pCx, n).set(input.centreX);
    r.arena.f32(pCy, n).set(input.centreY);
    r.arena.f32(pRad, n).set(input.radius);
    this.lastUploadMs = now() - upStart;
    this.lastUploadBytes = n * 12;

    const status = r.exports.pg_constraint_projection(
      n, pCx, pCy, pRad, input.minimumSpacing, input.iterations, input.relaxation, pCorr
    );
    const failed = this.statusToResult<ConstraintProjectionOutput>(status, started);
    if (failed) return failed;

    const rbStart = now();
    const centreX = r.arena.f32(pCx, n).slice();
    const centreY = r.arena.f32(pCy, n).slice();
    // corrections_out is written as an f32 word (see src/lib.rs), so read it as f32.
    const corrections = r.arena.f32(pCorr, 1)[0];
    this.lastReadbackMs = now() - rbStart;
    this.lastReadbackBytes = n * 8 + 4;

    return {
      ok: true,
      value: { centreX, centreY, corrections },
      elapsedMs: now() - started,
      backend: this.capabilities.kind,
    };
  }


  private unsupportedKernel<T>(kernel: KernelName): DispatchResult<T> {
    return {
      ok: false,
      error: { code: "unsupported-kernel", message: `not implemented in the wasm backend: ${kernel}` },
      elapsedMs: 0,
      backend: "wasm",
    };
  }
  async polygonIntersectionBatch(
    input: PolygonIntersectionBatchInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<PolygonIntersectionBatchOutput>> {
    const started = now();
    const r = this.ready();
    if (!r) return this.unavailable();
    void options;
    const vertCount = input.vertices.length / 2;
    const ringCount = input.ringSizes.length;
    const pairCount = input.pairs.length / 2;
    r.arena.begin();
    r.arena.reserve(vertCount * 8 + ringCount * 4 + pairCount * 8 + pairCount + 4 + 64);
    const pVerts = r.arena.alloc(vertCount * 8);
    const pSizes = r.arena.alloc(ringCount * 4);
    const pPairs = r.arena.alloc(pairCount * 8);
    const pFlags = r.arena.alloc(pairCount);
    const pHits = r.arena.alloc(4);
    const upStart = now();
    r.arena.f32(pVerts, vertCount * 2).set(input.vertices);
    r.arena.i32(pSizes, ringCount).set(input.ringSizes);
    r.arena.i32(pPairs, pairCount * 2).set(input.pairs);
    this.lastUploadMs = now() - upStart;
    const status = r.exports.pg_polygon_intersection_batch(
      pVerts, vertCount, pSizes, ringCount, pPairs, pairCount, pFlags, pHits
    );
    const failed = this.statusToResult<PolygonIntersectionBatchOutput>(status, started);
    if (failed) return failed;
    const rbStart = now();
    const flags = r.arena.u8(pFlags, pairCount).slice();
    const intersectingPairs = r.arena.i32(pHits, 1)[0];
    this.lastReadbackMs = now() - rbStart;
    return { ok: true, value: { flags, intersectingPairs }, elapsedMs: now() - started, backend: this.capabilities.kind };
  }
  async polygonOffsetBatch(
    input: PolygonOffsetBatchInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<PolygonOffsetBatchOutput>> {
    const started = now();
    const r = this.ready();
    if (!r) return this.unavailable();
    void options;
    const vertCount = input.vertices.length / 2;
    const ringCount = input.ringSizes.length;
    r.arena.begin();
    r.arena.reserve(vertCount * 16 + ringCount * 8 + 64);
    const pVerts = r.arena.alloc(vertCount * 8);
    const pSizes = r.arena.alloc(ringCount * 4);
    const pDeltas = r.arena.alloc(ringCount * 4);
    const pOut = r.arena.alloc(vertCount * 8);
    const upStart = now();
    r.arena.f32(pVerts, vertCount * 2).set(input.vertices);
    r.arena.i32(pSizes, ringCount).set(input.ringSizes);
    r.arena.f32(pDeltas, ringCount).set(input.deltas);
    this.lastUploadMs = now() - upStart;
    const status = r.exports.pg_polygon_offset_batch(
      pVerts, vertCount, pSizes, ringCount, pDeltas, input.miterLimit, pOut
    );
    const failed = this.statusToResult<PolygonOffsetBatchOutput>(status, started);
    if (failed) return failed;
    const rbStart = now();
    const vertices = r.arena.f32(pOut, vertCount * 2).slice();
    this.lastReadbackMs = now() - rbStart;
    return { ok: true, value: { vertices }, elapsedMs: now() - started, backend: this.capabilities.kind };
  }
  async spatialHashBuild(
    input: SpatialHashBuildInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<SpatialHashBuildOutput>> {
    const started = now();
    const r = this.ready();
    if (!r) return this.unavailable();
    void options;
    const n = input.count;
    r.arena.begin();
    r.arena.reserve(n * 20 + 64);
    const pX = r.arena.alloc(n * 4);
    const pY = r.arena.alloc(n * 4);
    const pBo = r.arena.alloc(n * 4);
    const pSo = r.arena.alloc(n * 4);
    const pSb = r.arena.alloc(n * 4);
    const upStart = now();
    r.arena.f32(pX, n).set(input.x);
    r.arena.f32(pY, n).set(input.y);
    this.lastUploadMs = now() - upStart;
    const status = r.exports.pg_spatial_hash_build(
      n, pX, pY, input.cellSize, input.bucketCount, pBo, pSo, pSb
    );
    const failed = this.statusToResult<SpatialHashBuildOutput>(status, started);
    if (failed) return failed;
    const rbStart = now();
    const bucketOf = r.arena.i32(pBo, n).slice();
    const sortedOrder = r.arena.i32(pSo, n).slice();
    const sortedBucket = r.arena.i32(pSb, n).slice();
    this.lastReadbackMs = now() - rbStart;
    return { ok: true, value: { bucketOf, sortedOrder, sortedBucket }, elapsedMs: now() - started, backend: this.capabilities.kind };
  }
  async quadtreeBuild(_i: QuadtreeBuildInput, _o?: DispatchOptions): Promise<DispatchResult<QuadtreeBuildOutput>> { return this.unsupportedKernel("quadtree-build"); }
  async splineBatch(
    input: SplineBatchInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<SplineBatchOutput>> {
    const started = now();
    const r = this.ready();
    if (!r) return this.unavailable();
    void options;
    const vertCount = input.vertices.length / 2;
    const ringCount = input.ringSizes.length;
    r.arena.begin();
    r.arena.reserve(vertCount * 24 + ringCount * 8 + 64);
    const pVerts = r.arena.alloc(vertCount * 8);
    const pSizes = r.arena.alloc(ringCount * 4);
    const pOutV = r.arena.alloc(vertCount * 16);
    const pOutS = r.arena.alloc(ringCount * 4);
    const upStart = now();
    r.arena.f32(pVerts, vertCount * 2).set(input.vertices);
    r.arena.i32(pSizes, ringCount).set(input.ringSizes);
    this.lastUploadMs = now() - upStart;
    const status = r.exports.pg_spline_batch(pVerts, vertCount, pSizes, ringCount, pOutV, pOutS);
    const failed = this.statusToResult<SplineBatchOutput>(status, started);
    if (failed) return failed;
    const rbStart = now();
    const vertices = r.arena.f32(pOutV, vertCount * 4).slice();
    const ringSizes = r.arena.i32(pOutS, ringCount).slice();
    this.lastReadbackMs = now() - rbStart;
    return { ok: true, value: { vertices, ringSizes }, elapsedMs: now() - started, backend: this.capabilities.kind };
  }
  async vectorOpsBatch(
    input: VectorOpsBatchInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<VectorOpsBatchOutput>> {
    const started = now();
    const r = this.ready();
    if (!r) return this.unavailable();
    void options;
    const n = input.a.length;
    r.arena.begin();
    r.arena.reserve(n * 12 + 16);
    const pA = r.arena.alloc(n * 4);
    const pB = r.arena.alloc(n * 4);
    const pOut = r.arena.alloc(n * 4);
    const pDot = r.arena.alloc(8);
    const upStart = now();
    r.arena.f32(pA, n).set(input.a);
    r.arena.f32(pB, n).set(input.b);
    this.lastUploadMs = now() - upStart;
    const status = r.exports.pg_vector_ops(n, pA, pB, input.alpha, pOut, pDot);
    const failed = this.statusToResult<VectorOpsBatchOutput>(status, started);
    if (failed) return failed;
    const rbStart = now();
    const out = r.arena.f32(pOut, n).slice();
    const dot = r.arena.f64(pDot, 1)[0];
    this.lastReadbackMs = now() - rbStart;
    return { ok: true, value: { out, dot }, elapsedMs: now() - started, backend: this.capabilities.kind };
  }

  async dispose(): Promise<void> {
    this.exports = null;
    this.arena = null;
  }
}

/**
 * Mark the backend unavailable.
 *
 * The kernel list is CLEARED as well as the availability flag. A backend that
 * cannot load its artifact implements nothing usable, so advertising six kernels
 * would be exactly the dishonest capability reporting the contract forbids.
 */
function setUnavailable(capabilities: BackendCapabilities, reason: string): void {
  const mutable = capabilities as {
    available: boolean;
    reason?: string;
    kernels: readonly KernelName[];
  };
  mutable.available = false;
  mutable.reason = reason;
  mutable.kernels = [];
}

function now(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}

// Re-export the runtime so callers can probe the artifact (and so the parity
// tests can reach the pg_probe_* entry points) without importing an internal path.
export { loadWasm, simdSupported, STATUS, EXPECTED_ABI_VERSION } from "./wasm-runtime.js";
export type { WasmExports, WasmLoadResult } from "./wasm-runtime.js";

/** Factory mirroring the other backends. */
export function createWasmBackend(options: { readonly wasmPath?: string | URL } = {}): WasmBackend {
  return new WasmBackend(options);
}

/** SIMD variant factory; refuses to init when the built artifact is scalar. */
export function createWasmSimdBackend(options: { readonly wasmPath?: string | URL } = {}): WasmBackend {
  return new WasmBackend({ simd: true, wasmPath: options.wasmPath });
}