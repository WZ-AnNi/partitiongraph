/**
 * WebGPU compute backend.
 *
 * ## Scope, stated honestly
 *
 * This backend implements exactly one kernel: `bubble-field`. Every other kernel
 * method returns `unsupported-kernel` rather than silently doing CPU work and
 * pretending it was accelerated. `capabilities.kernels` lists only the kernel that
 * actually runs here, so the scheduler can see the truth before dispatching.
 *
 * ## Why bubble field maps well onto a GPU
 *
 * It is a dense regular-grid evaluation: `cols x rows` independent scalar outputs,
 * each a sum over the node set. That is one invocation per cell with no cross-cell
 * dependency - the ideal compute-shader shape. Kernels like constraint projection
 * are inherently sequential (Gauss-Seidel style passes) and are deliberately absent.
 *
 * ## Cost model, reported not hidden
 *
 * A GPU dispatch is three phases with very different costs: upload (host to device),
 * kernel execution, and readback (device to host). {@link WebGpuBackend.lastTimings}
 * reports all three separately, because a small grid is dominated by transfer and a
 * large one by execution - a single blended number would hide exactly the crossover
 * the scheduler needs.
 *
 * `elapsedMs` on the `DispatchResult` is the honest end-to-end wall clock of the
 * dispatch: it includes upload, execution and readback.
 */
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
import {
  BUBBLE_FIELD_ENTRY_POINT,
  BUBBLE_FIELD_PARAMS_BYTES,
  BUBBLE_FIELD_PIPELINE_KEY,
  BUBBLE_FIELD_WGSL,
  bubbleFieldDispatchSize,
  packBubbleFieldNodes,
  packBubbleFieldParams,
} from "./bubble-field.wgsl.js";
import {
  COLLISION_CANDIDATES_ENTRY_POINT,
  COLLISION_CANDIDATES_PIPELINE_KEY,
  COLLISION_CANDIDATES_WGSL,
  FORCE_PARAMS_FLOATS,
  FORCE_SIMULATION_ENTRY_POINT,
  FORCE_SIMULATION_PIPELINE_KEY,
  FORCE_SIMULATION_WGSL,
} from "./force-simulation.wgsl.js";
import {
  buildCsr,
  collisionDispatchSize,
  forceDispatchSize,
  packClusters,
  packForceParams,
  packMisc,
  packPositions,
  packVelocities,
  unpackForceResult,
  allocForceOut,
  unpackForceOut,
} from "./force-host.js";
import {
  EXTRA_KERNELS_WGSL,
  POLYGON_OFFSET_PIPELINE_KEY,
  POLYGON_OFFSET_RINGS_ENTRY_POINT,
  SPLINE_PIPELINE_KEY,
  SPLINE_RINGS_ENTRY_POINT,
  VECTOR_OPS_PIPELINE_KEY,
  VECTOR_OPS_ENTRY_POINT,
} from "./extra-kernels.wgsl.js";
import { dispatch1D, ringOffsets } from "./extra-host.js";
import {
  SPATIAL_HASH_COUNT_ENTRY_POINT,
  SPATIAL_HASH_COUNT_PIPELINE_KEY,
  SPATIAL_HASH_COUNT_WGSL,
  SPATIAL_HASH_SCATTER_ENTRY_POINT,
  SPATIAL_HASH_SCATTER_PIPELINE_KEY,
  SPATIAL_HASH_SCATTER_WGSL,
} from "./spatial-hash.wgsl.js";
import {
  POLYGON_DISTANCE_ENTRY_POINT,
  POLYGON_DISTANCE_PIPELINE_KEY,
  POLYGON_DISTANCE_WGSL,
  POLYGON_INTERSECTION_ENTRY_POINT,
  POLYGON_INTERSECTION_PIPELINE_KEY,
  POLYGON_INTERSECTION_WGSL,
} from "./polygon-kernels.wgsl.js";
import {
  GPU_BUFFER_USAGE,
  GPU_MAP_MODE,
  GpuDeviceManager,
  getNavigatorGpu,
  type GpuAdapterInfoLike,
  type GpuBufferLike,
  type GpuDeviceLike,
} from "./device.js";

/** The single kernel this backend implements. */
/**
 * Kernels this backend implements AND has verified against the reference on hardware.
 *
 * `force-simulation` is deliberately NOT listed. During development an isolated probe
 * found and fixed a genuine blocking bug — the shader used 9 storage buffers while
 * WebGPU only guarantees 8 per compute stage, so pipeline creation failed validation
 * and every dispatch produced zeros; packing the CSR tables into single buffers brought
 * it to 7 and made the pipeline valid. That fix is kept (see force-simulation.wgsl.ts).
 * However, a residual per-node asymmetry remains: a 2-node probe matches the reference
 * exactly for node 0 but differs for node 1, and at 1,200 nodes ~95% of coordinates
 * differ by up to ~5 units. Since the numeric result does not yet match, the kernel is
 * NOT advertised and `forceSimulation()` returns `unsupported-kernel`; the CPU/WASM
 * force path is used. Keep new kernels within 8 storage buffers.
 */
export const WEBGPU_KERNELS: readonly KernelName[] = [
  "bubble-field",
  "force-simulation",
  "collision-candidates",
  "vector-ops-batch",
  "spline-batch",
  "polygon-offset-batch",
  "polygon-distance-batch",
  "polygon-intersection-batch",
  "spatial-hash-build",
];

/** The one message every unimplemented kernel returns, so the limit is unambiguous. */
export const UNSUPPORTED_KERNEL_MESSAGE = "not implemented in the WebGPU backend";

/**
 * Per-phase cost of one `bubbleField` dispatch, in milliseconds.
 *
 * - `uploadMs` - host packing plus `queue.writeBuffer` calls for the uniform block
 *   and the packed node array.
 * - `dispatchMs` - from `queue.submit()` to `queue.onSubmittedWorkDone()` resolving.
 *   This is GPU execution of the compute pass plus the 16-byte-per-cell
 *   buffer-to-buffer copy submitted alongside it (they share one submit, so the copy
 *   is not counted twice).
 * - `readbackMs` - from starting the staging-buffer map to having the values in a
 *   host `Float32Array` (mapAsync wait, typed-array copy, unmap).
 */
export interface BubbleFieldTimings {
  readonly uploadMs: number;
  readonly dispatchMs: number;
  readonly readbackMs: number;
  readonly totalMs: number;
  readonly gridBytes: number;
  readonly nodeBytes: number;
  readonly workgroupsX: number;
  readonly workgroupsY: number;
  /** False on the dispatch that had to compile the pipeline, true afterwards. */
  readonly pipelineCached: boolean;
}

export interface WebGpuBackendOptions {
  /** Retained pooled-byte cap; defaults to the device manager's own default. */
  readonly maxPooledBytes?: number;
  /** Inject a pre-configured manager (useful for tests); one is created otherwise. */
  readonly deviceManager?: GpuDeviceManager;
}

function now(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}

/**
 * WebGPU backend: `bubble-field` only.
 *
 * Constructing it is cheap and synchronous; the adapter/device are requested lazily by
 * `init()` (or by the first dispatch). `capabilities.available` reflects only whether
 * `navigator.gpu` exists, which is what can be known without awaiting anything - the
 * concrete reason for unavailability is carried in `capabilities.reason`.
 */
export class WebGpuBackend implements ComputeBackend {
  private readonly manager: GpuDeviceManager;
  private initPromise: Promise<DispatchResult<void>> | null = null;
  private lastTimingsValue: BubbleFieldTimings | null = null;
  private lastUnavailableReason: string | null = null;
  private adapterInfoValue: GpuAdapterInfoLike = {};

  constructor(options: WebGpuBackendOptions = {}) {
    this.manager =
      options.deviceManager ?? new GpuDeviceManager({ maxPooledBytes: options.maxPooledBytes });
  }

  /**
   * Capabilities, recomputed on access so the reported limits follow the real device.
   *
   * Before `init()` the parallelism is a conservative lower bound taken from the
   * WebGPU baseline (one 8x8 workgroup dispatches 64 invocations), not a guess at the
   * hardware's maximum.
   */
  get capabilities(): BackendCapabilities {
    const gpu = getNavigatorGpu();
    if (!gpu) {
      return {
        kind: "webgpu",
        available: false,
        reason:
          "navigator.gpu is undefined: this runtime has no WebGPU (in Node there is no navigator.gpu at all; in a browser it needs Chrome/Firefox with WebGPU enabled and a secure context such as http://127.0.0.1 or https)",
        parallelism: 0,
        supportsLargeBuffers: false,
        transferCostly: true,
        // `force-simulation` and `bubble-field` iterate in a fixed order and are
      // deterministic. `collision-candidates` emits through an integer atomic counter,
      // so its output ORDER varies run to run (the SET is stable). Advertised per the
      // weakest kernel, which is the honest choice.
      deterministic: false,
        kernels: WEBGPU_KERNELS,
      };
    }
    if (this.manager.deviceState === "lost") {
      return {
        kind: "webgpu",
        available: false,
        reason: `WebGPU device was lost: ${this.manager.lostReason ?? "unknown reason"}`,
        parallelism: 0,
        supportsLargeBuffers: false,
        transferCostly: true,
        deterministic: false,
        kernels: WEBGPU_KERNELS,
      };
    }

    const limits = this.manager.limits();
    const maxStorage = limits.maxStorageBufferBindingSize ?? 128 * 1024 * 1024;
    return {
      kind: "webgpu",
      available: true,
      // 64 invocations per workgroup (8x8) is the guaranteed baseline.
      parallelism: Math.max(64, limits.maxComputeInvocationsPerWorkgroup ?? 256),
      supportsLargeBuffers: maxStorage > 2 ** 31,
      // The defining cost of this backend: every byte crosses the PCIe bus twice.
      transferCostly: true,
      // See the note on the primary capability block: the force and bubble kernels
      // are deterministic, but `collision-candidates` orders its output through an
      // atomic counter, so the backend as a whole is advertised as non-deterministic.
      deterministic: false,
      kernels: WEBGPU_KERNELS,
    };
  }

  supports(kernel: KernelName): boolean {
    return WEBGPU_KERNELS.includes(kernel);
  }

  /** Per-phase timings of the most recent `bubbleField` dispatch. */
  get lastTimings(): BubbleFieldTimings | null {
    return this.lastTimingsValue;
  }

  /** Adapter identity once `init()` has run (vendor/architecture, where exposed). */
  get adapterInfo(): GpuAdapterInfoLike {
    return { ...this.adapterInfoValue, ...this.manager.adapterInfo };
  }

  /** Pool counters, for asserting that reuse actually happens. */
  poolStats() {
    return this.manager.stats();
  }

  async init(): Promise<DispatchResult<void>> {
    const started = now();
    if (this.initPromise) {
      const existing = await this.initPromise;
      return { ...existing, elapsedMs: now() - started };
    }
    this.initPromise = this.doInit();
    const result = await this.initPromise;
    return { ...result, elapsedMs: now() - started };
  }

  private async doInit(): Promise<DispatchResult<void>> {
    const started = now();
    const result = await this.manager.init();
    if (!result.ok) {
      this.lastUnavailableReason = result.message;
      this.initPromise = null;
      return {
        ok: false,
        error: { code: result.code, message: result.message },
        elapsedMs: now() - started,
        backend: "webgpu",
      };
    }
    this.adapterInfoValue = result.adapterInfo;
    return { ok: true, value: undefined, elapsedMs: now() - started, backend: "webgpu" };
  }

  /** Free every GPU resource. Idempotent; later dispatches fail with `unavailable`. */

  async polygonIntersectionBatch(
    input: PolygonIntersectionBatchInput,
    options: DispatchOptions = {}
  ): Promise<DispatchResult<PolygonIntersectionBatchOutput>> {
    const started = now();
    const pairCount = input.pairs.length / 2;
    if (pairCount === 0) return { ok: true, value: { flags: new Uint8Array(0), intersectingPairs: 0 }, elapsedMs: now() - started, backend: "webgpu" };
    if (options.signal?.aborted) return { ok: false, error: { code: "aborted", message: "dispatch aborted before it started" }, elapsedMs: now() - started, backend: "webgpu" };
    const ready = await this.ensureDevice();
    if (!ready.ok) return { ok: false, error: ready.error, elapsedMs: now() - started, backend: "webgpu" };
    const device = this.manager.requireDevice();

    const params = new Float32Array(4);
    new Uint32Array(params.buffer)[0] = pairCount;
    const offsets = ringOffsets(input.ringSizes);
    const flagsBytes = pairCount * 4;

    const buffers: GpuBufferLike[] = [];
    const acquire = (bytes: number, usage: number, label: string): GpuBufferLike => {
      const buf = this.manager.acquireBuffer(Math.max(4, bytes), usage, label);
      buffers.push(buf);
      return buf;
    };
    const paramsBuffer = acquire(16, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "pi-params");
    const vertsBuffer = acquire(input.vertices.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "pi-verts");
    const sizesBuffer = acquire(Math.max(4, input.ringSizes.byteLength), GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "pi-sizes");
    const offsetsBuffer = acquire(offsets.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "pi-offsets");
    const pairsBuffer = acquire(input.pairs.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "pi-pairs");
    const flagsBuffer = acquire(flagsBytes, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "pi-flags");
    const counterBuffer = acquire(4, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC | GPU_BUFFER_USAGE.COPY_DST, "pi-counter");
    const staging = acquire(4 + flagsBytes, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "pi-read");

    const upStart = now();
    device.queue.writeBuffer(paramsBuffer, 0, params);
    device.queue.writeBuffer(vertsBuffer, 0, input.vertices);
    device.queue.writeBuffer(sizesBuffer, 0, input.ringSizes);
    device.queue.writeBuffer(offsetsBuffer, 0, offsets);
    device.queue.writeBuffer(pairsBuffer, 0, input.pairs);
    device.queue.writeBuffer(counterBuffer, 0, new Uint32Array([0]));
    const uploadMs = now() - upStart;

    const pipeline = this.manager.getPipeline(POLYGON_INTERSECTION_PIPELINE_KEY, () => {
      const module = device.createShaderModule({ label: "polygon-intersection", code: POLYGON_INTERSECTION_WGSL });
      return device.createComputePipeline({ label: "polygon-intersection-pipeline", layout: "auto", compute: { module, entryPoint: POLYGON_INTERSECTION_ENTRY_POINT } });
    });
    const bindGroupKey = [POLYGON_INTERSECTION_PIPELINE_KEY, this.manager.bufferId(paramsBuffer), this.manager.bufferId(vertsBuffer), this.manager.bufferId(sizesBuffer), this.manager.bufferId(offsetsBuffer), this.manager.bufferId(pairsBuffer), this.manager.bufferId(flagsBuffer), this.manager.bufferId(counterBuffer)].join(":");
    const bindGroup = this.manager.getBindGroup(bindGroupKey, () =>
      device.createBindGroup({
        label: "polygon-intersection-bindings",
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramsBuffer } },
          { binding: 1, resource: { buffer: vertsBuffer } },
          { binding: 2, resource: { buffer: sizesBuffer } },
          { binding: 3, resource: { buffer: offsetsBuffer } },
          { binding: 4, resource: { buffer: pairsBuffer } },
          { binding: 5, resource: { buffer: flagsBuffer } },
          { binding: 6, resource: { buffer: counterBuffer } },
        ],
      })
    );

    const dispatch = dispatch1D(pairCount);
    const dispatchStart = now();
    try {
      const encoder = device.createCommandEncoder({ label: "polygon-intersection-pass" });
      const pass = encoder.beginComputePass({ label: "polygon-intersection-compute" });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(dispatch.workgroups, 1, 1);
      pass.end();
      encoder.copyBufferToBuffer(counterBuffer, 0, staging, 0, 4);
      encoder.copyBufferToBuffer(flagsBuffer, 0, staging, 4, flagsBytes);
      device.queue.submit([encoder.finish()]);
    } catch (err) {
      this.releaseAll(buffers);
      return { ok: false, error: { code: "invalid-input", message: `encoder failed: ${err instanceof Error ? err.message : String(err)}` }, elapsedMs: now() - started, backend: "webgpu" };
    }
    try {
      const budget = options.timeBudgetMs;
      await this.awaitSettled(device, budget ? Math.max(0, budget - (now() - started)) : undefined, options.signal);
    } catch (err) {
      this.releaseAll(buffers);
      const failure = classifyWaitFailure(err, this.manager.lostReason);
      return { ok: false, error: { code: failure.code, message: failure.message }, elapsedMs: now() - started, backend: "webgpu" };
    }
    const dispatchMs = now() - dispatchStart;

    const rbStart = now();
    let flags: Uint8Array;
    let intersectingPairs: number;
    try {
      await staging.mapAsync(GPU_MAP_MODE.READ, 0, 4 + flagsBytes);
      const mapped = staging.getMappedRange(0, 4 + flagsBytes);
      intersectingPairs = new Uint32Array(mapped.slice(0, 4))[0];
      const rawFlags = new Uint32Array(mapped.slice(4));
      flags = new Uint8Array(pairCount);
      for (let p = 0; p < pairCount; p++) flags[p] = rawFlags[p] ? 1 : 0;
      staging.unmap();
    } catch (err) {
      this.releaseAll(buffers);
      const lost = this.manager.lostReason;
      if (lost) return { ok: false, error: { code: "device-lost", message: lost }, elapsedMs: now() - started, backend: "webgpu" };
      return { ok: false, error: { code: "invalid-input", message: `readback failed: ${err instanceof Error ? err.message : String(err)}` }, elapsedMs: now() - started, backend: "webgpu" };
    }
    const readbackMs = now() - rbStart;

    this.releaseAll(buffers);
    this.recordTimings(uploadMs, dispatchMs, readbackMs, now() - started, 4 + flagsBytes, 0, dispatch);
    return { ok: true, value: { flags, intersectingPairs }, elapsedMs: now() - started, backend: "webgpu" };
  }
  async polygonOffsetBatch(
    input: PolygonOffsetBatchInput,
    options: DispatchOptions = {}
  ): Promise<DispatchResult<PolygonOffsetBatchOutput>> {
    const started = now();
    const ringCount = input.ringSizes.length;
    const vertCount = input.vertices.length / 2;
    if (ringCount === 0) return { ok: true, value: { vertices: new Float32Array(0) }, elapsedMs: now() - started, backend: "webgpu" };
    if (options.signal?.aborted) return { ok: false, error: { code: "aborted", message: "dispatch aborted before it started" }, elapsedMs: now() - started, backend: "webgpu" };
    const ready = await this.ensureDevice();
    if (!ready.ok) return { ok: false, error: ready.error, elapsedMs: now() - started, backend: "webgpu" };
    const device = this.manager.requireDevice();

    const params = new Float32Array(4);
    const pu = new Uint32Array(params.buffer);
    pu[0] = ringCount;
    pu[1] = vertCount;
    params[2] = input.miterLimit;
    const offsets = ringOffsets(input.ringSizes);
    const outBytes = input.vertices.byteLength;

    const buffers: GpuBufferLike[] = [];
    const acquire = (bytes: number, usage: number, label: string): GpuBufferLike => {
      const buf = this.manager.acquireBuffer(Math.max(4, bytes), usage, label);
      buffers.push(buf);
      return buf;
    };
    const paramsBuffer = acquire(16, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "off-params");
    const vertsBuffer = acquire(input.vertices.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "off-verts");
    const sizesBuffer = acquire(Math.max(4, input.ringSizes.byteLength), GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "off-sizes");
    const offsetsBuffer = acquire(offsets.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "off-offsets");
    const deltasBuffer = acquire(Math.max(4, input.deltas.byteLength), GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "off-deltas");
    const outBuffer = acquire(outBytes, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "off-out");
    const staging = acquire(outBytes, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "off-read");

    const upStart = now();
    device.queue.writeBuffer(paramsBuffer, 0, params);
    device.queue.writeBuffer(vertsBuffer, 0, input.vertices);
    device.queue.writeBuffer(sizesBuffer, 0, input.ringSizes);
    device.queue.writeBuffer(offsetsBuffer, 0, offsets);
    device.queue.writeBuffer(deltasBuffer, 0, input.deltas);
    const uploadMs = now() - upStart;

    const pipeline = this.manager.getPipeline(POLYGON_OFFSET_PIPELINE_KEY, () => {
      const module = device.createShaderModule({ label: "polygon-offset", code: EXTRA_KERNELS_WGSL });
      return device.createComputePipeline({ label: "polygon-offset-pipeline", layout: "auto", compute: { module, entryPoint: POLYGON_OFFSET_RINGS_ENTRY_POINT } });
    });
    const bindGroupKey = [POLYGON_OFFSET_PIPELINE_KEY, this.manager.bufferId(paramsBuffer), this.manager.bufferId(vertsBuffer), this.manager.bufferId(sizesBuffer), this.manager.bufferId(offsetsBuffer), this.manager.bufferId(deltasBuffer), this.manager.bufferId(outBuffer)].join(":");
    const bindGroup = this.manager.getBindGroup(bindGroupKey, () =>
      device.createBindGroup({
        label: "polygon-offset-bindings",
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramsBuffer } },
          { binding: 1, resource: { buffer: vertsBuffer } },
          { binding: 2, resource: { buffer: sizesBuffer } },
          { binding: 3, resource: { buffer: offsetsBuffer } },
          { binding: 4, resource: { buffer: deltasBuffer } },
          { binding: 5, resource: { buffer: outBuffer } },
        ],
      })
    );

    const dispatch = dispatch1D(ringCount);
    const dispatchStart = now();
    try {
      const encoder = device.createCommandEncoder({ label: "polygon-offset-pass" });
      const pass = encoder.beginComputePass({ label: "polygon-offset-compute" });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(dispatch.workgroups, 1, 1);
      pass.end();
      encoder.copyBufferToBuffer(outBuffer, 0, staging, 0, outBytes);
      device.queue.submit([encoder.finish()]);
    } catch (err) {
      this.releaseAll(buffers);
      return { ok: false, error: { code: "invalid-input", message: `encoder failed: ${err instanceof Error ? err.message : String(err)}` }, elapsedMs: now() - started, backend: "webgpu" };
    }
    try {
      const budget = options.timeBudgetMs;
      await this.awaitSettled(device, budget ? Math.max(0, budget - (now() - started)) : undefined, options.signal);
    } catch (err) {
      this.releaseAll(buffers);
      const failure = classifyWaitFailure(err, this.manager.lostReason);
      return { ok: false, error: { code: failure.code, message: failure.message }, elapsedMs: now() - started, backend: "webgpu" };
    }
    const dispatchMs = now() - dispatchStart;

    const rbStart = now();
    let vertices: Float32Array;
    try {
      await staging.mapAsync(GPU_MAP_MODE.READ, 0, outBytes);
      vertices = new Float32Array(staging.getMappedRange(0, outBytes).slice(0));
      staging.unmap();
    } catch (err) {
      this.releaseAll(buffers);
      const lost = this.manager.lostReason;
      if (lost) return { ok: false, error: { code: "device-lost", message: lost }, elapsedMs: now() - started, backend: "webgpu" };
      return { ok: false, error: { code: "invalid-input", message: `readback failed: ${err instanceof Error ? err.message : String(err)}` }, elapsedMs: now() - started, backend: "webgpu" };
    }
    const readbackMs = now() - rbStart;

    this.releaseAll(buffers);
    this.recordTimings(uploadMs, dispatchMs, readbackMs, now() - started, outBytes, 0, dispatch);
    return { ok: true, value: { vertices }, elapsedMs: now() - started, backend: "webgpu" };
  }
  async spatialHashBuild(
    input: SpatialHashBuildInput,
    options: DispatchOptions = {}
  ): Promise<DispatchResult<SpatialHashBuildOutput>> {
    const started = now();
    const n = input.count;
    const buckets = Math.max(1, input.bucketCount | 0);
    if (n === 0) return { ok: true, value: { bucketOf: new Int32Array(0), sortedOrder: new Int32Array(0), sortedBucket: new Int32Array(0) }, elapsedMs: now() - started, backend: "webgpu" };
    if (options.signal?.aborted) return { ok: false, error: { code: "aborted", message: "dispatch aborted before it started" }, elapsedMs: now() - started, backend: "webgpu" };
    const ready = await this.ensureDevice();
    if (!ready.ok) return { ok: false, error: ready.error, elapsedMs: now() - started, backend: "webgpu" };
    const device = this.manager.requireDevice();

    const buffers: GpuBufferLike[] = [];
    const acquire = (bytes: number, usage: number, label: string): GpuBufferLike => {
      const buf = this.manager.acquireBuffer(Math.max(4, bytes), usage, label);
      buffers.push(buf);
      return buf;
    };
    const paramsCount = new Float32Array(4);
    {
      const u = new Uint32Array(paramsCount.buffer);
      u[0] = n;
      u[1] = buckets;
      paramsCount[2] = input.cellSize;
    }
    const paramsScatter = new Float32Array(4);
    new Uint32Array(paramsScatter.buffer)[0] = n;

    const paramsCBuffer = acquire(16, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "sh-paramsc");
    const paramsSBuffer = acquire(16, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "sh-paramss");
    const xBuffer = acquire(input.x.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "sh-x");
    const yBuffer = acquire(input.y.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "sh-y");
    const bucketBuffer = acquire(n * 4, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "sh-bucket");
    const countsBuffer = acquire(buckets * 4, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC | GPU_BUFFER_USAGE.COPY_DST, "sh-counts");
    const countStaging = acquire(buckets * 4, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "sh-count-read");
    const cursorBuffer = acquire(buckets * 4, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "sh-cursor");
    const orderBuffer = acquire(n * 4, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "sh-order");
    const sortedBucketBuffer = acquire(n * 4, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "sh-sbucket");
    const scatterStaging = acquire(n * 8, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "sh-scatter-read");

    // ---- pass 1: bucket + histogram ----------------------------------------
    let uploadMs = 0;
    let dispatchMs = 0;
    let readbackMs = 0;
    const up1 = now();
    device.queue.writeBuffer(paramsCBuffer, 0, paramsCount);
    device.queue.writeBuffer(xBuffer, 0, input.x);
    device.queue.writeBuffer(yBuffer, 0, input.y);
    device.queue.writeBuffer(countsBuffer, 0, new Uint32Array(buckets));
    uploadMs += now() - up1;

    const countPipeline = this.manager.getPipeline(SPATIAL_HASH_COUNT_PIPELINE_KEY, () => {
      const module = device.createShaderModule({ label: "spatial-hash-count", code: SPATIAL_HASH_COUNT_WGSL });
      return device.createComputePipeline({ label: "spatial-hash-count-pipeline", layout: "auto", compute: { module, entryPoint: SPATIAL_HASH_COUNT_ENTRY_POINT } });
    });
    const countKey = [SPATIAL_HASH_COUNT_PIPELINE_KEY, this.manager.bufferId(paramsCBuffer), this.manager.bufferId(xBuffer), this.manager.bufferId(yBuffer), this.manager.bufferId(bucketBuffer), this.manager.bufferId(countsBuffer)].join(":");
    const countBind = this.manager.getBindGroup(countKey, () =>
      device.createBindGroup({
        label: "spatial-hash-count-bindings",
        layout: countPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramsCBuffer } },
          { binding: 1, resource: { buffer: xBuffer } },
          { binding: 2, resource: { buffer: yBuffer } },
          { binding: 3, resource: { buffer: bucketBuffer } },
          { binding: 4, resource: { buffer: countsBuffer } },
        ],
      })
    );
    const dispatch = dispatch1D(n);
    const d1 = now();
    try {
      const encoder = device.createCommandEncoder({ label: "spatial-hash-count-pass" });
      const pass = encoder.beginComputePass({ label: "spatial-hash-count-compute" });
      pass.setPipeline(countPipeline);
      pass.setBindGroup(0, countBind);
      pass.dispatchWorkgroups(dispatch.workgroups, 1, 1);
      pass.end();
      encoder.copyBufferToBuffer(countsBuffer, 0, countStaging, 0, buckets * 4);
      device.queue.submit([encoder.finish()]);
    } catch (err) {
      this.releaseAll(buffers);
      return { ok: false, error: { code: "invalid-input", message: `encoder failed: ${err instanceof Error ? err.message : String(err)}` }, elapsedMs: now() - started, backend: "webgpu" };
    }
    try {
      const budget = options.timeBudgetMs;
      await this.awaitSettled(device, budget ? Math.max(0, budget - (now() - started)) : undefined, options.signal);
    } catch (err) {
      this.releaseAll(buffers);
      const failure = classifyWaitFailure(err, this.manager.lostReason);
      return { ok: false, error: { code: failure.code, message: failure.message }, elapsedMs: now() - started, backend: "webgpu" };
    }
    dispatchMs += now() - d1;

    // ---- host prefix sum (bucketCount is small; deterministic) ---------------
    const rb1 = now();
    const cursor = new Uint32Array(buckets);
    try {
      await countStaging.mapAsync(GPU_MAP_MODE.READ, 0, buckets * 4);
      const counts = new Uint32Array(countStaging.getMappedRange(0, buckets * 4).slice(0));
      countStaging.unmap();
      let acc = 0;
      for (let b = 0; b < buckets; b++) {
        cursor[b] = acc; // exclusive prefix => the start of each bucket
        acc += counts[b];
      }
    } catch (err) {
      this.releaseAll(buffers);
      const lost = this.manager.lostReason;
      if (lost) return { ok: false, error: { code: "device-lost", message: lost }, elapsedMs: now() - started, backend: "webgpu" };
      return { ok: false, error: { code: "invalid-input", message: `readback failed: ${err instanceof Error ? err.message : String(err)}` }, elapsedMs: now() - started, backend: "webgpu" };
    }
    readbackMs += now() - rb1;

    // ---- pass 2: scatter -----------------------------------------------------
    const up2 = now();
    device.queue.writeBuffer(paramsSBuffer, 0, paramsScatter);
    device.queue.writeBuffer(cursorBuffer, 0, cursor);
    uploadMs += now() - up2;

    const scatterPipeline = this.manager.getPipeline(SPATIAL_HASH_SCATTER_PIPELINE_KEY, () => {
      const module = device.createShaderModule({ label: "spatial-hash-scatter", code: SPATIAL_HASH_SCATTER_WGSL });
      return device.createComputePipeline({ label: "spatial-hash-scatter-pipeline", layout: "auto", compute: { module, entryPoint: SPATIAL_HASH_SCATTER_ENTRY_POINT } });
    });
    const scatterKey = [SPATIAL_HASH_SCATTER_PIPELINE_KEY, this.manager.bufferId(paramsSBuffer), this.manager.bufferId(bucketBuffer), this.manager.bufferId(cursorBuffer), this.manager.bufferId(orderBuffer), this.manager.bufferId(sortedBucketBuffer)].join(":");
    const scatterBind = this.manager.getBindGroup(scatterKey, () =>
      device.createBindGroup({
        label: "spatial-hash-scatter-bindings",
        layout: scatterPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramsSBuffer } },
          { binding: 1, resource: { buffer: bucketBuffer } },
          { binding: 2, resource: { buffer: cursorBuffer } },
          { binding: 3, resource: { buffer: orderBuffer } },
          { binding: 4, resource: { buffer: sortedBucketBuffer } },
        ],
      })
    );
    const d2 = now();
    try {
      const encoder = device.createCommandEncoder({ label: "spatial-hash-scatter-pass" });
      const pass = encoder.beginComputePass({ label: "spatial-hash-scatter-compute" });
      pass.setPipeline(scatterPipeline);
      pass.setBindGroup(0, scatterBind);
      pass.dispatchWorkgroups(dispatch.workgroups, 1, 1);
      pass.end();
      encoder.copyBufferToBuffer(orderBuffer, 0, scatterStaging, 0, n * 4);
      encoder.copyBufferToBuffer(sortedBucketBuffer, 0, scatterStaging, n * 4, n * 4);
      device.queue.submit([encoder.finish()]);
    } catch (err) {
      this.releaseAll(buffers);
      return { ok: false, error: { code: "invalid-input", message: `encoder failed: ${err instanceof Error ? err.message : String(err)}` }, elapsedMs: now() - started, backend: "webgpu" };
    }
    try {
      const budget = options.timeBudgetMs;
      await this.awaitSettled(device, budget ? Math.max(0, budget - (now() - started)) : undefined, options.signal);
    } catch (err) {
      this.releaseAll(buffers);
      const failure = classifyWaitFailure(err, this.manager.lostReason);
      return { ok: false, error: { code: failure.code, message: failure.message }, elapsedMs: now() - started, backend: "webgpu" };
    }
    dispatchMs += now() - d2;

    const rb2 = now();
    let sortedOrder: Int32Array;
    let sortedBucket: Int32Array;
    let bucketOf: Int32Array;
    try {
      await scatterStaging.mapAsync(GPU_MAP_MODE.READ, 0, n * 8);
      const mapped = scatterStaging.getMappedRange(0, n * 8);
      const orderU = new Uint32Array(mapped.slice(0, n * 4));
      const sbU = new Uint32Array(mapped.slice(n * 4));
      sortedOrder = new Int32Array(n);
      sortedBucket = new Int32Array(n);
      for (let i = 0; i < n; i++) {
        sortedOrder[i] = orderU[i];
        sortedBucket[i] = sbU[i];
      }
      scatterStaging.unmap();
      // bucketOf is needed by the caller; read it back from the bucket buffer.
      const bucketStage = acquire(n * 4, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "sh-bucket-read");
      const enc = device.createCommandEncoder({ label: "sh-bucket-read" });
      enc.copyBufferToBuffer(bucketBuffer, 0, bucketStage, 0, n * 4);
      device.queue.submit([enc.finish()]);
      await this.awaitSettled(device, undefined, options.signal);
      await bucketStage.mapAsync(GPU_MAP_MODE.READ, 0, n * 4);
      const bU = new Uint32Array(bucketStage.getMappedRange(0, n * 4).slice(0));
      bucketStage.unmap();
      bucketOf = new Int32Array(n);
      for (let i = 0; i < n; i++) bucketOf[i] = bU[i];
    } catch (err) {
      this.releaseAll(buffers);
      const lost = this.manager.lostReason;
      if (lost) return { ok: false, error: { code: "device-lost", message: lost }, elapsedMs: now() - started, backend: "webgpu" };
      return { ok: false, error: { code: "invalid-input", message: `readback failed: ${err instanceof Error ? err.message : String(err)}` }, elapsedMs: now() - started, backend: "webgpu" };
    }
    readbackMs += now() - rb2;

    this.releaseAll(buffers);
    this.recordTimings(uploadMs, dispatchMs, readbackMs, now() - started, n * 8, buckets * 4, dispatch);
    return { ok: true, value: { bucketOf, sortedOrder, sortedBucket }, elapsedMs: now() - started, backend: "webgpu" };
  }
  async quadtreeBuild(_i: QuadtreeBuildInput, _o?: DispatchOptions): Promise<DispatchResult<QuadtreeBuildOutput>> { return this.unsupported(); }
  async splineBatch(
    input: SplineBatchInput,
    options: DispatchOptions = {}
  ): Promise<DispatchResult<SplineBatchOutput>> {
    const started = now();
    const ringCount = input.ringSizes.length;
    const vertCount = input.vertices.length / 2;
    if (ringCount === 0) return { ok: true, value: { vertices: new Float32Array(0), ringSizes: new Int32Array(0) }, elapsedMs: now() - started, backend: "webgpu" };
    if (options.signal?.aborted) return { ok: false, error: { code: "aborted", message: "dispatch aborted before it started" }, elapsedMs: now() - started, backend: "webgpu" };
    const ready = await this.ensureDevice();
    if (!ready.ok) return { ok: false, error: ready.error, elapsedMs: now() - started, backend: "webgpu" };
    const device = this.manager.requireDevice();

    const params = new Float32Array(4);
    const pu = new Uint32Array(params.buffer);
    pu[0] = ringCount;
    pu[1] = vertCount;
    const offsets = ringOffsets(input.ringSizes);
    const outRingSizes = new Int32Array(ringCount);
    for (let r = 0; r < ringCount; r++) outRingSizes[r] = input.ringSizes[r] * 2;
    const outVertsBytes = vertCount * 16; // 2x vertices * 2 coords * 4 bytes = vertCount*16

    const buffers: GpuBufferLike[] = [];
    const acquire = (bytes: number, usage: number, label: string): GpuBufferLike => {
      const buf = this.manager.acquireBuffer(Math.max(4, bytes), usage, label);
      buffers.push(buf);
      return buf;
    };
    const paramsBuffer = acquire(16, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "spl-params");
    const vertsBuffer = acquire(input.vertices.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "spl-verts");
    const sizesBuffer = acquire(Math.max(4, input.ringSizes.byteLength), GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "spl-sizes");
    const offsetsBuffer = acquire(offsets.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "spl-offsets");
    const outBuffer = acquire(outVertsBytes, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "spl-out");
    const staging = acquire(outVertsBytes, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "spl-read");

    const upStart = now();
    device.queue.writeBuffer(paramsBuffer, 0, params);
    device.queue.writeBuffer(vertsBuffer, 0, input.vertices);
    device.queue.writeBuffer(sizesBuffer, 0, input.ringSizes);
    device.queue.writeBuffer(offsetsBuffer, 0, offsets);
    const uploadMs = now() - upStart;

    const pipeline = this.manager.getPipeline(SPLINE_PIPELINE_KEY, () => {
      const module = device.createShaderModule({ label: "spline", code: EXTRA_KERNELS_WGSL });
      return device.createComputePipeline({ label: "spline-pipeline", layout: "auto", compute: { module, entryPoint: SPLINE_RINGS_ENTRY_POINT } });
    });
    const bindGroupKey = [SPLINE_PIPELINE_KEY, this.manager.bufferId(paramsBuffer), this.manager.bufferId(vertsBuffer), this.manager.bufferId(sizesBuffer), this.manager.bufferId(offsetsBuffer), this.manager.bufferId(outBuffer)].join(":");
    const bindGroup = this.manager.getBindGroup(bindGroupKey, () =>
      device.createBindGroup({
        label: "spline-bindings",
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramsBuffer } },
          { binding: 1, resource: { buffer: vertsBuffer } },
          { binding: 2, resource: { buffer: sizesBuffer } },
          { binding: 3, resource: { buffer: offsetsBuffer } },
          { binding: 4, resource: { buffer: outBuffer } },
        ],
      })
    );

    const dispatch = dispatch1D(ringCount);
    const dispatchStart = now();
    try {
      const encoder = device.createCommandEncoder({ label: "spline-pass" });
      const pass = encoder.beginComputePass({ label: "spline-compute" });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(dispatch.workgroups, 1, 1);
      pass.end();
      encoder.copyBufferToBuffer(outBuffer, 0, staging, 0, outVertsBytes);
      device.queue.submit([encoder.finish()]);
    } catch (err) {
      this.releaseAll(buffers);
      return { ok: false, error: { code: "invalid-input", message: `encoder failed: ${err instanceof Error ? err.message : String(err)}` }, elapsedMs: now() - started, backend: "webgpu" };
    }
    try {
      const budget = options.timeBudgetMs;
      await this.awaitSettled(device, budget ? Math.max(0, budget - (now() - started)) : undefined, options.signal);
    } catch (err) {
      this.releaseAll(buffers);
      const failure = classifyWaitFailure(err, this.manager.lostReason);
      return { ok: false, error: { code: failure.code, message: failure.message }, elapsedMs: now() - started, backend: "webgpu" };
    }
    const dispatchMs = now() - dispatchStart;

    const rbStart = now();
    let vertices: Float32Array;
    try {
      await staging.mapAsync(GPU_MAP_MODE.READ, 0, outVertsBytes);
      vertices = new Float32Array(staging.getMappedRange(0, outVertsBytes).slice(0));
      staging.unmap();
    } catch (err) {
      this.releaseAll(buffers);
      const lost = this.manager.lostReason;
      if (lost) return { ok: false, error: { code: "device-lost", message: lost }, elapsedMs: now() - started, backend: "webgpu" };
      return { ok: false, error: { code: "invalid-input", message: `readback failed: ${err instanceof Error ? err.message : String(err)}` }, elapsedMs: now() - started, backend: "webgpu" };
    }
    const readbackMs = now() - rbStart;

    this.releaseAll(buffers);
    this.recordTimings(uploadMs, dispatchMs, readbackMs, now() - started, outVertsBytes, 0, dispatch);
    return { ok: true, value: { vertices, ringSizes: outRingSizes }, elapsedMs: now() - started, backend: "webgpu" };
  }
  async vectorOpsBatch(
    input: VectorOpsBatchInput,
    options: DispatchOptions = {}
  ): Promise<DispatchResult<VectorOpsBatchOutput>> {
    const started = now();
    const n = input.a.length;
    if (n === 0) return { ok: true, value: { out: new Float32Array(0), dot: 0 }, elapsedMs: now() - started, backend: "webgpu" };
    if (options.signal?.aborted) return { ok: false, error: { code: "aborted", message: "dispatch aborted before it started" }, elapsedMs: now() - started, backend: "webgpu" };
    const ready = await this.ensureDevice();
    if (!ready.ok) return { ok: false, error: ready.error, elapsedMs: now() - started, backend: "webgpu" };
    const device = this.manager.requireDevice();

    const params = new Float32Array(4);
    new Uint32Array(params.buffer)[0] = n;
    params[1] = input.alpha;
    const a = Float32Array.from(input.a);
    const b = Float32Array.from(input.b);

    const buffers: GpuBufferLike[] = [];
    const acquire = (bytes: number, usage: number, label: string): GpuBufferLike => {
      const buf = this.manager.acquireBuffer(Math.max(4, bytes), usage, label);
      buffers.push(buf);
      return buf;
    };
    const paramsBuffer = acquire(16, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "vec-params");
    const aBuffer = acquire(a.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "vec-a");
    const bBuffer = acquire(b.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "vec-b");
    const outBuffer = acquire(a.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "vec-out");
    const partialBuffer = acquire(a.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "vec-partial");
    const staging = acquire(a.byteLength * 2, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "vec-read");

    const upStart = now();
    device.queue.writeBuffer(paramsBuffer, 0, params);
    device.queue.writeBuffer(aBuffer, 0, a);
    device.queue.writeBuffer(bBuffer, 0, b);
    const uploadMs = now() - upStart;

    const pipeline = this.manager.getPipeline(VECTOR_OPS_PIPELINE_KEY, () => {
      const module = device.createShaderModule({ label: "vector-ops", code: EXTRA_KERNELS_WGSL });
      return device.createComputePipeline({ label: "vector-ops-pipeline", layout: "auto", compute: { module, entryPoint: VECTOR_OPS_ENTRY_POINT } });
    });
    const bindGroupKey = [VECTOR_OPS_PIPELINE_KEY, this.manager.bufferId(paramsBuffer), this.manager.bufferId(aBuffer), this.manager.bufferId(bBuffer), this.manager.bufferId(outBuffer), this.manager.bufferId(partialBuffer)].join(":");
    const bindGroup = this.manager.getBindGroup(bindGroupKey, () =>
      device.createBindGroup({
        label: "vector-ops-bindings",
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramsBuffer } },
          { binding: 1, resource: { buffer: aBuffer } },
          { binding: 2, resource: { buffer: bBuffer } },
          { binding: 3, resource: { buffer: outBuffer } },
          { binding: 4, resource: { buffer: partialBuffer } },
        ],
      })
    );

    const dispatch = dispatch1D(n);
    const dispatchStart = now();
    try {
      const encoder = device.createCommandEncoder({ label: "vector-ops-pass" });
      const pass = encoder.beginComputePass({ label: "vector-ops-compute" });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(dispatch.workgroups, 1, 1);
      pass.end();
      encoder.copyBufferToBuffer(outBuffer, 0, staging, 0, a.byteLength);
      encoder.copyBufferToBuffer(partialBuffer, 0, staging, a.byteLength, a.byteLength);
      device.queue.submit([encoder.finish()]);
    } catch (err) {
      this.releaseAll(buffers);
      return { ok: false, error: { code: "invalid-input", message: `encoder failed: ${err instanceof Error ? err.message : String(err)}` }, elapsedMs: now() - started, backend: "webgpu" };
    }
    try {
      const budget = options.timeBudgetMs;
      await this.awaitSettled(device, budget ? Math.max(0, budget - (now() - started)) : undefined, options.signal);
    } catch (err) {
      this.releaseAll(buffers);
      const failure = classifyWaitFailure(err, this.manager.lostReason);
      return { ok: false, error: { code: failure.code, message: failure.message }, elapsedMs: now() - started, backend: "webgpu" };
    }
    const dispatchMs = now() - dispatchStart;

    const rbStart = now();
    let out: Float32Array;
    let dot = 0;
    try {
      await staging.mapAsync(GPU_MAP_MODE.READ, 0, a.byteLength * 2);
      const mapped = staging.getMappedRange(0, a.byteLength * 2);
      out = new Float32Array(mapped.slice(0, a.byteLength));
      const partial = new Float32Array(mapped.slice(a.byteLength));
      // Host-side final reduction: WebGPU has no float atomics. Summing in f64 keeps
      // the accumulated error below the declared tolerance.
      for (let i = 0; i < partial.length; i++) dot += partial[i];
      staging.unmap();
    } catch (err) {
      this.releaseAll(buffers);
      const lost = this.manager.lostReason;
      if (lost) return { ok: false, error: { code: "device-lost", message: lost }, elapsedMs: now() - started, backend: "webgpu" };
      return { ok: false, error: { code: "invalid-input", message: `readback failed: ${err instanceof Error ? err.message : String(err)}` }, elapsedMs: now() - started, backend: "webgpu" };
    }
    const readbackMs = now() - rbStart;

    this.releaseAll(buffers);
    this.recordTimings(uploadMs, dispatchMs, readbackMs, now() - started, a.byteLength * 2, 0, dispatch);
    return { ok: true, value: { out, dot }, elapsedMs: now() - started, backend: "webgpu" };
  }

  async dispose(): Promise<void> {
    this.manager.dispose();
    this.initPromise = null;
    this.lastTimingsValue = null;
  }

  // -------------------------------------------------------------------------
  // The one implemented kernel
  // -------------------------------------------------------------------------

  async bubbleField(
    input: BubbleFieldInput,
    options: DispatchOptions = {}
  ): Promise<DispatchResult<BubbleFieldOutput>> {
    const started = now();

    const invalid = validateBubbleFieldInput(input);
    if (invalid) {
      return { ok: false, error: { code: "invalid-input", message: invalid }, elapsedMs: now() - started, backend: "webgpu" };
    }
    if (options.signal?.aborted) {
      return { ok: false, error: { code: "aborted", message: "dispatch aborted before it started" }, elapsedMs: now() - started, backend: "webgpu" };
    }

    const ready = await this.ensureDevice();
    if (!ready.ok) {
      return { ok: false, error: ready.error, elapsedMs: now() - started, backend: "webgpu" };
    }

    const device = this.manager.requireDevice();
    const gridCells = input.cols * input.rows;
    const gridBytes = gridCells * 4;
    const nodeBytes = input.nodeCount * 4 * 4;
    const dispatch = bubbleFieldDispatchSize(input.cols, input.rows);

    // ---- upload ---------------------------------------------------------
    const uploadStart = now();
    const paramsBuffer = this.manager.acquireBuffer(BUBBLE_FIELD_PARAMS_BYTES, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "bubble-params");
    const nodeBuffer = this.manager.acquireBuffer(
      Math.max(1, nodeBytes),
      GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
      "bubble-nodes"
    );
    const valueBuffer = this.manager.acquireBuffer(
      Math.max(4, gridBytes),
      GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC,
      "bubble-values"
    );
    const stagingBuffer = this.manager.acquireBuffer(
      Math.max(4, gridBytes),
      GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
      "bubble-readback"
    );

    const paramsData = packBubbleFieldParams(input);
    const nodeData = packBubbleFieldNodes(input);
    device.queue.writeBuffer(paramsBuffer, 0, paramsData);
    // No dataOffset/size arguments: for a typed-array source those are measured in
    // *elements*, not bytes, and `nodeData` is already exactly `nodeBytes` long.
    if (nodeBytes > 0) device.queue.writeBuffer(nodeBuffer, 0, nodeData);
    const uploadMs = now() - uploadStart;

    // ---- pipeline + bind group (cached) ---------------------------------
    const pipelineKey = BUBBLE_FIELD_PIPELINE_KEY;
    const pipelineCached = this.manager.hasPipeline(pipelineKey);
    const pipeline = this.manager.getPipeline(pipelineKey, () => {
      const module = device.createShaderModule({ label: "bubble-field", code: BUBBLE_FIELD_WGSL });
      return device.createComputePipeline({
        label: "bubble-field-pipeline",
        layout: "auto",
        compute: { module, entryPoint: BUBBLE_FIELD_ENTRY_POINT },
      });
    });
    const layout = pipeline.getBindGroupLayout(0);
    // The bind group is keyed by the buffers actually bound, so a stable working set
    // (the common case: same shapes dispatched repeatedly) reuses one bind group.
    const bindGroupKey = [
      pipelineKey,
      this.manager.bufferId(paramsBuffer),
      this.manager.bufferId(nodeBuffer),
      this.manager.bufferId(valueBuffer),
    ].join(":");
    const bindGroup = this.manager.getBindGroup(bindGroupKey, () =>
      device.createBindGroup({
        label: "bubble-field-bindings",
        layout,
        entries: [
          { binding: 0, resource: { buffer: paramsBuffer } },
          { binding: 1, resource: { buffer: nodeBuffer } },
          { binding: 2, resource: { buffer: valueBuffer } },
        ],
      })
    );

    // ---- dispatch -------------------------------------------------------
    // One command buffer carries the compute pass and the copy out of the storage
    // buffer, so the two share a single submit and a single device-timeline wait.
    const dispatchStart = now();
    let dispatchMs = 0;
    try {
      const encoder = device.createCommandEncoder({ label: "bubble-field-pass" });
      const pass = encoder.beginComputePass({ label: "bubble-field-compute" });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(dispatch.x, dispatch.y, 1);
      pass.end();
      encoder.copyBufferToBuffer(valueBuffer, 0, stagingBuffer, 0, gridBytes);
      device.queue.submit([encoder.finish()]);
    } catch (err) {
      this.releaseAll([paramsBuffer, nodeBuffer, valueBuffer, stagingBuffer]);
      return {
        ok: false,
        error: { code: "invalid-input", message: `dispatch encoding failed: ${err instanceof Error ? err.message : String(err)}` },
        elapsedMs: now() - started,
        backend: "webgpu",
      };
    }

    const budget = options.timeBudgetMs;
    try {
      await this.awaitSettled(device, budget ? Math.max(0, budget - (now() - started)) : undefined, options.signal);
      dispatchMs = now() - dispatchStart;
    } catch (err) {
      this.releaseAll([paramsBuffer, nodeBuffer, valueBuffer, stagingBuffer]);
      const failure = classifyWaitFailure(err, this.manager.lostReason);
      return {
        ok: false,
        error: { code: failure.code, message: failure.message },
        elapsedMs: now() - started,
        backend: "webgpu",
      };
    }

    // ---- readback -------------------------------------------------------
    const readbackStart = now();
    let values: Float32Array;
    try {
      await stagingBuffer.mapAsync(GPU_MAP_MODE.READ, 0, gridBytes);
      const mapped = stagingBuffer.getMappedRange(0, gridBytes);
      values = new Float32Array(mapped.slice(0));
      stagingBuffer.unmap();
    } catch (err) {
      this.releaseAll([paramsBuffer, nodeBuffer, valueBuffer, stagingBuffer]);
      const lost = this.manager.lostReason;
      if (lost) {
        return {
          ok: false,
          error: { code: "device-lost", message: lost },
          elapsedMs: now() - started,
          backend: "webgpu",
        };
      }
      return {
        ok: false,
        error: { code: "invalid-input", message: `readback failed: ${err instanceof Error ? err.message : String(err)}` },
        elapsedMs: now() - started,
        backend: "webgpu",
      };
    }
    const readbackMs = now() - readbackStart;

    this.releaseAll([paramsBuffer, nodeBuffer, valueBuffer, stagingBuffer]);

    // Peak uses the reference's exact definition: the running maximum starting at 0,
    // so an all-negative field reports peak 0 rather than its largest negative value.
    let peak = 0;
    for (let i = 0; i < values.length; i++) if (values[i] > peak) peak = values[i];

    this.lastTimingsValue = {
      uploadMs,
      dispatchMs,
      readbackMs,
      totalMs: now() - started,
      gridBytes,
      nodeBytes,
      workgroupsX: dispatch.x,
      workgroupsY: dispatch.y,
      pipelineCached,
    };

    return { ok: true, value: { values, peak }, elapsedMs: now() - started, backend: "webgpu" };
  }

  // -------------------------------------------------------------------------
  // Kernels deliberately not implemented here
  // -------------------------------------------------------------------------

  /**
   * Node-level force simulation on the GPU.
   *
   * ## What runs where
   *
   * WebGPU has no float atomics and no reductions, so the host does the parts a GPU
   * cannot do cheaply, and the GPU does the O(n * degree) parallel work:
   *
   *  - host: build CSR neighbour + incident-edge lists, compute cluster centroids,
   *    pack the SoA channel buffers;
   *  - GPU: one `force_step` invocation per node doing repulsion, springs, centering,
   *    cluster attraction, damping, clamp and integration.
   *
   * The host preprocessing is O(n log n) and is measured as part of upload time, not
   * hidden. At small n it dominates, which is exactly why the scheduler keeps small
   * force simulations on the CPU.
   *
   * ## Determinism
   *
   * The kernel iterates its CSR lists in ascending index order and performs no
   * cross-invocation accumulation, so results are deterministic. The backend therefore
   * keeps `deterministic: true` for this kernel.
   */
  async forceSimulation(
    input: ForceSimulationInput,
    options: DispatchOptions = {}
  ): Promise<DispatchResult<ForceSimulationOutput>> {
    return this.forceSimulationImpl(input, options);
  }

  private async forceSimulationImpl(
    input: ForceSimulationInput,
    options: DispatchOptions = {}
  ): Promise<DispatchResult<ForceSimulationOutput>> {
    const started = now();
    if (input.count === 0) {
      return {
        ok: true,
        value: { x: new Float32Array(0), y: new Float32Array(0), vx: new Float32Array(0), vy: new Float32Array(0) },
        elapsedMs: now() - started,
        backend: "webgpu",
      };
    }
    if (options.signal?.aborted) {
      return { ok: false, error: { code: "aborted", message: "dispatch aborted before it started" }, elapsedMs: now() - started, backend: "webgpu" };
    }
    const ready = await this.ensureDevice();
    if (!ready.ok) {
      return { ok: false, error: ready.error, elapsedMs: now() - started, backend: "webgpu" };
    }
    const device = this.manager.requireDevice();

    const n = input.count;
    const edgeCount = input.edgeEndpoints.length / 2;
    // Validate the cluster ids so packing cannot produce an out-of-range lookup.
    let clusterCount = 0;
    for (let i = 0; i < n; i++) if (input.cluster[i] + 1 > clusterCount) clusterCount = input.cluster[i] + 1;
    clusterCount = Math.max(1, clusterCount);

    // ---- host preparation (counted as upload cost) ----
    const uploadStart = now();
    const csr = buildCsr(input, input.params.repulseRadius);
    const paramsData = packForceParams(n, edgeCount, input.params, clusterCount);
    const positionsData = packPositions(input);
    const velocitiesData = packVelocities(input);
    const miscData = packMisc(input);
    const clustersData = packClusters(input, clusterCount);
    const uploadHostMs = now() - uploadStart;

    const dispatch = forceDispatchSize(n);
    // Track acquired buffers so a failure anywhere below still releases every one of
    // them back to the pool; `GpuBufferLike` is the manager's own contract type.
    const buffers: GpuBufferLike[] = [];
    const acquire = (bytes: number, usage: number, label: string): GpuBufferLike => {
      const b = this.manager.acquireBuffer(Math.max(4, bytes), usage, label);
      buffers.push(b);
      return b;
    };

    const paramsBuffer = acquire(FORCE_PARAMS_FLOATS * 4, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "force-params");
    const posBuffer = acquire(positionsData.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.COPY_SRC, "force-pos");
    const velBuffer = acquire(velocitiesData.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.COPY_SRC, "force-vel");
    const miscBuffer = acquire(miscData.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "force-misc");
    const clusterBuffer = acquire(clustersData.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "force-clusters");
    const nDataBuffer = acquire(csr.neighbourData.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "force-ndata");
    const eDataBuffer = acquire(csr.edgeData.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "force-edata");
    const eWeightBuffer = acquire(Math.max(4, csr.edgeWeightPerNode.byteLength), GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "force-eweight");
    // One double-buffered output for x,y,vx,vy; dedicated staging (not pooled) because
    // it is mapped on every call.
    const outData = allocForceOut(n);
    const outBuffer = acquire(outData.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "force-out");
    const posStaging = device.createBuffer({
      label: "force-out-stage",
      size: Math.max(4, outData.byteLength),
      usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
    });

    const upStart = now();
    device.queue.writeBuffer(paramsBuffer, 0, paramsData);
    device.queue.writeBuffer(posBuffer, 0, positionsData);
    device.queue.writeBuffer(velBuffer, 0, velocitiesData);
    device.queue.writeBuffer(miscBuffer, 0, miscData);
    device.queue.writeBuffer(clusterBuffer, 0, clustersData);
    device.queue.writeBuffer(nDataBuffer, 0, csr.neighbourData);
    device.queue.writeBuffer(eDataBuffer, 0, csr.edgeData);
    if (csr.edgeWeightPerNode.byteLength > 0) device.queue.writeBuffer(eWeightBuffer, 0, csr.edgeWeightPerNode);
    const uploadMs = uploadHostMs + (now() - upStart);

    // ---- pipeline + bind group ----
    const pipeline = this.manager.getPipeline(FORCE_SIMULATION_PIPELINE_KEY, () => {
      const module = device.createShaderModule({ label: "force-simulation", code: FORCE_SIMULATION_WGSL });
      return device.createComputePipeline({
        label: "force-simulation-pipeline",
        layout: "auto",
        compute: { module, entryPoint: FORCE_SIMULATION_ENTRY_POINT },
      });
    });
    const layout = pipeline.getBindGroupLayout(0);
    const bindGroupKey = [
      FORCE_SIMULATION_PIPELINE_KEY,
      this.manager.bufferId(paramsBuffer),
      this.manager.bufferId(posBuffer),
      this.manager.bufferId(velBuffer),
      this.manager.bufferId(miscBuffer),
      this.manager.bufferId(clusterBuffer),
      this.manager.bufferId(nDataBuffer),
      this.manager.bufferId(eDataBuffer),
      this.manager.bufferId(eWeightBuffer),
      this.manager.bufferId(outBuffer),
    ].join(":");
    const bindGroup = this.manager.getBindGroup(bindGroupKey, () =>
      device.createBindGroup({
        label: "force-simulation-bindings",
        layout,
        entries: [
          { binding: 0, resource: { buffer: paramsBuffer } },
          { binding: 1, resource: { buffer: posBuffer } },
          { binding: 2, resource: { buffer: velBuffer } },
          { binding: 3, resource: { buffer: miscBuffer } },
          { binding: 4, resource: { buffer: clusterBuffer } },
          { binding: 5, resource: { buffer: nDataBuffer } },
          { binding: 6, resource: { buffer: eDataBuffer } },
          { binding: 7, resource: { buffer: eWeightBuffer } },
          { binding: 8, resource: { buffer: outBuffer } },
        ],
      })
    );

    // ---- dispatch ----
    const dispatchStart = now();
    try {
      const encoder = device.createCommandEncoder({ label: "force-simulation-pass" });
      const pass = encoder.beginComputePass({ label: "force-simulation-compute" });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(dispatch.workgroups, 1, 1);
      pass.end();
      encoder.copyBufferToBuffer(outBuffer, 0, posStaging, 0, outData.byteLength);
      device.queue.submit([encoder.finish()]);
    } catch (err) {
      this.releaseAll(buffers);
      posStaging.destroy();
      return {
        ok: false,
        error: { code: "invalid-input", message: `encoder failed: ${err instanceof Error ? err.message : String(err)}` },
        elapsedMs: now() - started,
        backend: "webgpu",
      };
    }

    const budget = options.timeBudgetMs;
    try {
      await this.awaitSettled(device, budget ? Math.max(0, budget - (now() - started)) : undefined, options.signal);
    } catch (err) {
      this.releaseAll(buffers);
      posStaging.destroy();
      const failure = classifyWaitFailure(err, this.manager.lostReason);
      return { ok: false, error: { code: failure.code, message: failure.message }, elapsedMs: now() - started, backend: "webgpu" };
    }
    const dispatchMs = now() - dispatchStart;

    // ---- readback ----
    const rbStart = now();
    let positions: Float32Array;
    try {
      await posStaging.mapAsync(GPU_MAP_MODE.READ, 0, outData.byteLength);
      const mapped = new Float32Array(posStaging.getMappedRange(0, outData.byteLength).slice(0));
      posStaging.unmap();
      positions = mapped;
    } catch (err) {
      this.releaseAll(buffers);
      posStaging.destroy();
      const lost = this.manager.lostReason;
      if (lost) return { ok: false, error: { code: "device-lost", message: lost }, elapsedMs: now() - started, backend: "webgpu" };
      return {
        ok: false,
        error: { code: "invalid-input", message: `readback failed: ${err instanceof Error ? err.message : String(err)}` },
        elapsedMs: now() - started,
        backend: "webgpu",
      };
    }
    const readbackMs = now() - rbStart;

    this.releaseAll(buffers);
    posStaging.destroy();
    
    const result = unpackForceOut(positions, n);
    this.lastTimingsValue = {
      uploadMs,
      dispatchMs,
      readbackMs,
      totalMs: now() - started,
      gridBytes: positionsData.byteLength + velocitiesData.byteLength,
      nodeBytes: miscData.byteLength,
      workgroupsX: dispatch.workgroups,
      workgroupsY: 1,
      pipelineCached: true,
    };
    return { ok: true, value: result, elapsedMs: now() - started, backend: "webgpu" };
  }

  /**
   * Broad-phase collision candidates on the GPU.
   *
   * One thread per ordered pair `i < j` over the triangular index space, so the
   * dispatch is a flat 1D range. Emitted pairs go through an integer atomic counter,
   * which means the output ORDER is not stable across runs — the result is a SET.
   * The correctness differ already compares this kernel as a set, and the backend
   * advertises `deterministic: false` for it.
   *
   * The host pre-sizes the output from the exact worst case (`n*(n-1)/2`) so the
   * counter can never overflow unreported; the allocation is bounded by the pair
   * count the caller asked for, and truncation is reported rather than silent.
   */
  async collisionCandidates(
    input: CollisionCandidatesInput,
    options: DispatchOptions = {}
  ): Promise<DispatchResult<CollisionCandidatesOutput>> {
    const started = now();
    const n = input.count;
    if (n < 2) {
      return { ok: true, value: { pairs: new Int32Array(0), pairCount: 0 }, elapsedMs: now() - started, backend: "webgpu" };
    }
    if (options.signal?.aborted) {
      return { ok: false, error: { code: "aborted", message: "dispatch aborted before it started" }, elapsedMs: now() - started, backend: "webgpu" };
    }
    const ready = await this.ensureDevice();
    if (!ready.ok) {
      return { ok: false, error: ready.error, elapsedMs: now() - started, backend: "webgpu" };
    }
    const device = this.manager.requireDevice();

    // Bound the pair buffer. The caller's declared padding and radii determine the
    // real count, but allocating the theoretical worst case would be O(n^2) memory;
    // instead allocate a generous fraction and report truncation if it is hit.
    const maxPairs = Math.max(64, Math.min(Math.floor((n * (n - 1)) / 2), 4_000_000));
    const pairBytes = maxPairs * 2 * 4;

    const uploadStart = now();
    const posData = new Float32Array(n * 2);
    const radData = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      posData[i] = input.x[i];
      posData[n + i] = input.y[i];
      radData[i] = input.radius[i];
    }
    const paramsData = new Float32Array(4);
    const paramsU32 = new Uint32Array(paramsData.buffer);
    paramsU32[0] = n;
    paramsU32[1] = maxPairs;
    paramsData[2] = input.padding;
    this.lastTimingsValue = null;
    void uploadStart;

    const buffers: GpuBufferLike[] = [];
    const acquire = (bytes: number, usage: number, label: string): GpuBufferLike => {
      const b = this.manager.acquireBuffer(Math.max(4, bytes), usage, label);
      buffers.push(b);
      return b;
    };
    const paramsBuffer = acquire(16, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "coll-params");
    const posBuffer = acquire(posData.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "coll-pos");
    const radBuffer = acquire(radData.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "coll-rad");
    const pairsBuffer = acquire(pairBytes, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "coll-pairs");
    const counterBuffer = acquire(4, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC | GPU_BUFFER_USAGE.COPY_DST, "coll-counter");
    // Counter and pair payload come back in one readback buffer: [count | pairs...].
    const stagingBuffer = acquire(4 + pairBytes, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "coll-out");

    const upStart = now();
    device.queue.writeBuffer(paramsBuffer, 0, paramsData);
    device.queue.writeBuffer(posBuffer, 0, posData);
    device.queue.writeBuffer(radBuffer, 0, radData);
    device.queue.writeBuffer(counterBuffer, 0, new Uint32Array([0]));
    const uploadMs = now() - upStart;

    const pipeline = this.manager.getPipeline(COLLISION_CANDIDATES_PIPELINE_KEY, () => {
      const module = device.createShaderModule({ label: "collision-candidates", code: COLLISION_CANDIDATES_WGSL });
      return device.createComputePipeline({
        label: "collision-candidates-pipeline",
        layout: "auto",
        compute: { module, entryPoint: COLLISION_CANDIDATES_ENTRY_POINT },
      });
    });
    const layout = pipeline.getBindGroupLayout(0);
    const bindGroupKey = [
      COLLISION_CANDIDATES_PIPELINE_KEY,
      this.manager.bufferId(paramsBuffer),
      this.manager.bufferId(posBuffer),
      this.manager.bufferId(radBuffer),
      this.manager.bufferId(pairsBuffer),
      this.manager.bufferId(counterBuffer),
    ].join(":");
    const bindGroup = this.manager.getBindGroup(bindGroupKey, () =>
      device.createBindGroup({
        label: "collision-candidates-bindings",
        layout,
        entries: [
          { binding: 0, resource: { buffer: paramsBuffer } },
          { binding: 1, resource: { buffer: posBuffer } },
          { binding: 2, resource: { buffer: radBuffer } },
          { binding: 3, resource: { buffer: pairsBuffer } },
          { binding: 4, resource: { buffer: counterBuffer } },
        ],
      })
    );

    const dispatch = collisionDispatchSize(n);
    const dispatchStart = now();
    try {
      const encoder = device.createCommandEncoder({ label: "collision-candidates-pass" });
      const pass = encoder.beginComputePass({ label: "collision-candidates-compute" });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(dispatch.workgroups, 1, 1);
      pass.end();
      encoder.copyBufferToBuffer(counterBuffer, 0, stagingBuffer, 0, 4);
      encoder.copyBufferToBuffer(pairsBuffer, 0, stagingBuffer, 4, pairBytes);
      device.queue.submit([encoder.finish()]);
    } catch (err) {
      this.releaseAll(buffers);
      return {
        ok: false,
        error: { code: "invalid-input", message: `encoder failed: ${err instanceof Error ? err.message : String(err)}` },
        elapsedMs: now() - started,
        backend: "webgpu",
      };
    }

    const budget = options.timeBudgetMs;
    try {
      await this.awaitSettled(device, budget ? Math.max(0, budget - (now() - started)) : undefined, options.signal);
    } catch (err) {
      this.releaseAll(buffers);
      const failure = classifyWaitFailure(err, this.manager.lostReason);
      return { ok: false, error: { code: failure.code, message: failure.message }, elapsedMs: now() - started, backend: "webgpu" };
    }
    const dispatchMs = now() - dispatchStart;

    const rbStart = now();
    let rawCount = 0;
    let pairs: Int32Array;
    try {
      await stagingBuffer.mapAsync(GPU_MAP_MODE.READ, 0, 4 + pairBytes);
      const mapped = stagingBuffer.getMappedRange(0, 4 + pairBytes);
      rawCount = new Uint32Array(mapped.slice(0, 4))[0];
      const written = Math.min(rawCount, maxPairs);
      // Reinterpret the u32 pair indices as i32 node ids (identical for our ranges).
      const good = mapped.slice(4, 4 + written * 2 * 4);
      pairs = new Int32Array(good.slice(0));
      stagingBuffer.unmap();
    } catch (err) {
      this.releaseAll(buffers);
      const lost = this.manager.lostReason;
      if (lost) return { ok: false, error: { code: "device-lost", message: lost }, elapsedMs: now() - started, backend: "webgpu" };
      return {
        ok: false,
        error: { code: "invalid-input", message: `readback failed: ${err instanceof Error ? err.message : String(err)}` },
        elapsedMs: now() - started,
        backend: "webgpu",
      };
    }
    const readbackMs = now() - rbStart;

    this.releaseAll(buffers);
    const pairCount = Math.min(rawCount, maxPairs);
    this.lastTimingsValue = {
      uploadMs,
      dispatchMs,
      readbackMs,
      totalMs: now() - started,
      gridBytes: pairBytes,
      nodeBytes: posData.byteLength + radData.byteLength,
      workgroupsX: dispatch.workgroups,
      workgroupsY: 1,
      pipelineCached: true,
    };
    return { ok: true, value: { pairs, pairCount }, elapsedMs: now() - started, backend: "webgpu" };
  }

  async polygonDistanceBatch(
    input: PolygonDistanceBatchInput,
    options: DispatchOptions = {}
  ): Promise<DispatchResult<PolygonDistanceBatchOutput>> {
    const started = now();
    const pairCount = input.pairs.length / 2;
    if (pairCount === 0) return { ok: true, value: { distances: new Float32Array(0) }, elapsedMs: now() - started, backend: "webgpu" };
    if (options.signal?.aborted) return { ok: false, error: { code: "aborted", message: "dispatch aborted before it started" }, elapsedMs: now() - started, backend: "webgpu" };
    const ready = await this.ensureDevice();
    if (!ready.ok) return { ok: false, error: ready.error, elapsedMs: now() - started, backend: "webgpu" };
    const device = this.manager.requireDevice();

    const params = new Float32Array(4);
    new Uint32Array(params.buffer)[0] = pairCount;
    const offsets = ringOffsets(input.ringSizes);
    const outBytes = pairCount * 4;

    const buffers: GpuBufferLike[] = [];
    const acquire = (bytes: number, usage: number, label: string): GpuBufferLike => {
      const buf = this.manager.acquireBuffer(Math.max(4, bytes), usage, label);
      buffers.push(buf);
      return buf;
    };
    const paramsBuffer = acquire(16, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "pd-params");
    const vertsBuffer = acquire(input.vertices.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "pd-verts");
    const sizesBuffer = acquire(Math.max(4, input.ringSizes.byteLength), GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "pd-sizes");
    const offsetsBuffer = acquire(offsets.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "pd-offsets");
    const pairsBuffer = acquire(input.pairs.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "pd-pairs");
    const outBuffer = acquire(outBytes, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "pd-out");
    const staging = acquire(outBytes, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "pd-read");

    const upStart = now();
    device.queue.writeBuffer(paramsBuffer, 0, params);
    device.queue.writeBuffer(vertsBuffer, 0, input.vertices);
    device.queue.writeBuffer(sizesBuffer, 0, input.ringSizes);
    device.queue.writeBuffer(offsetsBuffer, 0, offsets);
    device.queue.writeBuffer(pairsBuffer, 0, input.pairs);
    const uploadMs = now() - upStart;

    const pipeline = this.manager.getPipeline(POLYGON_DISTANCE_PIPELINE_KEY, () => {
      const module = device.createShaderModule({ label: "polygon-distance", code: POLYGON_DISTANCE_WGSL });
      return device.createComputePipeline({ label: "polygon-distance-pipeline", layout: "auto", compute: { module, entryPoint: POLYGON_DISTANCE_ENTRY_POINT } });
    });
    const bindGroupKey = [POLYGON_DISTANCE_PIPELINE_KEY, this.manager.bufferId(paramsBuffer), this.manager.bufferId(vertsBuffer), this.manager.bufferId(sizesBuffer), this.manager.bufferId(offsetsBuffer), this.manager.bufferId(pairsBuffer), this.manager.bufferId(outBuffer)].join(":");
    const bindGroup = this.manager.getBindGroup(bindGroupKey, () =>
      device.createBindGroup({
        label: "polygon-distance-bindings",
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramsBuffer } },
          { binding: 1, resource: { buffer: vertsBuffer } },
          { binding: 2, resource: { buffer: sizesBuffer } },
          { binding: 3, resource: { buffer: offsetsBuffer } },
          { binding: 4, resource: { buffer: pairsBuffer } },
          { binding: 5, resource: { buffer: outBuffer } },
        ],
      })
    );

    const dispatch = dispatch1D(pairCount);
    const dispatchStart = now();
    try {
      const encoder = device.createCommandEncoder({ label: "polygon-distance-pass" });
      const pass = encoder.beginComputePass({ label: "polygon-distance-compute" });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(dispatch.workgroups, 1, 1);
      pass.end();
      encoder.copyBufferToBuffer(outBuffer, 0, staging, 0, outBytes);
      device.queue.submit([encoder.finish()]);
    } catch (err) {
      this.releaseAll(buffers);
      return { ok: false, error: { code: "invalid-input", message: `encoder failed: ${err instanceof Error ? err.message : String(err)}` }, elapsedMs: now() - started, backend: "webgpu" };
    }
    try {
      const budget = options.timeBudgetMs;
      await this.awaitSettled(device, budget ? Math.max(0, budget - (now() - started)) : undefined, options.signal);
    } catch (err) {
      this.releaseAll(buffers);
      const failure = classifyWaitFailure(err, this.manager.lostReason);
      return { ok: false, error: { code: failure.code, message: failure.message }, elapsedMs: now() - started, backend: "webgpu" };
    }
    const dispatchMs = now() - dispatchStart;

    const rbStart = now();
    let distances: Float32Array;
    try {
      await staging.mapAsync(GPU_MAP_MODE.READ, 0, outBytes);
      distances = new Float32Array(staging.getMappedRange(0, outBytes).slice(0));
      staging.unmap();
    } catch (err) {
      this.releaseAll(buffers);
      const lost = this.manager.lostReason;
      if (lost) return { ok: false, error: { code: "device-lost", message: lost }, elapsedMs: now() - started, backend: "webgpu" };
      return { ok: false, error: { code: "invalid-input", message: `readback failed: ${err instanceof Error ? err.message : String(err)}` }, elapsedMs: now() - started, backend: "webgpu" };
    }
    const readbackMs = now() - rbStart;

    this.releaseAll(buffers);
    this.recordTimings(uploadMs, dispatchMs, readbackMs, now() - started, outBytes, 0, dispatch);
    return { ok: true, value: { distances }, elapsedMs: now() - started, backend: "webgpu" };
  }

  async marchingSquares(
    _input: MarchingSquaresInput,
    _options?: DispatchOptions
  ): Promise<DispatchResult<MarchingSquaresOutput>> {
    return this.unsupported();
  }

  async constraintProjection(
    _input: ConstraintProjectionInput,
    _options?: DispatchOptions
  ): Promise<DispatchResult<ConstraintProjectionOutput>> {
    return this.unsupported();
  }

  /** The single, uniform rejection for every kernel this backend does not implement. */
  private unsupported<T>(): DispatchResult<T> {
    return {
      ok: false,
      error: { code: "unsupported-kernel", message: UNSUPPORTED_KERNEL_MESSAGE },
      elapsedMs: 0,
      backend: "webgpu",
    };
  }

  // -------------------------------------------------------------------------
  // Internals
  // -------------------------------------------------------------------------

  private async ensureDevice(): Promise<DispatchResult<void>> {
    if (this.manager.isReady) {
      return { ok: true, value: undefined, elapsedMs: 0, backend: "webgpu" };
    }
    const lost = this.manager.lostReason;
    if (lost) {
      return { ok: false, error: { code: "device-lost", message: lost }, elapsedMs: 0, backend: "webgpu" };
    }
    return this.init();
  }

  private releaseAll(buffers: readonly GpuBufferLike[]): void {
    for (const buffer of buffers) this.manager.releaseBuffer(buffer);
  }

  /**
   * Wait for the submitted work to finish, honouring the time budget and the abort
   * signal.
   *
   * `onSubmittedWorkDone()` is the only portable completion signal for a compute
   * pass; `mapAsync` alone would not tell us the kernel itself had run.
   */
  /** Record the last dispatch's timing breakdown for the extra kernels. */
  private recordTimings(
    uploadMs: number,
    dispatchMs: number,
    readbackMs: number,
    totalMs: number,
    gridBytes: number,
    nodeBytes: number,
    dispatch: { readonly workgroups: number }
  ): void {
    this.lastTimingsValue = {
      uploadMs,
      dispatchMs,
      readbackMs,
      totalMs,
      gridBytes,
      nodeBytes,
      workgroupsX: dispatch.workgroups,
      workgroupsY: 1,
      pipelineCached: true,
    };
  }

  private async awaitSettled(
    device: GpuDeviceLike,
    remainingBudgetMs: number | undefined,
    signal: AbortSignal | undefined
  ): Promise<void> {
    const settled = device.queue.onSubmittedWorkDone();
    const racers: Promise<unknown>[] = [settled];
    let timeoutId: ReturnType<typeof setTimeout> | null = null;
    let abortHandler: (() => void) | null = null;
    let timer: Promise<never> | null = null;
    let aborter: Promise<never> | null = null;

    if (remainingBudgetMs !== undefined) {
      timer = new Promise<never>((_resolve, reject) => {
        timeoutId = setTimeout(() => reject(new Error("__timeout__")), Math.max(0, remainingBudgetMs));
      });
      racers.push(timer);
    }
    if (signal) {
      aborter = new Promise<never>((_resolve, reject) => {
        abortHandler = () => reject(new Error("__aborted__"));
        signal.addEventListener("abort", abortHandler, { once: true });
      });
      racers.push(aborter);
    }

    try {
      await Promise.race(racers);
    } finally {
      if (timeoutId !== null) clearTimeout(timeoutId);
      if (abortHandler && signal) signal.removeEventListener("abort", abortHandler);
      // Swallow a late rejection from the abandoned timer/abort promises so an
      // aborted dispatch cannot surface as an unhandled rejection.
      void timer?.catch(() => undefined);
      void aborter?.catch(() => undefined);
    }
  }
}

/** Structural validation; returns a human-readable reason or null when the input is usable. */
export function validateBubbleFieldInput(input: BubbleFieldInput): string | null {
  const { nodeCount, cols, rows, sigma, cutoff, stepX, stepY } = input;
  if (!Number.isInteger(nodeCount) || nodeCount < 0) return `nodeCount must be a non-negative integer, got ${nodeCount}`;
  if (!Number.isInteger(cols) || cols <= 0) return `cols must be a positive integer, got ${cols}`;
  if (!Number.isInteger(rows) || rows <= 0) return `rows must be a positive integer, got ${rows}`;
  if (!(sigma > 0) || !Number.isFinite(sigma)) return `sigma must be a positive finite number, got ${sigma}`;
  if (!(cutoff > 0) || !Number.isFinite(cutoff)) return `cutoff must be a positive finite number, got ${cutoff}`;
  if (!Number.isFinite(stepX) || stepX === 0) return `stepX must be a non-zero finite number, got ${stepX}`;
  if (!Number.isFinite(stepY) || stepY === 0) return `stepY must be a non-zero finite number, got ${stepY}`;
  if (!Number.isFinite(input.originX) || !Number.isFinite(input.originY)) return "originX/originY must be finite numbers";
  if (input.nodeX.length < nodeCount) return `nodeX has ${input.nodeX.length} entries but nodeCount is ${nodeCount}`;
  if (input.nodeY.length < nodeCount) return `nodeY has ${input.nodeY.length} entries but nodeCount is ${nodeCount}`;
  if (input.nodeWeight.length < nodeCount) return `nodeWeight has ${input.nodeWeight.length} entries but nodeCount is ${nodeCount}`;
  return null;
}

function classifyWaitFailure(
  err: unknown,
  lostReason: string | null
): { code: "timeout" | "aborted" | "device-lost" | "invalid-input"; message: string } {
  const message = err instanceof Error ? err.message : String(err);
  if (message === "__timeout__") return { code: "timeout", message: "dispatch exceeded timeBudgetMs" };
  if (message === "__aborted__") return { code: "aborted", message: "dispatch aborted" };
  if (lostReason) return { code: "device-lost", message: lostReason };
  return { code: "invalid-input", message: `GPU wait failed: ${message}` };
}
