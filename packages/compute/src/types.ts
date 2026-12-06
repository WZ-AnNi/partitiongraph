/**
 * Heterogeneous compute layer — shared type vocabulary.
 *
 * The engine must be able to run the same algorithm on TypeScript, Rust/WASM,
 * WASM SIMD, WASM Threads, Workers or WebGPU, and get *the same answer*. This
 * module defines the single set of structures every backend speaks, so a kernel is
 * written once against these types and the backend is a runtime choice.
 *
 * Design rules encoded here:
 *
 *  1. **Flat, transferable data.** Inputs and outputs are typed arrays plus scalars.
 *     No object graphs, no closures — a payload can be structured-cloned to a
 *     worker or uploaded to a GPU buffer without a serialisation pass.
 *  2. **Explicit lifetimes.** `ComputeBuffer` has `release()`; the scheduler tracks
 *     ownership so GPU/worker memory is reclaimed deterministically.
 *  3. **Async + cancellable.** Every dispatch returns a promise with an abort
 *     signal, because a GPU round-trip is inherently asynchronous.
 *  4. **Honest capability reporting.** A backend that cannot run a kernel says so
 *     instead of silently falling back.
 */

export type BackendKind = "typescript" | "ts-worker" | "wasm" | "wasm-simd" | "wasm-threads" | "webgpu";

/** Capability flags a backend advertises. */
export interface BackendCapabilities {
  readonly kind: BackendKind;
  /** Whether this backend is usable in the current environment. */
  readonly available: boolean;
  /** Why it is unavailable, when it is. */
  readonly reason?: string;
  /** Maximum parallel workgroups/threads it can use (1 = serial). */
  readonly parallelism: number;
  /** Whether it supports kernels operating on large (`> 2^32` element) buffers. */
  readonly supportsLargeBuffers: boolean;
  /** Whether data upload/download overhead is non-trivial (GPU: true). */
  readonly transferCostly: boolean;
  /** Whether results are bit-identical to the TypeScript reference. */
  readonly deterministic: boolean;
  /** Kernels this backend implements, by name. */
  readonly kernels: readonly KernelName[];
}

/** Kernels the engine can dispatch. */
export type KernelName =
  | "force-simulation"
  | "collision-candidates"
  | "polygon-distance-batch"
  | "polygon-intersection-batch"
  | "polygon-offset-batch"
  | "bubble-field"
  | "marching-squares"
  | "constraint-projection"
  | "spatial-hash-build"
  | "quadtree-build"
  | "spline-batch"
  | "vector-ops-batch";

/** Cancellation + budgeting for a dispatch. */
export interface DispatchOptions {
  /** Cancel the computation. Backends must honour it as soon as they can. */
  readonly signal?: AbortSignal;
  /** Wall-clock budget; exceeding it fails the dispatch with `timeout`. */
  readonly timeBudgetMs?: number;
  /** Backend-specific tuning hints. */
  readonly hints?: Readonly<Record<string, number>>;
}

export type DispatchErrorCode =
  | "unavailable"
  | "unsupported-kernel"
  | "timeout"
  | "aborted"
  | "device-lost"
  | "invalid-input"
  | "out-of-memory";

export interface DispatchError {
  readonly code: DispatchErrorCode;
  readonly message: string;
}

/** Result of a dispatch: always either data or an explicit failure. */
export type DispatchResult<T> =
  | { readonly ok: true; readonly value: T; readonly elapsedMs: number; readonly backend: BackendKind }
  | { readonly ok: false; readonly error: DispatchError; readonly elapsedMs: number; readonly backend: BackendKind };

// ---------------------------------------------------------------------------
// Kernel payloads (shared by every backend)
// ---------------------------------------------------------------------------

/** Node simulation input, laid out structure-of-arrays. */
export interface ForceSimulationInput {
  readonly count: number;
  readonly x: Float32Array;
  readonly y: Float32Array;
  readonly vx: Float32Array;
  readonly vy: Float32Array;
  readonly radius: Float32Array;
  readonly mass: Float32Array;
  readonly fixed: Uint8Array;
  readonly cluster: Int32Array;
  /** Edge endpoint indices (into the node arrays), 2 per edge. */
  readonly edgeEndpoints: Int32Array;
  readonly edgeWeight: Float32Array;
  readonly params: ForceParams;
}

export interface ForceParams {
  readonly edgeStrength: number;
  readonly edgeLength: number;
  readonly repulsionStrength: number;
  readonly repulsionMinDistance: number;
  readonly clusterStrength: number;
  readonly centeringStrength: number;
  readonly damping: number;
  readonly maxVelocity: number;
  readonly timeStep: number;
  /** Neighbour search radius for repulsion. */
  readonly repulseRadius: number;
}

/** Output positions/velocities. Same layout as the input's mutable arrays. */
export interface ForceSimulationOutput {
  readonly x: Float32Array;
  readonly y: Float32Array;
  readonly vx: Float32Array;
  readonly vy: Float32Array;
}

/** Broad-phase candidate pairs for collision. */
export interface CollisionCandidatesInput {
  readonly count: number;
  readonly x: Float32Array;
  readonly y: Float32Array;
  readonly radius: Float32Array;
  readonly cellSize: number;
  readonly padding: number;
}

export interface CollisionCandidatesOutput {
  /** Flat [i, j, i, j, ...] pairs of node indices that are within contact range. */
  readonly pairs: Int32Array;
  readonly pairCount: number;
}

/** Batched polygon distance: each pair is a closed ring of `ringSizes[k]` vertices. */
export interface PolygonDistanceBatchInput {
  /** Concatenated ring vertices, x then y interleaved: [x0,y0,x1,y1,...]. */
  readonly vertices: Float32Array;
  /** Vertex count per ring. */
  readonly ringSizes: Int32Array;
  /** Pairs to evaluate: [ringA, ringB, ringA, ringB, ...]. */
  readonly pairs: Int32Array;
}

export interface PolygonDistanceBatchOutput {
  readonly distances: Float32Array;
}

/** Bubble field for one cluster, evaluated on a regular grid. */
export interface BubbleFieldInput {
  readonly nodeCount: number;
  readonly nodeX: Float32Array;
  readonly nodeY: Float32Array;
  readonly nodeWeight: Float32Array;
  readonly cols: number;
  readonly rows: number;
  readonly originX: number;
  readonly originY: number;
  readonly stepX: number;
  readonly stepY: number;
  /** Gaussian sigma (same for all nodes in this field). */
  readonly sigma: number;
  /** Kernel truncation radius in world units (typically 3*sigma). */
  readonly cutoff: number;
}

export interface BubbleFieldOutput {
  /** cols*rows scalar values, row-major. */
  readonly values: Float32Array;
  readonly peak: number;
}

/** Marching-squares case classification for a scalar grid. */
export interface MarchingSquaresInput {
  readonly cols: number;
  readonly rows: number;
  readonly values: Float32Array;
  readonly isoLevel: number;
  readonly insideAbove: boolean;
  readonly originX: number;
  readonly originY: number;
  readonly stepX: number;
  readonly stepY: number;
}

export interface MarchingSquaresOutput {
  /** Interpolated contour segments, 4 floats per segment: x0,y0,x1,y1. */
  readonly segments: Float32Array;
  readonly segmentCount: number;
  readonly ambiguousCells: number;
}

/** Batched constraint projection for region separation. */
export interface ConstraintProjectionInput {
  readonly regionCount: number;
  /** Region centre X/Y. */
  readonly centreX: Float32Array;
  readonly centreY: Float32Array;
  /** Effective radius per region (for circle-based separation). */
  readonly radius: Float32Array;
  readonly minimumSpacing: number;
  readonly iterations: number;
  readonly relaxation: number;
}

export interface ConstraintProjectionOutput {
  readonly centreX: Float32Array;
  readonly centreY: Float32Array;
  /** Number of pair corrections applied across all iterations. */
  readonly corrections: number;
}

/* ------------------------------------------------------------------------- *
 * Polygon intersection (boolean, batched)
 *
 * Same ring packing as `PolygonDistanceBatchInput`. For each requested pair the
 * kernel answers "do these two closed rings touch or overlap?". This is the
 * predicate the strict-geometry isolation path needs: a distance of 0 is not
 * enough on its own, because a fully nested ring has positive boundary distance
 * yet must still be treated as an overlap.
 * ------------------------------------------------------------------------- */
export interface PolygonIntersectionBatchInput {
  /** Concatenated ring vertices, x then y interleaved. */
  readonly vertices: Float32Array;
  /** Vertex count per ring. */
  readonly ringSizes: Int32Array;
  /** Pairs to evaluate: [ringA, ringB, ...]. */
  readonly pairs: Int32Array;
}

export interface PolygonIntersectionBatchOutput {
  /** 1 when the pair touches/overlaps, 0 otherwise. One byte per pair. */
  readonly flags: Uint8Array;
  /** Count of intersecting pairs (convenience, = sum of flags). */
  readonly intersectingPairs: number;
}

/**
 * Per-vertex polygon offset (batched).
 *
 * Each vertex is pushed along its mitered normal by `delta` (a negative delta
 * insets). The output keeps the SAME vertex count as the input, which is what
 * makes it a fixed-shape kernel: a full polygon clipper can add or drop vertices,
 * and that is deliberately not what this kernel promises. Mitres longer than
 * `miterLimit * |delta|` are clamped so a sharp spike cannot explode.
 */
export interface PolygonOffsetBatchInput {
  readonly vertices: Float32Array;
  readonly ringSizes: Int32Array;
  /** Offset distance per ring (negative = inset). */
  readonly deltas: Float32Array;
  /** Miter clamp, as a multiple of |delta| (e.g. 2). */
  readonly miterLimit: number;
}

export interface PolygonOffsetBatchOutput {
  /** Offset vertices, same layout and length as the input. */
  readonly vertices: Float32Array;
}

/**
 * Uniform spatial hash construction.
 *
 * Produces, for every point, the integer bucket it falls into and a
 * bucket-sorted permutation of the point indices (counting sort, so the order is
 * deterministic: within a bucket, original index order is preserved). This is the
 * broad-phase index the collision kernel consumes; building it on the compute
 * backend keeps the layout identical across backends.
 */
export interface SpatialHashBuildInput {
  readonly count: number;
  readonly x: Float32Array;
  readonly y: Float32Array;
  /** Cell edge length in world units; must be > 0. */
  readonly cellSize: number;
  /** Number of hash buckets (>= 1). */
  readonly bucketCount: number;
}

export interface SpatialHashBuildOutput {
  /** Bucket index per point, in [0, bucketCount). */
  readonly bucketOf: Int32Array;
  /** Point indices ordered by (bucket, original index). */
  readonly sortedOrder: Int32Array;
  /** Bucket in the same order as `sortedOrder`, so a caller can binary-search. */
  readonly sortedBucket: Int32Array;
}

/**
 * Quadtree construction over a point set.
 *
 * A flat, breadth-first node table. Every node stores its square bounds, either
 * its four child slots (internal) or a contiguous slice of the point permutation
 * (leaf). `nodeCount` says how many of the preallocated slots are used; the
 * caller sizes the table for the worst case.
 */
export interface QuadtreeBuildInput {
  readonly count: number;
  readonly x: Float32Array;
  readonly y: Float32Array;
  readonly boundsMinX: number;
  readonly boundsMinY: number;
  readonly boundsMaxX: number;
  readonly boundsMaxY: number;
  /** Stop subdividing at this depth. */
  readonly maxDepth: number;
  /** A node holding at most this many points becomes a leaf. */
  readonly leafCapacity: number;
}

export interface QuadtreeBuildOutput {
  /** Number of used node slots. */
  readonly nodeCount: number;
  readonly nodeMinX: Float32Array;
  readonly nodeMinY: Float32Array;
  readonly nodeSize: Float32Array;
  /** Index of the first of four children, or -1 for a leaf. */
  readonly nodeFirstChild: Int32Array;
  /** Depth of the node (root = 0). */
  readonly nodeDepth: Int32Array;
  /** First index into `pointOrder` (leaf), or -1 for an internal node. */
  readonly nodeFirstPoint: Int32Array;
  readonly nodePointCount: Int32Array;
  /** Point indices grouped so each leaf owns a contiguous slice. */
  readonly pointOrder: Int32Array;
}

/**
 * Closed-ring smoothing, one Chaikin corner-cutting pass (batched).
 *
 * Each input edge becomes two output points at 1/4 and 3/4 along it, so a ring of
 * m vertices yields 2m. The vertex count is a pure function of the input, which
 * keeps the output array fixed-shape and the result bit-comparable across
 * backends.
 */
export interface SplineBatchInput {
  readonly vertices: Float32Array;
  readonly ringSizes: Int32Array;
}

export interface SplineBatchOutput {
  /** Smoothed vertices: exactly 2 * input vertices per ring. */
  readonly vertices: Float32Array;
  /** Per-ring vertex counts (2 * input). */
  readonly ringSizes: Int32Array;
}

/**
 * Batched vector arithmetic: out = a * alpha + b, plus the dot product of a and b.
 * A deliberately exact kernel (no reordering) so it is a bit-parity reference for
 * the other backends' memory plumbing.
 */
export interface VectorOpsBatchInput {
  readonly a: Float32Array;
  readonly b: Float32Array;
  readonly alpha: number;
}

export interface VectorOpsBatchOutput {
  readonly out: Float32Array;
  readonly dot: number;
}
