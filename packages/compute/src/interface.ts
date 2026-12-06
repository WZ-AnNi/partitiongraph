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
} from "./types.js";

/**
 * A compute backend.
 *
 * Every method returns {@link DispatchResult}, never throws: a compute failure is a
 * value the caller must handle, which is what stops "the GPU silently produced
 * nothing and we rendered an empty frame" from being possible.
 */
export interface ComputeBackend {
  readonly capabilities: BackendCapabilities;

  /** True when this backend implements `kernel`. */
  supports(kernel: KernelName): boolean;

  /** Prepare the backend (compile shaders, instantiate WASM, spawn workers). */
  init(): Promise<DispatchResult<void>>;

  forceSimulation(input: ForceSimulationInput, options?: DispatchOptions): Promise<DispatchResult<ForceSimulationOutput>>;
  collisionCandidates(
    input: CollisionCandidatesInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<CollisionCandidatesOutput>>;
  polygonDistanceBatch(
    input: PolygonDistanceBatchInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<PolygonDistanceBatchOutput>>;
  bubbleField(input: BubbleFieldInput, options?: DispatchOptions): Promise<DispatchResult<BubbleFieldOutput>>;
  marchingSquares(
    input: MarchingSquaresInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<MarchingSquaresOutput>>;
  constraintProjection(
    input: ConstraintProjectionInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<ConstraintProjectionOutput>>;
  polygonIntersectionBatch(
    input: PolygonIntersectionBatchInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<PolygonIntersectionBatchOutput>>;
  polygonOffsetBatch(
    input: PolygonOffsetBatchInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<PolygonOffsetBatchOutput>>;
  spatialHashBuild(
    input: SpatialHashBuildInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<SpatialHashBuildOutput>>;
  quadtreeBuild(input: QuadtreeBuildInput, options?: DispatchOptions): Promise<DispatchResult<QuadtreeBuildOutput>>;
  splineBatch(input: SplineBatchInput, options?: DispatchOptions): Promise<DispatchResult<SplineBatchOutput>>;
  vectorOpsBatch(input: VectorOpsBatchInput, options?: DispatchOptions): Promise<DispatchResult<VectorOpsBatchOutput>>;

  /** Free GPU/worker resources. Idempotent. */
  dispose(): Promise<void>;
}

/** Scan a backend's capabilities without initialising it. */
export interface BackendProbe {
  readonly kind: string;
  probe(): Promise<BackendCapabilities>;
}
