/**
 * Public API of @partitiongraph/compute.
 *
 * The backend contract (implement {@link ComputeBackend}), the scheduler that routes
 * kernels to backends, the reference TypeScript backend, and the kernel input/output
 * types those signatures use. Scheduler policy and the worker wire protocol live on
 * `./internal`.
 */

export type { ComputeBackend } from "./interface.js";

export type {
  BackendCapabilities,
  BackendKind,
  BubbleFieldInput,
  BubbleFieldOutput,
  CollisionCandidatesInput,
  CollisionCandidatesOutput,
  ConstraintProjectionInput,
  ConstraintProjectionOutput,
  DispatchError,
  DispatchErrorCode,
  DispatchOptions,
  DispatchResult,
  ForceParams,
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
  QuadtreeBuildInput,
  QuadtreeBuildOutput,
  SpatialHashBuildInput,
  SpatialHashBuildOutput,
  SplineBatchInput,
  SplineBatchOutput,
  VectorOpsBatchInput,
  VectorOpsBatchOutput,
} from "./types.js";

export { TypeScriptBackend } from "./typescript-backend.js";
export { ComputeScheduler } from "./scheduler.js";
export { WorkerBackend } from "./worker-backend.js";
export type { WorkerBackendOptions } from "./worker-backend.js";
export { detectEnvironment } from "./capabilities.js";
export type { EnvironmentInfo } from "./capabilities.js";
export {
  checkAgainstReference,
  compareFloats,
  formatReports,
  makeFixtures,
} from "./correctness.js";
export type { CorrectnessOptions, DiagnosticReport, FixtureSet } from "./correctness.js";
