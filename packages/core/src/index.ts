/**
 * Public API of @partitiongraph/core — the data model and dataset generator.
 *
 * This is the vocabulary every other package shares: node/edge/cluster views, the graph
 * snapshot, viewports and the generated datasets. PRNG and viewport math internals live on
 * `./internal`.
 */

export type {
  AABB,
  ClusterId,
  EdgeId,
  NodeId,
  RegionId,
  RegionGeometry,
  Vec2,
  Viewport,
  IsolationMode,
  ValidationResult,
  Violation,
  FailureReason,
  RegionValidationStatus,
  SolverOptions,
  SolverResult,
  SolverStatus,
} from "./types.js";

export {
  Graph,
  NodeFlag,
} from "./graph.js";
export type {
  ClusterInit,
  ClusterState,
  EdgeInit,
  EdgeView,
  GraphSnapshot,
  NodeInit,
  NodeView,
} from "./graph.js";

export {
  DATASET_SCALES,
  fittingViewport,
  generateDataset,
  generateScale,
  verifyDataset,
} from "./dataset.js";
export type {
  Dataset,
  DatasetMetadata,
  DatasetScale,
  DatasetSpec,
} from "./dataset.js";
