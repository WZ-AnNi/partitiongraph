/**
 * Declarative entry point for PartitionGraph.
 *
 * Describe the graph you want and get a running one back:
 *
 * ```ts
 * import { createPartitionGraph } from "@partitiongraph/partitiongraph";
 *
 * const pg = await createPartitionGraph({
 *   container: "#host",
 *   dataset: "large",
 *   renderer: "spiderweb",
 *   decoupled: true,
 * });
 * ```
 *
 * Every other `@partitiongraph/*` package is an implementation detail unless you need
 * lower-level control.
 */

export { createPartitionGraph } from "./app.js";
export type {
  FrameStats,
  PartitionGraphApp,
  PartitionGraphOptions,
  RendererName,
} from "./types.js";
