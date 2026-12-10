/**
 * Region-pipeline worker protocol.
 *
 * ## Why packed arrays instead of the GraphSnapshot object (measured)
 *
 * Sending the snapshot as-is structured-clones its whole object graph. At 20k nodes /
 * 80k edges that costs **165 ms** -- more than the pipeline CPU work it was meant to
 * offload (~118 ms), so it would be a net loss.
 *
 * The breakdown is informative: nodes 37.9 ms, **edges 149.6 ms**, clusters 1.5 ms,
 * bounds 0.12 ms. The pipeline never reads edges, so most of that clone is pure waste.
 *
 * Packing just what the pipeline reads into typed arrays:
 *   - structured clone: 0.46 ms
 *   - transfer (zero-copy): 0.19 ms
 * i.e. ~350x cheaper, which is what makes offloading worthwhile at all.
 *
 * ## Lag is safe (measured)
 *
 * The pipeline does not feed back into node positions: `{layout:false, regions:true}`
 * ticks move 0 of 5000 nodes while `{layout:true}` ticks move 4949. Geometry may
 * therefore come from the previous frame. With geometry 2 frames stale: containment
 * 0.0% outside (1 node in 5000), boundary separation still exactly 24.000 px, zero
 * touching pairs -- a cell is defined by cluster centroids, which move 5-6 px/frame.
 */

import type { AABB, ClusterState } from "@partitiongraph/core";
import type { PipelineOptions, PipelineResult } from "./pipeline.js";

/** Flat, transferable view of everything one pipeline run needs. */
export interface PackedPipelineInput {
  readonly count: number;
  /** Node positions, x then y per node. */
  readonly x: Float32Array;
  readonly y: Float32Array;
  readonly radius: Float32Array;
  readonly clusterOf: Int32Array;
  /** Cluster states (small: one per cluster). */
  readonly clusters: readonly ClusterState[];
  readonly bounds: AABB;
  readonly version: number;
}

export interface PipelineRequest {
  readonly id: number;
  readonly input: PackedPipelineInput;
  readonly options: PipelineOptions;
}

export interface PipelineResponse {
  readonly id: number;
  /**
   * Full pipeline result, not a hand-picked subset.
   *
   * The engine stores this as `lastPipeline` and its incremental path reads
   * `clusterVersions`, `collapsedClusters` and `collapseReasons` from it. An earlier
   * version of this protocol shipped only regions/valid/timings and cast the reply to
   * `PipelineResult`; the cast hid the missing fields until `clusterVersionsChanged()`
   * threw "Cannot read properties of undefined (reading 'get')" on the next frame.
   * Sending the whole result removes the possibility of that class of bug.
   */
  readonly result: PipelineResult;
  readonly regions: PipelineResult["regions"];
  readonly valid: boolean;
  /**
   * The validator's full verdict for this geometry.
   *
   * The pipeline computes it, and the main thread must publish it: without it a frame
   * shows `valid: true` with no record of WHAT was checked, which made the playground
   * display "no geometry validated this frame" and hid the real spacing numbers. It is
   * small (a handful of violation records), so there is no reason to drop it.
   */
  readonly validation: PipelineResult["validation"];
  readonly timings: PipelineResult["timings"];
  readonly solverStatus: PipelineResult["solverStatus"];
  readonly validRegionCount: number;
}

/**
 * Pack the pipeline-relevant subset of a snapshot into flat arrays.
 *
 * Deliberately excludes edges: the pipeline never reads them, and they are 149.6 ms of
 * the 165 ms object clone at large scale.
 */
export function packPipelineInput(
  snapshot: {
    readonly nodes: readonly { readonly x: number; readonly y: number; readonly radius: number; readonly cluster: number }[];
    readonly clusters: readonly ClusterState[];
    readonly bounds: AABB;
    readonly version: number;
  }
): PackedPipelineInput {
  const n = snapshot.nodes.length;
  const x = new Float32Array(n);
  const y = new Float32Array(n);
  const radius = new Float32Array(n);
  const clusterOf = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const nd = snapshot.nodes[i];
    x[i] = nd.x;
    y[i] = nd.y;
    radius[i] = nd.radius;
    clusterOf[i] = nd.cluster;
  }
  return { count: n, x, y, radius, clusterOf, clusters: snapshot.clusters, bounds: snapshot.bounds, version: snapshot.version };
}

/**
 * Rebuild a snapshot-shaped object for `runRegionPipeline` from packed input.
 *
 * The pipeline only iterates nodes when it reads positions/radii/cluster ids and when
 * it iterates cluster membership; `cluster.members` carries the ids, so a lightweight
 * node list is enough. Edges are intentionally absent -- the pipeline does not use them.
 */
export function unpackPipelineInput(input: PackedPipelineInput): {
  nodes: { id: number; x: number; y: number; radius: number; mass: number; cluster: number; flags: number }[];
  clusters: readonly ClusterState[];
  bounds: AABB;
  nodeCount: number;
  edgeCount: number;
  clusterCount: number;
  version: number;
} {
  const nodes = new Array(input.count);
  for (let i = 0; i < input.count; i++) {
    nodes[i] = { id: i, x: input.x[i], y: input.y[i], radius: input.radius[i], mass: 1, cluster: input.clusterOf[i], flags: 0 };
  }
  return {
    nodes,
    clusters: input.clusters,
    bounds: input.bounds,
    nodeCount: input.count,
    edgeCount: 0,
    clusterCount: input.clusters.length,
    version: input.version,
  };
}

/** Message handler used by both the browser Worker and a node worker_threads harness. */
export async function handlePipelineRequest(
  request: PipelineRequest,
  run: (snapshot: ReturnType<typeof unpackPipelineInput>, options: PipelineOptions) => Promise<PipelineResult> | PipelineResult
): Promise<PipelineResponse> {
  const result = await run(unpackPipelineInput(request.input), request.options);
  return {
    id: request.id,
    result,
    regions: result.regions,
    valid: result.valid,
    validation: result.validation,
    timings: result.timings,
    solverStatus: result.solverStatus,
    validRegionCount: result.validRegionCount,
  };
}