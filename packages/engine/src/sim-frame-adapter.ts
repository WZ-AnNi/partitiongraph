/**
 * Adapts a streamed SimFrame into the RenderFrame shape the renderer consumes.
 *
 * Key performance property: node/edge/cluster objects are created ONCE at init and
 * reused every frame. Only their mutable coordinates are overwritten, so a 20k-node
 * frame does not allocate 20k objects per tick. Region contours are rebuilt from the
 * packed float stream each frame (the dominant CPU cost, but still ~1 ms at 20k).
 */

import type { NodeView, EdgeView, ClusterState, RegionGeometry, Viewport } from "@partitiongraph/core";
import type { RenderFrame } from "@partitiongraph/renderer";
import type { SimFrame, SimInit } from "./sim-worker-protocol.js";

export class SimFrameAdapter {
  private nodes: NodeView[] = [];
  private edges: EdgeView[] = [];
  private clusters: ClusterState[] = [];
  private regions: RegionGeometry[] = [];
  private frameNo = 0;
  private lastVersion = -1;

  /** Call once with the static topology from the worker `ready` message. */
  init(init: SimInit, edgeEnds: Int32Array): void {
    const n = init.nodeData.length / 6;
    this.nodes = new Array(n);
    for (let i = 0; i < n; i++) {
      const b = i * 6;
      this.nodes[i] = {
        id: i,
        x: init.nodeData[b],
        y: init.nodeData[b + 1],
        radius: init.nodeData[b + 2],
        mass: init.nodeData[b + 3],
        cluster: init.nodeData[b + 4] | 0,
        flags: init.nodeData[b + 5] | 0,
      };
    }
    const m = init.edgeWeights.length;
    this.edges = new Array(m);
    for (let e = 0; e < m; e++) {
      this.edges[e] = { id: e, source: edgeEnds[e * 2], target: edgeEnds[e * 2 + 1], weight: init.edgeWeights[e] };
    }
    const cc = init.clusters;
    const cn = cc.length / 5;
    this.clusters = new Array(cn);
    for (let i = 0; i < cn; i++) {
      const b = i * 5;
      const id = cc[b] | 0;
      this.clusters[i] = {
        id, label: String(id), members: [],
        targetX: cc[b + 1], targetY: cc[b + 2],
        attraction: 1, repulsion: 1,
        padding: cc[b + 3], sigmaScale: cc[b + 4],
        centroidX: 0, centroidY: 0,
        bounds: { minX: 0, minY: 0, maxX: 0, maxY: 0 },
        version: 0,
      };
    }
  }

  /** Turn the latest streamed frame into a RenderFrame (objects reused). */
  adapt(frame: SimFrame, viewport: Viewport, fullRedraw = false): RenderFrame {
    const nd = frame.nodeData;
    for (let i = 0; i < frame.nodeCount; i++) {
      const b = i * 6;
      const node = this.nodes[i];
      (node as { x: number }).x = nd[b];
      (node as { y: number }).y = nd[b + 1];
    }
    const changed = frame.version !== this.lastVersion;
    this.lastVersion = frame.version;
    if (changed) this.regions = unpackRegions(frame.contours, frame.hardBoundaries);
    for (let i = 0; i < this.clusters.length && i * 2 + 1 < frame.centroids.length; i++) {
      const c = this.clusters[i] as { centroidX: number; centroidY: number };
      c.centroidX = frame.centroids[i * 2];
      c.centroidY = frame.centroids[i * 2 + 1];
    }
    return {
      frame: ++this.frameNo,
      version: frame.version,
      nodes: this.nodes,
      edges: this.edges,
      clusters: this.clusters,
      regions: this.regions,
      viewport,
      dirty: { nodes: true, edges: false, regions: changed, viewport: true, fullRedraw },
    };
  }
}

function unpackRegions(contours: Float32Array, hard: Float32Array): RegionGeometry[] {
  const out: RegionGeometry[] = [];
  for (const [src, isVisual] of [[contours, true], [hard, false]] as const) {
    let o = 0;
    let idx = 0;
    while (o + 1 < src.length) {
      const id = src[o++] | 0;
      const count = src[o++] | 0;
      const pts: { x: number; y: number }[] = new Array(count);
      for (let k = 0; k < count; k++) pts[k] = { x: src[o++], y: src[o++] };
      let g = out[idx];
      if (!g) {
        g = {
          regionId: id,
          hardBoundary: isVisual ? [] : pts,
          visualContour: isVisual ? pts : [],
          visualClamped: false,
          bounds: { minX: 0, minY: 0, maxX: 0, maxY: 0 }, area: 0, perimeter: 0,
          version: 0, valid: true, checkedAgainst: [],
        };
        out[idx] = g;
      } else {
        out[idx] = {
          ...g,
          hardBoundary: isVisual ? g.hardBoundary : pts,
          visualContour: isVisual ? pts : g.visualContour,
        };
      }
      idx++;
    }
  }
  return out;
}