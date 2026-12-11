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
import { generateDataset, NodeFlag } from "@partitiongraph/core";
import type { SimFrame, SimInit } from "./sim-worker-protocol.js";

/** Floats per node in the worker's packed frame (x, y, radius, cluster, flags). */
const NODE_STRIDE = 5;

export class SimFrameAdapter {
  private nodes: NodeView[] = [];
  private edges: EdgeView[] = [];
  private clusters: ClusterState[] = [];
  private regions: RegionGeometry[] = [];
  private frameNo = 0;
  private lastVersion = -1;
  /** Force the next adapt() to mark regions dirty (used when a theme flag changes). */
  private forceRegionRedraw = false;
  private selectedId: number | null = null;
  private appliedSelection: number | null = null;

  /**
   * Highlight one node (or clear with null). Decoupled frames come from the worker's
   * flags, so selection has to be applied on this side after each adapt().
   */
  setSelected(nodeId: number | null): void {
    this.selectedId = nodeId;
  }

  /** Mark regions for a redraw even if the version did not change. */
  markRegionsDirty(): void { this.forceRegionRedraw = true; }

  /** Latest node positions, indexed by slot — lets the main thread keep hit-testing in sync. */
  positions(out: Float32Array): void {
    for (let i = 0; i < this.nodes.length; i++) {
      out[i * 2] = this.nodes[i].x;
      out[i * 2 + 1] = this.nodes[i].y;
    }
  }

  /** Call once with the static topology from the worker `ready` message. */
  init(init: SimInit): void {
    // Same deterministic spec as the worker → identical topology. No hand-packing means
    // cluster.members, physics params and region metadata all survive.
    const ds = generateDataset(init.spec as never);
    const snap = ds.graph.snapshot();
    this.nodes = snap.nodes.map((nd) => ({ ...nd }));
    this.edges = snap.edges.map((e) => ({ ...e }));
    this.clusters = snap.clusters.map((c) => ({ ...c, members: [...c.members] }));
  }

  /** Turn the latest streamed frame into a RenderFrame (objects reused). */
  adapt(frame: SimFrame, viewport: Viewport, fullRedraw = false): RenderFrame {
    // The worker packs 5 floats per node: x, y, radius, cluster, flags. This MUST match
    // sim-worker-entry.ts packFrame; a mismatch here silently scrambles every coordinate.
    const nd = frame.nodeData;
    for (let i = 0; i < frame.nodeCount; i++) {
      const b = i * NODE_STRIDE;
      const node = this.nodes[i];
      (node as { x: number }).x = nd[b];
      (node as { y: number }).y = nd[b + 1];
    }
    // Overlay the main-thread selection onto the worker's flags: the worker knows
    // nothing about UI selection, and it would otherwise be overwritten every frame.
    for (let i = 0; i < this.nodes.length; i++) {
      const isSel = this.selectedId !== null && this.nodes[i].id === this.selectedId;
      const flags = (this.nodes[i].flags & ~NodeFlag.Selected) | (isSel ? NodeFlag.Selected : 0);
      (this.nodes[i] as { flags: number }).flags = flags;
    }
    // A selection change must reach the GPU even when the graph version is unchanged.
    const selectionChanged = this.selectedId !== this.appliedSelection;
    this.appliedSelection = this.selectedId;
    const changed = frame.version !== this.lastVersion || this.forceRegionRedraw;
    this.forceRegionRedraw = false;
    this.lastVersion = frame.version;
    if (changed) this.regions = unpackRegions(frame.contours, frame.hardBoundaries, frame.version);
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
      dirty: { nodes: selectionChanged || fullRedraw, edges: false, regions: changed, viewport: true, fullRedraw },
    };
  }
}

function unpackRegions(contours: Float32Array, hard: Float32Array, version: number): RegionGeometry[] {
  // Both streams use the same layout: [regionId, count, x0,y0, ...]. They are read in
  // lockstep by region so ids stay paired; reading them in two independent passes
  // produced thousands of phantom regions (the two streams have different byte lengths).
  const visual = readRegions(contours);
  const hardById = new Map<number, { x: number; y: number }[]>();
  for (const r of readRegions(hard)) hardById.set(r.id, r.pts);
  const out: RegionGeometry[] = [];
  for (const v of visual) {
    const pts = v.pts;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const p of pts) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    out.push({
      regionId: v.id,
      hardBoundary: hardById.get(v.id) ?? [],
      visualContour: pts,
      visualClamped: false,
      bounds: { minX, minY, maxX, maxY },
      area: 0,
      perimeter: 0,
      version,
      valid: true,
      checkedAgainst: [],
    });
  }
  return out;
}

function readRegions(src: Float32Array): { id: number; pts: { x: number; y: number }[] }[] {
  const out: { id: number; pts: { x: number; y: number }[] }[] = [];
  let o = 0;
  while (o + 1 < src.length) {
    const id = src[o++] | 0;
    const count = src[o++] | 0;
    if (count <= 0 || o + count * 2 > src.length) break;
    const pts: { x: number; y: number }[] = new Array(count);
    for (let k = 0; k < count; k++) pts[k] = { x: src[o++], y: src[o++] };
    out.push({ id, pts });
  }
  return out;
}