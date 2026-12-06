import { NodeFlag } from "@partitiongraph/core";
import type { AABB, ClusterState, EdgeView, GraphSnapshot, NodeView, RendererTheme, Viewport } from "@partitiongraph/renderer";

/**
 * Pure data conversion for the G6 backend: snapshot -> render specs, per-frame
 * position deltas, viewport culling and hit testing.
 *
 * Nothing here imports `@antv/g6`. The adapter turns these plain specs into G6
 * element data, which keeps the hot path testable in Node without a DOM.
 */

/** G6 element ids are strings while core node/edge ids are numbers. */
export const NODE_ID_PREFIX = "n";
export const EDGE_ID_PREFIX = "e";
export const REGION_ID_PREFIX = "r";

/** G6 id for a core node. */
export function nodeKey(id: number): string {
  return NODE_ID_PREFIX + id;
}

/** G6 id for a core edge. */
export function edgeKey(id: number): string {
  return EDGE_ID_PREFIX + id;
}

/** G6 id for a region element. */
export function regionKey(id: number): string {
  return REGION_ID_PREFIX + id;
}

/** Parse a node id back out of a G6 id, or null when it is not a node id. */
export function parseNodeKey(key: string): number | null {
  if (key.length < 2 || key.charCodeAt(0) !== NODE_ID_PREFIX.charCodeAt(0)) return null;
  const value = Number(key.slice(1));
  return Number.isInteger(value) ? value : null;
}

/** Parse an edge id back out of a G6 id, or null when it is not an edge id. */
export function parseEdgeKey(key: string): number | null {
  if (key.length < 2 || key.charCodeAt(0) !== EDGE_ID_PREFIX.charCodeAt(0)) return null;
  const value = Number(key.slice(1));
  return Number.isInteger(value) ? value : null;
}

/**
 * A node style fragment the adapter hands to G6.
 *
 * Declared explicitly (instead of `Record<string, unknown>`) so the adapter can
 * build G6's `NodeStyle` from it without a cast and the compiler still checks
 * every property it uses.
 */
export interface NodeStyleSpec {
  x: number;
  y: number;
  /** Circle radius in world units (core's `NodeView.radius`). */
  r: number;
  fill: string;
  fillOpacity: number;
  stroke: string;
  lineWidth: number;
  zIndex: number;
  /** G6 element styles carry extra properties; the adapter forwards them verbatim. */
  [key: string]: unknown;
}

export interface NodeDatumSpec {
  readonly id: string;
  readonly type: string;
  readonly style: NodeStyleSpec;
  /** G6 element data carries arbitrary extra fields (index signature on NodeData). */
  readonly [key: string]: unknown;
}

export interface EdgeStyleSpec {
  stroke: string;
  lineWidth: number;
  opacity: number;
  zIndex: number;
  /** G6 element styles carry extra properties; the adapter forwards them verbatim. */
  [key: string]: unknown;
}

export interface EdgeDatumSpec {
  readonly id: string;
  readonly source: string;
  readonly target: string;
  readonly type: string;
  readonly style: EdgeStyleSpec;
  /** G6 element data carries arbitrary extra fields (index signature on EdgeData). */
  readonly [key: string]: unknown;
}

/** Resolved node colour for a node, honouring selection/fixed flags. */
export function nodeFill(node: NodeView, theme: RendererTheme): string {
  if ((node.flags & NodeFlag.Selected) !== 0) return theme.nodeColorSelected;
  if ((node.flags & NodeFlag.Fixed) !== 0) return theme.nodeColorFixed;
  return theme.nodeColor;
}

/** Whether a node is renderable (hidden nodes keep their slot but are not drawn). */
export function isNodeVisible(node: NodeView): boolean {
  return (node.flags & NodeFlag.Hidden) === 0;
}

/** Node type registered with G6 for core nodes. */
export const NODE_TYPE = "pg-node";
/** Edge type registered with G6 for core edges. */
export const EDGE_TYPE = "line";
/** Node type registered with G6 for regions. */
export const REGION_TYPE = "pg-region";

/**
 * Convert a node to a G6 node datum.
 *
 * `radius` in core is a radius; G6 sizes circles by diameter (`r` is the drawn
 * radius in the adapter's custom shape, so the two agree by construction).
 */
export function toNodeDatum(node: NodeView, theme: RendererTheme, zIndex = 0): NodeDatumSpec {
  return {
    id: nodeKey(node.id),
    type: NODE_TYPE,
    style: {
      x: node.x,
      y: node.y,
      r: node.radius,
      fill: nodeFill(node, theme),
      fillOpacity: 1,
      stroke: "transparent",
      lineWidth: 0,
      zIndex,
    },
  };
}

/** Convert an edge to a G6 edge datum. */
export function toEdgeDatum(edge: EdgeView, theme: RendererTheme, zIndex = -1): EdgeDatumSpec {
  return {
    id: edgeKey(edge.id),
    source: nodeKey(edge.source),
    target: nodeKey(edge.target),
    type: EDGE_TYPE,
    style: {
      stroke: theme.edgeColor,
      lineWidth: 1,
      opacity: theme.edgeOpacity,
      zIndex,
    },
  };
}

/** Convert a whole snapshot's nodes. */
export function toNodeData(graph: GraphSnapshot, theme: RendererTheme): NodeDatumSpec[] {
  const out: NodeDatumSpec[] = new Array(graph.nodes.length);
  for (let i = 0; i < graph.nodes.length; i++) out[i] = toNodeDatum(graph.nodes[i], theme, 0);
  return out;
}

/** Convert a whole snapshot's edges. */
export function toEdgeData(graph: GraphSnapshot, theme: RendererTheme): EdgeDatumSpec[] {
  const out: EdgeDatumSpec[] = new Array(graph.edges.length);
  for (let i = 0; i < graph.edges.length; i++) out[i] = toEdgeDatum(graph.edges[i], theme, -1);
  return out;
}

/** Visible world rectangle for a viewport (mirrors core's `viewportWorldBounds`). */
export function visibleWorldBounds(viewport: Viewport, padding = 0): AABB {
  const halfW = viewport.width / (2 * Math.max(viewport.zoom, 1e-9)) + padding;
  const halfH = viewport.height / (2 * Math.max(viewport.zoom, 1e-9)) + padding;
  return {
    minX: viewport.x - halfW,
    minY: viewport.y - halfH,
    maxX: viewport.x + halfW,
    maxY: viewport.y + halfH,
  };
}

/** Does a circle intersect `bounds`? */
export function circleIntersectsBounds(x: number, y: number, radius: number, bounds: AABB): boolean {
  const cx = x < bounds.minX ? bounds.minX : x > bounds.maxX ? bounds.maxX : x;
  const cy = y < bounds.minY ? bounds.minY : y > bounds.maxY ? bounds.maxY : y;
  const dx = x - cx;
  const dy = y - cy;
  return dx * dx + dy * dy <= radius * radius;
}

/** Does the segment (x1,y1)-(x2,y2) intersect `bounds` (slab test)? */
export function segmentIntersectsBounds(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  bounds: AABB,
): boolean {
  // Trivially inside or overlapping by endpoint.
  if (x1 < bounds.minX && x2 < bounds.minX) return false;
  if (x1 > bounds.maxX && x2 > bounds.maxX) return false;
  if (y1 < bounds.minY && y2 < bounds.minY) return false;
  if (y1 > bounds.maxY && y2 > bounds.maxY) return false;
  // Liang-Barsky clip against the four slabs.
  const dx = x2 - x1;
  const dy = y2 - y1;
  let t0 = 0;
  let t1 = 1;
  const clip = (p: number, q: number): boolean => {
    if (p === 0) return q >= 0;
    const r = q / p;
    if (p < 0) {
      if (r > t1) return false;
      if (r > t0) t0 = r;
    } else {
      if (r < t0) return false;
      if (r < t1) t1 = r;
    }
    return true;
  };
  if (!clip(-dx, x1 - bounds.minX)) return false;
  if (!clip(dx, bounds.maxX - x1)) return false;
  if (!clip(-dy, y1 - bounds.minY)) return false;
  if (!clip(dy, bounds.maxY - y1)) return false;
  return t0 <= t1;
}

/** Cull nodes against the visible world bounds, writing indices into `out`. */
export function cullNodes(
  nodes: readonly NodeView[],
  bounds: AABB,
  out: Int32Array = new Int32Array(nodes.length),
): { indices: Int32Array; count: number } {
  let count = 0;
  for (let i = 0; i < nodes.length; i++) {
    const n = nodes[i];
    if (!isNodeVisible(n)) continue;
    if (circleIntersectsBounds(n.x, n.y, n.radius, bounds)) out[count++] = i;
  }
  return { indices: out, count };
}

/** Cull edges against the visible world bounds, writing indices into `out`. */
export function cullEdges(
  edges: readonly EdgeView[],
  positions: NodePositions,
  bounds: AABB,
  out: Int32Array = new Int32Array(edges.length),
): { indices: Int32Array; count: number } {
  let count = 0;
  for (let i = 0; i < edges.length; i++) {
    const e = edges[i];
    const s = positions.indexOf(e.source);
    const t = positions.indexOf(e.target);
    if (s < 0 || t < 0) continue;
    const sx = positions.xs[s];
    const sy = positions.ys[s];
    if (sx < bounds.minX && positions.xs[t] < bounds.minX) continue;
    if (sx > bounds.maxX && positions.xs[t] > bounds.maxX) continue;
    if (segmentIntersectsBounds(sx, sy, positions.xs[t], positions.ys[t], bounds)) out[count++] = i;
  }
  return { indices: out, count };
}

/**
 * Node id -> slot lookup plus the position arrays the hot path reads.
 *
 * Built once per structural load; per-frame updates overwrite positions in place
 * and report which nodes actually moved so only those are uploaded to G6.
 */
export class NodePositions {
  private readonly slotById = new Map<number, number>();
  ids: Int32Array = new Int32Array(0);
  xs: Float64Array = new Float64Array(0);
  ys: Float64Array = new Float64Array(0);
  rs: Float64Array = new Float64Array(0);

  /** Number of tracked nodes. */
  get size(): number {
    return this.ids.length;
  }

  /** Rebuild from a snapshot. O(n). */
  build(nodes: readonly NodeView[]): void {
    this.slotById.clear();
    const n = nodes.length;
    if (this.ids.length !== n) {
      this.ids = new Int32Array(n);
      this.xs = new Float64Array(n);
      this.ys = new Float64Array(n);
      this.rs = new Float64Array(n);
    }
    for (let i = 0; i < n; i++) {
      const node = nodes[i];
      this.ids[i] = node.id;
      this.xs[i] = node.x;
      this.ys[i] = node.y;
      this.rs[i] = node.radius;
      this.slotById.set(node.id, i);
    }
  }

  /** Slot of a node id, or -1 when unknown. */
  indexOf(id: number): number {
    const slot = this.slotById.get(id);
    return slot === undefined ? -1 : slot;
  }

  xOf(id: number): number {
    const slot = this.slotById.get(id);
    return slot === undefined ? Number.NaN : this.xs[slot];
  }

  yOf(id: number): number {
    const slot = this.slotById.get(id);
    return slot === undefined ? Number.NaN : this.ys[slot];
  }

  /**
   * Refresh positions from a frame, appending the G6 ids of nodes whose position
   * or radius changed to `moved`.
   *
   * Returns the number of moved nodes. Nodes present in the frame but unseen at
   * build time are appended to the position arrays so hit testing stays correct.
   */
  update(nodes: readonly NodeView[], moved: string[]): number {
    let count = 0;
    for (let i = 0; i < nodes.length; i++) {
      const node = nodes[i];
      const slot = this.slotById.get(node.id);
      if (slot === undefined) {
        this.append(node);
        continue;
      }
      if (this.xs[slot] === node.x && this.ys[slot] === node.y && this.rs[slot] === node.radius) continue;
      this.xs[slot] = node.x;
      this.ys[slot] = node.y;
      this.rs[slot] = node.radius;
      moved.push(nodeKey(node.id));
      count++;
    }
    return count;
  }

  private append(node: NodeView): void {
    const n = this.ids.length;
    const ids = new Int32Array(n + 1);
    ids.set(this.ids);
    const xs = new Float64Array(n + 1);
    xs.set(this.xs);
    const ys = new Float64Array(n + 1);
    ys.set(this.ys);
    const rs = new Float64Array(n + 1);
    rs.set(this.rs);
    ids[n] = node.id;
    xs[n] = node.x;
    ys[n] = node.y;
    rs[n] = node.radius;
    this.ids = ids;
    this.xs = xs;
    this.ys = ys;
    this.rs = rs;
    this.slotById.set(node.id, n);
  }
}

/**
 * Uniform-grid spatial index over node circles, used by {@link G6Adapter.hitTest}.
 *
 * Cell size adapts to the graph extent so a dense dataset does not degenerate
 * into a single bucket. Hash collisions between cells are harmless: candidates
 * are distance-checked before being accepted.
 */
export class NodeHitGrid {
  private readonly buckets = new Map<number, number[]>();
  private positions = new NodePositions();
  private cellSize = 64;
  private built = false;

  /** Build (or rebuild) the index from the current node positions. */
  build(positions: NodePositions): void {
    this.positions = positions;
    this.buckets.clear();
    const n = positions.size;
    if (n === 0) {
      this.built = true;
      return;
    }
    let sumRadius = 0;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < n; i++) {
      sumRadius += positions.rs[i];
      if (positions.xs[i] < minX) minX = positions.xs[i];
      if (positions.xs[i] > maxX) maxX = positions.xs[i];
      if (positions.ys[i] < minY) minY = positions.ys[i];
      if (positions.ys[i] > maxY) maxY = positions.ys[i];
    }
    const extent = Math.max(1, maxX - minX, maxY - minY);
    const averageRadius = sumRadius / n;
    // Aim for roughly one node per cell, but never smaller than the average node.
    const areaPerCell = Math.max(1e-6, (extent * extent) / n);
    this.cellSize = Math.max(averageRadius * 2, Math.sqrt(areaPerCell), 1);
    for (let i = 0; i < n; i++) {
      const key = this.cellKey(positions.xs[i], positions.ys[i]);
      const bucket = this.buckets.get(key);
      if (bucket) bucket.push(i);
      else this.buckets.set(key, [i]);
    }
    this.built = true;
  }

  /** Whether the index has been built at least once. */
  get isBuilt(): boolean {
    return this.built;
  }

  /** Forget the index; the next {@link hitTest} reports no hits. */
  clear(): void {
    this.buckets.clear();
    this.built = false;
  }

  private cellKey(x: number, y: number): number {
    const cx = Math.floor(x / this.cellSize);
    const cy = Math.floor(y / this.cellSize);
    // Two large odd multipliers; collisions only add candidates, never false hits.
    return (cx * 73856093) ^ (cy * 19349663);
  }

  /**
   * Topmost node whose circle contains `(x, y)`, or null.
   *
   * "Topmost" follows draw order: the last node in the array wins ties, which is
   * what a user sees when circles overlap.
   */
  hitTest(x: number, y: number): number | null {
    if (!this.built) return null;
    const cx = Math.floor(x / this.cellSize);
    const cy = Math.floor(y / this.cellSize);
    let bestId: number | null = null;
    let bestDistance = Infinity;
    let bestSlot = -1;
    // Nodes may extend beyond their centre cell, so check the 3x3 neighbourhood.
    for (let oy = -1; oy <= 1; oy++) {
      for (let ox = -1; ox <= 1; ox++) {
        const bucket = this.buckets.get((cx + ox) * 73856093 ^ (cy + oy) * 19349663);
        if (!bucket) continue;
        for (let k = 0; k < bucket.length; k++) {
          const slot = bucket[k];
          if (this.positions.rs[slot] <= 0) continue;
          const dx = x - this.positions.xs[slot];
          const dy = y - this.positions.ys[slot];
          const distance = dx * dx + dy * dy;
          const radius = this.positions.rs[slot];
          if (distance > radius * radius) continue;
          if (distance < bestDistance || (distance === bestDistance && slot > bestSlot)) {
            bestDistance = distance;
            bestSlot = slot;
            bestId = this.positions.ids[slot];
          }
        }
      }
    }
    return bestId;
  }
}

/**
 * Cluster label anchors for the G6 combo-free region layer.
 *
 * The engine draws clusters through `frame.regions`; this exposes their centroid
 * so adapters that also draw text labels can place them without recomputing the
 * snapshot.
 */
export function clusterAnchors(clusters: readonly ClusterState[]): { id: number; x: number; y: number; label: string }[] {
  const out: { id: number; x: number; y: number; label: string }[] = new Array(clusters.length);
  for (let i = 0; i < clusters.length; i++) {
    const c = clusters[i];
    out[i] = { id: c.id, x: c.centroidX, y: c.centroidY, label: c.label };
  }
  return out;
}

/** Snapshot bounds helper used when a frame omits explicit bounds. */
export function boundsOfNodes(nodes: readonly NodeView[]): AABB {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < nodes.length; i++) {
    const n = nodes[i];
    if (n.x - n.radius < minX) minX = n.x - n.radius;
    if (n.y - n.radius < minY) minY = n.y - n.radius;
    if (n.x + n.radius > maxX) maxX = n.x + n.radius;
    if (n.y + n.radius > maxY) maxY = n.y + n.radius;
  }
  if (!Number.isFinite(minX)) return { minX: 0, minY: 0, maxX: 0, maxY: 0 };
  return { minX, minY, maxX, maxY };
}