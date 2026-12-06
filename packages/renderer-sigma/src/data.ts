import type {
  AABB,
  ClusterState,
  EdgeView,
  GraphSnapshot,
  NodeView,
  RegionGeometry,
  RendererTheme,
  Viewport,
} from "@partitiongraph/renderer";
import { circleIntersectsBounds, visibleWorldBounds, worldToGraph } from "./camera.js";

/**
 * Pure, backend-free data layer for the Sigma adapter.
 *
 * Everything here is unit-testable in Node without a DOM or WebGL: it converts a
 * core {@link GraphSnapshot} into the plain node/edge records mirrored into the
 * Graphology graph, computes per-frame deltas, culls off-screen nodes, and
 * answers hit tests.
 *
 * Architectural note: nothing in this module is a source of truth. It mirrors
 * what core hands over. Positions are written to Sigma but never read back as
 * authoritative state — drag intent flows out through the event handlers and the
 * engine answers with a new frame.
 */

/** `NodeFlag.Selected` from @partitiongraph/core (redeclared to avoid a core import). */
export const NODE_FLAG_SELECTED = 2;
/** `NodeFlag.Fixed` from @partitiongraph/core. */
export const NODE_FLAG_FIXED = 1;
/** `NodeFlag.Hidden` from @partitiongraph/core. */
export const NODE_FLAG_HIDDEN = 8;

/** Graph-space position mirrored into Graphology (Y flipped, see camera.ts). */
export interface GraphPosition {
  readonly x: number;
  readonly y: number;
}

/** Node record written to Graphology. Only visual attributes live here. */
export interface NodeRecord {
  readonly id: number;
  readonly x: number;
  readonly y: number;
  /** Sigma renders `size` as a radius in graph units (see sigma's node shader). */
  readonly size: number;
  readonly color: string;
  readonly label: string;
  readonly visible: boolean;
}

/** Edge record written to Graphology. */
export interface EdgeRecord {
  readonly id: number;
  readonly source: number;
  readonly target: number;
  readonly color: string;
  readonly size: number;
}

/** Result of diffing a frame against the positions already mirrored. */
export interface PositionDelta {
  /** Node ids whose position changed, in frame order. */
  readonly moved: readonly number[];
  /** True when node identity changed (additions/removals), requiring a rebuild. */
  readonly structureChanged: boolean;
  /** Frame nodes with a Hidden flag set. */
  readonly hidden: readonly number[];
}

/** Resolve the fill colour for a node from its flags and the active theme. */
export function nodeColor(node: Pick<NodeView, "flags">, theme: RendererTheme): string {
  if ((node.flags & NODE_FLAG_SELECTED) !== 0) return theme.nodeColorSelected;
  if ((node.flags & NODE_FLAG_FIXED) !== 0) return theme.nodeColorFixed;
  return theme.nodeColor;
}

/** Build the visual record mirrored into Graphology for one node. */
export function nodeToRecord(node: NodeView, theme: RendererTheme): NodeRecord {
  const position = worldToGraph(node.x, node.y);
  return {
    id: node.id,
    x: position.x,
    y: position.y,
    size: node.radius,
    color: nodeColor(node, theme),
    label: "",
    visible: (node.flags & NODE_FLAG_HIDDEN) === 0,
  };
}

/** Build the visual record mirrored into Graphology for one edge. */
export function edgeToRecord(edge: EdgeView, theme: RendererTheme): EdgeRecord {
  return {
    id: edge.id,
    source: edge.source,
    target: edge.target,
    color: theme.edgeColor,
    size: 1,
  };
}

/**
 * Convert a whole snapshot into records. Called only from `setGraph`; the hot
 * path uses {@link computePositionDelta} instead.
 */
export function snapshotToRecords(
  graph: GraphSnapshot,
  theme: RendererTheme,
): { nodes: NodeRecord[]; edges: EdgeRecord[] } {
  const nodes: NodeRecord[] = new Array(graph.nodes.length);
  for (let i = 0; i < graph.nodes.length; i++) nodes[i] = nodeToRecord(graph.nodes[i], theme);
  const edges: EdgeRecord[] = new Array(graph.edges.length);
  for (let i = 0; i < graph.edges.length; i++) edges[i] = edgeToRecord(graph.edges[i], theme);
  return { nodes, edges };
}

/**
 * Diff a frame's nodes against the positions currently mirrored into Sigma.
 *
 * `previousGraphPositions` maps node id -> the **graph-space** position last
 * written to Graphology (Y already flipped, see `worldToGraph`). The result
 * drives incremental Graphology attribute writes: only nodes whose coordinates
 * actually changed are touched, and edges are never re-created (Graphology
 * derives endpoint positions from the node attributes automatically).
 */
export function computePositionDelta(
  nodes: readonly NodeView[],
  previousGraphPositions: ReadonlyMap<number, GraphPosition>,
): PositionDelta {
  const previous = previousGraphPositions;
  const moved: number[] = [];
  const hidden: number[] = [];
  for (const node of nodes) {
    if ((node.flags & NODE_FLAG_HIDDEN) !== 0) hidden.push(node.id);
    const prior = previous.get(node.id);
    if (prior === undefined) {
      moved.push(node.id);
      continue;
    }
    const target = worldToGraph(node.x, node.y);
    if (prior.x !== target.x || prior.y !== target.y) moved.push(node.id);
  }
  let structureChanged = nodes.length !== previous.size;
  if (!structureChanged) {
    for (const node of nodes) {
      if (!previous.has(node.id)) {
        structureChanged = true;
        break;
      }
    }
  }
  return { moved, structureChanged, hidden };
}

/** Node ids that are visible within the viewport, after culling. */
export interface CullResult {
  readonly visibleNodes: readonly number[];
  readonly visibleNodeCount: number;
  /** Edges with at least one endpoint visible. */
  readonly visibleEdges: readonly number[];
  readonly visibleEdgeCount: number;
}

/**
 * Viewport culling in world space.
 *
 * Sigma has its own GPU-side frustum culling; this routine exists so the adapter
 * can report honest `drawnNodes` / `drawnEdges` counters without a readback.
 */
export function cullFrame(
  nodes: readonly NodeView[],
  edges: readonly EdgeView[],
  viewport: Viewport,
): CullResult {
  const bounds = visibleWorldBounds(viewport);
  const visibleNodes: number[] = [];
  const nodeIndex = new Map<number, NodeView>();
  for (const node of nodes) {
    if ((node.flags & NODE_FLAG_HIDDEN) !== 0) continue;
    nodeIndex.set(node.id, node);
    if (circleIntersectsBounds(bounds, node.x, node.y, node.radius)) visibleNodes.push(node.id);
  }
  const visibleEdges: number[] = [];
  for (const edge of edges) {
    const source = nodeIndex.get(edge.source);
    const target = nodeIndex.get(edge.target);
    if (!source || !target) continue;
    // An edge is drawn when either endpoint survives culling, or when the
    // segment crosses the viewport from outside it on both ends.
    if (
      circleIntersectsBounds(bounds, source.x, source.y, source.radius) ||
      circleIntersectsBounds(bounds, target.x, target.y, target.radius) ||
      segmentIntersectsBounds(bounds, source.x, source.y, target.x, target.y)
    ) {
      visibleEdges.push(edge.id);
    }
  }
  return {
    visibleNodes,
    visibleNodeCount: visibleNodes.length,
    visibleEdges,
    visibleEdgeCount: visibleEdges.length,
  };
}

/** True when the segment (x1,y1)-(x2,y2) intersects an axis-aligned rectangle. */
export function segmentIntersectsBounds(
  bounds: AABB,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
): boolean {
  if (pointInBounds(bounds, x1, y1) || pointInBounds(bounds, x2, y2)) return true;
  // Liang-Barsky style slab test.
  let t0 = 0;
  let t1 = 1;
  const dx = x2 - x1;
  const dy = y2 - y1;
  const checks: readonly [number, number][] = [
    [-dx, x1 - bounds.minX],
    [dx, bounds.maxX - x1],
    [-dy, y1 - bounds.minY],
    [dy, bounds.maxY - y1],
  ];
  for (const [p, q] of checks) {
    if (p === 0) {
      if (q < 0) return false;
      continue;
    }
    const r = q / p;
    if (p < 0) {
      if (r > t1) return false;
      if (r > t0) t0 = r;
    } else {
      if (r < t0) return false;
      if (r < t1) t1 = r;
    }
  }
  return true;
}

function pointInBounds(bounds: AABB, x: number, y: number): boolean {
  return x >= bounds.minX && x <= bounds.maxX && y >= bounds.minY && y <= bounds.maxY;
}

/**
 * Uniform spatial hash used for hit testing. Nodes are bucketed by cell so a hit
 * test only scans a handful of candidates instead of the whole graph.
 */
export class HitGrid {
  private readonly cellSize: number;
  private readonly buckets = new Map<string, number[]>();
  private readonly positions = new Map<number, { x: number; y: number; r: number }>();

  constructor(cellSize = 64) {
    this.cellSize = cellSize > 0 && Number.isFinite(cellSize) ? cellSize : 64;
  }

  get size(): number {
    return this.positions.size;
  }

  /** Insert or replace a node's hit-test footprint. */
  insert(id: number, x: number, y: number, radius: number): void {
    this.remove(id);
    this.positions.set(id, { x, y, r: radius });
    for (const key of this.keysFor(x, y, radius)) {
      const bucket = this.buckets.get(key);
      if (bucket) {
        bucket.push(id);
      } else {
        this.buckets.set(key, [id]);
      }
    }
  }

  /** True when the node currently has a hit footprint in the grid. */
  has(id: number): boolean {
    return this.positions.has(id);
  }

  /** Remove a node from the grid. */
  remove(id: number): void {
    const prior = this.positions.get(id);
    if (!prior) return;
    this.positions.delete(id);
    for (const key of this.keysFor(prior.x, prior.y, prior.r)) {
      const bucket = this.buckets.get(key);
      if (!bucket) continue;
      const index = bucket.indexOf(id);
      if (index >= 0) bucket.splice(index, 1);
      if (bucket.length === 0) this.buckets.delete(key);
    }
  }

  /** Drop every entry (used when the graph is replaced). */
  clear(): void {
    this.buckets.clear();
    this.positions.clear();
  }

  /**
   * Nearest node whose circle contains the query point.
   *
   * Ties are broken by (a) smaller exact centre distance, then (b) lower node id,
   * so results are deterministic regardless of insertion order.
   */
  hitTest(x: number, y: number): number | null {
    const key = this.keyFor(x, y);
    const bucket = this.buckets.get(key);
    if (!bucket || bucket.length === 0) return null;
    let bestId: number | null = null;
    let bestDistance = Infinity;
    for (const id of bucket) {
      const entry = this.positions.get(id);
      if (!entry) continue;
      const dx = entry.x - x;
      const dy = entry.y - y;
      const distance = Math.sqrt(dx * dx + dy * dy);
      if (distance > entry.r) continue;
      if (distance < bestDistance || (distance === bestDistance && bestId !== null && id < bestId)) {
        bestDistance = distance;
        bestId = id;
      }
    }
    return bestId;
  }

  private keyFor(x: number, y: number): string {
    const cx = Math.floor(x / this.cellSize);
    const cy = Math.floor(y / this.cellSize);
    return cx + ":" + cy;
  }

  /**
   * All cells a node covers. A node larger than one cell registers in each cell
   * its bounding square touches, so a hit anywhere inside finds it.
   */
  private keysFor(x: number, y: number, radius: number): string[] {
    const minCx = Math.floor((x - radius) / this.cellSize);
    const maxCx = Math.floor((x + radius) / this.cellSize);
    const minCy = Math.floor((y - radius) / this.cellSize);
    const maxCy = Math.floor((y + radius) / this.cellSize);
    const keys: string[] = [];
    for (let cx = minCx; cx <= maxCx; cx++) {
      for (let cy = minCy; cy <= maxCy; cy++) keys.push(cx + ":" + cy);
    }
    return keys;
  }
}

/** Flatten point list into an SVG/canvas path command array (pure helper). */
export function contourPathData(points: readonly { x: number; y: number }[], close = true): string {
  if (points.length === 0) return "";
  const parts: string[] = [];
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    parts.push((i === 0 ? "M" : "L") + p.x.toFixed(2) + " " + p.y.toFixed(2));
  }
  if (close) parts.push("Z");
  return parts.join(" ");
}

/**
 * Region colours, resolved from the theme by region index. Core gives each
 * region a stable numeric id; colours cycle through the theme palette so the
 * mapping is deterministic across frames and backends.
 */
export function regionPalette(regions: readonly RegionGeometry[], theme: RendererTheme): {
  readonly fill: readonly string[];
  readonly stroke: readonly string[];
} {
  const fills: string[] = new Array(regions.length);
  const strokes: string[] = new Array(regions.length);
  for (let i = 0; i < regions.length; i++) {
    fills[i] = theme.regionFill.length > 0 ? theme.regionFill[i % theme.regionFill.length] : "transparent";
    strokes[i] = theme.regionStroke.length > 0 ? theme.regionStroke[i % theme.regionStroke.length] : "transparent";
  }
  return { fill: fills, stroke: strokes };
}

/** Labels for cluster bubbles are not drawn by Sigma; expose them for overlays. */
export function clusterCenters(clusters: readonly ClusterState[]): {
  readonly id: number;
  readonly x: number;
  readonly y: number;
  readonly label: string;
}[] {
  return clusters.map((cluster) => ({
    id: cluster.id,
    x: cluster.centroidX,
    y: cluster.centroidY,
    label: cluster.label,
  }));
}

/** Sum of squared distance between two world points (cheap comparison helper). */
export function distanceSquared(ax: number, ay: number, bx: number, by: number): number {
  const dx = ax - bx;
  const dy = ay - by;
  return dx * dx + dy * dy;
}
