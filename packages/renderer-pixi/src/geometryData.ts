import type { EdgeView, NodeView, RegionGeometry, RendererTheme } from "@partitiongraph/renderer";
import { NodeFlag } from "@partitiongraph/core";
import type { AABB, Viewport } from "@partitiongraph/core";
import { parseColor, toUnitAlpha, type Rgba } from "./colors.js";
import { cullEdges, cullNodes, visibleWorldBounds } from "./culling.js";
import { safeZoom } from "./camera.js";

/**
 * Builds the GPU-ready buffers for one frame. **Imports nothing from `pixi.js`.**
 *
 * This module owns every decision about *what* to draw; `pixiLayer.ts` owns only
 * *how* to hand it to the GPU. That split is what makes the interesting parts of
 * a renderer — data conversion, culling, batching, colour resolution — testable in
 * plain Node, where Pixi cannot initialise.
 *
 * ## Node batching strategy (and why)
 *
 * Two options were considered:
 *
 *  1. **One `Graphics` with `circle()` per node.** Pixi triangulates every circle
 *     on the CPU and re-tessellates the whole geometry whenever the path changes —
 *     i.e. every frame while nodes move. At 20k nodes that is ~20k disc
 *     tessellations per frame, and the cost scales linearly with visible nodes.
 *  2. **One instanced draw of a shared unit-circle fan.** A 34-vertex / 32-triangle
 *     fan is uploaded **once**; per-node data (centre, radius, colour) is a
 *     per-instance vertex attribute. Updating the frame is a `Float32Array` fill
 *     with **no triangulation at all**, and the whole visible node set becomes a
 *     single `drawElementsInstanced` call.
 *
 * Approach 2 is implemented. Visual quality is unchanged (the shared 32-gon is
 * what Pixi would tessellate to at these radii anyway), while the per-frame node
 * cost drops from O(n) CPU geometry work to O(n) memcpy plus one draw call.
 * The documented trade-off: one dynamic buffer upload per frame proportional to
 * *visible* nodes, and a uniform shape (scaled discs) per draw — which is exactly
 * what a partition-graph node needs. The alternative, batching by shape class,
 * would cost more draw calls than it saves without adding anything here.
 *
 * ## Instance buffer layout — 8 floats / 32 bytes per node
 *
 * ```text
 * [0] centreX   [1] centreY   [2] radius
 * [3] r         [4] g         [5] b
 * [6] selected  [7] fixed
 * ```
 *
 * Colours are normalised floats rather than a packed integer so no bit-unpacking
 * is needed in the shader, and the 32-byte stride keeps every attribute naturally
 * aligned for both WebGL2 and WebGPU vertex layouts.
 */

/** Floats written per node in the instance buffer. */
export const NODE_INSTANCE_FLOATS = 8;

/** Byte stride of one node instance. */
export const NODE_INSTANCE_STRIDE = NODE_INSTANCE_FLOATS * 4;

/** Floats written per edge vertex (x, y, r, g, b, a). */
export const EDGE_VERTEX_FLOATS = 6;

/** Packed per-node instance data, ready for a single `Buffer.update()`. */
export interface NodeInstanceData {
  /** Interleaved per-instance floats, `count * NODE_INSTANCE_FLOATS` long. */
  readonly data: Float32Array;
  /** Number of visible instances actually written. */
  readonly count: number;
  /** Total nodes in the source arrays (for stats). */
  readonly totalNodes: number;
  /** Node slots that survived culling, in draw order. */
  readonly visibleSlots: Int32Array;
}

/** Packed edge vertex data for one batched polyline pass. */
export interface EdgeVertexData {
  /** Interleaved `[x, y, r, g, b, a]` world-space vertices, two per edge. */
  readonly data: Float32Array;
  /** Number of vertices written (`2 * drawnEdges`). */
  readonly vertexCount: number;
  /** Number of visible edges. */
  readonly count: number;
  /** Total edges in the source arrays. */
  readonly totalEdges: number;
  readonly visibleSlots: Int32Array;
}

/** One region ready for a `Graphics` fill + stroke pass. */
export interface RegionRenderData {
  readonly regionId: number;
  /** Smoothed organic contour, flattened `[x0, y0, x1, y1, ...]`. */
  readonly contour: Float64Array;
  /** Hard isolation boundary, flattened; non-empty only when the theme asks. */
  readonly hardBoundary: Float64Array;
  readonly fillColor: number;
  readonly fillAlpha: number;
  readonly strokeColor: number;
  readonly strokeAlpha: number;
  readonly hardBoundaryColor: number;
  readonly bounds: AABB;
}

/** Inputs to a geometry build. */
export interface GeometryFrameInput {
  readonly nodes: readonly NodeView[];
  readonly edges: readonly EdgeView[];
  readonly regions: readonly RegionGeometry[];
  readonly viewport: Viewport;
  readonly theme: RendererTheme;
  readonly showHardBoundary: boolean;
}

/** Cached, reusable scratch buffers so a steady-state frame does not allocate. */
export class GeometryBuilder {
  private nodeInstanceBuffer = new Float32Array(0);
  private visibleNodeSlots = new Int32Array(0);
  /** Resolved node colours, refreshed when the theme changes. */
  private nodeColor: Rgba = { r: 125, g: 211, b: 252, a: 255 };
  private selectedColor: Rgba = { r: 251, g: 191, b: 36, a: 255 };
  private fixedColor: Rgba = { r: 244, g: 114, b: 182, a: 255 };
  private edgeColor: Rgba = { r: 71, g: 85, b: 105, a: 255 };
  private edgeAlpha = 0.45;
  /** Dense node arrays copied from the frame, indexed by slot. */
  private xs = new Float64Array(0);
  private ys = new Float64Array(0);
  private radii = new Float64Array(0);
  /** Node id per slot, so culling and hit results can be reported as ids. */
  private ids = new Float64Array(0);
  private flags = new Int32Array(0);

  private edgeSource = new Int32Array(0);
  private edgeTarget = new Int32Array(0);
  private visibleEdgeSlots = new Int32Array(0);
  private edgeBuffer = new Float32Array(0);
  /** False until the first ingest; the first one always reports movement. */
  private ingested = false;

  /** Re-resolve theme colours. Cheap; called from `setTheme` and `setGraph`. */
  refreshTheme(theme: RendererTheme): void {
    this.nodeColor = parseColor(theme.nodeColor);
    this.selectedColor = parseColor(theme.nodeColorSelected);
    this.fixedColor = parseColor(theme.nodeColorFixed);
    this.edgeColor = parseColor(theme.edgeColor);
    this.edgeAlpha = Number.isFinite(theme.edgeOpacity) ? Math.max(0, Math.min(1, theme.edgeOpacity)) : 1;
  }

  private ensureNodeCapacity(count: number): void {
    if (this.xs.length >= count) return;
    const cap = Math.max(count, Math.ceil(this.xs.length * 1.5) || 64);
    this.xs = new Float64Array(cap);
    this.ys = new Float64Array(cap);
    this.radii = new Float64Array(cap);
    this.ids = new Float64Array(cap);
    this.flags = new Int32Array(cap);
    this.visibleNodeSlots = new Int32Array(cap);
  }

  private ensureEdgeCapacity(count: number): void {
    if (this.edgeSource.length >= count) return;
    const cap = Math.max(count, Math.ceil(this.edgeSource.length * 1.5) || 64);
    this.edgeSource = new Int32Array(cap);
    this.edgeTarget = new Int32Array(cap);
    this.visibleEdgeSlots = new Int32Array(cap);
  }

  /**
   * Ingest node positions and flags into the dense scratch arrays.
   *
   * Reports whether any position changed, which the adapter uses to decide when
   * the hit grid must be invalidated.
   */
  ingestNodes(nodes: readonly NodeView[]): { moved: boolean; structureChanged: boolean } {
    const count = nodes.length;
    this.ensureNodeCapacity(count);
    // The very first ingest always counts as movement: the scratch arrays hold
    // zeroes, so a node legitimately at the origin would otherwise look unmoved
    // and the hit grid would never be built from these positions.
    let moved = !this.ingested;
    let structureChanged = !this.ingested;
    for (let i = 0; i < count; i++) {
      const n = nodes[i];
      if (this.ids[i] !== n.id) structureChanged = true;
      if (this.xs[i] !== n.x || this.ys[i] !== n.y) moved = true;
      this.xs[i] = n.x;
      this.ys[i] = n.y;
      this.radii[i] = n.radius;
      this.ids[i] = n.id;
      this.flags[i] = n.flags;
    }
    this.ingested = true;
    return { moved, structureChanged };
  }

  /** Ingest edge endpoints, resolving node ids to slots. */
  ingestEdges(edges: readonly EdgeView[], idToSlot: ReadonlyMap<number, number>): void {
    const count = edges.length;
    this.ensureEdgeCapacity(count);
    for (let i = 0; i < count; i++) {
      const e = edges[i];
      this.edgeSource[i] = idToSlot.get(e.source) ?? -1;
      this.edgeTarget[i] = idToSlot.get(e.target) ?? -1;
    }
  }

  /**
   * Build node instance data for the current viewport.
   *
   * Culling is done in world space against the visible rectangle inflated by one
   * screen pixel (converted to world units) so a node straddling the edge is kept.
   */
  buildNodes(viewport: Viewport, count: number, marginPx: number): NodeInstanceData {
    const zoom = safeZoom(viewport.zoom);
    const bounds = visibleWorldBounds(viewport, marginPx);
    const screenMarginWorld = marginPx / zoom;

    if (this.visibleNodeSlots.length < count) {
      this.visibleNodeSlots = new Int32Array(Math.max(count, 64));
    }
    const visible = this.visibleNodeSlots;
    const drawn = cullNodes(this.xs, this.ys, this.radii, count, bounds, screenMarginWorld, visible);

    const needed = drawn * NODE_INSTANCE_FLOATS;
    if (this.nodeInstanceBuffer.length < needed) {
      this.nodeInstanceBuffer = new Float32Array(Math.max(needed, 64 * NODE_INSTANCE_FLOATS));
    }
    const out = this.nodeInstanceBuffer;
    for (let k = 0; k < drawn; k++) {
      const slot = visible[k];
      const o = k * NODE_INSTANCE_FLOATS;
      const flags = this.flags[slot];
      const selected = (flags & NodeFlag.Selected) !== 0;
      const fixed = (flags & NodeFlag.Fixed) !== 0;
      const color = selected ? this.selectedColor : fixed ? this.fixedColor : this.nodeColor;
      out[o] = this.xs[slot];
      out[o + 1] = this.ys[slot];
      out[o + 2] = this.radii[slot];
      out[o + 3] = color.r / 255;
      out[o + 4] = color.g / 255;
      out[o + 5] = color.b / 255;
      out[o + 6] = selected ? 1 : 0;
      out[o + 7] = fixed ? 1 : 0;
    }
    return { data: out, count: drawn, totalNodes: count, visibleSlots: visible };
  }

  /** Build edge vertex data: two world-space vertices per visible edge. */
  buildEdges(viewport: Viewport, count: number, marginPx: number): EdgeVertexData {
    const bounds = visibleWorldBounds(viewport, marginPx);
    if (this.visibleEdgeSlots.length < count) {
      this.visibleEdgeSlots = new Int32Array(Math.max(count, 64));
    }
    const visible = this.visibleEdgeSlots;
    const drawn = cullEdges(this.xs, this.ys, this.edgeSource, this.edgeTarget, count, bounds, visible);
    const floats = drawn * 2 * EDGE_VERTEX_FLOATS;
    if (this.edgeBuffer.length < floats) {
      this.edgeBuffer = new Float32Array(Math.max(floats, 64 * EDGE_VERTEX_FLOATS * 2));
    }
    const out = this.edgeBuffer;
    const r = this.edgeColor.r / 255;
    const g = this.edgeColor.g / 255;
    const b = this.edgeColor.b / 255;
    const a = this.edgeAlpha * toUnitAlpha(this.edgeColor.a);
    let o = 0;
    let written = 0;
    for (let k = 0; k < drawn; k++) {
      const slot = visible[k];
      const s = this.edgeSource[slot];
      const t = this.edgeTarget[slot];
      if (s < 0 || t < 0) continue;
      out[o++] = this.xs[s];
      out[o++] = this.ys[s];
      out[o++] = r;
      out[o++] = g;
      out[o++] = b;
      out[o++] = a;
      out[o++] = this.xs[t];
      out[o++] = this.ys[t];
      out[o++] = r;
      out[o++] = g;
      out[o++] = b;
      out[o++] = a;
      written += 2;
    }
    return { data: out, vertexCount: written, count: drawn, totalEdges: count, visibleSlots: visible };
  }

  /** Node id at a slot (-1 when out of range). */
  idAt(slot: number): number {
    return slot >= 0 && slot < this.ids.length ? this.ids[slot] : -1;
  }

  get nodeXs(): Float64Array {
    return this.xs;
  }
  get nodeYs(): Float64Array {
    return this.ys;
  }
  get nodeRadii(): Float64Array {
    return this.radii;
  }

  /** Build region render data; contours are copied so callers cannot alias them. */
  static buildRegions(
    regions: readonly RegionGeometry[],
    theme: RendererTheme,
    showHardBoundary: boolean
  ): RegionRenderData[] {
    const out: RegionRenderData[] = new Array(regions.length);
    for (let i = 0; i < regions.length; i++) {
      const region = regions[i];
      const fill = parseColor(theme.regionFill[i % Math.max(1, theme.regionFill.length)]);
      const stroke = parseColor(theme.regionStroke[i % Math.max(1, theme.regionStroke.length)]);
      const hard = parseColor(theme.hardBoundaryColor);
      out[i] = {
        regionId: region.regionId,
        contour: flatten(region.visualContour),
        hardBoundary: showHardBoundary ? flatten(region.hardBoundary) : new Float64Array(0),
        fillColor: packRgb(fill),
        fillAlpha: clamp01(theme.regionFillOpacity * toUnitAlpha(fill.a)),
        strokeColor: packRgb(stroke),
        strokeAlpha: toUnitAlpha(stroke.a),
        hardBoundaryColor: packRgb(hard),
        bounds: region.bounds,
      };
    }
    return out;
  }

  /** Release scratch buffers (called from `destroy`). */
  reset(): void {
    this.xs = new Float64Array(0);
    this.ys = new Float64Array(0);
    this.radii = new Float64Array(0);
    this.ids = new Float64Array(0);
    this.flags = new Int32Array(0);
    this.edgeSource = new Int32Array(0);
    this.edgeTarget = new Int32Array(0);
    this.nodeInstanceBuffer = new Float32Array(0);
    this.edgeBuffer = new Float32Array(0);
    this.visibleNodeSlots = new Int32Array(0);
    this.visibleEdgeSlots = new Int32Array(0);
    this.ingested = false;
  }
}

function flatten(points: readonly { readonly x: number; readonly y: number }[]): Float64Array {
  const out = new Float64Array(points.length * 2);
  for (let i = 0; i < points.length; i++) {
    out[i * 2] = points[i].x;
    out[i * 2 + 1] = points[i].y;
  }
  return out;
}

function packRgb(c: Rgba): number {
  return ((c.r & 0xff) << 16) | ((c.g & 0xff) << 8) | (c.b & 0xff);
}

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return v < 0 ? 0 : v > 1 ? 1 : v;
}
