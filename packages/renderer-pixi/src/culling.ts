import type { AABB, Viewport } from "@partitiongraph/core";
import { safeZoom } from "./camera.js";

/**
 * Viewport culling, dependency free and unit tested.
 *
 * Culling is the single largest win for a 100k-node graph, and it must be exact
 * enough that a node is never dropped while *any* of it is visible. The test is
 * done in world space against the visible world rectangle, inflated per-primitive
 * so the primitive's own extent is accounted for.
 *
 * Two thresholds matter:
 *
 *  - **Nodes** are inflated by their radius, and additionally by a small
 *    screen-space margin so a sub-pixel-radius node still rasterises when its
 *    centre is a hair outside the rectangle but its stroke is inside.
 *  - **Edges** are conservatively culled by the AABB of their two endpoints. This
 *    is deliberately *not* a segment/rectangle intersection test: for a graph
 *    renderer the AABB test is a few nanoseconds and only over-includes, while a
 *    precise test costs more than drawing the edge. Over-inclusion is safe;
 *    under-inclusion would be a visual bug.
 */

/** Visible world rectangle for a viewport, matching `viewportWorldBounds`. */
export function visibleWorldBounds(viewport: Viewport, marginPx = 0): AABB {
  const zoom = safeZoom(viewport.zoom);
  const halfW = viewport.width / (2 * zoom) + marginPx / zoom;
  const halfH = viewport.height / (2 * zoom) + marginPx / zoom;
  return {
    minX: viewport.x - halfW,
    minY: viewport.y - halfH,
    maxX: viewport.x + halfW,
    maxY: viewport.y + halfH,
  };
}

/** True when a circle at `(x, y)` with `radius` intersects the rectangle. */
export function circleIntersectsBounds(
  bounds: AABB,
  x: number,
  y: number,
  radius: number
): boolean {
  const r = radius < 0 ? 0 : radius;
  return x + r >= bounds.minX && x - r <= bounds.maxX && y + r >= bounds.minY && y - r <= bounds.maxY;
}

/** True when a point is inside the rectangle. */
export function pointInBounds(bounds: AABB, x: number, y: number): boolean {
  return x >= bounds.minX && x <= bounds.maxX && y >= bounds.minY && y <= bounds.maxY;
}

/** True when the AABB span of a segment intersects the rectangle (conservative). */
export function segmentAabbIntersectsBounds(
  bounds: AABB,
  x0: number,
  y0: number,
  x1: number,
  y1: number
): boolean {
  const minX = x0 < x1 ? x0 : x1;
  const maxX = x0 < x1 ? x1 : x0;
  const minY = y0 < y1 ? y0 : y1;
  const maxY = y0 < y1 ? y1 : y0;
  return maxX >= bounds.minX && minX <= bounds.maxX && maxY >= bounds.minY && minY <= bounds.maxY;
}

/** True when two AABBs intersect (touching counts as intersecting). */
export function boundsIntersect(a: AABB, b: AABB): boolean {
  return a.maxX >= b.minX && a.minX <= b.maxX && a.maxY >= b.minY && a.minY <= b.maxY;
}

/**
 * Index buffer for a dense node array, computing which nodes survive culling.
 *
 * Returns the surviving node *slot indices* (positions in the source arrays),
 * writing into `out` to avoid per-frame allocation in the hot path. `out` must be
 * at least `count` long; the return value is the number of survivors.
 */
export function cullNodes(
  xs: Float64Array,
  ys: Float64Array,
  radii: Float64Array,
  count: number,
  bounds: AABB,
  screenMarginWorld: number,
  out: Int32Array
): number {
  let n = 0;
  for (let i = 0; i < count; i++) {
    if (circleIntersectsBounds(bounds, xs[i], ys[i], radii[i] + screenMarginWorld)) {
      out[n++] = i;
    }
  }
  return n;
}

/**
 * Cull edges by endpoint-index AABB. `sources`/`targets` are node slots, not ids.
 *
 * An edge whose endpoints are both culled can still cross the viewport, so the
 * test is on the segment's bounding box (which is exact for the common case and
 * conservative otherwise) rather than requiring both endpoints to be visible.
 */
export function cullEdges(
  xs: Float64Array,
  ys: Float64Array,
  sources: Int32Array,
  targets: Int32Array,
  count: number,
  bounds: AABB,
  out: Int32Array
): number {
  let n = 0;
  for (let i = 0; i < count; i++) {
    const s = sources[i];
    const t = targets[i];
    if (segmentAabbIntersectsBounds(bounds, xs[s], ys[s], xs[t], ys[t])) {
      out[n++] = i;
    }
  }
  return n;
}
