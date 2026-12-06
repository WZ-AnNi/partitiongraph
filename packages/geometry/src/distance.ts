import type { AABB } from "./aabb.js";
import { aabbDistance } from "./aabb.js";
import type { Polygon, Ring } from "./polygon.js";
import { boundsOfRing, pointInPolygon, pointOnRingBoundary, polygonBounds } from "./polygon.js";
import {
  type Vec2,
  closestPointOnSegment,
  distance,
  distanceSq,
  sub,
} from "./vector.js";

/** Distance from a point to a segment. */
export function pointSegmentDistance(p: Vec2, a: Vec2, b: Vec2): number {
  return distance(p, closestPointOnSegment(p, a, b));
}

export function pointSegmentDistanceSq(p: Vec2, a: Vec2, b: Vec2): number {
  return distanceSq(p, closestPointOnSegment(p, a, b));
}

/** Minimum distance from a point to a ring boundary. */
export function pointRingDistance(p: Vec2, ring: readonly Vec2[]): number {
  const n = ring.length;
  if (n === 0) return Infinity;
  if (n === 1) return distance(p, ring[0]);
  let best = Infinity;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const d = pointSegmentDistanceSq(p, ring[j], ring[i]);
    if (d < best) best = d;
  }
  return Math.sqrt(best);
}

export function pointPolygonDistance(p: Vec2, poly: Polygon): number {
  if (pointInPolygon(p, poly)) return 0;
  return pointRingDistance(p, poly[0] ?? []);
}

/**
 * Segment-segment distance (0 when they intersect).
 * Both `d2` early-outs use the squared-distance form to avoid sqrt in hot loops.
 */
export function segmentSegmentDistance(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2): number {
  return Math.sqrt(segmentSegmentDistanceSq(a0, a1, b0, b1));
}

export function segmentSegmentDistanceSq(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2): number {
  if (segmentsIntersectFast(a0, a1, b0, b1)) return 0;
  let best = pointSegmentDistanceSq(a0, b0, b1);
  const d1 = pointSegmentDistanceSq(a1, b0, b1);
  if (d1 < best) best = d1;
  const d2 = pointSegmentDistanceSq(b0, a0, a1);
  if (d2 < best) best = d2;
  const d3 = pointSegmentDistanceSq(b1, a0, a1);
  if (d3 < best) best = d3;
  return best;
}

function orient(a: Vec2, b: Vec2, c: Vec2): number {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

function onSeg(a: Vec2, b: Vec2, p: Vec2): boolean {
  return (
    Math.min(a.x, b.x) - 1e-12 <= p.x &&
    p.x <= Math.max(a.x, b.x) + 1e-12 &&
    Math.min(a.y, b.y) - 1e-12 <= p.y &&
    p.y <= Math.max(a.y, b.y) + 1e-12
  );
}

/** Fast inclusive segment intersection (touching counts). */
export function segmentsIntersectFast(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2): boolean {
  const d1 = orient(b0, b1, a0);
  const d2 = orient(b0, b1, a1);
  const d3 = orient(a0, a1, b0);
  const d4 = orient(a0, a1, b1);
  if (((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0))) return true;
  if (d1 === 0 && onSeg(b0, b1, a0)) return true;
  if (d2 === 0 && onSeg(b0, b1, a1)) return true;
  if (d3 === 0 && onSeg(a0, a1, b0)) return true;
  if (d4 === 0 && onSeg(a0, a1, b1)) return true;
  return false;
}

/**
 * Minimum distance between two rings' boundaries.
 *
 * Broad-phase: if the two bounding boxes are further apart than `maxDistance`,
 * return that box distance immediately (it is a valid lower bound, and we only
 * need exact values below the threshold). Narrow-phase is O(n*m) with internal
 * best-so-far pruning.
 *
 * @param maxDistance stop early once a distance <= this is found (default Infinity)
 */
export function ringRingDistance(a: readonly Vec2[], b: readonly Vec2[], maxDistance = Infinity): number {
  const na = a.length;
  const nb = b.length;
  if (na === 0 || nb === 0) return Infinity;
  if (na === 1 && nb === 1) return distance(a[0], b[0]);

  if (Number.isFinite(maxDistance)) {
    const ba = boundsOfRing(a);
    const bb = boundsOfRing(b);
    if (aabbDistance(ba, bb) > maxDistance) return aabbDistance(ba, bb);
  }

  let best = Infinity;
  for (let i = 0, ip = na - 1; i < na; ip = i++) {
    const a0 = a[ip];
    const a1 = a[i];
    const ax0 = Math.min(a0.x, a1.x);
    const ax1 = Math.max(a0.x, a1.x);
    const ay0 = Math.min(a0.y, a1.y);
    const ay1 = Math.max(a0.y, a1.y);
    for (let j = 0, jp = nb - 1; j < nb; jp = j++) {
      const b0 = b[jp];
      const b1 = b[j];
      // Cheap bbox rejection against current best.
      const dx = Math.max(0, Math.max(ax0 - Math.max(b0.x, b1.x), Math.min(b0.x, b1.x) - ax1));
      const dy = Math.max(0, Math.max(ay0 - Math.max(b0.y, b1.y), Math.min(b0.y, b1.y) - ay1));
      const lb = Math.hypot(dx, dy);
      if (lb >= best) continue;
      const d = Math.sqrt(segmentSegmentDistanceSq(a0, a1, b0, b1));
      if (d < best) {
        best = d;
        // Only early-out when a caller-supplied *finite* threshold was given.
        // (Comparing against Infinity would return the first pair's distance.)
        if (Number.isFinite(maxDistance) && best <= maxDistance) return best;
        if (best === 0) return 0;
      }
    }
  }
  return best;
}

export interface PolygonDistanceResult {
  /** 0 when the polygons overlap, touch or one contains the other. */
  readonly distance: number;
  /** True when the interiors overlap (not merely touching). */
  readonly overlap: boolean;
  /** True when boundaries touch but interiors do not. */
  readonly touching: boolean;
  /** True when one polygon is fully inside the other. */
  readonly contained: boolean;
  /** Witness points on each polygon for the reported distance (undefined for overlap). */
  readonly witnessA?: Vec2;
  readonly witnessB?: Vec2;
}

/** Does `inner` lie entirely inside `outer` (no boundary crossing)? */
export function ringInsideRing(outer: readonly Vec2[], inner: readonly Vec2[]): boolean {
  if (inner.length === 0 || outer.length === 0) return false;
  for (const p of inner) if (!pointInRingLocal(p, outer)) return false;
  return !ringBoundariesCross(outer, inner);
}

function pointInRingLocal(p: Vec2, ring: readonly Vec2[]): boolean {
  const n = ring.length;
  let wn = 0;
  for (let i = 0; i < n; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % n];
    if (a.y <= p.y) {
      if (b.y > p.y && (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x) > 0) wn++;
    } else if (b.y <= p.y && (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x) < 0) wn--;
  }
  return wn !== 0;
}

/** True when any pair of edges crosses (touching alone does not count). */
export function ringBoundariesCross(a: readonly Vec2[], b: readonly Vec2[]): boolean {
  const na = a.length;
  const nb = b.length;
  for (let i = 0; i < na; i++) {
    const a0 = a[i];
    const a1 = a[(i + 1) % na];
    for (let j = 0; j < nb; j++) {
      const b0 = b[j];
      const b1 = b[(j + 1) % nb];
      const d1 = orient(a0, a1, b0);
      const d2 = orient(a0, a1, b1);
      const d3 = orient(b0, b1, a0);
      const d4 = orient(b0, b1, a1);
      if (((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0))) return true;
    }
  }
  return false;
}

/**
 * Full polygon-polygon spatial relationship.
 *
 * Classification (exhaustive for simple polygons):
 *  1. Any proper edge crossing  -> overlap.
 *  2. Any edge touching         -> touching (or overlap if one is inside).
 *  3. Vertex of A inside B or vice versa -> (contained / overlap).
 *  4. Otherwise disjoint (or touching when the distance is 0).
 */
export function polygonPolygonDistance(a: Polygon, b: Polygon): PolygonDistanceResult {
  const ra = a[0] ?? [];
  const rb = b[0] ?? [];
  const ba = polygonBounds(a);
  const bb = polygonBounds(b);
  if (aabbDistance(ba, bb) > 0) {
    // Disjoint boxes: distance is a pure boundary distance.
    const d = ringRingDistance(ra, rb);
    return { distance: d, overlap: false, touching: d === 0, contained: false };
  }
  if (ringBoundariesCross(ra, rb)) {
    return { distance: 0, overlap: true, touching: false, contained: false };
  }
  const aInB = pointInPolygon(ra[0], b);
  const bInA = pointInPolygon(rb[0], a);
  if (aInB && bInA) {
    // Shared vertices only, e.g. identical polygons.
    return { distance: 0, overlap: true, touching: false, contained: true };
  }
  if (aInB || bInA) {
    return { distance: 0, overlap: true, touching: false, contained: true };
  }
  const d = ringRingDistance(ra, rb);
  return { distance: d, overlap: d === 0 && false, touching: d === 0, contained: false };
}

/** Squared distance helper shared by validators. */
export function distanceSquaredToRing(p: Vec2, ring: readonly Vec2[]): number {
  const n = ring.length;
  let best = Infinity;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const d = pointSegmentDistanceSq(p, ring[j], ring[i]);
    if (d < best) best = d;
  }
  return best;
}

/** Whether `p` lies within `d` of the polygon (inside counts as 0). */
export function pointWithinPolygon(p: Vec2, poly: Polygon, d: number): boolean {
  if (pointInPolygon(p, poly)) return true;
  if (pointOnRingBoundary(p, poly[0] ?? [], d)) return true;
  return pointPolygonDistance(p, poly) <= d;
}

/** Length of the shortest segment connecting the two rings, with witness points. */
export function ringRingClosestPair(
  a: readonly Vec2[],
  b: readonly Vec2[]
): { distance: number; pa: Vec2; pb: Vec2 } | null {
  const na = a.length;
  const nb = b.length;
  if (na === 0 || nb === 0) return null;
  let best = Infinity;
  let pa = a[0];
  let pb = b[0];
  for (let i = 0, ip = na - 1; i < na; ip = i++) {
    const a0 = a[ip];
    const a1 = a[i];
    for (let j = 0, jp = nb - 1; j < nb; jp = j++) {
      const b0 = b[jp];
      const b1 = b[j];
      const d = segmentSegmentDistanceSq(a0, a1, b0, b1);
      if (d < best) {
        // Reconstruct a witness pair for the current best.
        const cand = closestPointsOnSegments(a0, a1, b0, b1);
        best = d;
        pa = cand.pa;
        pb = cand.pb;
      }
    }
  }
  return { distance: Math.sqrt(best), pa, pb };
}

/** Closest points between two segments (handles all parallel/crossing cases). */
export function closestPointsOnSegments(
  a0: Vec2,
  a1: Vec2,
  b0: Vec2,
  b1: Vec2
): { pa: Vec2; pb: Vec2; distance: number } {
  if (segmentsIntersectFast(a0, a1, b0, b1)) {
    // Find an actual intersection point.
    const r = sub(a1, a0);
    const s = sub(b1, b0);
    const denom = r.x * s.y - r.y * s.x;
    if (Math.abs(denom) > 1e-15) {
      const qp = sub(b0, a0);
      const t = (qp.x * s.y - qp.y * s.x) / denom;
      const p = { x: a0.x + r.x * t, y: a0.y + r.y * t };
      return { pa: p, pb: p, distance: 0 };
    }
    return { pa: a0, pb: a0, distance: 0 };
  }
  const cands: Array<{ pa: Vec2; pb: Vec2; d2: number }> = [];
  const p1 = closestPointOnSegment(a0, b0, b1);
  cands.push({ pa: a0, pb: p1, d2: distanceSq(a0, p1) });
  const p2 = closestPointOnSegment(a1, b0, b1);
  cands.push({ pa: a1, pb: p2, d2: distanceSq(a1, p2) });
  const p3 = closestPointOnSegment(b0, a0, a1);
  cands.push({ pa: p3, pb: b0, d2: distanceSq(p3, b0) });
  const p4 = closestPointOnSegment(b1, a0, a1);
  cands.push({ pa: p4, pb: b1, d2: distanceSq(p4, b1) });
  let best = cands[0];
  for (let i = 1; i < cands.length; i++) if (cands[i].d2 < best.d2) best = cands[i];
  return { pa: best.pa, pb: best.pb, distance: Math.sqrt(best.d2) };
}

/** Distance from an AABB to a ring boundary. */
export function ringAabbDistance(ring: readonly Vec2[], box: AABB): number {
  const b = boundsOfRing(ring);
  const d = aabbDistance(b, box);
  return d;
}

export { ringRingDistance as minBoundaryDistance };
/**
 * True when two polygons' interiors overlap (sharing area), ignoring mere
 * boundary contact. Implemented from the primitives above so callers never need
 * to know the classification order.
 */
export function polygonsOverlap(a: Polygon, b: Polygon): boolean {
  const r = polygonPolygonDistance(a, b);
  return r.overlap;
}

/**
 * True when two polygons share at least one boundary point (distance 0) while
 * their interiors remain disjoint.
 */
export function polygonsTouch(a: Polygon, b: Polygon): boolean {
  const r = polygonPolygonDistance(a, b);
  return r.touching && !r.overlap;
}
