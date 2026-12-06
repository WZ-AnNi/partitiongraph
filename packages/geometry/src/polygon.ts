import { emptyAABB, type AABB, expandAABBByPoint } from "./aabb.js";
import { MERGE_TOL, EPS, relativeEps } from "./tolerance.js";
import {
  type Vec2,
  cross3,
  distance,
  distanceSq,
  closestPointOnSegment,
} from "./vector.js";

/**
 * A polygon is a set of rings. The **outer ring** is `rings[0]`; any further rings
 * are holes.
 *
 * Ring representation contract (relied upon everywhere):
 *  - A ring is an *open* vertex list: the closing edge from `ring[n-1]` to `ring[0]`
 *    is implicit. The first vertex is never repeated at the end.
 *  - No two consecutive vertices are identical (they are merged on construction).
 *  - Orientation is not enforced on input; use {@link signedArea} to inspect it and
 *    {@link ensureCCW} / {@link ensureCW} to normalise.
 *  - The coordinate frame is mathematical (y up). Positive area means CCW.
 */
export type Ring = Vec2[];
export type Polygon = Ring[];

/** A polygon with its cached measurements. */
export interface PolygonMetrics {
  /** Signed area of the outer ring minus holes. Positive for CCW outer ring. */
  readonly area: number;
  /** Sum of all ring perimeters. */
  readonly perimeter: number;
  /** Area-weighted centroid of the outer ring. */
  readonly centroid: Vec2;
  /** Bounding box. */
  readonly bounds: AABB;
  /** Number of vertices across all rings. */
  readonly vertexCount: number;
}

// ---------------------------------------------------------------------------
// Ring construction / normalisation
// ---------------------------------------------------------------------------

/** Collapse consecutive duplicate vertices (including wrap-around) in place-safe copy. */
export function dedupeRing(ring: readonly Vec2[], tol = MERGE_TOL): Ring {
  const out: Ring = [];
  for (const p of ring) {
    const last = out[out.length - 1];
    if (last && distanceSq(last, p) <= tol * tol) continue;
    out.push({ x: p.x, y: p.y });
  }
  while (out.length > 1) {
    const first = out[0];
    const last = out[out.length - 1];
    if (distanceSq(first, last) <= tol * tol) out.pop();
    else break;
  }
  return out;
}

/** Remove vertices that are collinear with their neighbours (within tolerance). */
export function removeCollinearVertices(ring: readonly Vec2[], tol = 1e-9): Ring {
  const r = dedupeRing(ring);
  if (r.length <= 3) return r;
  const out: Ring = [];
  const n = r.length;
  for (let i = 0; i < n; i++) {
    const prev = r[(i - 1 + n) % n];
    const cur = r[i];
    const next = r[(i + 1) % n];
    const abx = cur.x - prev.x;
    const aby = cur.y - prev.y;
    const bcx = next.x - cur.x;
    const bcy = next.y - cur.y;
    const cross = abx * bcy - aby * bcx;
    const scale = Math.hypot(abx, aby) * Math.hypot(bcx, bcy);
    if (Math.abs(cross) <= tol * Math.max(1, scale)) continue;
    out.push(cur);
  }
  return out.length >= 3 ? out : r;
}

/** Standard shoelace formula. Positive => CCW in a y-up frame. */
export function signedArea(ring: readonly Vec2[]): number {
  const n = ring.length;
  if (n < 3) return 0;
  let sum = 0;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const a = ring[j];
    const b = ring[i];
    sum += (a.x - b.x) * (a.y + b.y);
  }
  // Shoelace in the (x_i - x_j)(y_i + y_j) form yields the negation of the
  // standard CCW-positive area, so negate it back: positive means CCW.
  return sum / 2;
}

export function area(ring: readonly Vec2[]): number {
  return Math.abs(signedArea(ring));
}

export function isCCW(ring: readonly Vec2[]): boolean {
  return signedArea(ring) > 0;
}

/** Return a ring with the requested orientation (returns a copy when flipping). */
export function ensureOrientation(ring: readonly Vec2[], ccw: boolean): Ring {
  const copy = ring.map((p) => ({ x: p.x, y: p.y }));
  if (isCCW(copy) !== ccw) copy.reverse();
  return copy;
}

export function ensureCCW(ring: readonly Vec2[]): Ring {
  return ensureOrientation(ring, true);
}

export function ensureCW(ring: readonly Vec2[]): Ring {
  return ensureOrientation(ring, false);
}

export function perimeter(ring: readonly Vec2[]): number {
  const n = ring.length;
  if (n < 2) return 0;
  let sum = 0;
  for (let i = 0, j = n - 1; i < n; j = i++) sum += distance(ring[j], ring[i]);
  return sum;
}

/** Area-weighted centroid of the ring. Falls back to vertex average for degenerate rings. */
export function centroid(ring: readonly Vec2[]): Vec2 {
  const n = ring.length;
  if (n === 0) return { x: 0, y: 0 };
  if (n < 3) {
    let sx = 0;
    let sy = 0;
    for (const p of ring) {
      sx += p.x;
      sy += p.y;
    }
    return { x: sx / n, y: sy / n };
  }
  let a = 0;
  let cx = 0;
  let cy = 0;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const p0 = ring[j];
    const p1 = ring[i];
    const cr = p0.x * p1.y - p1.x * p0.y;
    a += cr;
    cx += (p0.x + p1.x) * cr;
    cy += (p0.y + p1.y) * cr;
  }
  a /= 2;
  if (Math.abs(a) < 1e-12) {
    let sx = 0;
    let sy = 0;
    for (const p of ring) {
      sx += p.x;
      sy += p.y;
    }
    return { x: sx / n, y: sy / n };
  }
  return { x: cx / (6 * a), y: cy / (6 * a) };
}

export function boundsOfRing(ring: readonly Vec2[]): AABB {
  const b = emptyAABB();
  for (const p of ring) expandAABBByPoint(b, p);
  return b;
}

export function polygonBounds(poly: Polygon): AABB {
  const b = emptyAABB();
  for (const ring of poly) for (const p of ring) expandAABBByPoint(b, p);
  return b;
}

export function polygonArea(poly: Polygon): number {
  if (poly.length === 0) return 0;
  let total = Math.abs(signedArea(poly[0]));
  for (let i = 1; i < poly.length; i++) total -= Math.abs(signedArea(poly[i]));
  return total;
}

export function polygonPerimeter(poly: Polygon): number {
  let total = 0;
  for (const ring of poly) total += perimeter(ring);
  return total;
}

export function polygonMetrics(poly: Polygon): PolygonMetrics {
  const outer = poly[0] ?? [];
  let vertexCount = 0;
  for (const r of poly) vertexCount += r.length;
  return {
    area: polygonArea(poly),
    perimeter: polygonPerimeter(poly),
    centroid: centroid(outer),
    bounds: polygonBounds(poly),
    vertexCount,
  };
}

// ---------------------------------------------------------------------------
// Predicates
// ---------------------------------------------------------------------------

/** Convexity check for a single ring (orientation-agnostic). */
export function isConvex(ring: readonly Vec2[]): boolean {
  const n = ring.length;
  if (n < 4) return true;
  let sign = 0;
  const tol = 1e-9;
  for (let i = 0; i < n; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % n];
    const c = ring[(i + 2) % n];
    const cr = cross3(a, b, c);
    if (Math.abs(cr) <= tol) continue;
    const s = cr > 0 ? 1 : -1;
    if (sign === 0) sign = s;
    else if (sign !== s) return false;
  }
  return true;
}

/**
 * Winding-number point-in-polygon test. Robust for points exactly on edges
 * (returns true) and works for self-touching rings.
 */
export function pointInRing(p: Vec2, ring: readonly Vec2[]): boolean {
  const n = ring.length;
  if (n < 3) return false;
  let wn = 0;
  for (let i = 0; i < n; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % n];
    // Check on-segment first.
    const cr = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
    if (Math.abs(cr) <= relativeEps(Math.abs(b.x - a.x) + Math.abs(b.y - a.y) + 1) * 16) {
      const dotp = (p.x - a.x) * (b.x - a.x) + (p.y - a.y) * (b.y - a.y);
      const len2 = (b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y);
      if (dotp >= -1e-9 && dotp <= len2 + 1e-9) return true;
    }
    if (a.y <= p.y) {
      if (b.y > p.y && cross3(a, b, p) > 0) wn++;
    } else if (b.y <= p.y && cross3(a, b, p) < 0) {
      wn--;
    }
  }
  return wn !== 0;
}

/** Point-in-polygon honouring holes. Points on a boundary count as inside. */
export function pointInPolygon(p: Vec2, poly: Polygon): boolean {
  if (poly.length === 0) return false;
  if (!pointInRing(p, poly[0])) return false;
  for (let i = 1; i < poly.length; i++) {
    if (pointInRing(p, poly[i])) {
      // Strictly inside a hole (not merely on its boundary) means outside.
      if (!pointOnRingBoundary(p, poly[i])) return false;
    }
  }
  return true;
}

/** True when `p` lies on the boundary of the ring within tolerance. */
export function pointOnRingBoundary(p: Vec2, ring: readonly Vec2[], tol = 1e-7): boolean {
  const n = ring.length;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const cp = closestPointOnSegment(p, ring[j], ring[i]);
    if (distanceSq(cp, p) <= tol * tol) return true;
  }
  return false;
}

/** True when every vertex of `inner` is inside `outer` and no edges cross. */
export function ringContainsRing(outer: readonly Vec2[], inner: readonly Vec2[]): boolean {
  for (const p of inner) if (!pointInRing(p, outer)) return false;
  return !ringsProperlyIntersect(outer, inner);
}

export function polygonContainsPolygon(outer: Polygon, inner: Polygon): boolean {
  if (outer.length === 0 || inner.length === 0) return false;
  if (!ringContainsRing(outer[0], inner[0])) return false;
  for (let i = 1; i < inner.length; i++) {
    if (!ringContainsRing(outer[0], inner[i])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Segment / ring intersection helpers
// ---------------------------------------------------------------------------

export interface SegmentIntersection {
  /** Parameter on segment A in [0,1]. */
  readonly u: number;
  /** Parameter on segment B in [0,1]. */
  readonly v: number;
  /** Intersection point. */
  readonly point: Vec2;
  /** True when the intersection is a proper crossing (interior to both). */
  readonly proper: boolean;
  /** True when the two segments are collinear and overlap. */
  readonly collinear: boolean;
}

const SEG_EPS = 1e-12;

/**
 * Intersect segments a-b and c-d.
 * Returns `null` when the segments do not touch. Collinear overlaps report the
 * first overlap endpoint with `collinear: true`.
 */
export function segmentIntersection(a: Vec2, b: Vec2, c: Vec2, d: Vec2): SegmentIntersection | null {
  const rx = b.x - a.x;
  const ry = b.y - a.y;
  const sx = d.x - c.x;
  const sy = d.y - c.y;
  const rxs = rx * sy - ry * sx;
  const qpx = c.x - a.x;
  const qpy = c.y - a.y;
  const denom = rxs;

  if (Math.abs(denom) <= SEG_EPS * Math.max(1, Math.abs(rx) + Math.abs(ry)) * Math.max(1, Math.abs(sx) + Math.abs(sy))) {
    // Parallel. Collinear?
    const qpxr = qpx * ry - qpy * rx;
    if (Math.abs(qpxr) > 1e-9 * Math.max(1, Math.abs(rx) + Math.abs(ry))) return null;
    // Collinear: compute overlap in parameter space of A.
    const len2 = rx * rx + ry * ry;
    if (len2 < SEG_EPS) return null;
    const t0 = (qpx * rx + qpy * ry) / len2;
    const t1 = t0 + (sx * rx + sy * ry) / len2;
    const lo = Math.max(0, Math.min(t0, t1));
    const hi = Math.min(1, Math.max(t0, t1));
    if (hi < lo - 1e-12) return null;
    const u = (lo + hi) / 2;
    const point = { x: a.x + rx * u, y: a.y + ry * u };
    const proper = hi - lo > 1e-12;
    return { u, v: 0, point, proper, collinear: true };
  }

  const u = (qpx * sy - qpy * sx) / denom;
  const v = (qpx * ry - qpy * rx) / denom;
  const tolU = 1e-9;
  if (u < -tolU || u > 1 + tolU || v < -tolU || v > 1 + tolU) return null;
  const cu = Math.min(1, Math.max(0, u));
  const point = { x: a.x + rx * cu, y: a.y + ry * cu };
  const proper = u > tolU && u < 1 - tolU && v > tolU && v < 1 - tolU;
  return { u: cu, v: Math.min(1, Math.max(0, v)), point, proper, collinear: false };
}

/** Fast boolean segment intersection (touching counts). */
export function segmentsIntersect(a: Vec2, b: Vec2, c: Vec2, d: Vec2): boolean {
  return segmentIntersection(a, b, c, d) !== null;
}

/** Does any edge of ring A properly cross any edge of ring B? */
export function ringsProperlyIntersect(a: readonly Vec2[], b: readonly Vec2[]): boolean {
  const na = a.length;
  const nb = b.length;
  for (let i = 0; i < na; i++) {
    const a0 = a[i];
    const a1 = a[(i + 1) % na];
    for (let j = 0; j < nb; j++) {
      const b0 = b[j];
      const b1 = b[(j + 1) % nb];
      const hit = segmentIntersection(a0, a1, b0, b1);
      if (hit && !hit.collinear) return true;
      if (hit && hit.collinear && hit.proper) return true;
    }
  }
  return false;
}

export interface SelfIntersection {
  readonly ringIndex: number;
  readonly segA: number;
  readonly segB: number;
  readonly point: Vec2;
}

/**
 * Detect self-intersections of a ring.
 *
 * Uses uniform-grid bucketing so cost is near-linear for typical rings instead of
 * O(n^2). Adjacent segments (sharing an endpoint) are excluded, as are
 * non-adjacent pairs that only touch at a shared endpoint.
 */
export function findSelfIntersections(ring: readonly Vec2[], tol = 1e-9): SelfIntersection[] {
  const n = ring.length;
  const out: SelfIntersection[] = [];
  if (n < 4) return out;

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const p of ring) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }
  const w = Math.max(maxX - minX, 1e-6);
  const h = Math.max(maxY - minY, 1e-6);
  const cells = Math.max(1, Math.min(256, Math.ceil(Math.sqrt(n))));
  const cw = w / cells;
  const ch = h / cells;
  const buckets = new Map<number, number[]>();
  const key = (cx: number, cy: number) => cy * cells + cx;
  const cellRange = (i: number) => {
    const a = ring[i];
    const b = ring[(i + 1) % n];
    const x0 = Math.max(0, Math.min(cells - 1, Math.floor((Math.min(a.x, b.x) - minX) / cw)));
    const x1 = Math.max(0, Math.min(cells - 1, Math.floor((Math.max(a.x, b.x) - minX) / cw)));
    const y0 = Math.max(0, Math.min(cells - 1, Math.floor((Math.min(a.y, b.y) - minY) / ch)));
    const y1 = Math.max(0, Math.min(cells - 1, Math.floor((Math.max(a.y, b.y) - minY) / ch)));
    return { x0, x1, y0, y1 };
  };
  for (let i = 0; i < n; i++) {
    const r = cellRange(i);
    for (let cy = r.y0; cy <= r.y1; cy++)
      for (let cx = r.x0; cx <= r.x1; cx++) {
        const k = key(cx, cy);
        let list = buckets.get(k);
        if (!list) {
          list = [];
          buckets.set(k, list);
        }
        list.push(i);
      }
  }

  const tested = new Set<number>();
  const report = (i: number, j: number, pt: Vec2) => {
    const code = i < j ? i * n + j : j * n + i;
    if (tested.has(code)) return;
    tested.add(code);
    out.push({ ringIndex: 0, segA: i, segB: j, point: pt });
  };

  for (const list of buckets.values()) {
    const m = list.length;
    for (let p = 0; p < m; p++) {
      for (let q = p + 1; q < m; q++) {
        let i = list[p];
        let j = list[q];
        if (i === j) continue;
        if (i > j) {
          const t = i;
          i = j;
          j = t;
        }
        if (j === i + 1 || (i === 0 && j === n - 1)) continue; // adjacent
        const a0 = ring[i];
        const a1 = ring[(i + 1) % n];
        const b0 = ring[j];
        const b1 = ring[(j + 1) % n];
        const hit = segmentIntersection(a0, a1, b0, b1);
        if (!hit) continue;
        if (hit.collinear) {
          if (!hit.proper) continue; // shared endpoint only
        } else if (!hit.proper) {
          // Endpoint touch: only a problem if the shared point is not a legitimate
          // shared vertex between non-adjacent segments (pinch).
          const nearA0 = distanceSq(hit.point, a0) <= tol * tol;
          const nearA1 = distanceSq(hit.point, a1) <= tol * tol;
          const nearB0 = distanceSq(hit.point, b0) <= tol * tol;
          const nearB1 = distanceSq(hit.point, b1) <= tol * tol;
          const legit = (nearA0 || nearA1) && (nearB0 || nearB1);
          if (legit) continue;
        }
        report(i, j, hit.point);
      }
    }
  }
  return out;
}

export function isSimpleRing(ring: readonly Vec2[]): boolean {
  if (ring.length < 3) return false;
  if (Math.abs(signedArea(ring)) <= 1e-12) return false;
  return findSelfIntersections(ring).length === 0;
}

// ---------------------------------------------------------------------------
// Construction helpers
// ---------------------------------------------------------------------------

/** Andrew's monotone chain convex hull. Returns CCW ring without duplicate end point. */
export function convexHull(points: readonly Vec2[]): Ring {
  const n = points.length;
  if (n < 3) return points.map((p) => ({ x: p.x, y: p.y }));
  const pts = points
    .map((p) => ({ x: p.x, y: p.y }))
    .sort((a, b) => (a.x === b.x ? a.y - b.y : a.x - b.x));
  const lower: Vec2[] = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross3(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper: Vec2[] = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross3(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return dedupeRing(lower.concat(upper));
}

/** Regular n-gon polygon (useful for tests and degenerate-case fixtures). */
export function regularPolygon(cx: number, cy: number, radius: number, sides: number, rotation = 0): Ring {
  const ring: Ring = [];
  for (let i = 0; i < sides; i++) {
    const a = rotation + (i / sides) * Math.PI * 2;
    ring.push({ x: cx + Math.cos(a) * radius, y: cy + Math.sin(a) * radius });
  }
  return ring;
}

export function rectangle(x0: number, y0: number, x1: number, y1: number): Ring {
  return [
    { x: x0, y: y0 },
    { x: x1, y: y0 },
    { x: x1, y: y1 },
    { x: x0, y: y1 },
  ];
}

export function scaleRing(ring: readonly Vec2[], sx: number, sy: number, origin: Vec2 = { x: 0, y: 0 }): Ring {
  return ring.map((p) => ({ x: origin.x + (p.x - origin.x) * sx, y: origin.y + (p.y - origin.y) * sy }));
}

export function translateRing(ring: readonly Vec2[], dx: number, dy: number): Ring {
  return ring.map((p) => ({ x: p.x + dx, y: p.y + dy }));
}

export function reverseRing(ring: readonly Vec2[]): Ring {
  return ring.slice().reverse().map((p) => ({ x: p.x, y: p.y }));
}

/**
 * Resample a closed ring to a target vertex count using arc-length parametrisation.
 * Used to normalise marching-squares output before spline smoothing.
 */
export function resampleRing(ring: readonly Vec2[], targetCount: number): Ring {
  const n = ring.length;
  if (n < 2 || targetCount < 3) return ring.map((p) => ({ x: p.x, y: p.y }));
  const cum: number[] = [0];
  for (let i = 0; i < n; i++) cum.push(cum[i] + distance(ring[i], ring[(i + 1) % n]));
  const total = cum[n];
  if (total < EPS) return ring.map((p) => ({ x: p.x, y: p.y }));
  const out: Ring = [];
  let seg = 0;
  for (let k = 0; k < targetCount; k++) {
    const target = (k / targetCount) * total;
    while (seg < n - 1 && cum[seg + 1] < target) seg++;
    const segLen = cum[seg + 1] - cum[seg];
    const t = segLen < EPS ? 0 : (target - cum[seg]) / segLen;
    const a = ring[seg];
    const b = ring[(seg + 1) % n];
    out.push({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
  }
  return dedupeRing(out);
}
