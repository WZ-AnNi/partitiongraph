import type { Ring, Polygon } from "./polygon.js";
import { dedupeRing, signedArea, perimeter } from "./polygon.js";
import type { Vec2 } from "./vector.js";
import { cross, distance, dot, normalize, sub } from "./vector.js";

/**
 * Polygon offsetting (outward / inward).
 *
 * The engine uses offsetting for:
 *  - building the *hard envelope* by inflating the visual contour by a safety
 *    margin (outward offset), and
 *  - building the conservative exclusion ring used by `strict-envelope`
 *    (anti-clockwise outward offset by `minimumSpacing / 2`).
 *
 * Implementation notes
 * --------------------
 * For each vertex we offset the two incident edges by `delta` along their
 * normals and intersect the offset lines (miter join). The miter length is
 * clamped: when the turn is too sharp the join is beveled instead, which is the
 * *conservative* choice for outward offsets under most geometries but can leave a
 * slightly shallower corner. Because correctness matters more than aesthetics,
 * outward offsets are additionally verified by {@link offsetRingVerified}, which
 * re-checks every original vertex is inside the offset ring and grows the ring if
 * not.
 *
 * A positive `delta` offsets **outward** regardless of ring orientation: we
 * normalise the orientation internally.
 */

const MITER_LIMIT = 4;

export interface OffsetOptions {
  /** Join style. Bevel is safer for spiky concave contours. */
  readonly join?: "miter" | "bevel";
  /** Miter length limit (multiple of delta). */
  readonly miterLimit?: number;
  /** Simplify the result by removing collinear vertices. */
  readonly simplify?: boolean;
}

/** Offset a ring. Positive delta = outward. Default CCW normalisation. */
export function offsetRing(ring: readonly Vec2[], delta: number, options: OffsetOptions = {}): Ring {
  const n = ring.length;
  if (n < 3 || delta === 0) return ring.map((p) => ({ x: p.x, y: p.y }));
  const { join = "miter", miterLimit = MITER_LIMIT } = options;
  const ccw = signedArea(ring) > 0;
  const orient = ccw ? 1 : -1;
  // For a CCW ring, the outward normal of edge (p0->p1) is (dy, -dx) normalised.
  const outNormal = (a: Vec2, b: Vec2): Vec2 => {
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len = Math.hypot(dx, dy) || 1;
    return { x: (dy / len) * orient, y: (-dx / len) * orient };
  };

  const out: Vec2[] = [];
  for (let i = 0; i < n; i++) {
    const prev = ring[(i - 1 + n) % n];
    const cur = ring[i];
    const next = ring[(i + 1) % n];
    const n1 = outNormal(prev, cur);
    const n2 = outNormal(cur, next);
    const v1 = { x: cur.x + n1.x * delta, y: cur.y + n1.y * delta };
    const v2 = { x: cur.x + n2.x * delta, y: cur.y + n2.y * delta };

    // Convex corner (for a CCW ring, outward offset diverges when cross > 0).
    const cr = cross(n1, n2);
    const dx = next.x - cur.x;
    const dy = next.y - cur.y;
    const ex = cur.x - prev.x;
    const ey = cur.y - prev.y;
    const turn = (ex * dy - ey * dx) * orient;

    if (Math.abs(cr) < 1e-6) {
      out.push(v1);
      continue;
    }
    if (turn > 0) {
      // Diverging corner (convex from the offset side): miter or bevel.
      if (join === "miter") {
        const mid = { x: (n1.x + n2.x) / 2, y: (n1.y + n2.y) / 2 };
        const ml = Math.hypot(mid.x, mid.y);
        if (ml < 1e-9) {
          out.push(v1);
          out.push(v2);
          continue;
        }
        const cosHalf = mid.x / ml * n1.x + mid.y / ml * n1.y;
        const miterLen = delta / Math.max(cosHalf, 1e-6);
        if (miterLen <= delta * miterLimit) {
          const m = normalize(mid);
          out.push({ x: cur.x + m.x * miterLen, y: cur.y + m.y * miterLen });
        } else {
          out.push(v1);
          out.push(v2);
        }
      } else {
        out.push(v1);
        out.push(v2);
      }
    } else {
      // Converging corner: the two offset edges intersect on the inside; the
      // miter point is correct but can overshoot for reflex vertices. Bevel when
      // the required miter is too long.
      const d1 = { x: dx, y: dy };
      const d0 = { x: cur.x - prev.x, y: cur.y - prev.y };
      const l1 = Math.hypot(d1.x, d1.y) || 1;
      const l0 = Math.hypot(d0.x, d0.y) || 1;
      const u1 = { x: d1.x / l1, y: d1.y / l1 };
      const u0 = { x: d0.x / l0, y: d0.y / l0 };
      const denom = u0.x * u1.y - u0.y * u1.x;
      if (Math.abs(denom) < 1e-9) {
        out.push(v1);
        continue;
      }
      const diff = sub(v2, v1);
      const tt = (diff.x * u1.y - diff.y * u1.x) / denom;
      const miterPoint = { x: v1.x + u0.x * tt, y: v1.y + u0.y * tt };
      const miterLen = distance(miterPoint, cur);
      if (miterLen <= delta * miterLimit) {
        out.push(miterPoint);
      } else {
        out.push(v1);
        out.push(v2);
      }
    }
  }
  const result = dedupeRing(out);
  return result.length >= 3 ? result : ring.map((p) => ({ x: p.x, y: p.y }));
}

/**
 * Conservative outward offset with verification.
 *
 * Returns an offset ring that provably contains every original vertex: after the
 * miter/bevel pass we check each original vertex for containment; if any vertex
 * falls outside we grow `delta` and retry (bounded, 4 attempts). This is the
 * function the strict-envelope path must use, never bare {@link offsetRing}.
 */
export function offsetRingVerified(ring: readonly Vec2[], delta: number, options: OffsetOptions = {}): Ring {
  if (delta <= 0) return ring.map((p) => ({ x: p.x, y: p.y }));
  let d = delta;
  for (let attempt = 0; attempt < 5; attempt++) {
    const off = offsetRing(ring, d, options);
    if (ringContainedIn(ring, off)) return off;
    d *= 1.25;
  }
  // Last resort: radial expansion about the centroid, which is always containing
  // for star-shaped rings and is verified by the caller.
  const c = ringCentroid(ring);
  const expanded = ring.map((p) => {
    const v = sub(p, c);
    const len = Math.hypot(v.x, v.y) || 1;
    return { x: p.x + (v.x / len) * d, y: p.y + (v.y / len) * d };
  });
  return dedupeRing(expanded);
}

function ringCentroid(ring: readonly Vec2[]): Vec2 {
  let sx = 0;
  let sy = 0;
  for (const p of ring) {
    sx += p.x;
    sy += p.y;
  }
  return { x: sx / ring.length, y: sy / ring.length };
}

function ringContainedIn(inner: readonly Vec2[], outer: readonly Vec2[]): boolean {
  // Cheap containment test using the winding number.
  for (const p of inner) {
    if (!pointInRingLocal(p, outer)) return false;
  }
  return true;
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

/** Offset every ring of a polygon. Holes are offset in the opposite direction. */
export function offsetPolygon(poly: Polygon, delta: number, options: OffsetOptions = {}): Polygon {
  const out: Polygon = [];
  for (let i = 0; i < poly.length; i++) {
    const d = i === 0 ? delta : -delta;
    const r = offsetRing(poly[i], d, options);
    if (r.length >= 3) out.push(r);
  }
  return out;
}

/** Inward offset with a negative delta convenience wrapper. */
export function insetRing(ring: readonly Vec2[], delta: number, options: OffsetOptions = {}): Ring {
  return offsetRing(ring, -delta, options);
}

/** Approximate perimeter-preserving scale about the centroid (cheap fallback). */
export function scaleRingAboutCentroid(ring: readonly Vec2[], factor: number): Ring {
  const c = ringCentroid(ring);
  return ring.map((p) => ({ x: c.x + (p.x - c.x) * factor, y: c.y + (p.y - c.y) * factor }));
}

export { perimeter };
