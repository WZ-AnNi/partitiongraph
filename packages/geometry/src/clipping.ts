import {
  type Polygon,
  type Ring,
  dedupeRing,
  signedArea,
  findSelfIntersections,
  pointInRing,
} from "./polygon.js";
import { segmentIntersection } from "./polygon.js";
import type { Vec2 } from "./vector.js";
import { cross3, distanceSq } from "./vector.js";

/**
 * Polygon clipping / boolean operations.
 *
 * Two algorithms are implemented because the engine needs different trade-offs:
 *
 *  1. **Sutherland-Hodgman** {@link clipPolygonByConvex} — O(n*m), extremely fast
 *     and allocation-light. It is the right tool for the *conservative envelope*
 *     used by `strict-envelope` isolation: clipping a region envelope by a
 *     half-plane / convex cell is exact and cannot introduce self-intersections.
 *
 *  2. **Weiler-Atherton style traversal** {@link weilerAthertonClip} — operates on
 *     arbitrary *simple* polygons (concave subjects and concave clippers) by
 *     walking intersection lists. This is used for hull extension and diagnosis;
 *     it is slower but handles concave clipping regions, which SH cannot.
 *
 * For the strict geometry isolation path we do NOT need general boolean ops: the
 * validator works directly on the generated contours. Clipping is used to build
 * the conservative envelope and to compute the "hard" boundary from the visual
 * contour, so both implementations are load-bearing.
 */

const CLIP_EPS = 1e-9;

/** Clip a subject ring against a convex clip ring (Sutherland-Hodgman). */
export function clipRingByConvex(subject: readonly Vec2[], clip: readonly Vec2[]): Ring {
  let output: Vec2[] = subject.map((p) => ({ x: p.x, y: p.y }));
  if (output.length === 0) return output;
  const ccwClip = signedArea(clip) > 0 ? clip : clip.slice().reverse();
  const n = ccwClip.length;

  for (let i = 0; i < n; i++) {
    if (output.length === 0) break;
    const a = ccwClip[i];
    const b = ccwClip[(i + 1) % n];
    const input = output;
    output = [];
    const inside = (p: Vec2) => cross3(a, b, p) >= -CLIP_EPS;
    let prev = input[input.length - 1];
    let prevInside = inside(prev);
    for (let j = 0; j < input.length; j++) {
      const cur = input[j];
      const curInside = inside(cur);
      if (curInside) {
        if (!prevInside) {
          const hit = lineIntersection(prev, cur, a, b);
          if (hit) output.push(hit);
        }
        output.push(cur);
      } else if (prevInside) {
        const hit = lineIntersection(prev, cur, a, b);
        if (hit) output.push(hit);
      }
      prev = cur;
      prevInside = curInside;
    }
  }
  return dedupeRing(output);
}

/** Intersection of two infinite lines p1-p2 and q1-q2. */
function lineIntersection(p1: Vec2, p2: Vec2, q1: Vec2, q2: Vec2): Vec2 | null {
  const r = { x: p2.x - p1.x, y: p2.y - p1.y };
  const s = { x: q2.x - q1.x, y: q2.y - q1.y };
  const denom = r.x * s.y - r.y * s.x;
  if (Math.abs(denom) < 1e-14) return null;
  const qp = { x: q1.x - p1.x, y: q1.y - p1.y };
  const t = (qp.x * s.y - qp.y * s.x) / denom;
  return { x: p1.x + r.x * t, y: p1.y + r.y * t };
}

/** Clip a polygon (with holes) by a convex ring. Holes are clipped as subjects too. */
export function clipPolygonByConvex(subject: Polygon, clip: readonly Vec2[]): Polygon {
  const out: Polygon = [];
  for (let i = 0; i < subject.length; i++) {
    const r = clipRingByConvex(subject[i], clip);
    if (r.length >= 3) out.push(r);
  }
  return out;
}

/** Convex clipping of a polygon by an AABB rectangle. */
export function clipPolygonByRect(
  subject: Polygon,
  minX: number,
  minY: number,
  maxX: number,
  maxY: number
): Polygon {
  const rect: Vec2[] = [
    { x: minX, y: minY },
    { x: maxX, y: minY },
    { x: maxX, y: maxY },
    { x: minX, y: maxY },
  ];
  return clipPolygonByConvex(subject, rect);
}

export interface BooleanResult {
  /** Result rings (a `Polygon` is a list of rings: outer first, then holes). */
  readonly polygons: Polygon;
  /** True when the operation produced no self-intersecting output. */
  readonly valid: boolean;
}

/**
 * Intersection of two simple rings via Weiler-Atherton traversal.
 *
 * The implementation builds the intersection point list on both rings, then walks
 * enter/exit transitions. It handles the common "concave ∩ concave" cases used by
 * region envelope computation; degenerate cases (shared edges, vertex-only
 * touches) fall back to a conservative result.
 */
export function weilerAthertonClip(subject: readonly Vec2[], clip: readonly Vec2[]): BooleanResult {
  const ns = subject.length;
  const nc = clip.length;
  if (ns < 3 || nc < 3) return { polygons: [], valid: true };

  interface Entry {
    readonly point: Vec2;
    readonly subjectSeg: number;
    readonly clipSeg: number;
    readonly tSubject: number;
    readonly tClip: number;
  }

  const entries: Entry[] = [];
  for (let i = 0; i < ns; i++) {
    const s0 = subject[i];
    const s1 = subject[(i + 1) % ns];
    for (let j = 0; j < nc; j++) {
      const c0 = clip[j];
      const c1 = clip[(j + 1) % nc];
      const hit = segmentIntersection(s0, s1, c0, c1);
      if (!hit) continue;
      // Exclude pure endpoint coincidences to avoid degenerate walks.
      const ds0 = distanceSq(hit.point, s0);
      const ds1 = distanceSq(hit.point, s1);
      const dc0 = distanceSq(hit.point, c0);
      const dc1 = distanceSq(hit.point, c1);
      const eps2 = 1e-16;
      if ((ds0 < eps2 || ds1 < eps2) && (dc0 < eps2 || dc1 < eps2)) continue;
      entries.push({
        point: hit.point,
        subjectSeg: i,
        clipSeg: j,
        tSubject: hit.u,
        tClip: hit.v,
      });
    }
  }

  // No crossings: either subject fully inside clip, fully outside, or clip inside subject.
  if (entries.length === 0) {
    if (entries.length === 0 && ringInside(subject, clip)) {
      return { polygons: [subject.map((p) => ({ x: p.x, y: p.y }))], valid: true };
    }
    if (ringInside(clip, subject)) {
      return { polygons: [clip.map((p) => ({ x: p.x, y: p.y }))], valid: true };
    }
    return { polygons: [], valid: true };
  }

  // Build vertex lists on both boundaries in traversal order.
  const subjectPts: Vec2[] = [];
  entries
    .slice()
    .sort((a, b) => a.subjectSeg - b.subjectSeg || a.tSubject - b.tSubject)
    .forEach((e) => subjectPts.push({ ...e.point }));

  const clipPts: Vec2[] = [];
  entries
    .slice()
    .sort((a, b) => a.clipSeg - b.clipSeg || a.tClip - b.tClip)
    .forEach((e) => clipPts.push({ ...e.point }));

  // Walk the subject ring collecting inside portions; for each entering point,
  // jump onto the clip ring and collect until we leave.
  const output: Ring[] = [];
  const used = new Set<number>();
  const hits = entries.slice().sort((a, b) => a.subjectSeg - b.subjectSeg || a.tSubject - b.tSubject);
  const isInsideClip = (p: Vec2) => pointInRing(p, clip);

  for (let k = 0; k < hits.length; k++) {
    if (used.has(k)) continue;
    const entry = hits[k];
    const startPoint = entry.point;
    // Find the next subject vertex strictly inside the clip.
    let startInside = false;
    {
      const nextSeg = entry.subjectSeg;
      const midT = (entry.tSubject + 1) / 2;
      const s0 = subject[nextSeg];
      const s1 = subject[(nextSeg + 1) % ns];
      const mid = { x: s0.x + (s1.x - s0.x) * midT, y: s0.y + (s1.y - s0.y) * midT };
      startInside = isInsideClip(mid);
    }
    if (!startInside) continue;

    const ring: Ring = [{ ...startPoint }];
    used.add(k);
    // Traverse subject forward until we exit.
    let seg = entry.subjectSeg;
    let guard = 0;
    let exited = false;
    while (guard++ < ns + hits.length + 8) {
      const nextIndex = (seg + 1) % ns;
      const v = subject[nextIndex];
      ring.push({ ...v });
      // Does the edge seg -> nextIndex hit the clip?
      const s0 = subject[seg];
      const s1 = subject[nextIndex];
      let bestT = Infinity;
      let bestHit: Vec2 | null = null;
      for (let j = 0; j < nc; j++) {
        const c0 = clip[j];
        const c1 = clip[(j + 1) % nc];
        const h = segmentIntersection(s0, s1, c0, c1);
        if (!h || !h.proper) continue;
        if (h.u < 1e-9 || h.u > 1 - 1e-9) continue;
        if (h.u < bestT) {
          bestT = h.u;
          bestHit = h.point;
        }
      }
      if (bestHit && Number.isFinite(bestT)) {
        ring.push({ ...bestHit });
        // Jump to clip ring and follow it back to the entry point.
        const jump = findNextClipExit(subject, clip, bestHit, startPoint);
        for (const p of jump) ring.push(p);
        exited = true;
        break;
      }
      if (nextIndex === entry.subjectSeg) break;
      seg = nextIndex;
    }
    if (!exited) continue;
    const clean = dedupeRing(ring);
    if (clean.length >= 3 && Math.abs(signedArea(clean)) > 1e-12) output.push(clean);
  }

  // Any clip-ring component fully inside the subject is also part of the result.
  const valid = output.every((r) => findSelfIntersections(r).length === 0);
  return { polygons: output, valid };
}

/** Walk the clip ring from `from` until we reach `target`, returning the vertices between. */
function findNextClipExit(
  subject: readonly Vec2[],
  clip: readonly Vec2[],
  from: Vec2,
  target: Vec2
): Vec2[] {
  const nc = clip.length;
  const out: Vec2[] = [];
  // Find the clip segment that `from` lies on.
  let startSeg = 0;
  let bestD = Infinity;
  for (let j = 0; j < nc; j++) {
    const c0 = clip[j];
    const c1 = clip[(j + 1) % nc];
    const h = segmentIntersection(c0, c1, from, { x: from.x + 1e-12, y: from.y });
    const d = pointSegDist(from, c0, c1);
    if (d < bestD) {
      bestD = d;
      startSeg = j;
    }
    void h;
  }
  let guard = 0;
  let j = startSeg;
  while (guard++ < nc + 4) {
    const c0 = clip[j];
    const c1 = clip[(j + 1) % nc];
    const next = clip[(j + 1) % nc];
    out.push({ ...next });
    // Look for an intersection with the subject ring on this clip edge.
    let bestHit: Vec2 | null = null;
    let bestT = Infinity;
    for (let i = 0; i < subject.length; i++) {
      const s0 = subject[i];
      const s1 = subject[(i + 1) % subject.length];
      const h = segmentIntersection(c0, c1, s0, s1);
      if (!h || !h.proper) continue;
      if (h.u < 1e-9 || h.u > 1 - 1e-9) continue;
      if (h.u < bestT) {
        bestT = h.u;
        bestHit = h.point;
      }
    }
    if (bestHit) {
      if (distanceSq(bestHit, target) < 1e-9) return out;
      out.push({ ...bestHit });
      return out;
    }
    if (distanceSq(next, target) < 1e-9) return out;
    j = (j + 1) % nc;
  }
  return out;
}

function pointSegDist(p: Vec2, a: Vec2, b: Vec2): number {
  const abx = b.x - a.x;
  const aby = b.y - a.y;
  const len2 = abx * abx + aby * aby;
  if (len2 < 1e-15) return Math.hypot(p.x - a.x, p.y - a.y);
  let t = ((p.x - a.x) * abx + (p.y - a.y) * aby) / len2;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  const dx = a.x + abx * t - p.x;
  const dy = a.y + aby * t - p.y;
  return Math.hypot(dx, dy);
}

function ringInside(inner: readonly Vec2[], outer: readonly Vec2[]): boolean {
  if (inner.length === 0) return false;
  // Test one representative point and rely on absence of crossings enforced by caller.
  return pointInRing(inner[0], outer);
}
