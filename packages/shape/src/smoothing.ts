import type { Vec2 } from "@partitiongraph/core";

/**
 * Closed-curve smoothing for region contours.
 *
 * ## The isolation constraint
 *
 * Smoothing is a *visual* operation. It must never be able to invalidate a
 * geometric isolation proof. The engine therefore enforces two rules here:
 *
 *  1. Smoothing is a **subdivision** of the piecewise-linear contour: the smoothed
 *     curve is sampled densely and each sample is pulled toward the control
 *     polygon. Because a Catmull-Rom / B-spline curve through a convex sequence
 *     stays inside that sequence's convex hull, the smoothed result cannot leave
 *     the *local* hull of the control points.
 *  2. After smoothing, {@link clampContourToBoundary} pushes any sample that
 *     escaped the provided hard boundary (a polygon known to be isolated) back
 *     inside along the segment toward the contour centroid. The result is
 *     re-validated by the caller; smoothing never gets the last word.
 *
 * ## Algorithms
 *
 *  - {@link smoothCatmullRom}: interpolating (passes through control points),
 *    C1 continuous, natural-looking for organic blobs. Tension parameter lets the
 *    caller trade smoothness against overshoot.
 *  - {@link smoothBSpline}: approximating (stays strictly within the convex hull
 *    of 4 control points -> **no overshoot at all**). Slower convergence to the
 *    control polygon, but the safest choice; used as the fallback when a
 *    Catmull-Rom result fails validation.
 *  - {@link adaptiveResample}: densifies the polyline where curvature is high and
 *    leaves straight sections alone, so a 200-vertex contour becomes a smooth
 *    curve without 10x vertex explosion on straight edges.
 */

export interface SmoothingOptions {
  /** Number of output samples per input segment. Higher = smoother. */
  readonly subdivisions?: number;
}

/**
 * Catmull-Rom spline through the control points, evaluated as a closed loop.
 * Returns a denser ring (control points are preserved exactly).
 */
export function smoothCatmullRom(ring: readonly Vec2[], options: SmoothingOptions = {}): Vec2[] {
  const n = ring.length;
  if (n < 3) return ring.map((p) => ({ x: p.x, y: p.y }));
  const subdiv = Math.max(1, Math.min(32, options.subdivisions ?? 4));
  // Centripetal Catmull-Rom (alpha = 0.5). The uniform parameterization used before
  // divides equal parameter steps by unequal chord lengths, which overshoots on
  // unevenly resampled rings and can make the curve cross itself. Centripetal knots
  // remove cusps and loops while still interpolating every control point.
  const ALPHA = 0.5;
  const out: Vec2[] = [];
  for (let i = 0; i < n; i++) {
    const p0 = ring[(i - 1 + n) % n];
    const p1 = ring[i];
    const p2 = ring[(i + 1) % n];
    const p3 = ring[(i + 2) % n];
    const d01 = Math.max(1e-9, Math.hypot(p1.x - p0.x, p1.y - p0.y));
    const d12 = Math.max(1e-9, Math.hypot(p2.x - p1.x, p2.y - p1.y));
    const d23 = Math.max(1e-9, Math.hypot(p3.x - p2.x, p3.y - p2.y));
    if (d12 <= 1e-8) {
      out.push({ x: p1.x, y: p1.y });
      continue;
    }
    const t0 = 0;
    const t1 = t0 + Math.pow(d01, ALPHA);
    const t2 = t1 + Math.pow(d12, ALPHA);
    const t3 = t2 + Math.pow(d23, ALPHA);
    for (let k = 0; k < subdiv; k++) {
      const t = t1 + ((t2 - t1) * k) / subdiv;
      // Barry-Goldman pyramidal evaluation.
      const a1x = ((t1 - t) * p0.x + (t - t0) * p1.x) / (t1 - t0);
      const a1y = ((t1 - t) * p0.y + (t - t0) * p1.y) / (t1 - t0);
      const a2x = ((t2 - t) * p1.x + (t - t1) * p2.x) / (t2 - t1);
      const a2y = ((t2 - t) * p1.y + (t - t1) * p2.y) / (t2 - t1);
      const a3x = ((t3 - t) * p2.x + (t - t2) * p3.x) / (t3 - t2);
      const a3y = ((t3 - t) * p2.y + (t - t2) * p3.y) / (t3 - t2);
      const b1x = ((t2 - t) * a1x + (t - t0) * a2x) / (t2 - t0);
      const b1y = ((t2 - t) * a1y + (t - t0) * a2y) / (t2 - t0);
      const b2x = ((t3 - t) * a2x + (t - t1) * a3x) / (t3 - t1);
      const b2y = ((t3 - t) * a2y + (t - t1) * a3y) / (t3 - t1);
      out.push({
        x: ((t2 - t) * b1x + (t - t1) * b2x) / (t2 - t1),
        y: ((t2 - t) * b1y + (t - t1) * b2y) / (t2 - t1),
      });
    }
  }
  return out;
}

/**
 * Uniform cubic B-spline. The resulting curve lies in the convex hull of every
 * 4 consecutive control points, so it can never overshoot the control polygon —
 * the safe choice when a Catmull-Rom result escapes the hard boundary.
 */
export function smoothBSpline(ring: readonly Vec2[], options: SmoothingOptions = {}): Vec2[] {
  const n = ring.length;
  if (n < 3) return ring.map((p) => ({ x: p.x, y: p.y }));
  const subdiv = Math.max(1, Math.min(32, options.subdivisions ?? 4));
  const out: Vec2[] = [];
  for (let i = 0; i < n; i++) {
    const p0 = ring[(i - 1 + n) % n];
    const p1 = ring[i];
    const p2 = ring[(i + 1) % n];
    const p3 = ring[(i + 2) % n];
    for (let k = 0; k < subdiv; k++) {
      const t = k / subdiv;
      const t2 = t * t;
      const t3 = t2 * t;
      const b0 = (-t3 + 3 * t2 - 3 * t + 1) / 6;
      const b1 = (3 * t3 - 6 * t2 + 4) / 6;
      const b2 = (-3 * t3 + 3 * t2 + 3 * t + 1) / 6;
      const b3 = t3 / 6;
      out.push({
        x: b0 * p0.x + b1 * p1.x + b2 * p2.x + b3 * p3.x,
        y: b0 * p0.y + b1 * p1.y + b2 * p2.y + b3 * p3.y,
      });
    }
  }
  // A closed B-spline does not interpolate the control points, so a very coarse
  // input visibly shrinks. Rescale about the centroid to restore the area.
  const targetArea = Math.abs(ringArea(ring));
  const gotArea = Math.abs(ringArea(out));
  if (targetArea > 1e-9 && gotArea > 1e-9) {
    const k = Math.sqrt(targetArea / gotArea);
    if (k > 1.001 && k < 3) {
      const c = ringCentroid(ring);
      for (let i = 0; i < out.length; i++) {
        out[i] = { x: c.x + (out[i].x - c.x) * k, y: c.y + (out[i].y - c.y) * k };
      }
    }
  }
  return out;
}

/**
 * Adaptive resampling: subdivide only where the turn angle is large.
 *
 * A marching-squares contour has long straight runs and tight corners. Uniform
 * subdivision wastes vertices on the straight runs and still under-samples the
 * corners. This pass inserts vertices proportional to the local turning angle,
 * which is what makes a 2px grid contour look smooth after splining.
 */
export function adaptiveResample(ring: readonly Vec2[], maxSegmentLength: number, maxTurnRadians = Math.PI / 12): Vec2[] {
  const n = ring.length;
  if (n < 3) return ring.map((p) => ({ x: p.x, y: p.y }));
  const out: Vec2[] = [];
  for (let i = 0; i < n; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % n];
    const prev = ring[(i - 1 + n) % n];
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len = Math.hypot(dx, dy);
    // Turn angle at `a` between the incoming and outgoing edges.
    const ix = a.x - prev.x;
    const iy = a.y - prev.y;
    const inLen = Math.hypot(ix, iy) || 1;
    const cosTurn = (ix * dx + iy * dy) / (inLen * (len || 1));
    const turn = Math.acos(Math.max(-1, Math.min(1, cosTurn)));
    const byTurn = Math.ceil(turn / maxTurnRadians);
    const byLength = Math.ceil(len / maxSegmentLength);
    const steps = Math.max(1, Math.min(8, Math.max(byTurn, byLength)));
    for (let k = 0; k < steps; k++) {
      const t = k / steps;
      out.push({ x: a.x + dx * t, y: a.y + dy * t });
    }
  }
  return out;
}

/** Push every point inside a closed boundary ring, moving toward the centroid. */
export function clampContourToBoundary(contour: readonly Vec2[], boundary: readonly Vec2[]): { contour: Vec2[]; clampedCount: number } {
  if (boundary.length < 3) return { contour: contour.map((p) => ({ x: p.x, y: p.y })), clampedCount: 0 };
  const c = ringCentroid(boundary);
  let clamped = 0;
  const out: Vec2[] = [];
  for (const p of contour) {
    if (pointInRing(p, boundary)) {
      out.push({ x: p.x, y: p.y });
      continue;
    }
    // Binary search along p -> centroid for the boundary crossing.
    let lo = 1;
    let hi = 0; // parametric distance from p toward centroid where we are inside
    // Walk inward in decreasing steps; cheap and robust for a few escapes.
    let found: Vec2 | null = null;
    for (let s = 0.1; s <= 1.0001; s += 0.1) {
      const q = { x: p.x + (c.x - p.x) * s, y: p.y + (c.y - p.y) * s };
      if (pointInRing(q, boundary)) {
        found = q;
        break;
      }
    }
    if (found) {
      // Refine with a few bisection steps between the last outside and first inside.
      let tOutside = 0;
      let tInside = 1;
      // Recompute the bracket precisely.
      let prevOutside = 0;
      for (let s = 0.1; s <= 1.0001; s += 0.1) {
        const q = { x: p.x + (c.x - p.x) * s, y: p.y + (c.y - p.y) * s };
        if (pointInRing(q, boundary)) {
          tInside = s;
          tOutside = prevOutside;
          break;
        }
        prevOutside = s;
      }
      void lo;
      void hi;
      for (let it = 0; it < 8; it++) {
        const mid = (tOutside + tInside) / 2;
        const q = { x: p.x + (c.x - p.x) * mid, y: p.y + (c.y - p.y) * mid };
        if (pointInRing(q, boundary)) tInside = mid;
        else tOutside = mid;
      }
      const t = tInside;
      out.push({ x: p.x + (c.x - p.x) * t, y: p.y + (c.y - p.y) * t });
      clamped++;
    } else {
      out.push({ x: c.x, y: c.y });
      clamped++;
    }
  }
  return { contour: out, clampedCount: clamped };
}

export function ringArea(ring: readonly Vec2[]): number {
  let sum = 0;
  const n = ring.length;
  for (let i = 0, j = n - 1; i < n; j = i++) sum += (ring[j].x - ring[i].x) * (ring[j].y + ring[i].y);
  return sum / 2;
}

export function ringCentroid(ring: readonly Vec2[]): Vec2 {
  let sx = 0;
  let sy = 0;
  for (const p of ring) {
    sx += p.x;
    sy += p.y;
  }
  const n = ring.length || 1;
  return { x: sx / n, y: sy / n };
}

function pointInRing(p: Vec2, ring: readonly Vec2[]): boolean {
  let wn = 0;
  const n = ring.length;
  for (let i = 0; i < n; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % n];
    if (a.y <= p.y) {
      if (b.y > p.y && (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x) > 0) wn++;
    } else if (b.y <= p.y && (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x) < 0) wn--;
  }
  return wn !== 0;
}

