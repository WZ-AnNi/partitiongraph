import type { AABB, Vec2 } from "@partitiongraph/core";
import { buildBubbleField, type BubbleFieldOptions } from "./bubble-field.js";
import type { ScalarField } from "./scalar-field.js";
import { marchingSquares, type ContourResult } from "./marching-squares.js";
import { adaptiveResample, clampContourToBoundary, smoothCatmullRom, smoothBSpline } from "./smoothing.js";
import type { ClusterState, NodeView } from "@partitiongraph/core";

/**
 * Contour pipeline: bubble field -> marching squares -> resample -> spline ->
 * clamp to the hard boundary.
 *
 * This is the module that turns a cluster's node cloud into the organic closed
 * silhouette the user sees, while guaranteeing the silhouette stays inside the
 * region's validated hard boundary.
 *
 * Pipeline stages, and why each exists:
 *  1. **Field** (bubble-field): per-cluster scalar field, never fused with other
 *     clusters.
 *  2. **Marching squares**: iso-contour extraction with ambiguous-case handling.
 *  3. **Ring selection**: the largest closed ring becomes the outer contour.
 *     Smaller rings are holes when they are strictly inside and winding-opposite.
 *  4. **Adaptive resample**: densify corners, leave straight runs alone.
 *  5. **Spline**: Catmull-Rom for natural shape.
 *  6. **Clamp**: push escaped samples back inside the hard boundary; if the
 *     clamped fraction is too high, fall back to a B-spline (no overshoot) and
 *     re-clamp. This is the isolation guarantee, applied *after* aesthetics.
 */

export interface ContourStyle {
  /** Grid resolution target (longer axis). */
  readonly resolution?: number;
  /** Iso level fraction of the field peak. */
  readonly isoFraction?: number;
  /** Spline samples per control segment. */
  readonly subdivisions?: number;
  /** Max world length of a segment before subdivision. */
  readonly maxSegmentLength?: number;
  /** Spline family. `auto` = Catmull-Rom with B-spline fallback. */
  readonly spline?: "catmull-rom" | "bspline" | "auto";
  /** Simplify the contour to at most this many vertices (0 = no limit). */
  readonly maxVertices?: number;
}

export interface ContourPipelineResult {
  /** Smoothed, closed visual contour (CCW). */
  readonly contour: Vec2[];
  /** Number of points pushed back inside the hard boundary. */
  readonly clampedCount: number;
  /** Which spline actually produced the result. */
  readonly splineUsed: "catmull-rom" | "bspline" | "none";
  /** True when the contour is fully inside the hard boundary. */
  readonly insideBoundary: boolean;
  /** Raw marching-squares output, for debugging/visualisation. */
  readonly rawRings: readonly Vec2[][];
  readonly fieldBounds: AABB;
  readonly isoLevel: number;
}

export interface ContourRequest {
  readonly nodes: readonly NodeView[];
  readonly cluster: ClusterState;
  /** Hard boundary the visual contour must stay within. */
  readonly hardBoundary: readonly Vec2[];
  readonly style?: ContourStyle;
  readonly fieldOptions?: BubbleFieldOptions;
}

/** Run the whole contour pipeline for one cluster. */
export function buildContour(request: ContourRequest): ContourPipelineResult {
  const style = request.style ?? {};
  const resolution = style.resolution ?? 96;
  const isoFraction = style.isoFraction ?? 0.32;
  const subdivisions = style.subdivisions ?? 3;
  const maxSegmentLength = style.maxSegmentLength ?? 14;

  const bubble = buildBubbleField(request.nodes, request.cluster, {
    ...request.fieldOptions,
    resolution,
    isoLevel: isoFraction,
  });

  if (bubble.peak <= 0 || request.cluster.members.length === 0) {
    return emptyResult(request, bubble.field, bubble.isoLevel);
  }

  const ms = marchingSquares(bubble.field, { isoLevel: bubble.isoLevel });
  const outer = pickOuterRing(ms);
  if (!outer) return emptyResult(request, bubble.field, bubble.isoLevel);

  const resampled = adaptiveResample(outer, maxSegmentLength);
  const splinePref = style.spline ?? "auto";

  const attempt = (spline: "catmull-rom" | "bspline"): Vec2[] => {
    const sampled = spline === "catmull-rom" ? smoothCatmullRom(resampled, { subdivisions }) : smoothBSpline(resampled, { subdivisions });
    return sampled;
  };

  let splineUsed: "catmull-rom" | "bspline" | "none" = "none";
  let contour: Vec2[] = resampled.map((p) => ({ x: p.x, y: p.y }));
  let clampedCount = 0;

  if (request.hardBoundary.length >= 3) {
    if (splinePref !== "bspline") {
      const cr = attempt("catmull-rom");
      const cl = clampContourToBoundary(cr, request.hardBoundary);
      // If more than 8% of samples had to be clamped the spline is overshooting
      // badly; a B-spline cannot overshoot, so prefer it.
      if (cl.clampedCount / Math.max(1, cr.length) <= 0.08) {
        contour = cl.contour;
        clampedCount = cl.clampedCount;
        splineUsed = "catmull-rom";
      }
    }
    if (splineUsed === "none") {
      const bs = attempt("bspline");
      const cl = clampContourToBoundary(bs, request.hardBoundary);
      contour = cl.contour;
      clampedCount = cl.clampedCount;
      splineUsed = "bspline";
    }
  } else {
    const spline = splinePref === "bspline" ? "bspline" : "catmull-rom";
    contour = attempt(spline);
    splineUsed = spline;
  }

  // Ensure CCW orientation for outer contours.
  if (signedArea2(contour) < 0) contour.reverse();

  if (style.maxVertices && contour.length > style.maxVertices) {
    contour = decimateRing(contour, style.maxVertices);
  }

  const insideBoundary = request.hardBoundary.length < 3 || ringInsideRing(contour, request.hardBoundary);

  return {
    contour,
    clampedCount,
    splineUsed,
    insideBoundary,
    rawRings: ms.rings,
    fieldBounds: bubble.bounds,
    isoLevel: bubble.isoLevel,
  };
}

function emptyResult(request: ContourRequest, field: ScalarField, isoLevel: number): ContourPipelineResult {
  // Fall back to the hard boundary so a cluster is never left without geometry.
  const fallback = request.hardBoundary.map((p) => ({ x: p.x, y: p.y }));
  if (signedArea2(fallback) < 0) fallback.reverse();
  return {
    contour: fallback,
    clampedCount: 0,
    splineUsed: "none",
    insideBoundary: true,
    rawRings: [],
    fieldBounds: field.bounds(),
    isoLevel,
  };
}

function pickOuterRing(ms: ContourResult): readonly Vec2[] | null {
  let best: readonly Vec2[] | null = null;
  let bestArea = 0;
  for (const ring of ms.outers) {
    const a = Math.abs(signedArea2(ring));
    if (a > bestArea) {
      bestArea = a;
      best = ring;
    }
  }
  if (best) return best;
  // No classified outer ring: take the largest raw ring.
  for (const ring of ms.rings) {
    const a = Math.abs(signedArea2(ring));
    if (a > bestArea) {
      bestArea = a;
      best = ring;
    }
  }
  return best;
}

function signedArea2(ring: readonly Vec2[]): number {
  let sum = 0;
  const n = ring.length;
  for (let i = 0, j = n - 1; i < n; j = i++) sum += (ring[j].x - ring[i].x) * (ring[j].y + ring[i].y);
  return sum / 2;
}

function ringInsideRing(inner: readonly Vec2[], outer: readonly Vec2[]): boolean {
  for (const p of inner) if (!pointInRingLocal(p, outer)) return false;
  return true;
}

function pointInRingLocal(p: Vec2, ring: readonly Vec2[]): boolean {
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

/** Uniform decimation that keeps the ring within `target` vertices. */
function decimateRing(ring: readonly Vec2[], target: number): Vec2[] {
  if (ring.length <= target) return ring.map((p) => ({ x: p.x, y: p.y }));
  const step = ring.length / target;
  const out: Vec2[] = [];
  for (let k = 0; k < target; k++) {
    const idx = Math.min(ring.length - 1, Math.round(k * step));
    out.push({ x: ring[idx].x, y: ring[idx].y });
  }
  return out;
}
