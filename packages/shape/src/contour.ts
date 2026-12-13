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
 *  2. **Iso level chosen from the data** (`adaptiveIso`): the contour must enclose the
 *     cluster's own nodes, so the level is lowered until every member sits inside the
 *     field's level set. A fixed fraction of the peak (the old behaviour) put ~11% of
 *     nodes visually outside their region even though the hard boundary contained
 *     100% — the user-visible "nodes outside my region" defect.
 *  3. **Marching squares**: iso-contour extraction with ambiguous-case handling.
 *  4. **Ring selection**: the largest closed ring becomes the outer contour.
 *     Smaller rings are holes when they are strictly inside and winding-opposite.
 *  5. **Adaptive resample**: densify corners, leave straight runs alone.
 *  6. **Spline**: Catmull-Rom for natural shape.
 *  7. **Clamp**: push escaped samples back inside the hard boundary; if the
 *     clamped fraction is too high, fall back to a B-spline (no overshoot) and
 *     re-clamp. This is the isolation guarantee, applied *after* aesthetics.
 */

export interface ContourStyle {
  /** Grid resolution target (longer axis). */
  readonly resolution?: number;
  /** Iso level fraction of the field peak (used when `adaptiveIso` is off). */
  readonly isoFraction?: number;
  /**
   * Lower the iso level until every member node lies inside the extracted level set.
   * Default **true**: a region that visibly excludes its own nodes is a defect, and
   * a fixed fraction of the peak cannot guarantee containment (rim nodes of a sparse
   * cluster sit at 15-25% of the peak).
   *
   * The chosen level never exceeds `isoFraction`, so a dense cluster keeps its tight
   * silhouette; it is one closed-form step (the lowest per-node field ratio), not a
   * search over levels.
   */
  readonly adaptiveIso?: boolean;
  /** Lowest iso fraction `adaptiveIso` may pick (default 0.02). */
  readonly isoMin?: number;
  /** Spline samples per control segment. */
  readonly subdivisions?: number;
  /** Max world length of a segment before subdivision. */
  readonly maxSegmentLength?: number;
  /** Spline family. `auto` = Catmull-Rom with B-spline fallback. */
  readonly spline?: "catmull-rom" | "bspline" | "auto";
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

  // Pick the iso level so the level set encloses every member node, then reuse the
  // bubble field (the field does not depend on the level).
  const iso = chooseIsoLevel(request, bubble, {
    adaptive: style.adaptiveIso !== false,
    top: isoFraction,
    floor: style.isoMin ?? 0.02,
  });

  const ms = marchingSquares(bubble.field, { isoLevel: iso });
  const outer = pickOuterRing(ms);
  if (!outer) return emptyResult(request, bubble.field, iso);

  // A single published ring cannot represent a disconnected level set (multi-lobe
  // clusters, invariant G9) -- and a low adaptive level can make the level set open
  // at the field border, so marching squares keeps only a fragment and most nodes
  // fall outside their own contour (sparse-cloud defect: 1 of 12 contained). Both
  // cases fall back to the convex hull of the member positions: simple, contains
  // every node by construction, and still clamped into the hard boundary.
  const memberPts: Vec2[] = [];
  forEachMemberPoint(request, (x, y) => memberPts.push({ x, y }));
  let fallbackToHull = ms.outers.length > 1;
  if (!fallbackToHull && memberPts.length > 0) {
    // Cheap probe: test the extreme members (the likeliest to be cut off). Two or
    // more outside means the picked ring is a fragment, not the cloud.
    let pMinX = memberPts[0];
    let pMaxX = memberPts[0];
    let pMinY = memberPts[0];
    let pMaxY = memberPts[0];
    for (const p of memberPts) {
      if (p.x < pMinX.x) pMinX = p;
      if (p.x > pMaxX.x) pMaxX = p;
      if (p.y < pMinY.y) pMinY = p;
      if (p.y > pMaxY.y) pMaxY = p;
    }
    let extremeOutside = 0;
    for (const p of [pMinX, pMaxX, pMinY, pMaxY]) if (!pointInRingLocal(p, outer)) extremeOutside++;
    if (extremeOutside > 0) {
      // Full count only in the suspicious case: if a large fraction of the cloud is
      // outside the picked ring, the level set was open/fragmented. A couple of rim
      // samples outside is normal and must keep the organic spline.
      let outside = 0;
      for (const p of memberPts) if (!pointInRingLocal(p, outer)) outside++;
      // Half is the line: above it the "contour" is a fragment, below it the organic
      // ring is merely a tight fit (rim nodes slightly outside is normal and the
      // spline is preferable visually).
      if (outside / memberPts.length > 0.5) fallbackToHull = true;
    }
  }
  if (fallbackToHull) {
    const hull = convexHullOf(memberPts);
    if (hull.length >= 3) {
      let contour = hull;
      let clampedCount = 0;
      if (request.hardBoundary.length >= 3) {
        const cl = clampContourToBoundary(hull, request.hardBoundary);
        contour = cl.contour;
        clampedCount = cl.clampedCount;
      }
      if (signedArea2(contour) < 0) contour.reverse();
      return {
        contour,
        clampedCount,
        splineUsed: "none",
        insideBoundary:
          request.hardBoundary.length < 3 || ringInsideRing(contour, request.hardBoundary),
        rawRings: ms.rings,
        fieldBounds: bubble.bounds,
        isoLevel: iso,
      };
    }
  }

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

  const insideBoundary = request.hardBoundary.length < 3 || ringInsideRing(contour, request.hardBoundary);

  return {
    contour,
    clampedCount,
    splineUsed,
    insideBoundary,
    rawRings: ms.rings,
    fieldBounds: bubble.bounds,
    isoLevel: iso,
  };
}

/**
 * Iterate this cluster's member positions.
 *
 * The engine passes the exact member views in `fieldOptions.members`, so this is
 * O(members). The fallback (filter the full node array by cluster id) stays for
 * callers that do not have the member list; it is O(all nodes) *per cluster*, which
 * at 30 clusters / 5k nodes is 150k pointless comparisons per frame.
 */
function forEachMemberPoint(request: ContourRequest, fn: (x: number, y: number) => void): void {
  const provided = request.fieldOptions?.members;
  if (provided !== undefined) {
    for (const n of provided) fn(n.x, n.y);
    return;
  }
  const wanted = new Set(request.cluster.members);
  for (const n of request.nodes) if (wanted.has(n.id)) fn(n.x, n.y);
}

/** Field value at a world point as a fraction of the peak (nearest sample). */
function fieldRatioAt(field: ScalarField, peak: number, x: number, y: number): number {
  const gx = Math.round((x - field.originX) / field.stepX);
  const gy = Math.round((y - field.originY) / field.stepY);
  const ix = Math.max(0, Math.min(field.cols - 1, gx));
  const iy = Math.max(0, Math.min(field.rows - 1, gy));
  return field.values[iy * field.cols + ix] / peak;
}

/**
 * Choose the iso level so the extracted contour encloses the cluster's own nodes.
 *
 * Why not a fixed fraction: the field peaks where nodes are dense, so a node on the
 * rim of a sparse cluster can sit at 15-25% of the peak. A fixed 0.32 level leaves
 * those nodes outside their own region (measured: ~11% of all nodes, despite the
 * hard boundary containing 100%). Taking the lowest per-node ratio and stepping
 * slightly below it gives the tightest silhouette that still contains the cluster.
 */
function chooseIsoLevel(
  request: ContourRequest,
  bubble: { field: ScalarField; peak: number },
  opts: { adaptive: boolean; top: number; floor: number }
): number {
  if (!opts.adaptive) return opts.top * bubble.peak;
  // Careful with units: `marchingSquares` takes an ABSOLUTE field value, so the computed
  // level must be converted back with the peak. Comparing a ratio against an absolute
  // level silently left the contour at the fixed default.
  let lowest = Infinity;
  let sawMember = false;
  forEachMemberPoint(request, (x, y) => {
    sawMember = true;
    const ratio = fieldRatioAt(bubble.field, bubble.peak, x, y);
    if (ratio < lowest) lowest = ratio;
  });
  if (!sawMember) return opts.top * bubble.peak;
  if (!Number.isFinite(lowest)) return opts.top * bubble.peak;
  // 2% of headroom keeps a node whose value equals the level strictly inside.
  const fraction = Math.max(opts.floor, Math.min(opts.top, lowest * 0.98));
  return fraction * bubble.peak;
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

/** Andrew's monotone-chain hull (counter-clockwise, collinear points dropped). */
function convexHullOf(points: readonly Vec2[]): Vec2[] {
  if (points.length < 3) return points.map((p) => ({ x: p.x, y: p.y }));
  const pts = points
    .map((p) => ({ x: p.x, y: p.y }))
    .sort((a, b) => a.x - b.x || a.y - b.y);
  const cross = (o: Vec2, a: Vec2, b: Vec2): number =>
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lower: Vec2[] = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper: Vec2[] = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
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

