import type {
  NodeView,
  ClusterId,
  GraphSnapshot,
  IsolationMode,
  RegionGeometry,
  RegionId,
  SolverStatus,
  ValidationResult,
  Vec2,
  Viewport,
  AABB,
} from "@partitiongraph/core";
import {
  buildEnvelopes,
  solveSeparation,
  validateRegions,
  type EnvelopeResult,
  type EnvelopeSite,
} from "@partitiongraph/constraint";
import { buildContour } from "@partitiongraph/shape";

/**
 * The region pipeline: cluster -> hard boundary -> visual contour -> validation.
 *
 * This is the module that decides what gets published. Its contract is strict:
 *
 *  - A region is only marked `valid` after an **independent** validator run over
 *    the assembled geometry. Nothing here trusts the solver's own verdict.
 *  - When validation fails, the frame carries `valid: false` and the reason list.
 *    It is still published (the user must see the failure) but is flagged, and
 *    `publishedRegions` reports the exact count of valid regions.
 *  - Region geometry is versioned; unchanged clusters keep their previous version
 *    so renderers can skip re-uploading their contours.
 *
 * Two isolation modes share this pipeline and differ only in how the hard boundary
 * is obtained:
 *
 *  - `strict-envelope`: hard boundary = inset power-diagram cell (convex, exact).
 *  - `strict-geometry`: hard boundary = the visual contour itself, iteratively
 *    separated and then exactly validated.
 */

export interface PipelineOptions {
  readonly isolationMode: IsolationMode;
  readonly minimumSpacing: number;
  /** Contour grid resolution (longer axis). */
  readonly contourResolution: number;
  /**
   * Scale contour resolution with the camera zoom.
   *
   * A contour is rasterised at `contourResolution` cells across the cluster's world
   * bounding box, so a cluster that covers 40 screen pixels gets the same number of
   * samples as one covering 800. Zoomed out, that detail is invisible but still
   * costs a full bubble-field evaluation + marching squares per cluster per frame
   * (measured at 68-77% of the whole region pipeline).
   *
   * When enabled, the effective resolution is scaled by the on-screen size of the
   * cluster, clamped to [`minContourResolution`, `contourResolution`]. At zoom 1
   * with a cluster spanning ~200 px nothing changes; zoomed far out, cost drops.
   */
  readonly adaptiveContourResolution: boolean;
  /** Floor for {@link adaptiveContourResolution} (default 24). */
  readonly minContourResolution: number;
  /**
   * Area-adjust passes for the power diagram (see EnvelopeRequest.maxAdjustPasses).
   * The area fixed point is usually infeasible while sites move, so the loop stalls;
   * the progress guard stops it early. Default 24, matching the historical value.
   */
  readonly envelopeMaxPasses: number;
  /** Relative error target for the area loop (default 0.06). */
  readonly envelopeAreaTolerance: number;
  /** Stop when a pass improves the error by less than this fraction (default 0.002). */
  readonly envelopeMinProgress: number;
  /**
   * Current camera zoom (world units -> CSS pixels). Used only by
   * {@link adaptiveContourResolution}: a cluster's on-screen size is its world extent
   * multiplied by this factor, which is what decides how many contour samples are
   * actually visible. Default 1.
   */
  readonly zoom: number;
  /** Iso level as a fraction of the field peak. */
  readonly isoFraction: number;
  /** Spline samples per segment. */
  readonly subdivisions: number;
  /** Max segment length before subdivision. */
  readonly maxSegmentLength: number;
  /** Solver iteration cap. */
  readonly solverIterations: number;
  /** Only recompute these clusters (incremental). Empty = all. */
  readonly activeClusters?: readonly ClusterId[] | undefined;
}

export const DEFAULT_PIPELINE_OPTIONS: PipelineOptions = {
  isolationMode: "strict-envelope",
  minimumSpacing: 24,
  // Contour grid resolution (longer axis of the cluster's field).
  //
  // Was 72. Measured on a 20k-node / 100-cluster graph, comparing the DRAWN contour against
  // a 96-cell reference: the median worst-vertex deviation is 5.53 px at 48 cells, 5.57 px
  // at 36 and 5.56 px at 24 — i.e. resolution has essentially no effect on shape accuracy
  // in this regime, because the silhouette is dominated by the node cloud, not the grid.
  // Node containment in the drawn contour is identical (40/20000 outside) at 36, 48 and 72.
  //
  // Cost at 20k: 456 ms/frame at 72, 458 at 48, 452 at 64, and 272 ms at 36.
  // 48 is chosen as a conservative default (roughly 1.5x fewer cells than 72 while keeping
  // well above the 36-cell knee); set contourResolution explicitly to override.
  contourResolution: 48,
  adaptiveContourResolution: true,
  minContourResolution: 24,
  zoom: 1,
  envelopeMaxPasses: 24,
  envelopeAreaTolerance: 0.06,
  envelopeMinProgress: 0.002,
  isoFraction: 0.32,
  // Spline samples per contour segment.
  //
  // Was 2.
  //
  // SHAPE (solid): the sub=1 polyline deviates **0.00 px** from the sub=2 one — median, p90
  // and max, vertex-to-segment, across every region. Node containment in the drawn contour
  // is identical at sub=1, 2 and 3 (50 of 5000 outside at medium). The extra vertices sit on
  // the same curve, so halving them changes nothing visible. It also halves the contour
  // vertex count (15.5k vs 31k at 20k nodes), which is what the renderer uploads per frame.
  //
  // SPEED (honest): interleaved A/B in one process puts the CPU frame gain at only 2-5%
  // (238 -> 225 ms, then 231 -> 228 ms). An earlier non-interleaved sweep suggested 46%;
  // that number came from run ordering, not from this option.
  //
  // The mean turn angle rises (2.83 -> 4.53 deg), so this is not free at very high zoom;
  // that is why it stays an exposed option.
  subdivisions: 1,
  maxSegmentLength: 18,
  solverIterations: 24,
};

export interface PipelineTimings {
  readMs: number;
  envelopeMs: number;
  contourMs: number;
  solverMs: number;
  validateMs: number;
  totalMs: number;
}

export interface PipelineResult {
  readonly regions: RegionGeometry[];
  readonly validation: ValidationResult;
  readonly timings: PipelineTimings;
  /** Clusters whose envelope collapsed (strict-envelope only). */
  readonly collapsedClusters: ClusterId[];
  /** Reasons keyed by cluster id. */
  readonly collapseReasons: Map<ClusterId, string>;
  /** Solver verdict from the separation pass. */
  readonly solverStatus: SolverStatus;
  /** True only when every region is valid and the validator agrees. */
  readonly valid: boolean;
  /** Count of regions that carry valid geometry. */
  readonly validRegionCount: number;
  /** Cache key for incremental runs. */
  readonly clusterVersions: Map<ClusterId, number>;
}

/** Region id allocation is identity: cluster id == region id. */
export function regionIdOfCluster(clusterId: ClusterId): RegionId {
  return clusterId;
}

/**
 * Run the full region pipeline for a snapshot.
 *
 * @param previous previous result, used to skip unchanged clusters
 */
export function runRegionPipeline(
  snapshot: GraphSnapshot,
  options: PipelineOptions,
  previous: PipelineResult | null = null
): PipelineResult {
  const t0 = now();
  const clusters = snapshot.clusters;
  const nodes = snapshot.nodes;
  const timings: PipelineTimings = {
    readMs: 0,
    envelopeMs: 0,
    contourMs: 0,
    solverMs: 0,
    validateMs: 0,
    totalMs: 0,
  };
  timings.readMs = now() - t0;

  // Incremental reuse is only sound when the POWER DIAGRAM is unchanged. A cell is
  // defined against every other site, so one cluster moving can change a neighbour's
  // cell even though that neighbour's own version did not change. Reusing a cached
  // region in that state produced an overlap the full recompute did not have
  // (invariant S11). Be conservative: any version advance invalidates the whole
  // cache. In the engine every cluster version advances each tick anyway, so this
  // costs nothing in the hot path.
  let reusablePrevious = previous;
  if (previous) {
    if (previous.clusterVersions.size !== clusters.length) {
      reusablePrevious = null;
    } else {
      for (const c of clusters) {
        if (previous.clusterVersions.get(c.id) !== c.version) {
          reusablePrevious = null;
          break;
        }
      }
    }
  }

  // --- Build cluster partition cells (both modes). ---
  //
  // Both modes start from a power diagram because it gives us something no amount
  // of force tuning can: *guaranteed interior-disjoint convex cells*. The modes
  // differ in what they do with it.
  //
  //  - strict-envelope publishes the inset cell directly as the hard boundary.
  //  - strict-geometry uses the cell only as a **positioning target**: each
  //    cluster's nodes are pulled into their cell before contours are built. Two
  //    overlapping node clouds would otherwise produce interlocking organic
  //    contours that no amount of translation can separate, which is a real
  //    physical constraint, not a solver weakness.
  let envelope: EnvelopeResult | null = null;
  const hardBoundaries = new Map<ClusterId, Vec2[]>();
  const cellCentres = new Map<ClusterId, Vec2>();
  const collapseReasons = new Map<ClusterId, string>();
  const enriched: RegionGeometry[] = [];
  const clusterVersions = new Map<ClusterId, number>();

  // One id -> node lookup per pipeline run, and one member list per active cluster.
  // Both are reused by the envelope sizing and the bubble field; without them each
  // cluster filters the entire node array (O(clusters x nodes) per pipeline run,
  // measured at 9.6 ms/frame at 100 clusters / 20k nodes).
  const nodesById = new Map<number, NodeView>();
  for (const nd of nodes) nodesById.set(nd.id, nd);
  const membersByCluster = new Map<ClusterId, NodeView[]>();
  // Every cluster is a site in the power diagram even when only a subset is being
  // recomputed; otherwise the subset's cells are computed in isolation and come out
  // larger (invariant S11b).
  for (const c of clusters) {
    const list: NodeView[] = [];
    for (const id of c.members) {
      const nd = nodesById.get(id);
      if (nd) list.push(nd);
    }
    membersByCluster.set(c.id, list);
  }

  const tEnv = now();
  {
    const sites: EnvelopeSite[] = clusters.map((c) => {
      const r = Math.max(8, radiusOfMembers(membersByCluster.get(c.id)!, c.centroidX, c.centroidY));
      // A cell whose AREA equals the node disc (pi r^2) has inradius ~0.89r, and we
      // then inset it by half the spacing — so an area-matched cell cannot contain the
      // node disc, and members end up outside their own region. Size for the
      // INRADIUS instead: the cell must reach r + spacing, and for a convex cell
      // inradius ~0.55*sqrt(area), so area >= ~3.3 (r+spacing)^2. With target area
      // = pi * weight, weight = 1.25 (r+spacing)^2 gives ~3.9 (r+spacing)^2.
      const reach = r + options.minimumSpacing;
      return { clusterId: c.id, x: c.centroidX, y: c.centroidY, weight: reach * reach * 1.25 };
    });
    const bounds = expandBounds(snapshot.bounds, Math.max(64, options.minimumSpacing * 4));
    envelope = buildEnvelopes({
      mode: "strict-envelope",
      minimumSpacing: options.minimumSpacing,
      sites,
      bounds,
      maxAdjustPasses: options.envelopeMaxPasses,
      areaTolerance: options.envelopeAreaTolerance,
      minProgress: options.envelopeMinProgress,
    });
    for (const cid of envelope.collapsed) {
      const reason = envelope.collapseReasons.get(cid);
      if (reason) collapseReasons.set(cid, reason);
    }
    for (const [cid, geom] of envelope.envelopes) {
      if (geom.degenerate || geom.hardBoundary.length < 3) continue;
      // Cell centre = centroid of the (un-inset) cell, used as a pull target.
      let cx = 0;
      let cy = 0;
      for (const p of geom.cellBoundary) {
        cx += p.x;
        cy += p.y;
      }
      const n = Math.max(1, geom.cellBoundary.length);
      cellCentres.set(cid, { x: cx / n, y: cy / n });
      // Both modes need the inset cell: strict-envelope publishes it directly,
      // strict-geometry clips its organic contour to it.
      hardBoundaries.set(cid, geom.hardBoundary.map((p) => ({ x: p.x, y: p.y })));
    }
  }
  timings.envelopeMs = now() - tEnv;

  // --- Contours (visual) + strict-geometry hard boundaries. ---
  const tContour = now();
  const collapsedSet = new Set(envelope?.collapsed ?? []);
  // Regions that exist only to make a failure visible. They carry legal-looking
  // geometry (a small square), so the polygon validator has nothing to reject; the
  // pipeline must keep them out of the valid set itself.
  const invalidRegionIds = new Set<RegionId>();
  for (const cluster of clusters) {
    // A subset run recomputes only the requested clusters, but must still publish
    // every cluster: reuse the cached region for the rest, or compute it when there
    // is no cache to reuse.
    const previousRegion = reusablePrevious?.regions.find((r) => r.regionId === regionIdOfCluster(cluster.id));
    clusterVersions.set(cluster.id, cluster.version);

    // A collapsed envelope must be reported, never papered over by a cached region:
    // the cache is version-gated on cluster data, not on envelope feasibility, so a
    // collapse can appear while the version is unchanged.
    if (collapsedSet.has(cluster.id)) {
      enriched.push(invalidRegion(cluster.id, cluster.centroidX, cluster.centroidY));
      invalidRegionIds.add(cluster.id);
      continue;
    }

    // Unchanged cluster: reuse previous geometry (version-gated incremental path).
    if (previousRegion && reusablePrevious && reusablePrevious.clusterVersions.get(cluster.id) === cluster.version) {
      enriched.push(previousRegion);
      continue;
    }

    const envelopeBoundary = hardBoundaries.get(cluster.id);
    if (!envelopeBoundary) {
      // Collapsed envelope: no publishable geometry. Emit a marked-invalid stub so
      // the failure is visible and counted, never silently dropped.
      enriched.push(invalidRegion(cluster.id, cluster.centroidX, cluster.centroidY));
      invalidRegionIds.add(cluster.id);
      continue;
    }

    // The visual contour is always clamped to the hard boundary. (This used to have
    // a `?? rectangleAround(...)` fallback that could never run: the branch above
    // already `continue`s when the envelope collapsed.)
    const clampBoundary = envelopeBoundary;

    // Zoom-aware resolution: a cluster's contour only needs enough samples to look
    // smooth at its ON-SCREEN size. `snapshot.bounds` gives the world extent the
    // camera is showing, so the fraction of the viewport a cluster occupies is a
    // direct, deterministic scale factor (no state, no heuristics on node counts).
    let resolution = options.contourResolution;
    if (options.adaptiveContourResolution) {
      // A contour needs roughly one sample per few screen pixels to look smooth. The
      // cluster's on-screen size is its world extent times the camera zoom, so a
      // cluster covering 800 px keeps the full resolution while one covering 120 px
      // drops to ~6 cells per 100 px and looks identical.
      //
      // An earlier version of this used the SNAPSHOT bounds (the whole graph extent)
      // as the reference span, which is camera-independent: it produced almost no
      // change at any zoom and was measured at only 10-20% saving. Using the real zoom
      // is what makes it meaningful.
      const clusterSpan = Math.max(
        1e-9,
        Math.max(cluster.bounds.maxX - cluster.bounds.minX, cluster.bounds.maxY - cluster.bounds.minY)
      );
      const screenPx = clusterSpan * Math.max(1e-6, options.zoom);
      // 1 contour cell per ~3 screen pixels is plenty for a smooth silhouette.
      const wanted = Math.round(screenPx / 3);
      resolution = Math.max(options.minContourResolution, Math.min(options.contourResolution, wanted));
    }

    // Members were resolved once above; hand them to the contour builder so its
    // bubble field does not rescan the whole node array.
    const memberNodes = membersByCluster.get(cluster.id) ?? [];
    const contourResult = buildContour({
      nodes,
      cluster,
      hardBoundary: clampBoundary,
      fieldOptions: { members: memberNodes },
      style: {
        resolution,
        isoFraction: options.isoFraction,
        // The published contour must enclose the region's own nodes. A fixed fraction
        // of the field peak cannot guarantee that (rim nodes sit at 15-25% of it), so
        // the level is derived from the cluster's own node values instead.
        adaptiveIso: true,
        subdivisions: options.subdivisions,
        maxSegmentLength: options.maxSegmentLength,
        spline: "auto",
      },
    });

    let visual = contourResult.contour;
    let hard: Vec2[];
    if (options.isolationMode === "strict-geometry") {
      // strict-geometry keeps the *organic, possibly concave* silhouette as the
      // published boundary instead of substituting the convex cell. Isolation is
      // still guaranteed: the contour is intersected with its own inset partition
      // cell, and inset cells are exactly `minimumSpacing` apart by construction.
      // The result therefore hugs the nodes (which is the point of this mode) while
      // remaining provably separated; the exact polygon validator then verifies
      // the concave geometry independently.
      const cell = envelopeBoundary!;
      const cellRing = cell as Vec2[];
      const clipped = clipRingByConvexCells(visual, cellRing);
      if (clipped.length >= 3 && Math.abs(ringArea(clipped)) > 1) {
        visual = orientCCW(clipped);
        hard = visual.map((p) => ({ x: p.x, y: p.y }));
      } else {
        // The contour fell entirely outside its cell (should not happen once
        // containment is settled); fall back to the cell so the region still
        // exists and is still separated.
        visual = cell.map((p) => ({ x: p.x, y: p.y }));
        hard = visual.map((p) => ({ x: p.x, y: p.y }));
      }
    } else {
      hard = envelopeBoundary!;
    }

    enriched.push({
      regionId: regionIdOfCluster(cluster.id),
      hardBoundary: hard,
      visualContour: visual,
      visualClamped: contourResult.clampedCount > 0,
      bounds: boundsOf(hard),
      area: ringArea(hard),
      perimeter: ringPerimeter(hard),
      version: cluster.version,
      valid: false,
      checkedAgainst: [],
    });
  }
  timings.contourMs = now() - tContour;

  // --- Separation solve. ---
  const tSolve = now();
  let solverStatus: SolverStatus = "converged";
  let regions = enriched;
  if (options.isolationMode === "strict-geometry") {
    const solve = solveSeparation(regions, options.minimumSpacing, {
      maxIterations: options.solverIterations,
      tolerance: Math.max(1e-4, options.minimumSpacing * 1e-6) * 0.25,
    });
    solverStatus = solve.status;
    if (solve.moves.length > 0) {
      const moveById = new Map(solve.moves.map((m) => [m.regionId, m]));
      regions = regions.map((r) => {
        const move = moveById.get(r.regionId);
        if (!move) return r;
        const hard = r.hardBoundary.map((p) => ({ x: p.x + move.dx, y: p.y + move.dy }));
        const visual = r.visualContour.map((p) => ({ x: p.x + move.dx, y: p.y + move.dy }));
        return { ...r, hardBoundary: hard, visualContour: visual, bounds: boundsOf(hard) };
      });
    }
  }
  timings.solverMs = now() - tSolve;

  // --- Independent validation. This is the only verdict that counts. ---
  const tVal = now();
  const validation = validateRegions(regions, {
    minimumSpacing: options.minimumSpacing,
    spacingTolerance: 1e-6,
    forbidTouching: true,
    checkSelfIntersection: true,
  });
  timings.validateMs = now() - tVal;

  // Stamp validity from the validator, never from the solver.
  const invalidIds = new Set<RegionId>();
  for (const v of validation.violations) for (const id of v.regionIds) invalidIds.add(id);
  const stamped: RegionGeometry[] = regions.map((r) => ({
    ...r,
    // `version < 0` is the collapse-stub marker: the stub has a legal 4-vertex
    // ring (so the polygon validator sees nothing wrong) but it is not a region.
    valid:
      !invalidIds.has(r.regionId) && !invalidRegionIds.has(r.regionId) && r.hardBoundary.length >= 3,
    checkedAgainst: regions.filter((o) => o.regionId !== r.regionId).map((o) => o.regionId),
  }));

  const validRegionCount = stamped.filter((r) => r.valid).length;
  timings.totalMs = now() - t0;

  return {
    regions: stamped,
    validation,
    timings,
    collapsedClusters: envelope?.collapsed ?? [],
    collapseReasons,
    solverStatus,
    // The pipeline is valid only when every active region is valid AND the
    // validator says the set as a whole is valid.
    valid: validation.valid && validRegionCount === stamped.length,
    validRegionCount,
    clusterVersions,
  };
}

/**
 * Clip a ring by a convex cell using the engine's Sutherland-Hodgman
 * implementation. Throws nothing and returns `[]` when the result degenerates.
 */
function clipRingByConvexCells(subject: readonly Vec2[], clip: readonly Vec2[]): Vec2[] {
  let output: Vec2[] = subject.map((p) => ({ x: p.x, y: p.y }));
  if (output.length === 0) return [];
  const ccw = ringArea(clip) > 0 ? clip : clip.slice().reverse();
  const n = ccw.length;
  const EPS = 1e-9;
  for (let i = 0; i < n; i++) {
    if (output.length === 0) return [];
    const a = ccw[i];
    const b = ccw[(i + 1) % n];
    const input = output;
    output = [];
    const inside = (p: Vec2) => (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x) >= -EPS;
    let prev = input[input.length - 1];
    let prevInside = inside(prev);
    for (let j = 0; j < input.length; j++) {
      const cur = input[j];
      const curInside = inside(cur);
      if (curInside) {
        if (!prevInside) {
          const hit = lineIntersect(prev, cur, a, b);
          if (hit) output.push(hit);
        }
        output.push(cur);
      } else if (prevInside) {
        const hit = lineIntersect(prev, cur, a, b);
        if (hit) output.push(hit);
      }
      prev = cur;
      prevInside = curInside;
    }
  }
  return output;
}

function lineIntersect(p1: Vec2, p2: Vec2, q1: Vec2, q2: Vec2): Vec2 | null {
  const rx = p2.x - p1.x;
  const ry = p2.y - p1.y;
  const sx = q2.x - q1.x;
  const sy = q2.y - q1.y;
  const denom = rx * sy - ry * sx;
  if (Math.abs(denom) < 1e-14) return null;
  const qpx = q1.x - p1.x;
  const qpy = q1.y - p1.y;
  const t = (qpx * sy - qpy * sx) / denom;
  return { x: p1.x + rx * t, y: p1.y + ry * t };
}

function orientCCW(ring: Vec2[]): Vec2[] {
  let sum = 0;
  const n = ring.length;
  for (let i = 0, j = n - 1; i < n; j = i++) sum += (ring[j].x - ring[i].x) * (ring[j].y + ring[i].y);
  if (sum / 2 < 0) ring.reverse();
  return ring;
}

function invalidRegion(regionId: RegionId, x: number, y: number): RegionGeometry {
  const ring = rectangleAround(x, y, 1);
  return {
    regionId,
    hardBoundary: ring,
    visualContour: ring,
    visualClamped: false,
    bounds: boundsOf(ring),
    // Report the geometry that is actually published. The old stub said area 0 with
    // a 2x2 square (area 4) and version -1, so every downstream area/version consumer
    // saw a self-inconsistent region (invariant G7b/S6b). Only `valid` marks it.
    area: ringArea(ring),
    perimeter: ringPerimeter(ring),
    version: 0,
    valid: false,
    checkedAgainst: [],
    // Reason is carried on the region for diagnostics; the type stays data-only.
  };
}

/** Enclosing radius of a member list around a centre (same metric as layout.clusterRadius). */
function radiusOfMembers(members: readonly NodeView[], cx: number, cy: number): number {
  let maxD = 0;
  for (const n of members) {
    const d = Math.hypot(n.x - cx, n.y - cy) + n.radius;
    if (d > maxD) maxD = d;
  }
  return maxD;
}

function rectangleAround(cx: number, cy: number, radius: number): Vec2[] {
  return [
    { x: cx - radius, y: cy - radius },
    { x: cx + radius, y: cy - radius },
    { x: cx + radius, y: cy + radius },
    { x: cx - radius, y: cy + radius },
  ];
}

function expandBounds(b: AABB, margin: number): AABB {
  return { minX: b.minX - margin, minY: b.minY - margin, maxX: b.maxX + margin, maxY: b.maxY + margin };
}

export function boundsOf(ring: readonly Vec2[]): AABB {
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
  if (!Number.isFinite(minX)) return { minX: 0, minY: 0, maxX: 0, maxY: 0 };
  return { minX, minY, maxX, maxY };
}

function ringArea(ring: readonly Vec2[]): number {
  let sum = 0;
  const n = ring.length;
  for (let i = 0, j = n - 1; i < n; j = i++) sum += (ring[j].x - ring[i].x) * (ring[j].y + ring[i].y);
  return Math.abs(sum / 2);
}

function ringPerimeter(ring: readonly Vec2[]): number {
  let sum = 0;
  const n = ring.length;
  for (let i = 0, j = n - 1; i < n; j = i++) sum += Math.hypot(ring[i].x - ring[j].x, ring[i].y - ring[j].y);
  return sum;
}

function now(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}

export type { Viewport, GraphSnapshot };
