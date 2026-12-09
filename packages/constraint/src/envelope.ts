import type { ClusterId, IsolationMode, RegionId, Vec2, AABB } from "@partitiongraph/core";
import { computePowerDiagram, insetPowerCell, type PowerCell, type PowerSite } from "@partitiongraph/geometry";

/**
 * `strict-envelope` isolation.
 *
 * ## The idea
 *
 * Give every cluster a **conservative convex envelope** that is guaranteed to be
 * separated from every other cluster's envelope. We use a power diagram for this
 * because its cells are exact half-plane intersections:
 *
 *  - cells are interior-disjoint by construction (no numeric search, no
 *    iteration),
 *  - insetting a cell inward by `minimumSpacing / 2` is exact (shift every
 *    half-plane constant), so two adjacent inset cells are exactly
 *    `minimumSpacing` apart,
 *  - the resulting geometry is convex, so a later polygon-polygon distance check
 *    is cheap and cannot disagree with the construction.
 *
 * ## Handling degenerate / collapsed cells
 *
 * A site whose inset cell collapses (the cluster is physically smaller than the
 * required spacing, or it is dominated by a neighbour) is reported as
 * `cell-collapse` rather than silently relaxed. The caller decides whether to
 * shrink the spacing, move clusters apart, or fail the frame. This is the
 * "explicit failure state" requirement: a collapsed envelope is never published
 * as valid.
 *
 * ## Relationship to the visual contour
 *
 * The envelope is the *hard* boundary. The bubble-field silhouette is clipped to
 * it, so the user sees an organic shape while isolation rests on exact convex
 * geometry.
 */

export interface EnvelopeRequest {
  readonly mode: IsolationMode;
  /** Required minimum boundary separation between any two regions. */
  readonly minimumSpacing: number;
  /** Cluster sites: id, centre and power weight (typically squared radius). */
  readonly sites: readonly EnvelopeSite[];
  /** Outer bound used to seed each cell. Should cover all sites with margin. */
  readonly bounds: AABB;
  /**
   * Maximum area-adjust passes (each rebuilds the power diagram).
   *
   * The area fixed point is frequently infeasible -- sites move every frame and their
   * target areas cannot all be satisfied at once -- so the error plateaus instead of
   * converging. Measured on 100 sites: 1.2763 -> 1.2404 over 24 passes (<0.12% per
   * pass), never reaching the 0.06 exit threshold. Lowering the cap trades a few
   * percent of area fidelity for a proportional saving in diagram rebuilds.
   *
   * Default 24 (the historical value). The loop also stops early when a pass stops
   * making progress, so a stalled iteration never pays the full cost.
   */
  readonly maxAdjustPasses?: number;
  /** Relative error below which the loop stops (default 0.06). */
  readonly areaTolerance?: number;
  /**
   * Stop when a pass improves the max relative error by less than this fraction
   * (default 0.002 = 0.2%). Guards the infeasible-plateau case, where the loop would
   * otherwise spin to the cap for a negligible gain.
   */
  readonly minProgress?: number;
}

export interface EnvelopeSite {
  readonly clusterId: ClusterId;
  readonly x: number;
  readonly y: number;
  /** Power weight; larger = larger cell. Use the cluster's squared radius. */
  readonly weight: number;
}

export interface EnvelopeResult {
  /** One envelope per cluster, keyed by cluster id. */
  readonly envelopes: Map<ClusterId, EnvelopeGeometry>;
  /** Clusters whose envelope collapsed and therefore cannot be isolated. */
  readonly collapsed: ClusterId[];
  /** Reason strings for collapsed clusters, parallel to `collapsed`. */
  readonly collapseReasons: Map<ClusterId, string>;
}

export interface EnvelopeGeometry {
  readonly clusterId: ClusterId;
  /** The published hard boundary (the inset cell). Convex, CCW. */
  readonly hardBoundary: readonly Vec2[];
  /** The un-inset cell, useful for diagnostics and for growing the contour. */
  readonly cellBoundary: readonly Vec2[];
  readonly bounds: AABB;
  readonly area: number;
  /** True when the cell collapsed to nothing after insetting. */
  readonly degenerate: boolean;
}

/**
 * Build strict envelopes for every cluster.
 *
 * Insetting each cell by `minimumSpacing / 2` means two *adjacent* clusters end up
 * `minimumSpacing` apart. Non-adjacent clusters are further apart, so the bound
 * holds globally.
 */
export function buildEnvelopes(request: EnvelopeRequest): EnvelopeResult {
  const { sites, minimumSpacing, bounds } = request;
  const halfSpacing = minimumSpacing / 2;

  const sorted = sites.slice().sort((a, b) => a.clusterId - b.clusterId);
  // Seed margin: enough that the outermost cells are clipped by the seed box, not
  // unbounded. A few spacings suffice; a huge margin would keep doomed cells
  // artificially large and hide genuine collapses.
  const margin = Math.max(minimumSpacing * 2, 1);
  const diagramOptions = { bounds, margin };

  // ---- Area-prescribed weights ----
  // Raw `radius^2` weights are wrong: a large cluster's weight pushes the shared
  // bisector far into its neighbour, so small clusters get starved and their cells
  // collapse even when a perfect partition exists. We instead solve for weights
  // that make each cell's AREA match the cluster's target area, using the standard
  // fixed-point iteration for area-constrained power diagrams:
  //
  //     w_i <- w_i + alpha * (targetArea_i - actualArea_i) / max(1, actualRadius_i)
  //
  // The iteration is monotone in practice and converges in a handful of passes for
  // well-separated sites; the bound is fixed so cost stays predictable.
  const targetArea = sorted.map((s) => Math.PI * s.weight);
  const weights = sorted.map(() => 0);
  let diagram = computePowerDiagram(
    sorted.map((s, i) => ({ id: s.clusterId, x: s.x, y: s.y, w: weights[i] })),
    diagramOptions
  );
  // The area-target fixed point is often INFEASIBLE: cluster sites move every frame
  // and their target areas cannot all be met simultaneously, so the relative error
  // plateaus (measured: 1.2763 -> 1.2404 across 24 passes, under 0.12% per pass) and
  // never reaches the 0.06 exit threshold. Running all 24 passes therefore costs 24
  // full power-diagram rebuilds for a 2.8% error improvement.
  //
  // The cap is configurable so the caller can trade that last few percent of area
  // fidelity for time, and the loop also stops when progress stalls (see below).
  const maxAdjustPasses = request.maxAdjustPasses ?? 24;
  const areaTolerance = request.areaTolerance ?? 0.06;
  const minProgress = request.minProgress ?? 0.002;
  const alpha = 0.35;
  let previousError = Infinity;
  for (let pass = 0; pass < maxAdjustPasses; pass++) {
    let maxRelError = 0;
    for (let i = 0; i < sorted.length; i++) {
      const cell = diagram.bySiteId.get(sorted[i].clusterId);
      const actual = cell ? cell.area : 0;
      const target = targetArea[i];
      const relError = Math.abs(actual - target) / Math.max(1, target);
      if (relError > maxRelError) maxRelError = relError;
      const scale = Math.max(1, Math.sqrt(Math.max(target, 1)));
      weights[i] += (alpha * (target - actual)) / scale;
    }
    if (maxRelError < areaTolerance) break;
    // Stalled: the fixed point is infeasible for this site configuration, so further
    // passes buy almost nothing for the AREA target. Stop instead of paying for the
    // full cap -- but only once the configuration has had enough passes for an
    // infeasible layout to actually break the geometry.
    //
    // The regression suite has an extreme case (four sites inside a 4-unit world with a
    // 1000-unit required spacing) whose whole point is that the collapse must be
    // REPORTED, not optimised away. Stopping too early skipped that report, so the
    // progress guard is disabled for the first few passes: those are cheap, and they are
    // what turns an infeasible configuration into an explicit collapsed cell.
    const improvement = previousError === Infinity ? Infinity : (previousError - maxRelError) / previousError;
    previousError = maxRelError;
    const guarded = pass >= 3;
    if (guarded && improvement < minProgress) break;
    diagram = computePowerDiagram(
      sorted.map((s, i) => ({ id: s.clusterId, x: s.x, y: s.y, w: weights[i] })),
      diagramOptions
    );
  }

  const envelopes = new Map<ClusterId, EnvelopeGeometry>();
  const collapsed: ClusterId[] = [];
  const collapseReasons = new Map<ClusterId, string>();

  for (const site of sorted) {
    const cell: PowerCell | undefined = diagram.bySiteId.get(site.clusterId);
    if (!cell) {
      collapsed.push(site.clusterId);
      collapseReasons.set(site.clusterId, "no power cell produced for site");
      continue;
    }
    // Exact convex inset: shift every defining half-plane inward.
    const inset = insetPowerCell(cell, halfSpacing);
    // A cell is genuinely usable only when the inset produced a non-degenerate
    // polygon. Vertex count alone is not enough: clipping can leave three collinear
    // vertices whose area is zero, which is a collapsed cell that would otherwise
    // be published as valid. Require a minimum absolute area as well.
    const insetArea = inset.length >= 3 ? Math.abs(signedArea(inset)) : 0;
    const minimumArea = Math.max(1e-9, minimumSpacing * minimumSpacing * 1e-4);
    if (inset.length < 3 || insetArea < minimumArea) {
      collapsed.push(site.clusterId);
      collapseReasons.set(
        site.clusterId,
        `cell collapsed after insetting by ${halfSpacing.toFixed(3)}: inset has ${inset.length} vertices and area ${insetArea.toFixed(6)} (original cell area ${cell.area.toFixed(2)})`
      );
      // Still publish the *un-inset* cell as a degenerate envelope marked invalid,
      // so downstream code has geometry but the validator will reject it.
      envelopes.set(site.clusterId, {
        clusterId: site.clusterId,
        hardBoundary: cell.ring,
        cellBoundary: cell.ring,
        bounds: cell.bounds,
        area: 0,
        degenerate: true,
      });
      continue;
    }
    const b = boundsOfRing(inset);
    envelopes.set(site.clusterId, {
      clusterId: site.clusterId,
      hardBoundary: inset,
      cellBoundary: cell.ring,
      bounds: b,
      area: Math.abs(signedArea(inset)),
      degenerate: false,
    });
  }

  return { envelopes, collapsed, collapseReasons };
}

function boundsOfRing(ring: readonly Vec2[]): AABB {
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

function signedArea(ring: readonly Vec2[]): number {
  let sum = 0;
  const n = ring.length;
  for (let i = 0, j = n - 1; i < n; j = i++) sum += (ring[j].x - ring[i].x) * (ring[j].y + ring[i].y);
  return sum / 2;
}

/**
 * Incremental envelope update.
 *
 * Reuses envelopes for clusters whose site did not move beyond `moveThreshold`,
 * recomputing the power diagram only when at least one site moved. This is the
 * difference between an O(n log n) rebuild per frame and an O(1) no-op.
 */
export function updateEnvelopes(
  previous: EnvelopeResult | null,
  request: EnvelopeRequest,
  previousSites: readonly EnvelopeSite[] | null,
  moveThreshold = 0.05
): { result: EnvelopeResult; recomputed: boolean } {
  if (!previous || !previousSites) return { result: buildEnvelopes(request), recomputed: true };
  if (previousSites.length !== request.sites.length) return { result: buildEnvelopes(request), recomputed: true };

  let moved = 0;
  const prevById = new Map(previousSites.map((s) => [s.clusterId, s]));
  for (const s of request.sites) {
    const p = prevById.get(s.clusterId);
    if (!p) {
      moved = Infinity;
      break;
    }
    if (Math.abs(p.x - s.x) > moveThreshold || Math.abs(p.y - s.y) > moveThreshold || Math.abs(p.weight - s.weight) > moveThreshold) {
      moved++;
    }
  }
  // A local move can only affect neighbouring cells, but the power diagram has no
  // cheap local update without an adjacency list; rebuilding is O(n) and with
  // clusters <= 500 that is well under a millisecond. Recompute on any move.
  if (moved === 0) return { result: previous, recomputed: false };
  return { result: buildEnvelopes(request), recomputed: true };
}

/** Convert envelope geometry to the region payload the engine publishes. */
export function envelopeToRegionPayload(
  env: EnvelopeGeometry,
  regionId: RegionId
): { regionId: RegionId; hardBoundary: readonly Vec2[]; bounds: AABB; area: number; degenerate: boolean } {
  return {
    regionId,
    hardBoundary: env.hardBoundary,
    bounds: env.bounds,
    area: env.area,
    degenerate: env.degenerate,
  };
}
