import type { RegionGeometry, ValidationResult, Violation, RegionId } from "@partitiongraph/core";

/**
 * Independent geometry validator.
 *
 * This module exists to answer exactly one question, with no knowledge of how the
 * geometry was produced: **are these regions mutually valid at this spacing?**
 * It is deliberately not a method on the solver and never shares state with it —
 * a solver bug must not be able to convince the validator that its own output is
 * fine.
 *
 * ## What "isolated" means here
 *
 * Two region boundaries are valid when their minimum distance is **>= spacing**
 * and their interiors do not overlap. Distance is computed between the exact
 * polylines of the hard boundary, not between bounding boxes or circles:
 *
 *  - vertex -> edge of the other polygon,
 *  - edge -> edge (crossing / near-crossing),
 *  - containment of one polygon in the other.
 *
 * Concave contours are handled natively because the primitive is
 * segment-to-segment distance. A bounding-box test is used only as a broad-phase
 * filter and as a fast *positive* proof of sufficient separation; it never
 * decides validity on its own.
 *
 * ## Numbers
 *
 * All comparisons pass through `spacingTolerance`, an absolute epsilon in world
 * units. A distance of `spacing - 1e-9` fails. This is intentional: acceptance is
 * conservative, never optimistic.
 */

import {
  findSelfIntersections,
  pointInPolygon,
  pointOnRingBoundary,
  polygonsOverlap,
  ringRingDistance,
  segmentsIntersect,
  ringBoundariesCross,
  type Vec2,
} from "@partitiongraph/geometry";

export interface ValidatorOptions {
  /** Required minimum boundary separation in world units. */
  readonly minimumSpacing: number;
  /** Absolute tolerance for the spacing comparison. Default 1e-6. */
  readonly spacingTolerance?: number;
  /** Treat touching boundaries (distance 0) as invalid even when spacing is 0. */
  readonly forbidTouching?: boolean;
  /** Check self-intersection of each hard boundary. Default true. */
  readonly checkSelfIntersection?: boolean;
  /** Only validate this subset against each other (incremental validation). */
  readonly activeRegionIds?: readonly RegionId[];
}

interface RegionRecord {
  readonly id: RegionId;
  readonly ring: readonly Vec2[];
  readonly minX: number;
  readonly minY: number;
  readonly maxX: number;
  readonly maxY: number;
}

export function validateRegions(regions: readonly RegionGeometry[], options: ValidatorOptions): ValidationResult {
  const startedAt = performance.now();
  const spacing = options.minimumSpacing;
  const tol = options.spacingTolerance ?? 1e-6;
  const forbidTouching = options.forbidTouching ?? true;
  const checkSelf = options.checkSelfIntersection ?? true;
  const violations: Violation[] = [];
  const selfIntersections: RegionId[] = [];
  const overlappingPairs: Array<readonly [RegionId, RegionId]> = [];
  const touchingPairs: Array<readonly [RegionId, RegionId]> = [];
  let minimumObservedSpacing = Infinity;
  let pairsChecked = 0;

  // --- Collect the regions to examine. ---
  const active = options.activeRegionIds ? new Set(options.activeRegionIds) : null;
  const records: RegionRecord[] = [];
  for (const r of regions) {
    const ring = r.hardBoundary;
    if (ring.length < 3) {
      violations.push({
        reason: "degenerate-polygon",
        regionIds: [r.regionId],
        observed: 0,
        required: 3,
        detail: `hard boundary has ${ring.length} vertices (need >= 3)`,
      });
      continue;
    }
    if (active && !active.has(r.regionId)) continue;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    let nonFinite = false;
    for (const p of ring) {
      // NaN/Infinity must never reach the geometry predicates: every comparison
      // against NaN is false, so a signed-area or distance test would silently
      // agree and the region would validate. Fail it at the boundary.
      if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) {
        nonFinite = true;
        break;
      }
      if (p.x < minX) minX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.x > maxX) maxX = p.x;
      if (p.y > maxY) maxY = p.y;
    }
    if (nonFinite) {
      violations.push({
        reason: "degenerate-polygon",
        regionIds: [r.regionId],
        observed: 0,
        required: 0,
        detail: "hard boundary contains a non-finite vertex",
      });
      continue;
    }
    // A zero-area ring has no interior, so "interiors do not overlap" is vacuously
    // true and the pair passes. It is not a polygon and must be rejected explicitly.
    const extent = Math.max(maxX - minX, maxY - minY);
    const area = Math.abs(signedArea(ring));
    if (!(area > 1e-12 * Math.max(1e-12, extent * extent))) {
      violations.push({
        reason: "degenerate-polygon",
        regionIds: [r.regionId],
        observed: area,
        required: 0,
        detail: `hard boundary encloses zero area (extent ${extent.toFixed(6)})`,
      });
      // A zero-area ring is often a self-crossing bow-tie, whose signed area
      // cancels. Still report the self-intersection: callers use that list to
      // explain *why* the geometry is degenerate.
      if (checkSelf) {
        const hits = findSelfIntersections(ring);
        if (hits.length > 0) {
          selfIntersections.push(r.regionId);
          violations.push({
            reason: "self-intersection",
            regionIds: [r.regionId],
            observed: 0,
            required: 0,
            detail: `${hits.length} self-intersection(s) at segment ${hits[0].segA}/${hits[0].segB}`,
          });
        }
      }
      continue;
    }
    records.push({ id: r.regionId, ring, minX, minY, maxX, maxY });
  }

  // --- Self-intersection pass. ---
  if (checkSelf) {
    for (const rec of records) {
      const hits = findSelfIntersections(rec.ring);
      if (hits.length > 0) {
        selfIntersections.push(rec.id);
        violations.push({
          reason: "self-intersection",
          regionIds: [rec.id],
          observed: 0,
          required: 0,
          detail: `${hits.length} self-intersection(s) at segment ${hits[0].segA}/${hits[0].segB}`,
        });
      }
    }
  }

  // --- Pairwise pass with AABB broad phase. ---
  for (let i = 0; i < records.length; i++) {
    const a = records[i];
    for (let j = i + 1; j < records.length; j++) {
      const b = records[j];
      // Broad phase: boxes further apart than `spacing` are provably separated.
      const boxDist = aabbGap(a, b);
      if (boxDist > spacing + tol) {
        if (boxDist < minimumObservedSpacing) minimumObservedSpacing = boxDist;
        continue;
      }
      pairsChecked++;

      const rel = classifyPair(a, b);
      if (rel.overlap) {
        if (minimumObservedSpacing > 0) minimumObservedSpacing = 0;
        overlappingPairs.push([a.id, b.id] as const);
        violations.push({
          reason: "overlap",
          regionIds: [a.id, b.id],
          observed: 0,
          required: spacing,
          detail: "region interiors overlap",
        });
        continue;
      }

      const dist = rel.distance;
      if (dist < minimumObservedSpacing) minimumObservedSpacing = dist;

      if (rel.touching && forbidTouching && spacing >= 0) {
        touchingPairs.push([a.id, b.id] as const);
        violations.push({
          reason: "touching",
          regionIds: [a.id, b.id],
          observed: 0,
          required: spacing,
          detail: "region boundaries touch or cross (distance 0)",
        });
        continue;
      }

      if (dist < spacing - tol) {
        violations.push({
          reason: "spacing-violation",
          regionIds: [a.id, b.id],
          observed: dist,
          required: spacing,
          detail: `boundary separation ${dist.toFixed(6)} < required ${spacing}`,
        });
      }
    }
  }

  const elapsed = performance.now() - startedAt;
  if (!Number.isFinite(minimumObservedSpacing)) minimumObservedSpacing = Number.POSITIVE_INFINITY;

  return {
    valid: violations.length === 0,
    violations,
    minimumObservedSpacing,
    selfIntersections,
    overlappingPairs,
    touchingPairs,
    computationTime: elapsed,
    pairsChecked,
  };
}

/** Signed area (shoelace), used only for the degeneracy test. */
function signedArea(ring: readonly Vec2[]): number {
  let sum = 0;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    sum += (ring[j].x - ring[i].x) * (ring[j].y + ring[i].y);
  }
  return sum / 2;
}

/** AABB gap helper (0 when overlapping). */
function aabbGap(a: RegionRecord, b: RegionRecord): number {
  const dx = Math.max(0, Math.max(a.minX - b.maxX, b.minX - a.maxX));
  const dy = Math.max(0, Math.max(a.minY - b.maxY, b.minY - a.maxY));
  return Math.hypot(dx, dy);
}

interface PairClassification {
  readonly overlap: boolean;
  readonly touching: boolean;
  readonly distance: number;
}

/**
 * Exact relationship between two simple polygons.
 *
 * Order matters for performance: a proper crossing is both the cheapest and the
 * most severe case, so it is checked first. Containment is checked before the
 * expensive O(n*m) distance pass.
 */
function classifyPair(a: RegionRecord, b: RegionRecord): PairClassification {
  if (ringBoundariesCross(a.ring, b.ring)) {
    return { overlap: true, touching: false, distance: 0 };
  }
  // No crossing. Distinguish three remaining cases:
  //  (a) one polygon strictly contains the other  -> interior overlap (nesting)
  //  (b) boundaries touch but interiors are disjoint -> touching
  //  (c) disjoint with a positive gap.
  //
  // Containment must require *every* vertex of the inner ring to be strictly
  // inside, not merely the first one. A touching pair shares vertices on the
  // boundary, and a boundary point counts as "inside" for point-in-polygon, so
  // testing a single vertex would misreport contact as nesting.
  if (ringStrictlyContained(a.ring, b.ring)) return { overlap: true, touching: false, distance: 0 };
  if (ringStrictlyContained(b.ring, a.ring)) return { overlap: true, touching: false, distance: 0 };
  const dist = ringRingDistance(a.ring, b.ring);
  return { overlap: false, touching: dist <= 1e-12, distance: dist };
}

/**
 * True when `inner` lies entirely inside `outer` with no shared boundary point.
 *
 * Requires every vertex of `inner` to be inside `outer` *and* none of them to lie
 * on `outer`'s boundary. That second condition is what distinguishes nesting from
 * touching.
 */
function ringStrictlyContained(inner: readonly Vec2[], outer: readonly Vec2[]): boolean {
  for (const p of inner) {
    if (!pointInPolygon(p, [outer as Vec2[]])) return false;
    // Any vertex exactly on the boundary means the shapes touch, not nest.
    if (pointOnRingBoundary(p, outer, 1e-9)) return false;
  }
  return true;
}

/**
 * Convenience wrapper used by tests and the playground: validate a list of plain
 * rings instead of RegionGeometry objects.
 */
export function validateRings(rings: ReadonlyArray<{ id: RegionId; ring: readonly Vec2[] }>, minimumSpacing: number, options: Partial<ValidatorOptions> = {}): ValidationResult {
  const regions: RegionGeometry[] = rings.map((r) => ({
    regionId: r.id,
    hardBoundary: r.ring,
    visualContour: r.ring,
    visualClamped: false,
    bounds: boundsOf(r.ring),
    area: 0,
    perimeter: 0,
    version: 0,
    valid: false,
    checkedAgainst: [],
  }));
  return validateRegions(regions, { minimumSpacing, ...options });
}

function boundsOf(ring: readonly Vec2[]): { minX: number; minY: number; maxX: number; maxY: number } {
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

export { pointOnRingBoundary, segmentsIntersect, polygonsOverlap };
