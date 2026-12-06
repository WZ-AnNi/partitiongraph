/** Shared type vocabulary for the PartitionGraph engine. Framework-agnostic. */

export type NodeId = number;
export type EdgeId = number;
export type ClusterId = number;
export type RegionId = number;

/** A 2D point in world space. */
export interface Vec2 {
  readonly x: number;
  readonly y: number;
}

/** Axis-aligned bounding box. */
export interface AABB {
  readonly minX: number;
  readonly minY: number;
  readonly maxX: number;
  readonly maxY: number;
}

/** Camera / viewport state. Shared verbatim between core and every renderer. */
export interface Viewport {
  /** World-space x at the centre of the viewport. */
  readonly x: number;
  /** World-space y at the centre of the viewport. */
  readonly y: number;
  /** Pixels per world unit. */
  readonly zoom: number;
  /** Viewport size in CSS pixels. */
  readonly width: number;
  /** Viewport size in CSS pixels. */
  readonly height: number;
  /** Device pixel ratio used for backing-store sizing. */
  readonly dpr?: number;
}

export function identityViewport(width = 800, height = 600): Viewport {
  return { x: 0, y: 0, zoom: 1, width, height, dpr: 1 };
}

/** World -> screen. */
export function worldToScreen(vp: Viewport, x: number, y: number): { x: number; y: number } {
  return {
    x: (x - vp.x) * vp.zoom + vp.width / 2,
    y: (y - vp.y) * vp.zoom + vp.height / 2,
  };
}

/** Screen -> world. */
export function screenToWorld(vp: Viewport, x: number, y: number): { x: number; y: number } {
  return {
    x: (x - vp.width / 2) / vp.zoom + vp.x,
    y: (y - vp.height / 2) / vp.zoom + vp.y,
  };
}

/** Visible world rectangle for a viewport. */
export function viewportWorldBounds(vp: Viewport): AABB {
  const halfW = vp.width / (2 * vp.zoom);
  const halfH = vp.height / (2 * vp.zoom);
  return { minX: vp.x - halfW, minY: vp.y - halfH, maxX: vp.x + halfW, maxY: vp.y + halfH };
}

// ---------------------------------------------------------------------------
// Isolation modes
// ---------------------------------------------------------------------------

/**
 * How region separation is enforced.
 *
 * - `strict-envelope`: each region's hard boundary is a convex power-diagram cell
 *   inset by `minimumSpacing / 2`. Separation is a theorem, not a measurement:
 *   convex cells are interior-disjoint and insetting a convex half-plane
 *   intersection is exact. Fast, always verifiable, potentially lower packing
 *   density.
 * - `strict-geometry`: the hard boundary follows the actual (possibly concave)
 *   contour; separation is enforced by iterative projection and then *verified*
 *   with exact polygon-polygon distance. Higher packing density, more expensive.
 */
export type IsolationMode = "strict-envelope" | "strict-geometry";

/** Why a solve or validation failed. Never silently swallowed. */
export type FailureReason =
  | "spacing-violation"
  | "overlap"
  | "touching"
  | "self-intersection"
  | "degenerate-polygon"
  | "envelope-capsule-overflow"
  | "cell-collapse"
  | "iteration-limit"
  | "timeout";

export interface Violation {
  /** Failure classification. */
  readonly reason: FailureReason;
  /** Ids of the two regions involved (empty for single-region failures). */
  readonly regionIds: readonly RegionId[];
  /** Observed separation in world units (0 for overlap/self-intersection). */
  readonly observed: number;
  /** Required separation in world units. */
  readonly required: number;
  /** Human-readable detail, stable enough for tests to match on. */
  readonly detail: string;
}

export interface ValidationResult {
  /** True only when every check passed. A failed result must never be published as valid. */
  readonly valid: boolean;
  readonly violations: readonly Violation[];
  /** Smallest boundary separation observed across all checked pairs. */
  readonly minimumObservedSpacing: number;
  /** Region ids that self-intersect. */
  readonly selfIntersections: readonly RegionId[];
  /** Region id pairs whose interiors overlap. */
  readonly overlappingPairs: readonly (readonly [RegionId, RegionId])[];
  /** Region id pairs whose boundaries touch (distance 0 but no interior overlap). */
  readonly touchingPairs: readonly (readonly [RegionId, RegionId])[];
  /** Milliseconds spent inside the validator. */
  readonly computationTime: number;
  /** Number of pair checks actually performed after broad-phase culling. */
  readonly pairsChecked: number;
}

export type SolverStatus = "converged" | "iteration-limit" | "timeout" | "infeasible";

export interface SolverOptions {
  readonly maxIterations?: number;
  /** Wall-clock budget in milliseconds. */
  readonly timeBudgetMs?: number;
  /** Convergence threshold on total positional correction. */
  readonly tolerance?: number;
  /** Only refine this subset (incremental solving). */
  readonly activeRegionIds?: readonly RegionId[];
}

export interface SolverResult {
  readonly status: SolverStatus;
  readonly iterations: number;
  /** Whether a subsequent validator confirmed the result. */
  readonly valid: boolean;
  readonly violations: readonly Violation[];
  readonly elapsedMs: number;
  /** Total number of correction applications. */
  readonly corrections: number;
}

// ---------------------------------------------------------------------------
// Region geometry payloads
// ---------------------------------------------------------------------------

/**
 * A region's published geometry.
 *
 * Two boundaries coexist deliberately:
 *  - `hardBoundary`: the conservative, machine-checkable isolation boundary. It
 *    is what the validator proves things about.
 *  - `visualContour`: the smoothed, organic contour used for display. It is
 *    contained by `hardBoundary` (within `visualInsetTolerance`).
 *
 * Keeping them apart is a core architectural rule: visual smoothness must never
 * be able to invalidate an isolation proof, and the isolation proof must never
 * dictate the shape a user sees.
 */
export interface RegionGeometry {
  readonly regionId: RegionId;
  readonly hardBoundary: readonly Vec2[];
  readonly visualContour: readonly Vec2[];
  /** True when the contour had to be clamped to stay inside the hard boundary. */
  readonly visualClamped: boolean;
  readonly bounds: AABB;
  readonly area: number;
  readonly perimeter: number;
  /** Monotonic geometry version; bumps whenever any coordinate changes. */
  readonly version: number;
  /** Validator verdict for this region at `version`. */
  readonly valid: boolean;
  /** Region ids this geometry was checked against. */
  readonly checkedAgainst: readonly RegionId[];
}

/** Validation status for a region, as required by the region contract. */
export type RegionValidationStatus = "valid" | "invalid" | "unvalidated";
