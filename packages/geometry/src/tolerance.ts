/**
 * Numeric tolerance policy for all geometric predicates.
 *
 * The engine works in screen/world units (pixels), so absolute tolerances are
 * expressed in world units. Every predicate that compares a scalar against zero
 * must go through one of these helpers so that the behaviour is uniform and
 * documentable.
 *
 * Strategy:
 *  - `EPS` is the absolute epsilon used for the *arithmetic* (division guards).
 *  - `TOL` is the absolute epsilon used for the *semantic* comparisons
 *    (is this point on that segment, are these areas equal, ...).
 *  - Scale-relative comparisons use `relativeEps(scale)`, so a polygon spanning
 *    10_000 units does not have its winding confused by 1e-12 noise.
 *
 * All tolerances are exposed as configuration so callers can tighten them for
 * regression tests.
 */

/** Absolute epsilon used to guard divisions and denominators. */
export const EPS = 1e-12;

/** Semantic tolerance in world units (1e-9 px is far below any real geometry). */
export const TOL = 1e-9;

/** Tolerance used when merging coincident vertices (world units). */
export const MERGE_TOL = 1e-7;

export interface ToleranceConfig {
  /** Absolute epsilon for semantic comparisons (point-on-segment, area equality). */
  readonly abs: number;
  /** Relative epsilon: multiplied by a problem scale to get an absolute epsilon. */
  readonly rel: number;
  /** Tolerance for vertex merging / ring deduplication. */
  readonly merge: number;
}

export const DEFAULT_TOLERANCE: ToleranceConfig = {
  abs: TOL,
  rel: 1e-12,
  merge: MERGE_TOL,
};

/** A globally mutable tolerance used by hot paths that cannot thread config. */
let activeTolerance: ToleranceConfig = DEFAULT_TOLERANCE;

export function getTolerance(): ToleranceConfig {
  return activeTolerance;
}

export function setTolerance(tol: Partial<ToleranceConfig>): ToleranceConfig {
  activeTolerance = { ...activeTolerance, ...tol };
  return activeTolerance;
}

export function resetTolerance(): ToleranceConfig {
  activeTolerance = DEFAULT_TOLERANCE;
  return activeTolerance;
}

/** Absolute epsilon scaled by the magnitude of the operands. */
export function relativeEps(scale: number): number {
  return Math.max(activeTolerance.abs, Math.abs(scale) * activeTolerance.rel);
}

export function nearlyEqual(a: number, b: number, eps: number = activeTolerance.abs): boolean {
  return Math.abs(a - b) <= eps;
}

export function nearlyZero(a: number, eps: number = activeTolerance.abs): boolean {
  return Math.abs(a) <= eps;
}

export function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/** Sign with a dead-zone: -1, 0 or 1. */
export function sign(v: number, eps: number = activeTolerance.abs): -1 | 0 | 1 {
  if (v > eps) return 1;
  if (v < -eps) return -1;
  return 0;
}

/** Linear interpolation that is exact at t=0 and t=1. */
export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}
