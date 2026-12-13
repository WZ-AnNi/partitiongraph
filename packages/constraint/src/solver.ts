import type {
  RegionGeometry,
  RegionId,
  SolverOptions,
  SolverResult,
  SolverStatus,
  Violation,
  Vec2,
} from "@partitiongraph/core";
import { ringRingDistance, ringRingClosestPair } from "@partitiongraph/geometry";
import { validateRegions } from "./validator.js";

/**
 * Region separation solver.
 *
 * ## Approach: priority-ordered iterative projection
 *
 * The solver corrects violations by translating whole regions apart along the
 * shortest separating direction between their hard boundaries. It deliberately
 * does **not** deform regions: a region's shape is owned by its cluster's node
 * cloud and its envelope; the solver only moves centres. That keeps the system
 * physically meaningful (a cluster moves, it does not get squashed) and makes
 * convergence monotone in the correction magnitude.
 *
 * ## Priorities (highest first)
 *
 *  1. geometric validity (self-intersection is unfixable by translation -> fail),
 *  2. minimum spacing between regions,
 *  3. nothing else — node collision and layout targets are corrected upstream by
 *     the layout package, and visual quality is never allowed to win here.
 *
 * ## Failure is explicit
 *
 * If the loop exhausts its iteration budget while violations remain, the status is
 * `iteration-limit` and `valid: false`. The solver never stops on wall-clock time:
 * that would make the verdict depend on machine load. If two regions are nested,
 * translation can never separate them, so the status is `infeasible`.
 * There is no code path that returns `converged` without a validator pass.
 */

export interface SeparationSolverOptions extends SolverOptions {
  /** Over-relaxation factor. 1.0 = exact projection, >1 speeds convergence. */
  readonly relaxation?: number;
  /** Extra padding added to the required spacing for stability. */
  readonly spacingSlack?: number;
}

export interface RegionMove {
  readonly regionId: RegionId;
  readonly dx: number;
  readonly dy: number;
}

export interface SeparationSolveResult extends SolverResult {
  /** Accumulated translation per region; the caller applies these to cluster centres. */
  readonly moves: readonly RegionMove[];
  /** Validator output from the final state (always present, even on failure). */
  readonly validation: ReturnType<typeof validateRegions>;
}

/**
 * Solve for region separation by translating regions.
 *
 * @param regions current region geometry (only `hardBoundary` is used)
 * @param minimumSpacing required boundary separation
 */
export function solveSeparation(
  regions: readonly RegionGeometry[],
  minimumSpacing: number,
  options: SeparationSolverOptions = {}
): SeparationSolveResult {
  const startedAt = now();
  const maxIterations = options.maxIterations ?? 64;
  // Deliberately no wall-clock cutoff. The engine guarantees "identical input =>
  // identical geometry"; stopping on elapsed time makes the verdict depend on the
  // machine and its load (invariant S5b measured converged/32/valid on a frozen
  // clock versus timeout/1/invalid on a fast one, same inputs). Work is bounded by
  // maxIterations instead, which is deterministic.
  // The convergence tolerance must be strictly tighter than the validator's
  // spacing tolerance, otherwise the solver can declare victory while leaving a
  // deficit the validator (correctly) rejects. Push every pair slightly PAST the
  // requirement so numeric noise cannot re-open a gap.
  const spacingSlack = options.spacingSlack ?? Math.max(1e-4, minimumSpacing * 1e-6);
  const tolerance = options.tolerance ?? spacingSlack * 0.25;
  const relaxation = options.relaxation ?? 1.2;
  const required = minimumSpacing + spacingSlack;

  const activeSet = options.activeRegionIds ? new Set(options.activeRegionIds) : null;

  // Mutable translation accumulators, keyed by region id.
  const index = new Map<RegionId, number>();
  const px: number[] = [];
  const py: number[] = [];
  const dxAcc: number[] = [];
  const dyAcc: number[] = [];
  const rings: Vec2[][] = [];
  const ids: RegionId[] = [];

  for (const r of regions) {
    if (activeSet && !activeSet.has(r.regionId)) continue;
    index.set(r.regionId, ids.length);
    ids.push(r.regionId);
    rings.push(r.hardBoundary.map((p) => ({ x: p.x, y: p.y })));
    px.push(0);
    py.push(0);
    dxAcc.push(0);
    dyAcc.push(0);
  }

  const n = ids.length;
  let iterations = 0;
  let corrections = 0;
  let status: SolverStatus = "converged";
  const violations: Violation[] = [];

  // Snapshot the original rings for the final validator.
  const originalRings = rings.map((r) => r.map((p) => ({ x: p.x, y: p.y })));

  for (let iter = 0; iter < maxIterations; iter++) {
    iterations = iter + 1;
    let maxCorrection = 0;
    let moved = false;

    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const a = shiftRing(rings[i], px[i], py[i]);
        const b = shiftRing(rings[j], px[j], py[j]);
        const rel = separationBetween(a, b);
        if (rel.nested) {
          // Nesting cannot be repaired by translation at all.
          status = "infeasible";
          violations.push({
            reason: "overlap",
            regionIds: [ids[i], ids[j]],
            observed: 0,
            required,
            detail: "regions are nested; translation cannot separate them",
          });
          break;
        }
        const deficit = required - rel.distance;
        if (deficit <= tolerance) continue;
        // Separate along the shortest direction. When the boundaries actually
        // cross, the closest-pair direction is undefined (distance 0), so fall
        // back to the centroid axis, which always separates two crossing simple
        // polygons given enough iterations.
        const pair = ringRingClosestPair(a, b);
        let ux = 0;
        let uy = 0;
        if (pair && pair.distance > 1e-9) {
          ux = pair.pb.x - pair.pa.x;
          uy = pair.pb.y - pair.pa.y;
        } else {
          // Crossing boundaries have no well-defined closest pair, so separate
          // along the centroid axis. The vector must point from a TO b, matching
          // the convention used by the closest-pair branch below.
          const c1 = centroidOf(a);
          const c2 = centroidOf(b);
          ux = c2.x - c1.x;
          uy = c2.y - c1.y;
        }
        const len = Math.hypot(ux, uy);
        if (len < 1e-9) {
          // Coincident centroids: push apart along a deterministic direction.
          const c1 = centroidOf(a);
          const c2 = centroidOf(b);
          ux = c1.x - c2.x;
          uy = c1.y - c2.y;
          const l2 = Math.hypot(ux, uy);
          if (l2 < 1e-9) {
            const angle = (i * 0.61803398875 + j * 0.41421356) * Math.PI * 2;
            ux = Math.cos(angle);
            uy = Math.sin(angle);
          } else {
            ux /= l2;
            uy /= l2;
          }
        } else {
          ux /= len;
          uy /= len;
        }
        const push = (deficit / 2) * relaxation;
        px[i] -= ux * push;
        py[i] -= uy * push;
        px[j] += ux * push;
        py[j] += uy * push;
        dxAcc[i] -= ux * push;
        dyAcc[i] -= uy * push;
        dxAcc[j] += ux * push;
        dyAcc[j] += uy * push;
        corrections++;
        if (push > maxCorrection) maxCorrection = push;
        moved = true;
      }
      if (status === "infeasible") break;
    }

    if (status !== "converged") break;
    if (!moved || maxCorrection <= tolerance) {
      status = "converged";
      break;
    }
    if (iter === maxIterations - 1) status = "iteration-limit";
  }

  // --- Final validation on the shifted geometry. This is authoritative. ---
  const finalRegions: RegionGeometry[] = regions.map((r) => {
    const idx = index.get(r.regionId);
    if (idx === undefined) return r;
    const shifted = shiftRing(originalRings[idx], px[idx], py[idx]);
    return {
      ...r,
      hardBoundary: shifted,
      visualContour: shifted,
      bounds: boundsOf(shifted),
    };
  });
  const validation = validateRegions(finalRegions, {
    minimumSpacing,
    spacingTolerance: 1e-6,
    checkSelfIntersection: true,
  });

  const elapsed = now() - startedAt;
  const moves: RegionMove[] = [];
  for (let i = 0; i < n; i++) {
    if (Math.abs(px[i]) > 1e-9 || Math.abs(py[i]) > 1e-9) {
      moves.push({ regionId: ids[i], dx: px[i], dy: py[i] });
    }
  }

  // Status is downgraded whenever validation disagrees with the solver's belief.
  if (!validation.valid && status === "converged") status = "iteration-limit";
  if (validation.valid && status === "infeasible") status = "infeasible";

  return {
    status,
    iterations,
    valid: validation.valid,
    violations: validation.violations,
    elapsedMs: elapsed,
    corrections,
    moves,
    validation,
  };
}

function now(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}

function shiftRing(ring: readonly Vec2[], dx: number, dy: number): Vec2[] {
  const out: Vec2[] = new Array(ring.length);
  for (let i = 0; i < ring.length; i++) out[i] = { x: ring[i].x + dx, y: ring[i].y + dy };
  return out;
}

function centroidOf(ring: readonly Vec2[]): Vec2 {
  let sx = 0;
  let sy = 0;
  for (const p of ring) {
    sx += p.x;
    sy += p.y;
  }
  const n = ring.length || 1;
  return { x: sx / n, y: sy / n };
}

function boundsOf(ring: readonly Vec2[]) {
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
  return { minX, minY, maxX, maxY };
}

interface Separation {
  readonly distance: number;
  readonly overlap: boolean;
  readonly nested: boolean;
}

/**
 * Relationship between two shifted rings.
 *
 * Uses the exact geometry primitives; a bbox pre-check only short-circuits the
 * *clearly far apart* case, which is a sound positive proof.
 */
function separationBetween(a: readonly Vec2[], b: readonly Vec2[]): Separation {
  const ba = boundsOf(a);
  const bb = boundsOf(b);
  const boxGap = Math.max(
    0,
    Math.max(ba.minX - bb.maxX, bb.minX - ba.maxX, ba.minY - bb.maxY, bb.minY - ba.maxY)
  );
  if (boxGap > 0) {
    return { distance: ringRingDistance(a, b), overlap: false, nested: false };
  }
  // Containment must be checked BEFORE distance: a nested ring's *boundary*
  // distance to its container is positive (the gap between the two boundaries),
  // even though the interiors overlap completely.
  if (strictlyContained(a, b) || strictlyContained(b, a)) {
    return { distance: 0, overlap: true, nested: true };
  }
  const dist = ringRingDistance(a, b);
  if (dist > 0) return { distance: dist, overlap: false, nested: false };
  // Distance 0 without containment: boundaries touch or cross.
  return { distance: 0, overlap: true, nested: false };
}

/** True when `inner` is fully inside `outer` with no boundary contact. */
function strictlyContained(inner: readonly Vec2[], outer: readonly Vec2[]): boolean {
  for (const p of inner) {
    if (!pointInRing(p, outer)) return false;
    if (pointOnRing(p, outer, 1e-9)) return false;
  }
  return true;
}

function pointOnRing(p: Vec2, ring: readonly Vec2[], tol: number): boolean {
  const n = ring.length;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const a = ring[j];
    const b = ring[i];
    const ex = b.x - a.x;
    const ey = b.y - a.y;
    const len2 = ex * ex + ey * ey;
    let t = len2 < 1e-18 ? 0 : ((p.x - a.x) * ex + (p.y - a.y) * ey) / len2;
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    const dx = a.x + ex * t - p.x;
    const dy = a.y + ey * t - p.y;
    if (dx * dx + dy * dy <= tol * tol) return true;
  }
  return false;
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
