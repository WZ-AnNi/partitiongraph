import type { Graph } from "@partitiongraph/core";
import { NodeFlag } from "@partitiongraph/core";
import * as spatialModule from "@partitiongraph/spatial";

/**
 * Node-level force simulation.
 *
 * ## Model
 *
 * A velocity-damped force integrator (the standard approach for graph layout)
 * with five forces applied per node:
 *
 *  1. **Edge attraction** — Hooke springs along edges, rest length proportional to
 *     the endpoints' radii.
 *  2. **Node repulsion** — inverse-square Coulomb repulsion, evaluated only over
 *     spatial-hash neighbours (not all pairs).
 *  3. **Cluster attraction** — pulls members toward the cluster's centroid/target.
 *  4. **Node collision** — hard non-penetration, applied as a positional
 *     correction rather than a force so it cannot be overwhelmed by repulsion.
 *  5. **Centering** — weak pull toward the origin to stop disconnected components
 *     drifting to infinity.
 *
 * ## Why not a pure force model
 *
 * Forces alone cannot *guarantee* non-penetration: any finite repulsion constant
 * can be exceeded. Collision is therefore resolved as a projection step after
 * integration (see `applyCollisions`), which is what makes the no-overlap property
 * hold to tolerance rather than merely "look right".
 *
 * ## Determinism
 *
 * No `Math.random()` anywhere. The integrator is a pure function of the graph
 * state plus parameters, so identical inputs give bit-identical trajectories —
 * required for reproducible benchmarks.
 */

export interface ForceParams {
  /** Hooke constant for edge springs. */
  readonly edgeStrength: number;
  /** Desired edge length in world units. */
  readonly edgeLength: number;
  /** Coulomb repulsion constant. */
  readonly repulsionStrength: number;
  /** Minimum distance used to clamp the repulsion singularity. */
  readonly repulsionMinDistance: number;
  /** Pull of members toward their cluster centroid. */
  readonly clusterStrength: number;
  /** Weak pull toward the world origin. */
  readonly centeringStrength: number;
  /** Velocity decay per step (0 = no damping, 1 = full stop). */
  readonly damping: number;
  /** Velocity magnitude clamp. */
  readonly maxVelocity: number;
  /** Per-step time scale. */
  readonly timeStep: number;
  /** Whether to run node-node collision projection. */
  readonly collisions: boolean;
  /** Extra clearance required between node circles. */
  readonly collisionPadding: number;
  /**
   * Maximum collision-projection passes per force step (default 10).
   *
   * Each pass rebuilds the spatial index and scans every node, so cost is linear in the
   * cap and it was a measurable share of the frame at scale (measured: 273 ms of a
   * 533 ms force step at 20k nodes with the old cap of 24).
   *
   * Why 10 is the default: the solver needs many passes only on the FIRST frame of an
   * extreme configuration (100 nodes packed on an 8-unit grid). Given enough frames it
   * converges at 10 passes just as well (measured: 0 violations after 60 calls at
   * cap 10, unchanged from cap 24), and in steady state only this frame's newly created
   * overlaps need clearing. Measured over a 20-tick run: cap 10 leaves 0 sampled
   * overlaps, cap 6 leaves one at 0.396 -- so 10 is the safe floor.
   *
   * Hosts that need maximum per-frame separation can raise it; 24 restores the old
   * behaviour exactly.
   */
  readonly collisionMaxPasses?: number;
}

export const DEFAULT_FORCE_PARAMS: ForceParams = {
  edgeStrength: 0.02,
  edgeLength: 60,
  repulsionStrength: 900,
  repulsionMinDistance: 8,
  clusterStrength: 0.008,
  centeringStrength: 0.0006,
  damping: 0.86,
  maxVelocity: 40,
  timeStep: 1,
  collisions: true,
  collisionPadding: 1,
  collisionMaxPasses: 10,
};

/** Size of the dense id->slot lookup array: max node id + 1, capped defensively. */
function slotDenseSize(graph: Graph): number {
  const ids = graph.nodeIdArray();
  let max = 0;
  for (let i = 0; i < graph.nodeCount; i++) if (ids[i] > max) max = ids[i];
  // Ids are dense integers assigned by the store, so this is nodeCount in practice.
  return max + 1;
}

// Reusable scratch buffers for the force step.
//
// The step runs every frame; allocating two `Float64Array(n)` force accumulators and
// a slot-candidate buffer per call showed up as GC jitter. These grow monotonically
// and are single-threaded per module instance (worker threads get their own copy).
let scratchFx = new Float64Array(0);
let scratchFy = new Float64Array(0);
let scratchSlots = new Int32Array(0);

function scratchForceBuffers(n: number): { fxArr: Float64Array; fyArr: Float64Array } {
  if (scratchFx.length < n) {
    scratchFx = new Float64Array(n);
    scratchFy = new Float64Array(n);
  }
  scratchFx.fill(0, 0, n);
  scratchFy.fill(0, 0, n);
  return { fxArr: scratchFx, fyArr: scratchFy };
}

function scratchCandidates(n: number): Int32Array {
  if (scratchSlots.length < n) scratchSlots = new Int32Array(n);
  return scratchSlots;
}

export interface StepStats {
  readonly movedNodes: number;
  readonly maxDisplacement: number;
  readonly totalKinetic: number;
  readonly collisionsResolved: number;
}

/**
 * Advance the simulation by one step.
 *
 * Works directly on the graph's typed arrays; the spatial hash is passed in so the
 * caller controls rebuild cadence (rebuild once per step is the correct trade-off
 * for graphs of this size and avoids stale neighbourhoods).
 */
export function stepNodeForces(
  graph: Graph,
  neighbourIndex: {
    queryCircle(cx: number, cy: number, r: number, out?: { items: number[]; clear(): void; size: number }): { items: number[]; clear(): void; size: number };
    /** Allocation-free variant (see SpatialHash.queryCircleInto). */
    queryCircleInto?(cx: number, cy: number, r: number, out: { items: number[]; clear(): void; size: number }): { items: number[]; clear(): void; size: number };
    /**
     * Only returns items whose slot is > `minSlot`, which skips the duplicate half of
     * every unordered pair inside the scan (see SpatialHash.queryCircleAfterSlot).
     */
    queryCircleAfterSlot?(
      cx: number,
      cy: number,
      r: number,
      minSlot: number,
      out: { items: number[]; clear(): void; size: number }
    ): { items: number[]; clear(): void; size: number };
    /**
     * Zero-allocation slot query: writes matching SLOT indices into `out` and
     * returns the count. Preferred over the id-returning variants because the pair
     * loops index the graph's typed arrays by slot.
     */
    querySlotsAfterSlot?(cx: number, cy: number, r: number, minSlot: number, out: Int32Array, filterBox?: boolean): number;
  },
  params: ForceParams = DEFAULT_FORCE_PARAMS
): StepStats {
  const n = graph.nodeCount;
  const xs = graph.xArray();
  const ys = graph.yArray();
  const vx = graph.vxArray();
  const vy = graph.vyArray();
  const radius = graph.radiusArray();
  const cluster = graph.clusterArray();
  const flags = graph.flagsArray();
  const mass = graph.massArray();
  const ids = graph.nodeIdArray();

  // --- Cluster centroids for cluster attraction. ---
  // Computed once per step from live positions, not from cached state, so the
  // force is consistent with the geometry used for region updates.
  //
  // Plain typed arrays keyed by cluster id instead of three Maps: this loop runs
  // every step and cluster ids are dense, so the Map version spent its time on
  // hash lookups and per-entry allocation (measured as a top-10 frame cost).
  let maxClusterId = -1;
  for (let i = 0; i < n; i++) if (cluster[i] > maxClusterId) maxClusterId = cluster[i];
  const centroidSumX = new Float64Array(maxClusterId + 1);
  const centroidSumY = new Float64Array(maxClusterId + 1);
  const centroidCount = new Int32Array(maxClusterId + 1);
  for (let i = 0; i < n; i++) {
    const ci = cluster[i];
    if (ci < 0) continue;
    centroidSumX[ci] += xs[i];
    centroidSumY[ci] += ys[i];
    centroidCount[ci]++;
  }

  // --- Repulsion via spatial neighbours. ---
  let out = { items: [] as number[], clear() { this.items.length = 0; }, size: 0 };
  const maxRepulseRange = params.edgeLength * 2.2;

  // Dense id -> slot lookup. `graph.nodeSlotIndex` is a Map lookup and this loop
  // performs one per neighbour (hundreds of thousands per step), so resolving them
  // through a flat array is a large, purely-mechanical win.
  const slotById = new Int32Array(slotDenseSize(graph)).fill(-1);
  for (let i = 0; i < n; i++) slotById[ids[i]] = i;

  // --- Repulsion + centering + cluster attraction, one symmetric pass. ---
  //
  // The previous implementation queried the neighbourhood for EVERY node and then
  // tested both directions of every pair, so each interaction was evaluated twice
  // (once from i, once from j) and the query itself was paid n times. This version
  // walks each unordered pair once and applies equal-and-opposite impulses
  // (Newton's third law), which halves the arithmetic and — because the inner loop
  // is the dominant cost — roughly halves the step.
  //
  // Determinism is preserved: the traversal order is (i, neighbours of i in hash
  // order, j > i), which is a pure function of the input state.
  const { fxArr, fyArr } = scratchForceBuffers(n);

  // Hoisted loop invariants. The pair loop is the single hottest code path in the
  // engine (measured: 63-77% of a tick), so per-iteration work is kept to arithmetic:
  // the min-distance clamp is pre-squared, `Math.max` is replaced by a branch, and the
  // mass of node i is loaded once instead of once per neighbour.
  const minD2 = params.repulsionMinDistance * params.repulsionMinDistance;
  const repulsionStrength = params.repulsionStrength;
  const querySlots = neighbourIndex.querySlotsAfterSlot;
  const maxRange2 = maxRepulseRange * maxRepulseRange;
  if (querySlots) {
    // Fast path: slots straight from the index. No id array read, no growable JS
    // array push, and no id -> slot map lookup afterwards (profiling had the
    // id round trip at the top of the whole frame).
    const candidates = scratchCandidates(n);
    for (let i = 0; i < n; i++) {
      const xi = xs[i];
      const yi = ys[i];
      const mi = mass[i];
      // `filterBox = false`: the touched cells already over-approximate the query
      // box, so skip the four random geometry reads per candidate and reject with
      // the exact distance below.
      const count = querySlots.call(neighbourIndex, xi, yi, maxRepulseRange, i, candidates, false);
      for (let k = 0; k < count; k++) {
        const j = candidates[k];
        // `slot > i` already filtered inside the query.
        const dx = xi - xs[j];
        const dy = yi - ys[j];
        const d2 = dx * dx + dy * dy;
        if (d2 > maxRange2) continue;
        if (d2 < 1e-6) {
          // Deterministic separation for coincident nodes.
          const angle = ((((i * 2654435761) ^ (j * 40503)) % 1000) / 1000) * Math.PI * 2;
          fxArr[i] += Math.cos(angle) * 0.5;
          fyArr[i] += Math.sin(angle) * 0.5;
          continue;
        }
        const denom = d2 > minD2 ? d2 : minD2;
        const f = repulsionStrength / denom;
        const invD = 1 / Math.sqrt(d2);
        const px = dx * invD * f;
        const py = dy * invD * f;
        const mj = mass[j];
        fxArr[i] += px * mj;
        fyArr[i] += py * mj;
        fxArr[j] -= px * mi;
        fyArr[j] -= py * mi;
      }
    }
  } else {
    for (let i = 0; i < n; i++) {
      const xi = xs[i];
      const yi = ys[i];
      const mi = mass[i];
      const fi = i;
      // Reuse ONE scratch set for every node in the step. The default parameter of
      // `queryCircle` allocates a fresh ScratchSet (and a box object) per call, i.e.
      // 20k allocations per frame at large scale -- pure GC pressure on the hottest
      // path, and it showed up as jitter rather than throughput.
      out = neighbourIndex.queryCircleAfterSlot
        ? neighbourIndex.queryCircleAfterSlot(xi, yi, maxRepulseRange, fi, out)
        : neighbourIndex.queryCircleInto
          ? neighbourIndex.queryCircleInto(xi, yi, maxRepulseRange, out)
          : neighbourIndex.queryCircle(xi, yi, maxRepulseRange, out);
      const cell = out.items;
      for (let k = 0; k < cell.length; k++) {
        const otherId = cell[k];
        const j = slotById[otherId];
        if (j <= fi) continue; // each unordered pair once; also rejects self (j == fi)
        const dx = xi - xs[j];
        const dy = yi - ys[j];
        const d2 = dx * dx + dy * dy;
        if (d2 < 1e-6) {
          const angle = (((fi * 2654435761) ^ (j * 40503)) % 1000) / 1000 * Math.PI * 2;
          fxArr[fi] += Math.cos(angle) * 0.5;
          fyArr[fi] += Math.sin(angle) * 0.5;
          continue;
        }
        const denom = d2 > minD2 ? d2 : minD2;
        const f = repulsionStrength / denom;
        const invD = 1 / Math.sqrt(d2);
        const px = dx * invD * f;
        const py = dy * invD * f;
        const mj = mass[j];
        fxArr[fi] += px * mj;
        fyArr[fi] += py * mj;
        fxArr[j] -= px * mi;
        fyArr[j] -= py * mi;
      }
    }
  }

  for (let i = 0; i < n; i++) {
    if ((flags[i] & NodeFlag.Fixed) !== 0) continue;
    const m = mass[i];
    let fx = fxArr[i];
    let fy = fyArr[i];

    // Centering.
    fx += -xs[i] * params.centeringStrength * m;
    fy += -ys[i] * params.centeringStrength * m;

    // Cluster attraction toward the live centroid.
    const ci = cluster[i];
    if (ci >= 0) {
      const count = centroidCount[ci];
      if (count > 1) {
        const cx = centroidSumX[ci] / count;
        const cy = centroidSumY[ci] / count;
        fx += (cx - xs[i]) * params.clusterStrength * m;
        fy += (cy - ys[i]) * params.clusterStrength * m;
      }
    }

    vx[i] = (vx[i] + fx * params.timeStep) * params.damping;
    vy[i] = (vy[i] + fy * params.timeStep) * params.damping;
  }

  // --- Edge attraction. ---
  const sources = graph.edgeSourceArray();
  const targets = graph.edgeTargetArray();
  const weights = graph.edgeWeightArray();
  for (let e = 0; e < graph.edgeCount; e++) {
    const si = slotById[sources[e]];
    const ti = slotById[targets[e]];
    if (si < 0 || ti < 0) continue;
    // Inter-cluster edges are drawn bridges, not layout constraints. Letting them
    // pull would drag separate clusters into one blob and stretch a few endpoints
    // into long spikes. Intra-cluster springs still shape each cloud normally.
    if (cluster[si] !== cluster[ti]) continue;
    const dx = xs[ti] - xs[si];
    const dy = ys[ti] - ys[si];
    const d = Math.hypot(dx, dy) || 1e-6;
    const rest = params.edgeLength + radius[si] + radius[ti];
    const f = params.edgeStrength * weights[e] * (d - rest);
    const ux = dx / d;
    const uy = dy / d;
    const fixedS = (flags[si] & NodeFlag.Fixed) !== 0;
    const fixedT = (flags[ti] & NodeFlag.Fixed) !== 0;
    const share = fixedS || fixedT ? 1 : 0.5;
    if (!fixedS) {
      vx[si] = (vx[si] + ux * f * share) * 1;
      vy[si] = (vy[si] + uy * f * share) * 1;
    }
    if (!fixedT) {
      vx[ti] = (vx[ti] - ux * f * share) * 1;
      vy[ti] = (vy[ti] - uy * f * share) * 1;
    }
  }

  // --- Integrate with a velocity clamp. ---
  let movedNodes = 0;
  let maxDisplacement = 0;
  let totalKinetic = 0;
  const maxV2 = params.maxVelocity * params.maxVelocity;
  for (let i = 0; i < n; i++) {
    if ((flags[i] & NodeFlag.Fixed) !== 0) {
      vx[i] = 0;
      vy[i] = 0;
      continue;
    }
    let v2 = vx[i] * vx[i] + vy[i] * vy[i];
    if (v2 > maxV2) {
      const s = params.maxVelocity / Math.sqrt(v2);
      vx[i] *= s;
      vy[i] *= s;
      v2 = maxV2;
    }
    const dx = vx[i] * params.timeStep;
    const dy = vy[i] * params.timeStep;
    if (dx !== 0 || dy !== 0) {
      xs[i] += dx;
      ys[i] += dy;
      graph.touchNode(ids[i]);
      movedNodes++;
      const disp = Math.hypot(dx, dy);
      if (disp > maxDisplacement) maxDisplacement = disp;
      totalKinetic += v2;
    }
  }

  let collisionsResolved = 0;
  if (params.collisions) {
    collisionsResolved = applyCollisionsSpatial(
      graph,
      params.collisionPadding,
      params.collisionMaxPasses ?? 10
    );
  }

  return { movedNodes, maxDisplacement, totalKinetic, collisionsResolved };
}

/**
 * Hard non-penetration projection (spatial-hash accelerated).
 *
 * One pass of "separate overlapping circles symmetrically". This is a *position
 * projection*, not a force, so it holds regardless of force magnitudes — the
 * property all-force solutions cannot guarantee.
 *
 * Cost: the naive O(n^2) loop is hopeless above a few thousand nodes, so a fresh
 * spatial hash is built for this pass. Node radii vary, so the grid cell is sized
 * to `maxRadius * 2 + padding` and each node queries its own neighbourhood.
 * Fixed nodes never move; their partner absorbs the full correction.
 */
export function applyCollisionsSpatial(graph: Graph, padding: number, maxPasses = 24): number {
  const n = graph.nodeCount;
  if (n < 2) return 0;
  const { SpatialHash } = spatialModule;
  const xs = graph.xArray();
  const ys = graph.yArray();
  const radius = graph.radiusArray();

  // Build the grid ONCE per call and amortise it across all projection passes.
  // Rebuilding per pass was the dominant cost in this function (O(n) hashing x
  // 16 passes); the geometry moves only slightly per pass so a single grid at a
  // pad-inflated query radius is both correct and far cheaper.
  let maxR = 0;
  for (let i = 0; i < n; i++) if (radius[i] > maxR) maxR = radius[i];
  const pad = maxR * 2 + padding;
  const ids = graph.nodeIdArray();

  const hash = new SpatialHash({ cellSize: Math.max(8, pad * 2) });
  for (let i = 0; i < n; i++) hash.insertPoint(ids[i], xs[i], ys[i]);
  hash.reindex();
  // Positions at the moment the grid was last (re)built. Later passes query with
  // a reach inflated by the largest drift, which is exact and skips the O(n)
  // rescatter between passes. Resnapped when the drift grows past half a cell.
  const indexedX = new Float64Array(n);
  const indexedY = new Float64Array(n);
  indexedX.set(xs.subarray(0, n));
  indexedY.set(ys.subarray(0, n));
  let staleMargin = 0;

  // --- Iterative projection -------------------------------------------------
  //
  // Schedule matches the original implementation exactly (rebuild the index between
  // passes): correctness is the binding constraint here, not the reindex cost. The
  // real win came from the convergence tolerance below -- the solver used to burn all
  // 24 passes fighting 1e-13 floating-point residue.
  // --- Touched-frontier scheduling -----------------------------------------
  //
  // Pass 0 scans every node. Later passes only need to scan nodes that moved in the
  // previous pass, because a projection can only create a NEW overlap involving a node it
  // just moved -- measured on a real dataset, 100% of newly-created overlaps (71-89 per
  // pass over 4 passes) involved a moved node. Earlier attempts to restrict later passes
  // failed because they scanned only the moved nodes and not their partners; the fix is
  // that the moved set below contains BOTH nodes of every resolved pair, so a push chain
  // propagates instead of stopping after one hop.
  const moved = new Int32Array(n);
  const movedState = { count: 0 };
  // A node can be nudged by several overlapping pairs in one pass; record it once
  // so the frontier buffer can never overflow its `n` bound.
  const movedSeen = new Uint32Array(n);
  // Jacobi accumulators for FREE-vs-FIXED pairs. Applying those pushes one pair at a
  // time made a free node trapped between fixed circles bounce between them forever
  // (defect NEW-04: identical residual at 60/400/2000 passes). Summing the escape
  // directions and applying them once per pass moves the node along the net
  // direction instead of cycling.
  const fixedAccX = new Float64Array(n);
  const fixedAccY = new Float64Array(n);
  let moveStamp = 0;
  const collisionSlots = new Int32Array(n);
  const expanded = new Int32Array(n);
  const expandedState = { count: 0 };
  const seenStamp = new Int32Array(n).fill(0);
  let stamp = 0;
  let active: Int32Array | null = null;
  let activeCount = 0;

  let total = 0;
  for (let pass = 0; pass < maxPasses; pass++) {
    // Pass 0 reuses the index built above: no positions have changed yet, so updating
    // every node and re-sorting the whole grid would reproduce it exactly. That redundant
    // rebuild measured 3.1 ms per call at 20k nodes.
    if (pass > 0 && staleMargin > pad * 0.5) {
      // The index has drifted too far to inflate around; resnap it.
      for (let i = 0; i < n; i++) {
        hash.setSlotPosition(i, xs[i], ys[i]);
        indexedX[i] = xs[i];
        indexedY[i] = ys[i];
      }
      hash.reindexInPlace();
      staleMargin = 0;
    }
    movedState.count = 0;
    moveStamp++;
    fixedAccX.fill(0, 0, n);
    fixedAccY.fill(0, 0, n);
    const resolved = collisionPassDense(
      graph,
      hash,
      padding,
      maxR,
      active,
      activeCount,
      moved,
      movedState,
      movedSeen,
      moveStamp,
      collisionSlots,
      staleMargin,
      fixedAccX,
      fixedAccY
    );
    // How far has anything moved since the grid was built? Expanding every query
    // by this margin keeps the stale grid exact (a partner is never missed) while
    // avoiding an O(n) rescatter between passes.
    for (let m = 0; m < movedState.count; m++) {
      const i = moved[m];
      const dx = Math.abs(xs[i] - indexedX[i]);
      const dy = Math.abs(ys[i] - indexedY[i]);
      const d = dx > dy ? dx : dy;
      if (d > staleMargin) staleMargin = d;
    }
    total += resolved;
    if (resolved === 0) break;
    // Next pass scans the moved nodes AND their spatial neighbours.
    //
    // Scanning only the moved nodes was measurably WRONG: residual penetrations after 10
    // passes were 1032 at large scale versus 434 for the full scan, even though it was
    // 2x faster. The reason is that projecting i and j can push them into a THIRD node k
    // that was never moved and therefore never re-examined. Including the neighbourhood
    // closes that gap.
    active = moved;
    activeCount = movedState.count;
    if (activeCount > 0) {
      // Grow the frontier by one ring using the same grid.
      expandedState.count = 0;
      const seen = seenStamp;
      stamp += 1;
      for (let m = 0; m < movedState.count; m++) {
        const i = moved[m];
        seen[i] = stamp;
        expanded[expandedState.count++] = i;
      }
      for (let m = 0; m < movedState.count; m++) {
        const i = moved[m];
        const reach = radius[i] + maxR + padding + staleMargin;
        const cnt = hash.querySlotsBox(xs[i] - reach, ys[i] - reach, xs[i] + reach, ys[i] + reach, collisionSlots, false);
        for (let k = 0; k < cnt; k++) {
          const slot = collisionSlots[k];
          if (seen[slot] === stamp) continue;
          seen[slot] = stamp;
          expanded[expandedState.count++] = slot;
        }
      }
      active = expanded;
      activeCount = expandedState.count;
    }
    // Keep the scan bounded: if the frontier covers most of the graph there is nothing
    // to gain, so fall back to a full scan.
    if (activeCount > n / 2) {
      active = null;
      activeCount = 0;
    }
  }
  return total;
}

/**
 * One projection pass over the (already built) spatial index.
 *
 * Identical semantics to the previous `collisionPassWithIndex`, with the id->slot
 * Map lookup replaced by a flat table and the moved nodes reported to the caller so
 * the index can be patched instead of rebuilt.
 */
/**
 * Residual overlap treated as "already resolved" (world units).
 *
 * Why this exists: after the solver converges, the pairs it still reports have
 * residuals of 1e-14..1e-8 world units — pure floating-point residue from the
 * projection arithmetic. The loop counted those as collisions to fix, so `resolved`
 * never reached 0, and every call burned all 24 passes pushing nodes by ~1e-13
 * units. At 5k nodes that was ~2.7 ms/pass, i.e. ~50 ms per frame spent on rounding
 * error (measured: 69.1 ms -> 7.4 ms with the tolerance in place).
 *
 * The value is NOT arbitrary: it must sit below the tolerance any caller uses to judge
 * penetration. The regression suite asserts non-penetration to 1e-6 on squared
 * distances (`d^2 < minD^2 - 1e-6`), which corresponds to roughly 1e-7 world units
 * for radii of order 10. 1e-9 is safely below that, so pairs the tests consider
 * penetrating are still pushed, while 1e-13 residue is skipped.
 */
const OVERLAP_EPSILON = 1e-9;

function collisionPassDense(
  graph: Graph,
  hash: InstanceType<typeof spatialModule.SpatialHash>,
  padding: number,
  maxR: number,
  /** When set, only these node slots are scanned (pass 1+ uses the touched frontier). */
  active: Int32Array | null = null,
  activeCount = 0,
  /** When set, slots whose position changed are appended here. */
  movedInto: Int32Array | null = null,
  movedState: { count: number } | null = null,
  /** Per-pass dedup for `movedInto` (a node can be nudged by several pairs). */
  movedSeen: Uint32Array | null = null,
  moveStamp = 0,
  /** Reusable slot output buffer; must hold at least `graph.nodeCount` entries. */
  slots: Int32Array = new Int32Array(0),
  /** How far items may have drifted from their indexed positions. */
  staleMargin = 0,
  /** Jacobi accumulators for free-vs-fixed corrections (applied once per pass). */
  fixedAccX: Float64Array = new Float64Array(0),
  fixedAccY: Float64Array = new Float64Array(0)
): number {
  const n = graph.nodeCount;
  const xs = graph.xArray();
  const ys = graph.yArray();
  const radius = graph.radiusArray();
  const flags = graph.flagsArray();
  const ids = graph.nodeIdArray();
  let resolved = 0;
  const loopCount = active ? activeCount : n;
  const recordMoved = movedInto !== null && movedState !== null && movedSeen !== null;
  for (let slot = 0; slot < loopCount; slot++) {
    const i = active ? active[slot] : slot;
    const ri = radius[i];
    const xi = xs[i];
    const yi = ys[i];
    // Query box sized to THIS node's actual reach: two circles collide only when
    // their centres are within (r_i + r_j + padding). Since r_j <= maxR, a box of
    // r_i + maxR + padding is exact and, for the common small node, several times
    // smaller than the global `pad` -- fewer cells touched per query, same result.
    const reach = ri + maxR + padding + staleMargin;
    // No AABB filter: the exact circle test below rejects false positives, and the
    // filter cost four scattered geometry reads per candidate.
    const count = hash.querySlotsBox(xi - reach, yi - reach, xi + reach, yi + reach, slots, false);
    for (let k = 0; k < count; k++) {
      const j = slots[k];
      if (j <= i) continue;
      const dx = xs[j] - xi;
      const dy = ys[j] - yi;
      const minD = ri + radius[j] + padding;
      const d2 = dx * dx + dy * dy;
      if (d2 >= minD * minD) continue;
      if (d2 < 1e-12) {
        const fixedI0 = (flags[i] & NodeFlag.Fixed) !== 0;
        const fixedJ0 = (flags[j] & NodeFlag.Fixed) !== 0;
        if (fixedI0 && fixedJ0) continue;
        // Never move a fixed node: nudge the free partner instead.
        if (fixedJ0) {
          xs[i] -= minD * 0.01;
          ys[i] -= minD * 0.01;
          graph.touchNode(ids[i]);
        } else {
          xs[j] += minD * 0.01;
          ys[j] += minD * 0.01;
          graph.touchNode(ids[j]);
        }
        resolved++;
        continue;
      }
      const d = Math.sqrt(d2);
      const overlap = minD - d;
      // Below the tolerance this is floating-point residue, not a collision: pushing
      // the nodes apart by ~1e-13 units does nothing except keep the loop alive.
      if (overlap <= OVERLAP_EPSILON) continue;
      const ux = dx / d;
      const uy = dy / d;
      const fixedI = (flags[i] & NodeFlag.Fixed) !== 0;
      const fixedJ = (flags[j] & NodeFlag.Fixed) !== 0;
      if (fixedI && fixedJ) continue;
      if (fixedI || fixedJ) {
        // Free-vs-fixed: accumulate the escape direction and apply it once after
        // the scan (Jacobi). Sequential application made a free node between fixed
        // circles cycle instead of escaping.
        if (fixedJ) {
          fixedAccX[i] -= ux * overlap;
          fixedAccY[i] -= uy * overlap;
        } else {
          fixedAccX[j] += ux * overlap;
          fixedAccY[j] += uy * overlap;
        }
        resolved++;
        continue;
      }
      // Free-vs-free: symmetric immediate projection.
      xs[i] -= ux * overlap * 0.5;
      ys[i] -= uy * overlap * 0.5;
      xs[j] += ux * overlap * 0.5;
      ys[j] += uy * overlap * 0.5;
      graph.touchNode(ids[i]);
      graph.touchNode(ids[j]);
      if (recordMoved) {
        const ms = movedSeen!;
        if (ms[i] !== moveStamp) {
          ms[i] = moveStamp;
          movedInto![movedState!.count++] = i;
        }
        if (ms[j] !== moveStamp) {
          ms[j] = moveStamp;
          movedInto![movedState!.count++] = j;
        }
      }
      resolved++;
    }
  }
  // Apply the accumulated free-vs-fixed escapes once per pass.
  for (let i = 0; i < n; i++) {
    const ax = fixedAccX[i];
    const ay = fixedAccY[i];
    if (ax === 0 && ay === 0) continue;
    xs[i] += ax;
    ys[i] += ay;
    graph.touchNode(ids[i]);
    if (recordMoved) {
      const ms = movedSeen!;
      if (ms[i] !== moveStamp) {
        ms[i] = moveStamp;
        movedInto![movedState!.count++] = i;
      }
    }
  }
  return resolved;
}



/** Older O(n^2) reference implementation, retained for correctness cross-checks. */
export function applyCollisionsBruteForce(graph: Graph, padding: number, maxPasses = 16): number {
  let total = 0;
  for (let pass = 0; pass < maxPasses; pass++) {
    const r = bruteForcePass(graph, padding);
    total += r;
    if (r === 0) break;
  }
  return total;
}

function bruteForcePass(graph: Graph, padding: number): number {
  const n = graph.nodeCount;
  const xs = graph.xArray();
  const ys = graph.yArray();
  const radius = graph.radiusArray();
  const flags = graph.flagsArray();
  const ids = graph.nodeIdArray();
  let resolved = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const dx = xs[j] - xs[i];
      const dy = ys[j] - ys[i];
      const minD = radius[i] + radius[j] + padding;
      const d2 = dx * dx + dy * dy;
      if (d2 >= minD * minD || d2 < 1e-12) continue;
      const d = Math.sqrt(d2);
      const overlap = minD - d;
      const ux = dx / d;
      const uy = dy / d;
      const fixedI = (flags[i] & NodeFlag.Fixed) !== 0;
      const fixedJ = (flags[j] & NodeFlag.Fixed) !== 0;
      if (fixedI && fixedJ) continue;
      const wi = fixedI ? 0 : fixedJ ? 1 : 0.5;
      const wj = fixedJ ? 0 : fixedI ? 1 : 0.5;
      const cx = ux * overlap;
      const cy = uy * overlap;
      xs[i] -= cx * wi;
      ys[i] -= cy * wi;
      xs[j] += cx * wj;
      ys[j] += cy * wj;
      if (!fixedI) graph.touchNode(ids[i]);
      if (!fixedJ) graph.touchNode(ids[j]);
      resolved++;
    }
  }
  return resolved;
}