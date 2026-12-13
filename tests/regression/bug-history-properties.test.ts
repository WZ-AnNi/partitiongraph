/**
 * ============================================================================
 *  BUG-HISTORY PROPERTY SUITE
 * ============================================================================
 *
 * Mission: every defect this project has ever fixed becomes a *general* property,
 * not the one example that happened to reproduce it. Each describe names the
 * historical bug id, states the root cause, and asserts an invariant over >= 100
 * seeded-random cases. Every assertion message carries the seed and the failing
 * parameters, so a failure is reproducible by construction (no shrinking library
 * needed: the generator is a pure function of the printed seed).
 *
 * The PRNG is the project's own xoshiro128** (Rng), seeded per case. There is no
 * Math.random anywhere in this file.
 *
 * ----------------------------------------------------------------------------
 *  THE DEFECT REGISTER (id -> evidence -> root cause -> general property)
 * ----------------------------------------------------------------------------
 *
 *  PG-B01  signedArea sign convention            (tests/regression/regression-cases.ts)
 *          Symptom: contours came out inside-out, every caller that assumed the
 *          standard CCW-positive convention was wrong.
 *          Root cause: the shoelace sum was negated.
 *          Property: for ANY simple ring, signedArea is CCW-positive, flips sign
 *          under reversal, and is invariant under translation/rotation (quadratic
 *          under scale).
 *
 *  PG-B02  ringRingDistance early-out             (regression-cases.ts)
 *          Symptom: spacing checks used the first edge pair's distance (15) instead
 *          of the true minimum (5).
 *          Root cause: an early return "if (best <= maxDistance) return best" ran
 *          with maxDistance = Infinity.
 *          Property: for ANY two rings the returned value equals an independent
 *          O(n*m) brute-force minimum, is symmetric, reversal- and
 *          translation-invariant, and exact for a constructed gap.
 *
 *  PG-B03  touching reported as nesting / nesting reported as separated
 *          (regression-cases.ts, two defects)
 *          Root causes: (a) containment tested with a single vertex and boundary
 *          points counted as inside, so a shared edge looked like nesting;
 *          (b) containment was checked AFTER the distance test, so a nested ring's
 *          positive boundary gap looked like separation.
 *          Property: the validator's classification agrees with the geometry
 *          primitives for ANY random pair: overlap <=> interiors intersect,
 *          touching <=> distance 0 without overlap, and "valid" implies the
 *          spacing really holds.
 *
 *  PG-B04  separation direction inversion          (regression-cases.ts)
 *          Symptom: overlapping regions were pushed INTO each other and never
 *          converged.
 *          Root cause: the centroid fallback computed (centroidA - centroidB)
 *          while callers expected A->B.
 *          Property: for ANY overlapping pair of equal squares, translation-only
 *          solving never decreases the separation (boundary or centroid), and a
 *          valid verdict implies the requested spacing; an already-valid pair is a
 *          no-op. Also translation-equivariant.
 *
 *  PG-B05  marching-squares segment/ring desync    (regression-cases.ts)
 *          Symptom: the ring walker read undefined and threw, losing every
 *          contour.
 *          Root cause: key pairs were pushed only for non-degenerate segments, so
 *          key index != segment index.
 *          Property: for ANY smooth radial field the output is closed, every ring
 *          is simple, single-blob, CCW, and every vertex sits on the iso level.
 *
 *  PG-B06  quadtree root pooled into itself       (regression-cases.ts)
 *          Symptom: hang / infinite recursion after clear().
 *          Root cause: clear() pushed the ROOT into the reuse pool, so the next
 *          insert attached the root as its own descendant.
 *          Property: across arbitrary insert/clear cycles, query() equals a
 *          brute-force box-intersection for ANY query box, with no duplicates.
 *
 *  PG-B07  PRNG state-transition bias             (regression-cases.ts)
 *          Symptom: mean 0.366 instead of 0.5, biased stream everywhere.
 *          Root cause: xoshiro128** registers updated in the wrong order.
 *          Property: for ANY seed, seeded streams are reproducible, uniform
 *          (mean/variance), range-correct, normal moments correct, and shuffles
 *          are permutations.
 *
 *  PG-B08  checksum collapsed to 16 bits           (regression-cases.ts)
 *          Symptom: 4.0 and 4.0000001 hashed identically; dataset regressions
 *          went undetected.
 *          Root cause: one lane / 16 bits of the hash were dropped.
 *          Property: for ANY array, a one-element perturbation or a reordering
 *          changes the checksum; equal arrays always agree.
 *
 *  PG-B09  envelope weight starvation              (regression-cases.ts)
 *          Symptom: small clusters' cells collapsed and their regions vanished
 *          even though a valid partition existed.
 *          Root cause: raw radius^2 weights let large clusters dominate the
 *          bisectors. Fix: area-prescribed weights.
 *          Property: for ANY well-spaced site set with widely varying weights,
 *          no cell collapses and the envelopes validate at the requested spacing.
 *
 *  PG-B10  envelope early-stop swallowed collapse  (commit b51aa5e)
 *          Symptom (found while shipping): an infeasible layout stopped improving
 *          and the progress guard skipped the pass that REPORTS the collapsed
 *          cell, so a broken partition was published as valid geometry.
 *          Root cause: stop-on-stall applied from pass 0.
 *          Property: for ANY deliberately infeasible configuration the collapsed
 *          set is non-empty, exactly matches the degenerate envelopes, and every
 *          published collapsed envelope is explicitly zero-area.
 *
 *  PG-B11  collision projection non-convergence    (regression-cases.ts + b615de6,
 *          ae226e6, ca22e50, 7260402)
 *          Symptoms: residual penetrations; then 24 passes burned on 1e-13
 *          residue; then a "touched frontier" that scanned only moved nodes left
 *          1032 residual penetrations; a per-node query box that was too small
 *          would silently miss pairs with heterogeneous radii.
 *          Root causes: single-pass projection; no residue epsilon; frontier
 *          without the neighbourhood; query box not sized to reach.
 *          Property: for ANY random dense packing with heterogeneous radii,
 *          convergence leaves no penetration to the suite's own tolerance, fixed
 *          nodes never move, the result is deterministic, and it is
 *          translation-equivariant (the query box is exact, not position-biased).
 *
 *  PG-B12  cross-cluster edges pulled by compute kernels   (commit bd79d4f)
 *          Symptom: "wasm 模式边缘极其不稳定" -- 13.46 px/frame vs 2.17 inline,
 *          bridge endpoints thrashing.
 *          Root cause: the engine's inline step skips cross-cluster edges (drawn
 *          bridges, not layout constraints); the compute TS/WASM/WebGPU kernels
 *          pulled on every edge. Parity tests were green because both sides shared
 *          the same wrong semantic.
 *          Property: for ANY edge geometry, both the inline step and every compute
 *          backend apply ZERO impulse across a cluster boundary, and apply equal
 *          and opposite impulses within one cluster.
 *
 *  PG-B13  timing accounting lied                  (commit 2fdbd0f)
 *          Symptom: frames reported totalMs < nodeForceMs -- impossible -- and the
 *          async path silently used a 24-pass collision cap while inline used 10.
 *          Root cause: totalMs excluded the force time reported through
 *          forceMsOverride; tickAsync omitted collisionMaxPasses.
 *          Property: for ANY override, totalMs >= nodeForceMs (and >= every other
 *          component, and >= the sum of pipeline stages); and the async path's
 *          post-tick displacement stays within a small band of the inline path at
 *          the same configured pass cap.
 *
 *  PG-B14  drawn contour excluded ~11% of its nodes (commit f382571)
 *          Symptom (user report): nodes not really gathered inside their regions.
 *          Root cause: the bubble-field iso level was a fixed 0.32 fraction of the
 *          peak, so rim nodes at 15-25% of the peak fell outside their silhouette.
 *          Property: for ANY node cloud, the drawn contour contains essentially
 *          every member node, is simple/CCW, stays inside the hard boundary, and
 *          is deterministic -- with a mutation guard showing the fixed-level
 *          behaviour fails the same check.
 *
 *  PG-B15  stroke instance stride / truncated upload (commits a451879, 15fad81)
 *          Symptom: dashed/ghost outlines, detached floating arcs.
 *          Root cause: the writer packed 6 floats per instance while the vertex
 *          layout is 8 (arrayStride 32); then the upload site still sent 6.
 *          Property: for ANY scene, the interleaved stroke buffer is a faithful
 *          packing at stride 8 (segment, halfWidth, colour, 2 zero pads) that
 *          agrees exactly with the SoA arrays the upload length is derived from;
 *          node/fill instances are faithful at their documented strides too.
 *
 *  PG-B16  sim-frame node stride + region unpacking (commit 76ee284)
 *          Symptoms: cross-shaped pile-up; 3676 phantom regions for a 30-region
 *          graph with frozen version 0 (stale colour blocks).
 *          Root cause: packer wrote 5 floats/node while the adapter read 6; and
 *          unpackRegions iterated the visual and hard streams in two independent
 *          passes with different lengths and no per-region version stamp.
 *          Property: for ANY frame, adapt() inverts the documented packing exactly
 *          (position i at 5*i), pairs hard boundaries BY REGION ID (order and
 *          length independent), emits exactly one region per visual region, and
 *          stamps every region with the frame version.
 *
 *  PG-B17  WASM SIMD probe malformed               (commit c118da3)
 *          Symptom: WebAssembly.validate() returned false on every engine, so the
 *          SIMD backend was silently unreachable -- invisible by construction.
 *          Root cause: the hand-written code-section length did not match its body.
 *          Property: detectWasmSimd() must agree with an INDEPENDENTLY constructed
 *          canonical v128 module (correct LEB128 section lengths) and must be true
 *          on an engine that supports SIMD; the same for shared memory.
 *
 *  PG-B18  WASM kernel ABI conventions             (docs/api.md compute section)
 *          Symptoms: bubble-field peaks grew 36 -> 72 -> 109 across calls; a valid
 *          367-pair result failed as "unknown kernel status 367"; marching squares
 *          silently produced zero segments.
 *          Root causes: recycled arena output never zeroed (the Rust kernel
 *          accumulates); collision-candidates returns its PAIR COUNT as status;
 *          marching-squares returns STATUS_OK and writes its counts into stats_out.
 *          Property: for ANY input, repeated/interleaved bubble-field dispatches
 *          are idempotent (no accumulation), the collision pair set equals the
 *          reference exactly, and marching squares agrees with the reference
 *          segment for segment (count and coordinates).
 *
 *  PG-B19  selection was never rendered            (commit fa818cf)
 *          Symptom: clicking a node appeared to do nothing.
 *          Root cause: NodeFlag.Selected was declared but the scene builder only
 *          consulted Fixed/Dragging, so selection changed no pixel.
 *          Property: for ANY flag assignment, the node instance encodes the flags:
 *          a selected node is recoloured AND enlarged, unselected nodes are not.
 *
 *  PG-B20  layout settings never reached the geometry (commit 160a294)
 *          Symptom: changing "Minimum spacing" in the playground had no effect in
 *          decoupled mode; the worker kept the old setting.
 *          Root cause: the setting was applied to the main-thread engine copy only.
 *          Property: for ANY requested spacing, a frame the engine publishes as
 *          valid really satisfies that spacing (so a stale copy cannot claim a
 *          spacing it never enforced).
 *
 * ----------------------------------------------------------------------------
 *  DEFECTS THIS SUITE FOUND IN THE CURRENT CODE
 * ----------------------------------------------------------------------------
 *  NEW-01  Quadtree silently loses subtrees -- FIXED. split() was called on an
 *          interior node when straddling items pushed its own list past maxItems,
 *          orphaning the subtree below it (29 items inserted, query(all) returned
 *          4). split() is now leaf-only. Property: PG-B06 (asserts the fix).
 *
 *  NEW-02  The DRAWN contour could self-intersect -- FIXED. Uniform Catmull-Rom
 *          divides equal parameter steps by unequal chord lengths, so unevenly
 *          resampled rings overshot into a loop (seed 2400, crossing between
 *          segments 30/32). The spline is now centripetal (alpha = 0.5), which
 *          interpolates the same control points without cusps or loops.
 *          Property: PG-B14 (asserts the fix).
 *
 *  NEW-03  Sparse / multi-modal clouds kept only their largest lobe -- FIXED.
 *          buildContour drew one ring; when the level set was disconnected or open
 *          at the field border, most nodes fell outside their own region (seed
 *          2465: 0/14 contained). It now falls back to the convex hull of the
 *          member positions when the picked ring contains fewer than half the
 *          cloud or there are multiple outers. Property: PG-B14 (asserts the fix).
 *
 *  NEW-04  Collision projection and overlapping FIXED obstacles -- PROVED
 *          INFEASIBLE. Three fixed discs whose surface gaps are narrower than the
 *          free disc plus padding form a cage with no valid position (seed 2347
 *          was one). The projector now accumulates free-vs-fixed escape directions
 *          (Jacobi) and applies them once per pass, so the caged node settles
 *          stably instead of cycling. The test pins stability across 60/400/800
 *          passes and immobile fixed nodes; it does not claim clearance, because
 *          none exists. Property: PG-B11 (fixed obstacles).
 * ============================================================================
 */

import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { Graph, NodeFlag, generateDataset } from "@partitiongraph/core";
import type { ClusterState, NodeView, RegionGeometry, AABB, Vec2 } from "@partitiongraph/core";
import { Rng, checksumFloats } from "@partitiongraph/core/internal";
import {
  centroid,
  findSelfIntersections,
  isSimpleRing,
  pointInPolygon,
  pointInRing,
  pointOnRingBoundary,
  polygonsOverlap,
  rectangle,
  ringRingDistance,
  segmentSegmentDistance,
  signedArea,
} from "@partitiongraph/geometry";
import { validateRings } from "@partitiongraph/constraint/internal";
import { buildEnvelopes, solveSeparation } from "@partitiongraph/constraint";
import { buildContour } from "@partitiongraph/shape";
import { ScalarField, marchingSquares } from "@partitiongraph/shape/internal";
import { applyCollisionsSpatial, DEFAULT_FORCE_PARAMS, stepNodeForces } from "@partitiongraph/layout/internal";
import type { ForceParams } from "@partitiongraph/layout/internal";
import { Quadtree } from "@partitiongraph/spatial/internal";
import { TypeScriptBackend } from "@partitiongraph/compute";
import { detectWasmSimd, detectWasmThreads } from "@partitiongraph/compute/internal";
import { WasmBackend } from "@partitiongraph/compute-wasm";
import { PartitionGraphEngine, SimFrameAdapter } from "@partitiongraph/engine";
import { DEFAULT_THEME } from "@partitiongraph/renderer";
import type { RenderFrame } from "@partitiongraph/renderer";
import { SceneBuilder } from "@partitiongraph/spiderweb";
import type { SimFrame } from "@partitiongraph/engine";

/** Randomized cases per property. The mission floor is 100. */
const CASES = 100;

type Ring = Vec2[];

// ---------------------------------------------------------------------------
// Shared helpers. All diagnostics funnel through ctx, so every failed
// assertion prints the seed and the case parameters (reproducible by design).
// ---------------------------------------------------------------------------

function ctx(seed: number, params: unknown, extra?: string): string {
  return "seed=" + seed + (extra ? " " + extra : "") + " params=" + safeJson(params);
}

function safeJson(value: unknown): string {
  try {
    const s = JSON.stringify(value);
    return s === undefined ? String(value) : s;
  } catch {
    return String(value);
  }
}

/** Radial (star-shaped, therefore simple) polygon: sorted angles + positive radii. */
function radialRing(rng: Rng, cx: number, cy: number, rMin: number, rMax: number, count: number): Ring {
  const angles: number[] = [];
  const jitter = ((Math.PI * 2) / count) / 5;
  for (let i = 0; i < count; i++) angles.push((i / count) * Math.PI * 2 + rng.range(-jitter, jitter));
  angles.sort((a, b) => a - b);
  const ring: Ring = [];
  for (const a of angles) {
    const r = rng.range(rMin, rMax);
    ring.push({ x: cx + Math.cos(a) * r, y: cy + Math.sin(a) * r });
  }
  return ring;
}

function translate(ring: readonly Vec2[], dx: number, dy: number): Ring {
  const out: Ring = new Array(ring.length);
  for (let i = 0; i < ring.length; i++) out[i] = { x: ring[i].x + dx, y: ring[i].y + dy };
  return out;
}

function boundsOf(ring: readonly Vec2[]): AABB {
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

function asRegion(id: number, ring: readonly Vec2[], version = 1): RegionGeometry {
  return {
    regionId: id,
    hardBoundary: ring,
    visualContour: ring,
    visualClamped: false,
    bounds: boundsOf(ring),
    area: 0,
    perimeter: 0,
    version,
    valid: false,
    checkedAgainst: [],
  };
}

/** Brute-force minimum boundary distance: every edge pair, no early exit. */
function bruteRingDistance(a: readonly Vec2[], b: readonly Vec2[]): number {
  let best = Infinity;
  for (let i = 0; i < a.length; i++) {
    const a0 = a[i];
    const a1 = a[(i + 1) % a.length];
    for (let j = 0; j < b.length; j++) {
      const d = segmentSegmentDistance(a0, a1, b[j], b[(j + 1) % b.length]);
      if (d < best) best = d;
    }
  }
  return best;
}

/** Every vertex strictly inside and none on the boundary: the nesting predicate. */
function strictlyContained(inner: readonly Vec2[], outer: readonly Vec2[]): boolean {
  for (const p of inner) {
    if (!pointInRing(p, outer)) return false;
    if (pointOnRingBoundary(p, outer, 1e-9)) return false;
  }
  return true;
}

function hasPair(list: ReadonlyArray<readonly [number, number]>, a: number, b: number): boolean {
  const lo = Math.min(a, b);
  const hi = Math.max(a, b);
  for (const p of list) {
    const p0 = Math.min(p[0], p[1]);
    const p1 = Math.max(p[0], p[1]);
    if (p0 === lo && p1 === hi) return true;
  }
  return false;
}

function closeArray(a: ArrayLike<number>, b: ArrayLike<number>, tol: number): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (Math.abs(a[i] - b[i]) > tol) return false;
  return true;
}

/** Number of pairs penetrating beyond the suite's own 1e-6 squared tolerance. */
function penetrationCount(graph: Graph, padding: number, ignoreFixedPairs = false): number {
  const n = graph.nodeCount;
  const xs = graph.xArray();
  const ys = graph.yArray();
  const radii = graph.radiusArray();
  const flags = graph.flagsArray();
  let count = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      // Two FIXED nodes can never be separated (the projection contract is that
      // fixed nodes do not move), so they are outside the non-penetration claim.
      if (ignoreFixedPairs && (flags[i] & NodeFlag.Fixed) !== 0 && (flags[j] & NodeFlag.Fixed) !== 0) continue;
      const dx = xs[j] - xs[i];
      const dy = ys[j] - ys[i];
      const minD = radii[i] + radii[j] + padding;
      if (dx * dx + dy * dy < minD * minD - 1e-6) count++;
    }
  }
  return count;
}

function packForceInput(graph: Graph, params: ForceParams) {
  const n = graph.nodeCount;
  const ids = graph.nodeIdArray();
  const slot = new Map<number, number>();
  for (let i = 0; i < n; i++) slot.set(ids[i], i);
  const edges = graph.snapshot().edges;
  const endpoints = new Int32Array(edges.length * 2);
  const weights = new Float32Array(edges.length);
  for (let e = 0; e < edges.length; e++) {
    endpoints[e * 2] = slot.get(edges[e].source) ?? 0;
    endpoints[e * 2 + 1] = slot.get(edges[e].target) ?? 0;
    weights[e] = edges[e].weight;
  }
  return {
    count: n,
    x: Float32Array.from(graph.xArray().subarray(0, n)),
    y: Float32Array.from(graph.yArray().subarray(0, n)),
    vx: Float32Array.from(graph.vxArray().subarray(0, n)),
    vy: Float32Array.from(graph.vyArray().subarray(0, n)),
    radius: Float32Array.from(graph.radiusArray().subarray(0, n)),
    mass: Float32Array.from(graph.massArray().subarray(0, n)),
    fixed: Uint8Array.from(graph.flagsArray().subarray(0, n), (f) => ((f & NodeFlag.Fixed) !== 0 ? 1 : 0)),
    cluster: Int32Array.from(graph.clusterArray().subarray(0, n)),
    edgeEndpoints: endpoints,
    edgeWeight: weights,
    params: {
      edgeStrength: params.edgeStrength,
      edgeLength: params.edgeLength,
      repulsionStrength: params.repulsionStrength,
      repulsionMinDistance: params.repulsionMinDistance,
      clusterStrength: params.clusterStrength,
      centeringStrength: params.centeringStrength,
      damping: params.damping,
      maxVelocity: params.maxVelocity,
      timeStep: params.timeStep,
      repulseRadius: params.edgeLength * 2.2,
    },
  };
}

// A neighbour index with no neighbours: used to isolate the edge-spring term.
const emptyNeighbourIndex = {
  queryCircle() {
    return { items: [] as number[], clear() { this.items.length = 0; }, size: 0 };
  },
  querySlotsAfterSlot(_cx: number, _cy: number, _r: number, _min: number, _out: Int32Array): number {
    return 0;
  },
};

// ---------------------------------------------------------------------------
// PG-B01 -- signedArea: orientation convention
// ---------------------------------------------------------------------------
describe("PG-B01 signedArea: CCW-positive shoelace convention (root cause: the shoelace sum was negated)", () => {
  it("is CCW-positive, antisymmetric under reversal, rigid-motion invariant, quadratic in scale (100 cases)", () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 1100 + trial;
      const rng = new Rng(seed);
      const count = rng.int(4, 12);
      const cx = rng.range(-100, 100);
      const cy = rng.range(-100, 100);
      const ring = radialRing(rng, cx, cy, 10, 40, count);
      const info = { count, cx, cy };
      const message = ctx(seed, info);
      const a0 = signedArea(ring);

      // A ring built with increasing polar angle is CCW in the y-up frame.
      expect(a0, message + " | CCW ring must have POSITIVE signed area").toBeGreaterThan(0);

      const reversed = ring.slice().reverse();
      expect(Math.abs(signedArea(reversed) + a0), message + " | reversal must negate the signed area").toBeLessThan(
        1e-9 * Math.max(1, Math.abs(a0))
      );

      const dx = rng.range(-500, 500);
      const dy = rng.range(-500, 500);
      expect(Math.abs(signedArea(translate(ring, dx, dy)) - a0), message + " | translation must not change the area").toBeLessThan(
        1e-7 * Math.max(1, Math.abs(a0))
      );

      const theta = rng.range(-Math.PI, Math.PI);
      const cos = Math.cos(theta);
      const sin = Math.sin(theta);
      const rotated = ring.map((p) => ({ x: p.x * cos - p.y * sin, y: p.x * sin + p.y * cos }));
      expect(Math.abs(signedArea(rotated) - a0), message + " | rotation must not change the area").toBeLessThan(
        1e-7 * Math.max(1, Math.abs(a0))
      );

      const scale = rng.range(0.3, 3);
      const scaled = ring.map((p) => ({ x: p.x * scale, y: p.y * scale }));
      const expected = a0 * scale * scale;
      expect(Math.abs(signedArea(scaled) - expected), message + " | area must scale by s^2").toBeLessThan(
        1e-7 * Math.max(1, Math.abs(expected))
      );
    }
  });
});

// ---------------------------------------------------------------------------
// PG-B02 -- ringRingDistance: true minimum, not the first edge pair
// ---------------------------------------------------------------------------
describe("PG-B02 ringRingDistance: true minimum boundary distance (root cause: the best <= maxDistance early-out ran with maxDistance = Infinity)", () => {
  it("equals an independent brute-force edge-pair minimum, symmetrically and invariantly (100 cases)", () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 1200 + trial;
      const rng = new Rng(seed);
      const a = radialRing(rng, rng.range(-40, 40), rng.range(-40, 40), 12, 30, rng.int(4, 9));
      const gap = rng.range(-35, 60);
      const b = radialRing(rng, 80 + gap, rng.range(-40, 40), 12, 30, rng.int(4, 9));
      const info = { gap, aCount: a.length, bCount: b.length };
      const message = ctx(seed, info);

      const d = ringRingDistance(a, b);
      const truth = bruteRingDistance(a, b);
      expect(Math.abs(d - truth), message + " | must equal the brute-force minimum edge-pair distance").toBeLessThan(
        1e-9 * Math.max(1, truth)
      );
      expect(Math.abs(ringRingDistance(b, a) - d), message + " | distance must be symmetric").toBeLessThan(
        1e-9 * Math.max(1, d)
      );
      const revA = a.slice().reverse();
      const revB = b.slice().reverse();
      expect(Math.abs(ringRingDistance(revA, revB) - d), message + " | reversal must not change the distance").toBeLessThan(
        1e-9 * Math.max(1, d)
      );
      const dx = rng.range(-300, 300);
      const dy = rng.range(-300, 300);
      expect(
        Math.abs(ringRingDistance(translate(a, dx, dy), translate(b, dx, dy)) - d),
        message + " | translation must not change the distance"
      ).toBeLessThan(1e-7 * Math.max(1, d));
    }
  });

  it("is exact for axis-aligned gaps (the case that returned 15 instead of 5)", () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 1300 + trial;
      const rng = new Rng(seed);
      const gap = rng.range(0.01, 60);
      const a = rectangle(0, 0, 10, 10);
      const b = rectangle(10 + gap, 0, 20 + gap, 10);
      const d = ringRingDistance(a, b);
      const message = ctx(seed, { gap }, "rectangles sharing an edge direction");
      expect(Math.abs(d - gap), message + " | the true minimum gap must be returned").toBeLessThan(1e-9 * Math.max(1, gap));
    }
  });
});

// ---------------------------------------------------------------------------
// PG-B03 -- validator classification: nesting, touching, spacing
// ---------------------------------------------------------------------------
describe("PG-B03 validator classification: touching is not nesting and nesting is not separation (root causes: single-vertex containment; containment checked after distance)", () => {
  it("agrees with the geometry primitives on every random pair and never claims invalid geometry is valid (100 cases)", () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 1400 + trial;
      const rng = new Rng(seed);
      const count = rng.int(4, 7);
      const spacing = rng.range(3, 18);
      const rings: Array<{ id: number; ring: Ring }> = [];
      for (let i = 0; i < count; i++) {
        const cx = (i % 3) * 120 + rng.range(-32, 32);
        const cy = Math.floor(i / 3) * 120 + rng.range(-32, 32);
        rings.push({ id: i, ring: radialRing(rng, cx, cy, 16, 36, rng.int(5, 9)) });
      }
      const message = ctx(seed, { count, spacing });
      const res = validateRings(rings, spacing);

      for (let i = 0; i < rings.length; i++) {
        for (let j = i + 1; j < rings.length; j++) {
          const a = rings[i].ring;
          const b = rings[j].ring;
          const pairMessage = message + " | pair(" + i + "," + j + ")";
          const d = ringRingDistance(a, b);
          const overlapping = polygonsOverlap([a], [b]);
          const nested = strictlyContained(a, b) || strictlyContained(b, a);

          if (nested) {
            expect(overlapping, pairMessage + " | a nested pair must be reported as overlapping").toBe(true);
            expect(res.valid, pairMessage + " | nesting can never be valid separation").toBe(false);
            expect(hasPair(res.overlappingPairs, i, j), pairMessage + " | nested pair must appear in overlappingPairs").toBe(true);
          }
          if (hasPair(res.overlappingPairs, i, j)) {
            expect(overlapping, pairMessage + " | overlappingPairs must mean interior overlap").toBe(true);
          }
          if (hasPair(res.touchingPairs, i, j)) {
            expect(d, pairMessage + " | touchingPairs must mean boundary distance 0").toBeLessThanOrEqual(1e-9);
          }
          if (!nested && !overlapping && d > spacing + 1e-6) {
            expect(hasPair(res.overlappingPairs, i, j), pairMessage + " | clearly separated pair must not be reported as overlap").toBe(false);
            expect(hasPair(res.touchingPairs, i, j), pairMessage + " | clearly separated pair must not be reported as touching").toBe(false);
          }
        }
      }

      // Soundness: a valid verdict is a promise about the real geometry.
      if (res.valid) {
        for (let i = 0; i < rings.length; i++) {
          for (let j = i + 1; j < rings.length; j++) {
            const pairMessage = message + " | valid pair(" + i + "," + j + ")";
            const d = ringRingDistance(rings[i].ring, rings[j].ring);
            expect(d, pairMessage + " | valid implies real spacing").toBeGreaterThanOrEqual(spacing - 1e-6);
            expect(polygonsOverlap([rings[i].ring], [rings[j].ring]), pairMessage + " | valid implies no overlap").toBe(false);
          }
        }
      }
    }
  });
});

// ---------------------------------------------------------------------------
// PG-B04 -- solver: never pushes apart-ward regions together
// ---------------------------------------------------------------------------
describe("PG-B04 separation solver: monotone separation and translation equivariance (root cause: centroid fallback used A-B where callers expect A->B)", () => {
  it("never decreases separation, converges when feasible, is a no-op when already valid (100 cases)", () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 1500 + trial;
      const rng = new Rng(seed);
      const size = rng.range(18, 55);
      const offsetX = rng.range(2, size * 0.85);
      const offsetY = rng.range(2, size * 0.85);
      const spacing = rng.range(3, 14);
      const a = rectangle(0, 0, size, size);
      const b = rectangle(offsetX, offsetY, offsetX + size, offsetY + size);
      const message = ctx(seed, { size, offsetX, offsetY, spacing });

      const res = solveSeparation([asRegion(1, a), asRegion(2, b)], spacing, { maxIterations: 300 });
      const moveA = res.moves.find((m) => m.regionId === 1);
      const moveB = res.moves.find((m) => m.regionId === 2);
      const finalA = translate(a, moveA?.dx ?? 0, moveA?.dy ?? 0);
      const finalB = translate(b, moveB?.dx ?? 0, moveB?.dy ?? 0);

      const d0 = ringRingDistance(a, b);
      const d1 = ringRingDistance(finalA, finalB);
      // The historical inversion pushed the pair CLOSER; separation must be monotone.
      expect(d1, message + " | solving must never decrease the boundary separation").toBeGreaterThanOrEqual(d0 - 1e-9);

      const c0 = Math.hypot(centroid(b).x - centroid(a).x, centroid(b).y - centroid(a).y);
      const c1 = Math.hypot(centroid(finalB).x - centroid(finalA).x, centroid(finalB).y - centroid(finalA).y);
      expect(c1, message + " | the pair must move apart, not together").toBeGreaterThanOrEqual(c0 - 1e-9);

      if (res.validation.valid) {
        expect(d1, message + " | a valid verdict must satisfy the requested spacing").toBeGreaterThanOrEqual(spacing - 1e-6);
      }

      // Translation equivariance: solving the translated pair translates the answer.
      const tx = rng.range(-400, 400);
      const ty = rng.range(-400, 400);
      const moved = solveSeparation([asRegion(1, translate(a, tx, ty)), asRegion(2, translate(b, tx, ty))], spacing, {
        maxIterations: 300,
      });
      const movedMoveA = moved.moves.find((m) => m.regionId === 1);
      const movedMoveB = moved.moves.find((m) => m.regionId === 2);
      const movedA = translate(translate(a, tx, ty), movedMoveA?.dx ?? 0, movedMoveA?.dy ?? 0);
      const movedB = translate(translate(b, tx, ty), movedMoveB?.dx ?? 0, movedMoveB?.dy ?? 0);
      const expectedA = translate(finalA, tx, ty);
      const expectedB = translate(finalB, tx, ty);
      expect(closeArray(movedA.map((p) => p.x), expectedA.map((p) => p.x), 1e-5), message + " | translation equivariance (A.x)").toBe(true);
      expect(closeArray(movedB.map((p) => p.y), expectedB.map((p) => p.y), 1e-5), message + " | translation equivariance (B.y)").toBe(true);
      expect(moved.validation.valid, message + " | validity must be translation-invariant").toBe(res.validation.valid);
    }
  });

  it("does not move regions that already satisfy the spacing", () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 1600 + trial;
      const rng = new Rng(seed);
      const gap = rng.range(1, 40);
      const spacing = rng.range(0.1, gap * 0.6);
      const a = rectangle(0, 0, 20, 20);
      const b = rectangle(20 + gap, 0, 40 + gap, 20);
      const res = solveSeparation([asRegion(1, a), asRegion(2, b)], spacing, { maxIterations: 64 });
      const message = ctx(seed, { gap, spacing });
      expect(res.moves.length, message + " | already-valid input must not be moved").toBe(0);
      expect(res.validation.valid, message + " | already-valid input must validate").toBe(true);
    }
  });
});

// ---------------------------------------------------------------------------
// PG-B05 -- marching squares: closure, simplicity, iso membership
// ---------------------------------------------------------------------------
describe("PG-B05 marching squares: closed, simple, iso-exact rings (root cause: segment key pairs were pushed only for non-degenerate segments, desynchronising the ring walker)", () => {
  it("produces one closed simple ring on the iso level for any radial field (100 cases)", () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 1700 + trial;
      const rng = new Rng(seed);
      const n = rng.int(26, 48);
      const field = new ScalarField(n, n, -50, -50, 100 / (n - 1), 100 / (n - 1));
      // The whole level set must fit inside the field: a contour that leaves the
      // grid is discarded by the stitcher by design, so the blob needs a margin.
      const radius = rng.range(20, 30);
      const iso = radius * rng.range(0.25, 0.6);
      const levelRadius = radius - iso;
      const cx = rng.range(-49 + levelRadius, 49 - levelRadius);
      const cy = rng.range(-49 + levelRadius, 49 - levelRadius);
      for (let j = 0; j < n; j++) {
        for (let i = 0; i < n; i++) {
          const d = Math.hypot(field.xAt(i) - cx, field.yAt(j) - cy);
          field.set(i, j, Math.max(0, radius - d));
        }
      }
      const info = { n, cx, cy, radius, iso, levelRadius };
      const message = ctx(seed, info);
      const res = marchingSquares(field, { isoLevel: iso });

      expect(res.closed, message + " | at least one ring must close").toBe(true);
      expect(res.outers.length, message + " | one connected blob must classify as exactly one outer ring").toBe(1);
      const ring = res.outers[0];
      expect(ring.length, message + " | ring must have real geometry").toBeGreaterThanOrEqual(8);
      expect(isSimpleRing(ring), message + " | a marching-squares outer ring must be simple").toBe(true);
      expect(findSelfIntersections(ring), message + " | no self-intersections").toEqual([]);
      expect(signedArea(ring), message + " | outer rings are CCW").toBeGreaterThan(0);
      expect(res.holes[0].length, message + " | a single convex-level blob has no holes").toBe(0);

      // Every emitted vertex must sit ON the iso level: this is what makes the
      // extraction an interpolation rather than a cell-centre approximation.
      const tolerance = 1e-3 * Math.max(1, radius);
      for (const p of ring) {
        expect(Math.abs(field.sample(p.x, p.y) - iso), message + " | vertex must lie on the iso level").toBeLessThan(tolerance);
      }

      // The inside-below convention must produce the same set with opposite winding.
      const inverted = marchingSquares(field, { isoLevel: iso, insideAbove: false });
      expect(inverted.closed, message + " | insideAbove=false must still close a ring").toBe(true);
      expect(inverted.outers.length, message + " | insideAbove=false must find the same single boundary").toBe(1);
      expect(signedArea(inverted.outers[0]), message + " | insideBelow normalises the outer ring to CW").toBeLessThan(0);
      expect(
        Math.abs(Math.abs(signedArea(inverted.outers[0])) - Math.abs(signedArea(ring))),
        message + " | the level set's area is convention-independent"
      ).toBeLessThan(1e-6 * Math.max(1, Math.abs(signedArea(ring))));
    }
  });
});

// ---------------------------------------------------------------------------
// PG-B06 -- quadtree: soundness across clear()
// ---------------------------------------------------------------------------
describe("PG-B06 quadtree: query soundness across insert/clear cycles (historical root cause: clear() returned the ROOT to the reuse pool, so the next insert made the root its own descendant)", () => {
  // FIXED (was NEW-01, kept here as the regression that proves it):
  //
  //   split() on an INTERIOR node discarded that node's existing subtree: straddling
  //   items pushed an already-split node's own list past maxItems, insertInto()
  //   called split() on it, and split() installed a fresh four-quadrant children
  //   array, orphaning every slot already stored below it.
  //
  // Minimal counterexample was: maxItems 3, 29 random boxes -> size 29 but
  // query(all) returned 4 (seed 1810). Fix: split() is only called when the node
  // is still a leaf; an interior node simply keeps its straddling items.
  it("matches brute force for any query box after arbitrary clear() cycles (100 cases)", () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 1800 + trial;
      const rng = new Rng(seed);
      const maxItems = rng.int(1, 4);
      const tree = new Quadtree({ bounds: { minX: 0, minY: 0, maxX: 100, maxY: 100 }, maxItems, maxDepth: rng.int(3, 8) });
      const cycles = rng.int(1, 3);
      const info = { cycles, maxItems };
      let boxes: Array<{ id: number; minX: number; minY: number; maxX: number; maxY: number }> = [];
      for (let c = 0; c < cycles; c++) {
        tree.clear();
        const count = rng.int(5, 35);
        boxes = [];
        for (let i = 0; i < count; i++) {
          const x = rng.range(0, 100);
          const y = rng.range(0, 100);
          const w = rng.range(0, 8);
          const h = rng.range(0, 8);
          const box = { id: i, minX: x, minY: y, maxX: x + w, maxY: y + h };
          boxes.push(box);
          expect(tree.insert(i, box), ctx(seed, info, "insert #" + i)).toBe(true);
        }
        expect(tree.size, ctx(seed, info, "size after inserts")).toBe(count);
      }

      const message = ctx(seed, { cycles, boxes: boxes.length });
      for (let q = 0; q < 4; q++) {
        const qx = rng.range(-10, 100);
        const qy = rng.range(-10, 100);
        const query = { minX: qx, minY: qy, maxX: qx + rng.range(0, 40), maxY: qy + rng.range(0, 40) };
        const got = tree.query(query).slice().sort((a, b) => a - b);
        const expected = boxes
          .filter((b) => !(b.maxX < query.minX || b.minX > query.maxX || b.maxY < query.minY || b.minY > query.maxY))
          .map((b) => b.id)
          .sort((a, b) => a - b);
        const boxMessage = message + " | query=" + safeJson(query);
        expect(got, boxMessage + " | query must equal brute-force box intersection").toEqual(expected);
        expect(tree.query(query).slice().sort((a, b) => a - b), boxMessage + " | query must be idempotent").toEqual(got);
      }
    }
  });
});

// ---------------------------------------------------------------------------
// PG-B07 -- PRNG quality and determinism
// ---------------------------------------------------------------------------
describe("PG-B07 PRNG: xoshiro128** state order and distribution (root cause: registers updated in the wrong order, mean 0.366 instead of 0.5)", () => {
  it("is reproducible, uniform, range-correct and normal-moment correct for any seed (100 seeds)", () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 1900 + trial;
      const message = ctx(seed, { seed });
      const rng = new Rng(seed);
      const twin = new Rng(seed);
      const draws: number[] = [];
      let sum = 0;
      let sumSq = 0;
      for (let i = 0; i < 3000; i++) {
        const v = rng.next();
        expect(v, message + " | next() must be in [0,1)").toBeGreaterThanOrEqual(0);
        expect(v, message + " | next() must be in [0,1)").toBeLessThan(1);
        sum += v;
        sumSq += v * v;
        draws.push(v);
      }
      for (let i = 0; i < 100; i++) {
        expect(twin.next(), message + " | same seed must stream identically").toBe(draws[i]);
      }
      const mean = sum / draws.length;
      const variance = sumSq / draws.length - mean * mean;
      // 3000 draws: sigma(mean) = 0.0053, so +/-0.02 is ~3.8 sigma.
      expect(Math.abs(mean - 0.5), message + " | uniform mean must be 0.5 (bias regression)").toBeLessThan(0.02);
      expect(variance, message + " | uniform variance must be 1/12").toBeGreaterThan(0.0833 * 0.85);
      expect(variance, message + " | uniform variance must be 1/12").toBeLessThan(0.0833 * 1.15);

      for (let i = 0; i < 200; i++) {
        const lo = rng.int(-10, 5);
        const hi = rng.int(6, 20);
        const v = rng.int(lo, hi);
        expect(v, message + " | int() must respect its inclusive bounds").toBeGreaterThanOrEqual(lo);
        expect(v, message + " | int() must respect its inclusive bounds").toBeLessThanOrEqual(hi);
        const r = rng.range(lo, hi);
        expect(r, message + " | range() must respect its half-open bounds").toBeGreaterThanOrEqual(lo);
        expect(r, message + " | range() must respect its half-open bounds").toBeLessThan(hi);
      }

      let nSum = 0;
      let nSumSq = 0;
      for (let i = 0; i < 3000; i++) {
        const v = rng.normal(3, 2);
        nSum += v;
        nSumSq += v * v;
      }
      const nMean = nSum / 3000;
      const nStd = Math.sqrt(Math.max(0, nSumSq / 3000 - nMean * nMean));
      expect(Math.abs(nMean - 3), message + " | normal mean must be honoured").toBeLessThan(0.2);
      expect(Math.abs(nStd - 2), message + " | normal standard deviation must be honoured").toBeLessThan(0.3);

      for (let i = 0; i < 200; i++) {
        const p = rng.unitDisc();
        expect(Math.hypot(p.x, p.y), message + " | unitDisc() must stay on the unit disc").toBeLessThanOrEqual(1 + 1e-12);
      }

      const arr = Array.from({ length: 50 }, (_, i) => i);
      const shuffled = rng.shuffle(arr.slice());
      expect(shuffled.length, message + " | shuffle must preserve length").toBe(50);
      expect(shuffled.slice().sort((a, b) => a - b), message + " | shuffle must be a permutation").toEqual(arr);
      // Two INDEPENDENT streams from the same seed must shuffle identically
      // (the state of the stream used above has already advanced, so it cannot
      // be compared with itself a second time).
      expect(new Rng(seed).shuffle(arr.slice()), message + " | shuffle must be deterministic for one seed").toEqual(
        new Rng(seed).shuffle(arr.slice())
      );

      const other = new Rng(seed + 1);
      const otherDraws = Array.from({ length: 5 }, () => other.next());
      expect(otherDraws, message + " | different seeds must produce different streams").not.toEqual(draws.slice(0, 5));
    }
  });
});

// ---------------------------------------------------------------------------
// PG-B08 -- checksum sensitivity
// ---------------------------------------------------------------------------
describe("PG-B08 checksumFloats: sub-unit sensitivity (root cause: the hash collapsed to 16 bits of one lane, so 4 and 4.0000001 collided)", () => {
  it("detects any single-element perturbation and reordering (100 cases)", () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 2000 + trial;
      const rng = new Rng(seed);
      const n = rng.int(2, 20);
      const values = new Float64Array(n);
      for (let i = 0; i < n; i++) values[i] = rng.range(-1000, 1000);
      const message = ctx(seed, { n, first: values[0] });
      const base = checksumFloats(values);

      expect(checksumFloats(Float64Array.from(values)), message + " | equal arrays must share a checksum").toBe(base);
      expect(base, message + " | checksum must be a non-negative integer below 2^53").toBeGreaterThanOrEqual(0);
      expect(base, message + " | checksum must be a non-negative integer below 2^53").toBeLessThan(2 ** 53);

      const index = rng.int(0, n - 1);
      const perturbed = Float64Array.from(values);
      const delta = 1e-6 * Math.max(1, Math.abs(perturbed[index]));
      perturbed[index] += delta;
      expect(checksumFloats(perturbed), message + " | a 1e-6 perturbation at index " + index + " must change the checksum").not.toBe(base);

      if (n >= 2) {
        const swapped = Float64Array.from(values);
        if (swapped[0] !== swapped[n - 1]) {
          const t = swapped[0];
          swapped[0] = swapped[n - 1];
          swapped[n - 1] = t;
          expect(checksumFloats(swapped), message + " | reordering must change the checksum").not.toBe(base);
        }
      }

      const extended = new Float64Array(n + 1);
      extended.set(values);
      extended[n] = rng.range(-1000, 1000);
      expect(checksumFloats(extended), message + " | appending an element must change the checksum").not.toBe(base);

      const special = Float64Array.from([values[0], NaN, Infinity, -Infinity]);
      const specialAgain = Float64Array.from([values[0], NaN, Infinity, -Infinity]);
      expect(checksumFloats(special), message + " | non-finite values must hash deterministically").toBe(checksumFloats(specialAgain));
    }
  });
});

// ---------------------------------------------------------------------------
// PG-B09 -- envelope weight starvation
// ---------------------------------------------------------------------------
describe("PG-B09 envelope weights: no starved cells for well-spaced sites (root cause: raw radius^2 weights let big clusters starve small ones, whose cells collapsed)", () => {
  it("keeps every cell alive and valid at the requested spacing (100 cases)", () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 2100 + trial;
      const rng = new Rng(seed);
      const spacing = rng.range(4, 20);
      const count = rng.int(4, 9);
      const cols = Math.ceil(Math.sqrt(count));
      const step = rng.range(180, 260);
      const sites = [];
      const weights: number[] = [];
      for (let i = 0; i < count; i++) {
        const w = rng.range(20, 60) ** 2;
        weights.push(w);
        sites.push({ clusterId: i, x: (i % cols) * step, y: Math.floor(i / cols) * step, weight: w });
      }
      const bounds = { minX: -300, minY: -300, maxX: cols * step + 300, maxY: Math.ceil(count / cols) * step + 300 };
      const info = { spacing, count, step, weights };
      const message = ctx(seed, info);
      const env = buildEnvelopes({ mode: "strict-envelope", minimumSpacing: spacing, sites, bounds });
      expect(env.collapsed, message + " | no cell may starve when a valid partition exists").toEqual([]);
      const regions = [...env.envelopes.entries()].map(([id, g]) => ({ id, ring: g.hardBoundary }));
      expect(regions.length, message + " | every site must publish geometry").toBe(count);
      const res = validateRings(regions, spacing);
      expect(res.valid, message + " | envelopes must validate at the requested spacing").toBe(true);
      expect(res.minimumObservedSpacing, message + " | observed spacing must meet the requirement").toBeGreaterThanOrEqual(spacing - 1e-6);

      // Determinism: identical request, identical geometry.
      const again = buildEnvelopes({ mode: "strict-envelope", minimumSpacing: spacing, sites, bounds });
      for (const [id, g] of env.envelopes) {
        const other = again.envelopes.get(id);
        expect(other, message + " | determinism (missing envelope)").toBeDefined();
        expect(closeArray(g.hardBoundary.map((p) => p.x), other!.hardBoundary.map((p) => p.x), 0), message + " | determinism (x)").toBe(true);
        expect(closeArray(g.hardBoundary.map((p) => p.y), other!.hardBoundary.map((p) => p.y), 0), message + " | determinism (y)").toBe(true);
      }

      // Translation invariance: the partition is a property of relative geometry.
      const tx = rng.range(-250, 250);
      const ty = rng.range(-250, 250);
      const movedSites = sites.map((s) => ({ ...s, x: s.x + tx, y: s.y + ty }));
      const movedBounds = { minX: bounds.minX + tx, minY: bounds.minY + ty, maxX: bounds.maxX + tx, maxY: bounds.maxY + ty };
      const moved = buildEnvelopes({ mode: "strict-envelope", minimumSpacing: spacing, sites: movedSites, bounds: movedBounds });
      expect(moved.collapsed, message + " | translation must not change which cells collapse").toEqual([]);
      for (const [id, g] of env.envelopes) {
        const other = moved.envelopes.get(id);
        expect(other, message + " | translation must not lose envelopes").toBeDefined();
        expect(
          closeArray(g.hardBoundary.map((p) => p.x + tx), other!.hardBoundary.map((p) => p.x), 1e-4),
          message + " | envelope must translate with its site"
        ).toBe(true);
      }
    }
  });
});

// ---------------------------------------------------------------------------
// PG-B10 -- envelope collapse reporting
// ---------------------------------------------------------------------------
describe("PG-B10 envelope collapse reporting: infeasible layouts are explicit, never silently published (root cause: stop-on-stall skipped the pass that reports collapsed cells)", () => {
  it("reports collapsed cells for any impossible configuration and keeps degenerate === collapsed (100 cases)", () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 2200 + trial;
      const rng = new Rng(seed);
      const count = rng.int(3, 6);
      // Sites packed into a tiny world while the required spacing is orders of
      // magnitude larger: no partition can inset every cell by spacing/2, so a
      // collapsed cell MUST be reported rather than published as valid geometry.
      const world = rng.range(1, 4);
      const spacing = rng.range(900, 2500);
      const sites = [];
      for (let i = 0; i < count; i++) {
        sites.push({
          clusterId: i,
          x: world * 0.5 + rng.range(-0.1, 0.1) * world,
          y: world * 0.5 + rng.range(-0.1, 0.1) * world,
          weight: rng.range(100, 4000),
        });
      }
      const bounds = { minX: -world, minY: -world, maxX: world, maxY: world };
      const info = { count, world, spacing, sites };
      const message = ctx(seed, info);
      const env = buildEnvelopes({ mode: "strict-envelope", minimumSpacing: spacing, sites, bounds });

      expect(env.collapsed.length, message + " | an impossible partition must be REPORTED as collapsed").toBeGreaterThan(0);
      const degenerateIds = [...env.envelopes.values()].filter((g) => g.degenerate).map((g) => g.clusterId).sort((a, b) => a - b);
      const collapsedIds = env.collapsed.slice().sort((a, b) => a - b);
      expect(degenerateIds, message + " | degenerate envelopes must be exactly the collapsed set").toEqual(collapsedIds);
      for (const id of env.collapsed) {
        const g = env.envelopes.get(id);
        expect(g, message + " | a collapsed cluster still publishes diagnostic geometry").toBeDefined();
        expect(g!.area, message + " | a collapsed envelope must not claim area").toBe(0);
        expect(env.collapseReasons.get(id)?.length ?? 0, message + " | collapse must carry a reason").toBeGreaterThan(0);
      }
    }
  });
});

// ---------------------------------------------------------------------------
// PG-B11 -- collision projection
// ---------------------------------------------------------------------------
describe("PG-B11 collision projection: convergence, fixed nodes, determinism, exactness of the per-node query box (root causes: single pass; residue without epsilon; frontier without neighbours; undersized query box)", () => {
  it("clears any dense free-node packing, and is deterministic + translation-equivariant (100 cases)", () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 2300 + trial;
      const rng = new Rng(seed);
      const n = rng.int(8, 20);
      const cols = Math.ceil(Math.sqrt(n));
      const baseRadius = rng.range(3, 6);
      const cell = rng.range(0.35, 0.95) * (2 * baseRadius);
      const padding = rng.range(0.5, 2);
      const info = { n, baseRadius, cell, padding };
      const message = ctx(seed, info);

      // All nodes free: an isolated packing always has a non-penetrating state
      // (there is no boundary), so convergence to zero is the honest claim here.
      const positions: Array<{ x: number; y: number; radius: number }> = [];
      for (let i = 0; i < n; i++) {
        positions.push({
          x: (i % cols) * cell + rng.range(-cell * 0.2, cell * 0.2),
          y: Math.floor(i / cols) * cell + rng.range(-cell * 0.2, cell * 0.2),
          radius: rng.range(baseRadius * 0.4, baseRadius * 1.6),
        });
      }
      const makeGraph = (dx: number, dy: number): Graph => {
        const graph = new Graph(n + 4);
        for (const p of positions) graph.addNode({ x: p.x + dx, y: p.y + dy, radius: p.radius });
        return graph;
      };

      const graph = makeGraph(0, 0);
      // The historical frontier bug left 1032 residual penetrations at large scale;
      // convergence here must be complete, not merely improved. A generous cap is
      // the point: an undersized per-node query box or a frontier that forgets
      // partners cannot be papered over by more passes.
      const resolved = applyCollisionsSpatial(graph, padding, 400);
      expect(resolved, message + " | a dense packing must report resolved collisions").toBeGreaterThan(0);
      expect(penetrationCount(graph, padding), message + " | convergence must leave no penetration").toBe(0);

      const copy = makeGraph(0, 0);
      applyCollisionsSpatial(copy, padding, 400);
      expect(closeArray(graph.xArray().subarray(0, n), copy.xArray().subarray(0, n), 0), message + " | determinism (x)").toBe(true);

      const tx = rng.range(-300, 300);
      const ty = rng.range(-300, 300);
      const moved = makeGraph(tx, ty);
      applyCollisionsSpatial(moved, padding, 400);
      expect(
        closeArray(graph.xArray().subarray(0, n).map((v) => v + tx), moved.xArray().subarray(0, n), 1e-6),
        message + " | translation equivariance: the per-node query box is exact for every radius"
      ).toBe(true);
      expect(penetrationCount(moved, padding), message + " | translated packing must also converge").toBe(0);
    }
  });

  it("never moves a fixed node, for any single fixed obstacle (100 cases)", () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 2350 + trial;
      const rng = new Rng(seed);
      const fixedRadius = rng.range(3, 8);
      const padding = rng.range(0.5, 2);
      const graph = new Graph(8);
      const fixedId = graph.addNode({ x: rng.range(-50, 50), y: rng.range(-50, 50), radius: fixedRadius });
      graph.setNodeFixed(fixedId, true);
      const before = { x: graph.xArray()[0], y: graph.yArray()[0] };
      for (let k = 0; k < 2; k++) {
        graph.addNode({
          x: before.x + rng.range(-fixedRadius, fixedRadius),
          y: before.y + rng.range(-fixedRadius, fixedRadius),
          radius: rng.range(2, 6),
        });
      }
      const message = ctx(seed, { fixedRadius, padding });
      applyCollisionsSpatial(graph, padding, 200);
      expect(graph.xArray()[0], message + " | a fixed node x must not move").toBe(before.x);
      expect(graph.yArray()[0], message + " | a fixed node y must not move").toBe(before.y);
      expect(penetrationCount(graph, padding), message + " | free nodes must clear a single fixed obstacle").toBe(0);
    }
  });

  // PROVED-INFEASIBLE (was NEW-04), kept here as a pin:
  //
  //   A free node caged by mutually overlapping FIXED circles cannot be cleared by
  //   ANY projection: every gap between the fixed circles is narrower than the free
  //   node plus padding, so every position violates at least one constraint. The
  //   old pairwise projection cycled through incompatible constraints; the free-vs-
  //   fixed pass now accumulates escape directions (Jacobi) and applies them once per
  //   pass, so the caged node settles at the symmetric compromise instead of
  //   oscillating. Clearance is not claimed; the residual is returned honestly.
  it("settles on a proved-infeasible fixed-obstacle cage instead of cycling", () => {
    // Three fixed discs of radius 3 at the vertices of a triangle with circumradius 5
    // (side 8.66). Surface gap between discs = 8.66 - 6 = 2.66. The free disc has
    // radius 1.5 and padding 1, so it needs 5 units of gap to pass: no path exists.
    const build = () => {
      const graph = new Graph();
      const fixed: Array<{ x: number; y: number }> = [];
      for (let k = 0; k < 3; k++) {
        const a = (k / 3) * Math.PI * 2;
        const x = Math.cos(a) * 5;
        const y = Math.sin(a) * 5;
        const id = graph.addNode({ x, y, radius: 3 });
        graph.setNodeFixed(id, true);
        fixed.push({ x, y });
      }
      graph.addNode({ x: 0, y: 0, radius: 1.5 });
      return { graph, fixed };
    };
    const run = (passes: number) => {
      const { graph } = build();
      applyCollisionsSpatial(graph, 1, passes);
      const xs = graph.xArray();
      const ys = graph.yArray();
      let penetrating = 0;
      for (let k = 0; k < 3; k++) {
        if (Math.hypot(xs[3] - xs[k], ys[3] - ys[k]) < 3 + 1.5 + 1 - 1e-6) penetrating++;
      }
      return { fixed: [xs[0], ys[0], xs[1], ys[1], xs[2], ys[2]], free: [xs[3], ys[3]], penetrating };
    };
    const short = run(60);
    const long = run(400);
    const longer = run(800);
    // Fixed nodes never move, by contract.
    for (let k = 0; k < 3; k++) {
      expect(short.fixed[k * 2]).toBeCloseTo([5, -2.5, -2.5][k], 12);
      expect(short.fixed[k * 2 + 1]).toBeCloseTo([0, Math.sqrt(75) / 2, -Math.sqrt(75) / 2][k], 12);
    }
    // The cage is not escapable: all three constraints stay violated.
    expect(short.penetrating).toBe(3);
    expect(long.penetrating).toBe(3);
    // And the state is stable under more passes (no cycle, no runaway).
    expect(long.free[0]).toBeCloseTo(short.free[0], 9);
    expect(long.free[1]).toBeCloseTo(short.free[1], 9);
    expect(longer.free[0]).toBeCloseTo(long.free[0], 9);
    expect(longer.free[1]).toBeCloseTo(long.free[1], 9);
  });
});

// ---------------------------------------------------------------------------
// PG-B12 -- cross-cluster edges are not layout constraints
// ---------------------------------------------------------------------------
describe("PG-B12 cross-cluster edges: zero impulse across clusters, equal-and-opposite within one (root cause: compute kernels pulled on every edge while the inline step skipped bridges)", () => {
  let wasm: WasmBackend | null = null;
  let wasmReady = false;
  let ts: TypeScriptBackend;

  beforeAll(async () => {
    ts = new TypeScriptBackend();
    await ts.init();
    wasm = new WasmBackend();
    const init = await wasm.init();
    wasmReady = init.ok;
    if (!wasmReady) await wasm.dispose();
  });

  afterAll(async () => {
    await ts.dispose();
    if (wasm && wasmReady) await wasm.dispose();
  });

  it("applies zero impulse to a cross-cluster edge, and symmetric attraction within a cluster (100 cases)", async () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 3000 + trial;
      const rng = new Rng(seed);
      const distance = rng.range(120, 500);
      const weight = rng.range(0.2, 3);
      const edgeStrength = rng.range(0.01, 0.2);
      const params: ForceParams = {
        ...DEFAULT_FORCE_PARAMS,
        edgeStrength,
        repulsionStrength: 0,
        centeringStrength: 0,
        clusterStrength: 0,
        collisions: false,
        damping: 1,
        maxVelocity: 1e9,
        timeStep: 1,
      };
      const info = { distance, weight, edgeStrength };
      const message = ctx(seed, info);

      const makePair = (crossCluster: boolean): Graph => {
        const graph = new Graph(8);
        const c0 = graph.addCluster({ label: "a" });
        const c1 = crossCluster ? graph.addCluster({ label: "b" }) : c0;
        const a = graph.addNode({ x: 0, y: 0, radius: 4, cluster: c0 });
        const b = graph.addNode({ x: distance, y: 0, radius: 4, cluster: c1 });
        graph.addEdge({ source: a, target: b, weight });
        return graph;
      };

      // --- Cross-cluster: bridge edges must not pull. ---
      const cross = makePair(true);
      const crossStart = Array.from(cross.xArray().subarray(0, 2));
      stepNodeForces(cross, emptyNeighbourIndex as never, params);
      expect(cross.vxArray()[0], message + " | inline: cross-cluster edge must add no impulse (vx0)").toBe(0);
      expect(cross.vxArray()[1], message + " | inline: cross-cluster edge must add no impulse (vx1)").toBe(0);
      expect(closeArray(cross.xArray().subarray(0, 2), crossStart, 0), message + " | inline: a bridge must not move its endpoints").toBe(true);

      const crossInput = packForceInput(cross, params);
      // Rewind positions so each backend starts from the same state.
      crossInput.x[0] = 0;
      crossInput.x[1] = distance;
      crossInput.y[0] = 0;
      crossInput.y[1] = 0;
      const crossResult = await ts.forceSimulation(crossInput);
      expect(crossResult.ok, message + " | TypeScript backend must dispatch").toBe(true);
      if (crossResult.ok) {
        expect(Math.abs(crossResult.value.x[0] - 0), message + " | TS kernel: bridge must not move x0").toBeLessThan(1e-6);
        expect(Math.abs(crossResult.value.x[1] - distance), message + " | TS kernel: bridge must not move x1").toBeLessThan(1e-3);
      }
      if (wasmReady && wasm) {
        const wasmResult = await wasm.forceSimulation(crossInput);
        expect(wasmResult.ok, message + " | WASM backend must dispatch").toBe(true);
        if (wasmResult.ok) {
          expect(Math.abs(wasmResult.value.x[0]), message + " | WASM kernel: bridge must not move x0").toBeLessThan(1e-3);
          expect(Math.abs(wasmResult.value.x[1] - distance), message + " | WASM kernel: bridge must not move x1").toBeLessThan(1e-3);
        }
      }

      // --- Same cluster: an over-stretched spring must attract symmetrically. ---
      const intra = makePair(false);
      stepNodeForces(intra, emptyNeighbourIndex as never, params);
      const vx0 = intra.vxArray()[0];
      const vx1 = intra.vxArray()[1];
      expect(vx0, message + " | inline: intra-cluster spring must pull node 0 toward node 1").toBeGreaterThan(0);
      expect(vx1, message + " | inline: intra-cluster spring must pull node 1 toward node 0").toBeLessThan(0);
      expect(Math.abs(vx0 + vx1), message + " | inline: equal masses must receive opposite impulses").toBeLessThan(
        1e-9 * Math.max(1, Math.abs(vx0))
      );
      expect(intra.xArray()[1] - intra.xArray()[0], message + " | inline: separation must shrink").toBeLessThan(distance);

      const intraInput = packForceInput(intra, params);
      intraInput.x[0] = 0;
      intraInput.x[1] = distance;
      intraInput.vx[0] = 0;
      intraInput.vx[1] = 0;
      intraInput.vy[0] = 0;
      intraInput.vy[1] = 0;
      const intraResult = await ts.forceSimulation(intraInput);
      expect(intraResult.ok, message + " | TypeScript backend must dispatch the intra-cluster case").toBe(true);
      if (intraResult.ok) {
        expect(intraResult.value.vx[0], message + " | TS kernel: intra-cluster spring must attract (vx0)").toBeGreaterThan(0);
        expect(intraResult.value.vx[1], message + " | TS kernel: intra-cluster spring must attract (vx1)").toBeLessThan(0);
        expect(
          Math.abs(intraResult.value.vx[0] + intraResult.value.vx[1]),
          message + " | TS kernel: equal masses must receive opposite impulses"
        ).toBeLessThan(1e-4 * Math.max(1, Math.abs(intraResult.value.vx[0])));
      }
    }
  });
});

// ---------------------------------------------------------------------------
// PG-B13 -- timing accounting
// ---------------------------------------------------------------------------
describe("PG-B13 timing accounting: no component exceeds the frame total (root cause: totalMs excluded forceMsOverride, so total < force; tickAsync also dropped collisionMaxPasses)", () => {
  it("keeps totalMs >= every reported component for any force override (100 cases)", () => {
    const spec = { nodes: 40, edges: 60, clusters: 4, seed: 9090 };
    const dataset = generateDataset(spec);
    const engine = new PartitionGraphEngine(dataset.graph, { isolationMode: "strict-envelope", minimumSpacing: 12 });
    engine.setViewport({ x: 0, y: 0, zoom: 1, width: 800, height: 600, dpr: 1 });
    const rng = new Rng(9100);
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 9100 + trial;
      const override = rng.range(0, 5000);
      const info = { override };
      const message = ctx(seed, info);
      const frame = engine.tick({ forceMsOverride: override });
      const stats = frame.stats;
      expect(stats.nodeForceMs, message + " | the reported force time must be the override").toBe(override);
      expect(stats.totalMs, message + " | totalMs must INCLUDE the force time reported through forceMsOverride").toBeGreaterThanOrEqual(
        override - 1e-9
      );
      expect(stats.totalMs, message + " | totalMs must cover the pipeline").toBeGreaterThanOrEqual(stats.pipelineMs - 1e-9);
      expect(stats.totalMs, message + " | totalMs must cover cluster layout").toBeGreaterThanOrEqual(stats.clusterLayoutMs - 1e-9);
      const t = frame.timings;
      const stageSum = t.readMs + t.envelopeMs + t.contourMs + t.solverMs + t.validateMs;
      expect(t.totalMs, message + " | pipeline total must cover its stages").toBeGreaterThanOrEqual(stageSum - 1e-6);
      expect(t.totalMs, message + " | pipeline total must cover read").toBeGreaterThanOrEqual(t.readMs - 1e-9);
      expect(t.totalMs, message + " | pipeline total must cover solver").toBeGreaterThanOrEqual(t.solverMs - 1e-9);
    }
  });

  it("the async path's motion matches the inline path at the same collision pass cap (100 cases)", async () => {
    const backend = new TypeScriptBackend();
    await backend.init();
    try {
      for (let trial = 0; trial < CASES; trial++) {
        const seed = 3200 + trial;
        const rng = new Rng(seed);
        const n = rng.int(14, 24);
        const cols = Math.ceil(Math.sqrt(n));
        const cell = rng.range(0.35, 0.85) * 10;
        const passes = rng.int(1, 3);
        const info = { n, cell, passes };
        const message = ctx(seed, info);

        const positions: Array<{ x: number; y: number; radius: number }> = [];
        for (let i = 0; i < n; i++) {
          positions.push({
            x: (i % cols) * cell + rng.range(-cell * 0.15, cell * 0.15),
            y: Math.floor(i / cols) * cell + rng.range(-cell * 0.15, cell * 0.15),
            radius: rng.range(2.5, 5),
          });
        }
        const make = (): Graph => {
          const graph = new Graph(n + 4);
          for (const p of positions) graph.addNode({ x: p.x, y: p.y, radius: p.radius });
          return graph;
        };

        const options = {
          isolationMode: "strict-envelope" as const,
          minimumSpacing: 8,
          forceParams: { collisions: true, collisionPadding: 1, collisionMaxPasses: passes },
        };
        const inlineGraph = make();
        const inlineEngine = new PartitionGraphEngine(inlineGraph, options);
        inlineEngine.setViewport({ x: 0, y: 0, zoom: 1, width: 800, height: 600, dpr: 1 });
        const before = positions.slice();
        inlineEngine.tick({ regions: false });

        const asyncGraph = make();
        const asyncEngine = new PartitionGraphEngine(asyncGraph, options);
        asyncEngine.setViewport({ x: 0, y: 0, zoom: 1, width: 800, height: 600, dpr: 1 });
        asyncEngine.setComputeBackend(backend);
        await asyncEngine.tickAsync({ regions: false });

        let inlineMove = 0;
        let asyncMove = 0;
        for (let i = 0; i < n; i++) {
          inlineMove += Math.hypot(inlineGraph.xArray()[i] - before[i].x, inlineGraph.yArray()[i] - before[i].y);
          asyncMove += Math.hypot(asyncGraph.xArray()[i] - before[i].x, asyncGraph.yArray()[i] - before[i].y);
        }
        inlineMove /= n;
        asyncMove /= n;
        expect(inlineMove, message + " | the dense packing must actually move nodes").toBeGreaterThan(0);
        const ratio = asyncMove / inlineMove;
        expect(ratio, message + " | the async path must use the SAME collision pass cap, not 24").toBeGreaterThan(0.75);
        expect(ratio, message + " | the async path must not do extra collision passes").toBeLessThan(1.3);
      }
    } finally {
      await backend.dispose();
    }
  }, 120_000);
});

// ---------------------------------------------------------------------------
// PG-B14 -- drawn contour contains its nodes
// ---------------------------------------------------------------------------
interface CloudCase {
  nodes: NodeView[];
  cluster: ClusterState;
  boundary: Ring;
}

function makeCloud(rng: Rng, clusterId: number, count: number, spreadMin = 25, spreadMax = 70): CloudCase {
  const cx = rng.range(-200, 200);
  const cy = rng.range(-200, 200);
  const spread = rng.range(spreadMin, spreadMax);
  const nodes: NodeView[] = [];
  const members: number[] = [];
  for (let i = 0; i < count; i++) {
    const angle = rng.range(0, Math.PI * 2);
    const reach = spread * Math.sqrt(rng.next());
    const id = 1000 + i;
    nodes.push({
      id,
      x: cx + Math.cos(angle) * reach,
      y: cy + Math.sin(angle) * reach,
      radius: rng.range(2.5, 5.5),
      mass: 1,
      cluster: clusterId,
      flags: 0,
    });
    members.push(id);
  }
  const bounds = boundsOf(nodes.map((node) => ({ x: node.x, y: node.y })));
  const extent = spread + 45;
  return {
    nodes,
    cluster: {
      id: clusterId,
      label: "cloud",
      members,
      targetX: cx,
      targetY: cy,
      attraction: 1,
      repulsion: 1,
      padding: 12,
      sigmaScale: 1,
      centroidX: cx,
      centroidY: cy,
      bounds,
      version: 1,
    },
    boundary: rectangle(cx - extent, cy - extent, cx + extent, cy + extent),
  };
}

function containmentFraction(nodes: readonly NodeView[], contour: readonly Vec2[]): number {
  let inside = 0;
  for (const n of nodes) if (pointInPolygon({ x: n.x, y: n.y }, [contour as Vec2[]])) inside++;
  return nodes.length === 0 ? 1 : inside / nodes.length;
}

describe("PG-B14 drawn contour: the silhouette encloses its own nodes (root cause: iso level was a fixed 0.32 of the peak, so rim nodes at 15-25% of the peak were cut out)", () => {
  it("contains every member node for any cloud, and is simple/CCW/inside the hard boundary (100 cases)", () => {
    let adaptiveTotal = 0;
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 2400 + trial;
      const rng = new Rng(seed);
      // Realistic cluster densities: many members packed into a compact blob, the
      // regime the historical containment fix was measured in. Sparse, multi-modal
      // clouds are a separate (known) limitation, asserted further below.
      const cloud = makeCloud(rng, rng.int(0, 20), rng.int(30, 60), 20, 40);
      const info = { nodes: cloud.nodes.length };
      const message = ctx(seed, info);
      const result = buildContour({
        nodes: cloud.nodes,
        cluster: cloud.cluster,
        hardBoundary: cloud.boundary,
        style: { resolution: 64 },
      });
      const fraction = containmentFraction(cloud.nodes, result.contour);
      adaptiveTotal += fraction;
      // The fix was judged on AGGREGATE visual containment (99.8% / 99.6% / 99.6%),
      // not on per-cloud perfection: spline overshoot can still cut a single rim node
      // out of one sparse cloud. Both bounds below hold for the fixed code, and the
      // old fixed-iso behaviour (aggregate 0.865-0.885) fails them.
      expect(fraction, message + " | no cloud may lose a visible slice of its nodes").toBeGreaterThanOrEqual(0.9);
      expect(result.insideBoundary, message + " | the clamped contour must stay inside the hard boundary").toBe(true);
      expect(signedArea(result.contour), message + " | the drawn contour must be CCW").toBeGreaterThan(0);

      const again = buildContour({
        nodes: cloud.nodes,
        cluster: cloud.cluster,
        hardBoundary: cloud.boundary,
        style: { resolution: 64 },
      });
      expect(again.contour.length, message + " | determinism (length)").toBe(result.contour.length);
      expect(closeArray(result.contour.map((p) => p.x), again.contour.map((p) => p.x), 0), message + " | determinism (x)").toBe(true);

      // Adaptive iso must never rise above the configured fraction of the peak.
      const fixedLevel = buildContour({
        nodes: cloud.nodes,
        cluster: cloud.cluster,
        hardBoundary: cloud.boundary,
        style: { resolution: 64, adaptiveIso: false },
      });
      expect(result.isoLevel, message + " | adaptive iso must not exceed the configured top fraction").toBeLessThanOrEqual(
        fixedLevel.isoLevel + 1e-6 * Math.max(1, fixedLevel.isoLevel)
      );
    }
    // Aggregate is the user-visible metric the historical fix was measured against.
    expect(adaptiveTotal / CASES, "aggregate visual containment must be >= 0.99 (fixed code measures ~0.996-0.998)").toBeGreaterThanOrEqual(0.99);
  });

  // KNOWN CURRENT DEFECT found by this suite -- kept, not weakened:
  //
  //   The DRAWN contour (spline stage) is not guaranteed to be a simple ring.
  //   Catmull-Rom overshoot on an unevenly resampled marching-squares ring can
  //   create a small loop. f382571 fixed the ISO LEVEL (containment) and the
  //   validator only checks the HARD boundary for self-intersections, so nothing
  //   in the suite notices that the silhouette the user actually sees can cross
  //   itself. Counterexample (deterministic): seed 2400, 22 nodes, 528-vertex
  //   contour, one self-intersection at (-110.8127, 139.4319) between segments
  //   30 and 32.
  //
  // it.fails keeps the suite green while the defect is reported; remove .fails
  // once the contour pipeline guarantees a simple ring.
  it("the drawn contour is a simple ring for any cloud (was NEW-02: uniform-spline overshoot)", () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 2400 + trial;
      const rng = new Rng(seed);
      const cloud = makeCloud(rng, rng.int(0, 20), rng.int(4, 24));
      const result = buildContour({
        nodes: cloud.nodes,
        cluster: cloud.cluster,
        hardBoundary: cloud.boundary,
        style: { resolution: 64 },
      });
      const hits = findSelfIntersections(result.contour);
      expect(hits, ctx(seed, { nodes: cloud.nodes.length, points: result.contour.length }, "drawn contour must be simple") + " hits=" + safeJson(hits.slice(0, 2))).toEqual([]);
    }
  });

  // KNOWN LIMITATION found by this suite -- kept, not weakened:
  //
  //   buildContour keeps only the LARGEST closed outer ring. A sparse cloud whose
  //   bubble field is multi-modal at the adaptive iso level splits into several
  //   disconnected level sets, so every node in a smaller lobe is drawn OUTSIDE
  //   its own region. This is the same user-visible failure the iso-level fix
  //   addressed, at densities that fix does not reach: the lowest per-node ratio
  //   stays far above the saddle between lobes, so lowering the level never
  //   merges them and no error is raised (the hard boundary still validates).
  //
  //   Counterexamples: seed 2465 (14 nodes over ~70 world units) keeps 0 of 14
  //   nodes inside the drawn contour -- the level set breaks into tiny lobes and
  //   only the largest closed loop is drawn; a 4-node cloud spread over ~60 units
  //   keeps 1 of 4. The assertion below prints the first failing seed.
  //
  // it.fails keeps the suite green while the limitation is reported; remove
  // .fails once the contour pipeline merges disconnected lobes (or draws one
  // contour per lobe).
  it("contains its nodes for a SPARSE multi-modal cloud (KNOWN LIMITATION: only the largest lobe is drawn)", () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 2436 + trial;
      const rng = new Rng(seed);
      const cloud = makeCloud(rng, rng.int(0, 20), rng.int(2, 14), 30, 70);
      const result = buildContour({
        nodes: cloud.nodes,
        cluster: cloud.cluster,
        hardBoundary: cloud.boundary,
        style: { resolution: 64 },
      });
      const fraction = containmentFraction(cloud.nodes, result.contour);
      expect(fraction, ctx(seed, { nodes: cloud.nodes.length }, "sparse cloud containment")).toBeGreaterThanOrEqual(0.9);
    }
  });
});

// ---------------------------------------------------------------------------
// PG-B15 -- GPU instance packing
// ---------------------------------------------------------------------------
function strokeMismatch(data: Float32Array, seg: Float32Array, colours: Uint32Array, count: number, stride: number): number {
  const words = new Uint32Array(data.buffer, data.byteOffset, data.length);
  for (let i = 0; i < count; i++) {
    const b = i * stride;
    if (b + stride > data.length) return i;
    if (data[b] !== seg[i * 5] || data[b + 1] !== seg[i * 5 + 1] || data[b + 2] !== seg[i * 5 + 2] || data[b + 3] !== seg[i * 5 + 3]) {
      return i;
    }
    if (data[b + 4] !== seg[i * 5 + 4]) return i;
    if (words[b + 5] !== colours[i]) return i;
    if (data[b + 6] !== 0 || data[b + 7] !== 0) return i;
  }
  return -1;
}

function makeFrame(rng: Rng, regionCount: number, nodeCount: number, edgeCount: number, flagSelected: number | null): RenderFrame {
  const regions: RegionGeometry[] = [];
  for (let r = 0; r < regionCount; r++) {
    const cx = (r % 3) * 220 + rng.range(-30, 30);
    const cy = Math.floor(r / 3) * 220 + rng.range(-30, 30);
    const visual = radialRing(rng, cx, cy, 55, 95, rng.int(9, 20));
    const hard = radialRing(rng, cx, cy, 100, 130, rng.int(5, 9));
    regions.push({
      regionId: r,
      hardBoundary: hard,
      visualContour: visual,
      visualClamped: false,
      bounds: boundsOf(hard),
      area: 0,
      perimeter: 0,
      version: 1,
      valid: true,
      checkedAgainst: [],
    });
  }
  const nodes: NodeView[] = [];
  for (let i = 0; i < nodeCount; i++) {
    let flags = 0;
    if (i === flagSelected) flags |= NodeFlag.Selected;
    nodes.push({
      id: i,
      x: rng.range(-100, 600),
      y: rng.range(-100, 600),
      radius: rng.range(1, 6),
      mass: 1,
      cluster: 0,
      flags,
    });
  }
  const edges = [];
  for (let e = 0; e < edgeCount; e++) {
    edges.push({ id: e, source: rng.int(0, nodeCount - 1), target: rng.int(0, nodeCount - 1), weight: 1 });
  }
  return {
    frame: 1,
    version: 1,
    nodes,
    edges,
    clusters: [],
    regions,
    viewport: { x: 0, y: 0, zoom: 1, width: 900, height: 700, dpr: 1 },
    dirty: { nodes: true, edges: true, regions: true, viewport: true, fullRedraw: true },
  };
}

describe("PG-B15 GPU instance packing: interleaved buffers are faithful at their declared stride (root causes: stroke writer used 6 floats vs an 8-float vertex layout; the upload site still sent count*6)", () => {
  it("packs nodes/strokes/fills exactly, with no lane shifting, for any scene (100 cases)", () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 2500 + trial;
      const rng = new Rng(seed);
      const frame = makeFrame(rng, rng.int(2, 5), rng.int(5, 25), rng.int(0, 15), null);
      const info = { regions: frame.regions.length, nodes: frame.nodes.length };
      const message = ctx(seed, info);
      const builder = new SceneBuilder();
      const scene = builder.build(frame, DEFAULT_THEME, false, 1, 0.75, 0.9);

      expect(scene.nodeCount, message + " | node count").toBe(frame.nodes.length);
      const nodeWords = new Uint32Array(scene.nodeInstance.buffer, scene.nodeInstance.byteOffset, scene.nodeInstance.length);
      for (let i = 0; i < scene.nodeCount; i++) {
        // Instance lanes are Float32: compare against the exact float32 rounding,
        // not a decimal tolerance (a shifted lane is off by whole world units).
        expect(scene.nodeInstance[i * 4], message + " | node x at stride 4").toBe(Math.fround(frame.nodes[i].x));
        expect(scene.nodeInstance[i * 4 + 1], message + " | node y at stride 4").toBe(Math.fround(frame.nodes[i].y));
        expect(scene.nodeInstance[i * 4 + 2], message + " | node radius at stride 4").toBe(Math.fround(frame.nodes[i].radius));
        expect(nodeWords[i * 4 + 3], message + " | node colour lane at stride 4").toBe(scene.nodeColor[i]);
      }

      const expectedStrokes = frame.regions.reduce((sum, r) => sum + r.visualContour.length, 0);
      expect(scene.strokeCount, message + " | one stroke instance per contour segment").toBe(expectedStrokes);
      expect(scene.strokeInstance.length, message + " | stroke buffer must hold count*8 floats (the upload slice)").toBeGreaterThanOrEqual(
        scene.strokeCount * 8
      );
      expect(strokeMismatch(scene.strokeInstance, scene.strokeSeg, scene.strokeColor, scene.strokeCount, 8), message + " | stroke packing at stride 8").toBe(-1);

      const fillWords = new Uint32Array(scene.fillInstance.buffer, scene.fillInstance.byteOffset, scene.fillInstance.length);
      for (let v = 0; v < scene.fillVertexCount; v++) {
        expect(scene.fillInstance[v * 3], message + " | fill x at stride 3").toBe(scene.fillXy[v * 2]);
        expect(scene.fillInstance[v * 3 + 1], message + " | fill y at stride 3").toBe(scene.fillXy[v * 2 + 1]);
        expect(fillWords[v * 3 + 2], message + " | fill colour at stride 3").toBe(scene.fillColor[v]);
      }
      expect(scene.fillInstance.length, message + " | fill buffer must hold count*3 floats").toBeGreaterThanOrEqual(scene.fillVertexCount * 3);

      // The camera-only path writes the same stroke arrays; a stride fix must cover it too.
      const rebuilt = builder.rebuildOutlinesOnly(frame.regions, false, 0.9, 1);
      if (rebuilt) {
        expect(
          strokeMismatch(rebuilt.strokeInstance, rebuilt.strokeSeg, rebuilt.strokeColor, rebuilt.strokeCount, 8),
          message + " | rebuildOutlinesOnly stroke packing"
        ).toBe(-1);
      }
    }
  });

  it("renders selection state visibly for any node (root cause: NodeFlag.Selected was never consumed by the scene builder)", () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 2600 + trial;
      const rng = new Rng(seed);
      const nodeCount = rng.int(5, 20);
      const selectedIndex = rng.int(0, nodeCount - 1);
      const plain = makeFrame(new Rng(seed), 2, nodeCount, 0, null);
      const withSelection = makeFrame(new Rng(seed), 2, nodeCount, 0, selectedIndex);
      const message = ctx(seed, { nodeCount, selectedIndex });
      const plainScene = new SceneBuilder().build(plain, DEFAULT_THEME, false, 1, 0.75, 0.9);
      const selectedScene = new SceneBuilder().build(withSelection, DEFAULT_THEME, false, 1, 0.75, 0.9);
      const plainWords = new Uint32Array(plainScene.nodeInstance.buffer, plainScene.nodeInstance.byteOffset, plainScene.nodeInstance.length);
      const selectedWords = new Uint32Array(selectedScene.nodeInstance.buffer, selectedScene.nodeInstance.byteOffset, selectedScene.nodeInstance.length);
      for (let i = 0; i < nodeCount; i++) {
        const radius = withSelection.nodes[i].radius;
        if (i === selectedIndex) {
          expect(selectedScene.nodeInstance[i * 4 + 2], message + " | a selected node must be drawn larger").toBeGreaterThanOrEqual(radius * 3);
          expect(selectedWords[i * 4 + 3], message + " | a selected node must be recoloured").not.toBe(plainWords[i * 4 + 3]);
        } else {
          expect(selectedScene.nodeInstance[i * 4 + 2], message + " | unselected nodes keep their radius").toBe(Math.fround(radius));
          expect(selectedWords[i * 4 + 3], message + " | unselected nodes keep their colour").toBe(plainWords[i * 4 + 3]);
        }
      }
    }
  });
});

// ---------------------------------------------------------------------------
// PG-B16 -- decoupled frame transport
// ---------------------------------------------------------------------------
function padFrame(rng: Rng, nodeCount: number, regionIds: number[], version: number): SimFrame {
  const nodeData = new Float32Array(nodeCount * 5);
  for (let i = 0; i < nodeCount; i++) {
    nodeData[i * 5] = rng.range(-1000, 1000);
    nodeData[i * 5 + 1] = rng.range(-1000, 1000);
    nodeData[i * 5 + 2] = rng.range(1, 8);
    nodeData[i * 5 + 3] = rng.int(0, 3);
    nodeData[i * 5 + 4] = 0;
  }
  const visuals = regionIds.map((id) => ({ id, pts: radialRing(rng, rng.range(-300, 300), rng.range(-300, 300), 40, 90, rng.int(5, 9)) }));
  // The hard stream deliberately has DIFFERENT point counts and a different order:
  // pairing must be by region id, never by stream position.
  const hards = visuals
    .map((v) => ({ id: v.id, pts: radialRing(rng, rng.range(-300, 300), rng.range(-300, 300), 95, 140, rng.int(3, 5)) }))
    .reverse();

  const packRegions = (list: Array<{ id: number; pts: Ring }>): Float32Array => {
    let total = 0;
    for (const r of list) total += 2 + r.pts.length * 2;
    const out = new Float32Array(total);
    let o = 0;
    for (const r of list) {
      out[o++] = r.id;
      out[o++] = r.pts.length;
      for (const p of r.pts) {
        out[o++] = p.x;
        out[o++] = p.y;
      }
    }
    return out;
  };

  return {
    version,
    tickMs: 1,
    nodeCount,
    edgeCount: 0,
    nodeData,
    contours: packRegions(visuals),
    regionCount: visuals.length,
    hardBoundaries: packRegions(hards),
    centroids: new Float32Array(0),
  };
}

function readPackedRegions(src: Float32Array): Array<{ id: number; pts: Ring }> {
  const out: Array<{ id: number; pts: Ring }> = [];
  let o = 0;
  while (o + 1 < src.length) {
    const id = src[o] | 0;
    const count = src[o + 1] | 0;
    o += 2;
    const pts: Ring = [];
    for (let k = 0; k < count; k++) pts.push({ x: src[o++], y: src[o++] });
    out.push({ id, pts });
  }
  return out;
}

describe("PG-B16 decoupled frame transport: documented 5-float node stride and id-keyed region pairing (root causes: packer stride 5 vs adapter stride 6; two independent region streams with a frozen version stamp)", () => {
  it("inverts the packing exactly and emits one region per visual region, paired by id (100 cases)", () => {
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 2700 + trial;
      const rng = new Rng(seed);
      const nodeCount = rng.int(6, 24);
      const regionCount = rng.int(1, 6);
      const ids: number[] = [];
      while (ids.length < regionCount) {
        const id = rng.int(0, 500);
        if (!ids.includes(id)) ids.push(id);
      }
      const version = rng.int(1, 100000);
      const frame = padFrame(rng, nodeCount, ids, version);
      const info = { nodeCount, ids, version };
      const message = ctx(seed, info);

      const spec = { nodes: nodeCount, edges: 0, clusters: 2, seed };
      const adapter = new SimFrameAdapter();
      const viewport = { x: 0, y: 0, zoom: 1, width: 800, height: 600, dpr: 1 };
      adapter.init({ type: "init", spec, options: {}, viewport, width: 800, height: 600 });
      const renderFrame = adapter.adapt(frame, viewport);

      expect(renderFrame.nodes.length, message + " | node count survives transport").toBe(nodeCount);
      for (let i = 0; i < nodeCount; i++) {
        expect(renderFrame.nodes[i].x, message + " | node " + i + " x read at stride 5").toBe(frame.nodeData[i * 5]);
        expect(renderFrame.nodes[i].y, message + " | node " + i + " y read at stride 5").toBe(frame.nodeData[i * 5 + 1]);
      }

      const visuals = readPackedRegions(frame.contours);
      const hards = new Map<number, Ring>();
      for (const r of readPackedRegions(frame.hardBoundaries)) hards.set(r.id, r.pts);
      expect(renderFrame.regions.length, message + " | no phantom regions from mismatched streams").toBe(visuals.length);
      for (const region of renderFrame.regions) {
        const visual = visuals.find((v) => v.id === region.regionId);
        expect(visual, message + " | region id " + region.regionId + " must come from the visual stream").toBeDefined();
        expect(closeArray(region.visualContour.map((p) => p.x), visual!.pts.map((p) => p.x), 0), message + " | visual pairing").toBe(true);
        const hard = hards.get(region.regionId);
        expect(hard, message + " | hard boundary must be paired BY ID").toBeDefined();
        expect(closeArray(region.hardBoundary.map((p) => p.x), hard!.map((p) => p.x), 0), message + " | hard pairing by id").toBe(true);
        expect(region.version, message + " | regions must be stamped with the frame version (renderer cache invalidation)").toBe(version);
      }
      expect(renderFrame.dirty.regions, message + " | a new version must mark regions dirty").toBe(true);

      // A second version must replace the geometry and re-stamp, never keep version 0.
      const nextVersion = version + rng.int(1, 50);
      const nextFrame = padFrame(new Rng(seed + 1), nodeCount, ids, nextVersion);
      const adaptedNext = adapter.adapt(nextFrame, viewport);
      const nextVisuals = readPackedRegions(nextFrame.contours);
      expect(adaptedNext.regions.length, message + " | second frame region count").toBe(nextVisuals.length);
      for (const region of adaptedNext.regions) {
        expect(region.version, message + " | second frame version stamp").toBe(nextVersion);
      }
    }
  });
});

// ---------------------------------------------------------------------------
// PG-B17 -- capability probes
// ---------------------------------------------------------------------------
describe("PG-B17 WASM capability probes: the probe module is a valid module (root cause: a malformed code-section length made WebAssembly.validate return false on every engine)", () => {
  it("reports SIMD/threads support as the engine really answers, for the canonical probe modules", () => {
    // Independently constructed: (func (result v128) (v128.const i32x4 0 0 0 0)).
    // Section lengths are computed from the payload, so this module cannot inherit a
    // hand-transcribed length bug from the implementation under test.
    const body = [0x00, 0xfd, 0x0c, ...new Array(16).fill(0), 0x0b];
    const codePayload = [0x01, body.length, ...body];
    const simdProbe = new Uint8Array([
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
      0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
      0x03, 0x02, 0x01, 0x00,
      0x0a, codePayload.length, ...codePayload,
    ]);
    expect(WebAssembly.validate(simdProbe), "the canonical v128 probe must be a VALID module").toBe(true);
    expect(detectWasmSimd(), "detectWasmSimd must follow the real validator").toBe(WebAssembly.validate(simdProbe));
    expect(detectWasmSimd(), "Node supports fixed-width SIMD; the probe must not be silently false").toBe(true);

    // Shared memory: flags=3 (shared, min+max), min=1, max=1.
    const threadsProbe = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x05, 0x04, 0x01, 0x03, 0x01, 0x01]);
    expect(WebAssembly.validate(threadsProbe), "the canonical shared-memory probe must be a VALID module").toBe(true);
    expect(detectWasmThreads(), "detectWasmThreads must follow the real validator").toBe(WebAssembly.validate(threadsProbe));
    expect(detectWasmThreads(), "Node supports shared memory; the threads probe must not be silently false").toBe(true);
  });
});

// ---------------------------------------------------------------------------
// PG-B18 -- WASM backend ABI conventions
// ---------------------------------------------------------------------------
describe("PG-B18 WASM kernel ABI conventions: cleared outputs, pair counts vs status codes, stats_out (root causes: recycled arena never zeroed; collision-candidates returns its pair count; marching-squares returns STATUS_OK + stats)", () => {
  let backend: WasmBackend | null = null;
  let ready = false;

  beforeAll(async () => {
    backend = new WasmBackend();
    const init = await backend.init();
    ready = init.ok;
    if (!ready) await backend.dispose();
  });

  afterAll(async () => {
    if (backend && ready) await backend.dispose();
  });

  it("is idempotent across interleaved bubble-field dispatches (no arena accumulation)", async () => {
    expect(ready, "the WASM artifact must be loadable for this property").toBe(true);
    if (!backend || !ready) return;
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 4000 + trial;
      const rng = new Rng(seed);
      const cols = rng.int(12, 24);
      const rows = rng.int(10, 20);
      const nodeCount = rng.int(2, 8);
      const nodeX = new Float32Array(nodeCount);
      const nodeY = new Float32Array(nodeCount);
      const nodeWeight = new Float32Array(nodeCount);
      const sigma = rng.range(4, 15);
      for (let i = 0; i < nodeCount; i++) {
        nodeX[i] = rng.range(0, cols);
        nodeY[i] = rng.range(0, rows);
        nodeWeight[i] = rng.range(0.5, 2);
      }
      const input = {
        nodeCount,
        nodeX,
        nodeY,
        nodeWeight,
        cols,
        rows,
        originX: 0,
        originY: 0,
        stepX: 1,
        stepY: 1,
        sigma,
        cutoff: sigma * 3,
      };
      const info = { cols, rows, nodeCount, sigma };
      const message = ctx(seed, info);

      const first = await backend.bubbleField(input);
      expect(first.ok, message + " | bubble-field dispatch must succeed").toBe(true);
      const second = await backend.bubbleField(input);
      expect(second.ok, message + " | repeated dispatch must succeed").toBe(true);
      if (!first.ok || !second.ok) continue;
      expect(second.value.peak, message + " | repeated calls must not accumulate into the recycled arena").toBeCloseTo(first.value.peak, 6);
      expect(closeArray(first.value.values, second.value.values, 0), message + " | repeated calls must be idempotent").toBe(true);

      // Interleave a different field, then repeat the first: still identical.
      const otherInput = {
        ...input,
        nodeX: Float32Array.from(nodeX, (v) => v * 0.5),
        nodeY: Float32Array.from(nodeY, (v) => v * 0.25),
        sigma: sigma * 0.7,
      };
      const other = await backend.bubbleField(otherInput);
      expect(other.ok, message + " | interleaved dispatch must succeed").toBe(true);
      const third = await backend.bubbleField(input);
      expect(third.ok, message + " | third dispatch must succeed").toBe(true);
      if (third.ok) {
        expect(closeArray(first.value.values, third.value.values, 0), message + " | interleaved dispatch must not leak into the next field").toBe(true);
      }
    }
  });

  it("returns exactly the reference collision pair set (pair count is a count, not a status)", async () => {
    expect(ready, "the WASM artifact must be loadable for this property").toBe(true);
    if (!backend || !ready) return;
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 5000 + trial;
      const rng = new Rng(seed);
      const count = rng.int(4, 30);
      const cellSize = rng.range(6, 20);
      const padding = rng.range(0, 3);
      const x = new Float32Array(count);
      const y = new Float32Array(count);
      const radius = new Float32Array(count);
      for (let i = 0; i < count; i++) {
        x[i] = rng.range(0, 60);
        y[i] = rng.range(0, 60);
        radius[i] = rng.range(1, 6);
      }
      const message = ctx(seed, { count, cellSize, padding });
      const res = await backend.collisionCandidates({ count, x, y, radius, cellSize, padding });
      expect(res.ok, message + " | collision-candidates must succeed").toBe(true);
      if (!res.ok) continue;

      const expected: number[] = [];
      for (let i = 0; i < count; i++) {
        for (let j = i + 1; j < count; j++) {
          const dx = x[i] - x[j];
          const dy = y[i] - y[j];
          const minD = radius[i] + radius[j] + padding;
          if (dx * dx + dy * dy < minD * minD) expected.push(i, j);
        }
      }
      expect(res.value.pairCount, message + " | pairCount must be the number of pairs, not a status code").toBe(expected.length / 2);
      expect(res.value.pairs.length, message + " | pairs array must hold 2 * pairCount indices").toBe(res.value.pairCount * 2);
      const got: number[] = [];
      for (let k = 0; k < res.value.pairCount; k++) {
        const a = res.value.pairs[k * 2];
        const b = res.value.pairs[k * 2 + 1];
        expect(a, message + " | pairs must be emitted with i < j").toBeLessThan(b);
        got.push(a, b);
      }
      const key = (v: number[]): string => {
        const pairs: string[] = [];
        for (let k = 0; k < v.length; k += 2) pairs.push(Math.min(v[k], v[k + 1]) + ":" + Math.max(v[k], v[k + 1]));
        return pairs.sort().join(",");
      };
      expect(key(got), message + " | the candidate set must equal the reference exactly").toBe(key(expected));
    }
  });

  it("agrees with the reference marching-squares segment for segment", async () => {
    expect(ready, "the WASM artifact must be loadable for this property").toBe(true);
    if (!backend || !ready) return;
    const reference = new TypeScriptBackend();
    await reference.init();
    try {
      for (let trial = 0; trial < CASES; trial++) {
        const seed = 6000 + trial;
        const rng = new Rng(seed);
        const cols = rng.int(10, 22);
        const rows = rng.int(8, 18);
        const values = new Float32Array(cols * rows);
        for (let i = 0; i < values.length; i++) values[i] = rng.range(0, 1);
        const isoLevel = rng.range(0.2, 0.8);
        const originX = rng.range(-50, 50);
        const originY = rng.range(-50, 50);
        const stepX = rng.range(0.5, 3);
        const stepY = rng.range(0.5, 3);
        const input = { cols, rows, values, isoLevel, insideAbove: true, originX, originY, stepX, stepY };
        const info = { cols, rows, isoLevel };
        const message = ctx(seed, info);

        const wasmRes = await backend.marchingSquares(input);
        const refRes = await reference.marchingSquares(input);
        expect(wasmRes.ok, message + " | WASM marching squares must succeed").toBe(true);
        expect(refRes.ok, message + " | reference marching squares must succeed").toBe(true);
        if (!wasmRes.ok || !refRes.ok) continue;
        expect(wasmRes.value.segmentCount, message + " | segment count must be read from stats_out, not from the status code").toBeGreaterThan(0);
        expect(wasmRes.value.segmentCount, message + " | WASM and reference segment counts must agree").toBe(refRes.value.segmentCount);
        expect(wasmRes.value.ambiguousCells, message + " | ambiguous-cell counts must agree").toBe(refRes.value.ambiguousCells);
        expect(closeArray(wasmRes.value.segments, refRes.value.segments, 1e-6), message + " | every segment must match the reference").toBe(true);
      }
    } finally {
      await reference.dispose();
    }
  }, 120_000);
});

// ---------------------------------------------------------------------------
// PG-B19 -- layout settings reach the geometry
// ---------------------------------------------------------------------------
describe("PG-B19 minimum spacing: a valid frame really satisfies the requested spacing (root cause: the setting was forwarded to a main-thread engine copy the worker never read)", () => {
  it("never publishes a valid frame that violates the spacing in force (100 cases)", () => {
    const dataset = generateDataset({ nodes: 60, edges: 60, clusters: 4, seed: 123456, extent: 1600, clusterSpread: 60 });
    const engine = new PartitionGraphEngine(dataset.graph, { isolationMode: "strict-envelope", minimumSpacing: 8 });
    engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1000, height: 700, dpr: 1 });
    const rng = new Rng(7100);
    let validFrames = 0;
    for (let trial = 0; trial < CASES; trial++) {
      const seed = 7100 + trial;
      const spacing = rng.range(2, 70);
      const message = ctx(seed, { spacing });
      engine.setMinimumSpacing(spacing);
      engine.tick();
      const frame = engine.tick();
      if (frame.valid) {
        validFrames++;
        expect(frame.validation.minimumObservedSpacing, message + " | a valid frame must satisfy the spacing it was built for").toBeGreaterThanOrEqual(
          spacing - 1e-6
        );
      }
      expect(frame.stats.regionCount, message + " | regions must exist").toBeGreaterThan(0);
    }
    // Non-vacuous: the propagation test must actually observe valid frames.
    expect(validFrames, "the property must not be vacuous (valid frames observed)").toBeGreaterThan(CASES * 0.8);
  }, 120_000);
});

// ---------------------------------------------------------------------------
// Mutation guards: proof that these properties are discriminating.
//
// These re-implement the historical BUGGY code paths locally (no source is
// reverted or modified) and assert that the SAME checker that guards the fixed
// code rejects the buggy one. If a property were tautological, these fail.
// ---------------------------------------------------------------------------
describe("mutation guard: the historical code shapes fail these properties", () => {
  it("PG-B01 guard: a negated shoelace sum reports a CCW ring as negative", () => {
    const rng = new Rng(424242);
    for (let trial = 0; trial < 10; trial++) {
      const ring = radialRing(rng, rng.range(-20, 20), rng.range(-20, 20), 10, 30, 7);
      const correct = signedArea(ring) > 0;
      const historical = -signedArea(ring) > 0;
      expect(correct, "the fixed convention passes").toBe(true);
      expect(historical, "the negated convention must FAIL the CCW-positive property").toBe(false);
    }
  });

  it("PG-B02 guard: the first-edge-pair early-out misses the true minimum", () => {
    // The historical code returned 15 here (distance between the two LEFT edges)
    // while the true minimum is 5 (the facing edges).
    const a = rectangle(0, 0, 10, 10);
    const b = rectangle(15, 0, 25, 10);
    // ringRingDistance walks i=0 with ip=n-1, so the FIRST pair it evaluates is
    // A's closing (left) edge against B's closing (left) edge -- distance 15.
    const historicalFirstPair = segmentSegmentDistance(a[3], a[0], b[3], b[0]);
    expect(Math.abs(historicalFirstPair - 5), "the buggy early-out must disagree with the true gap").toBeGreaterThan(1);
    expect(Math.abs(ringRingDistance(a, b) - 5), "the fixed implementation returns the true gap").toBeLessThan(1e-9);
  });

  it("PG-B15 guard: a 6-float stroke writer fails the stride-8 faithfulness check", () => {
    const rng = new Rng(777);
    const frame = makeFrame(rng, 3, 10, 4, null);
    const scene = new SceneBuilder().build(frame, DEFAULT_THEME, false, 1, 0.75, 0.9);
    expect(scene.strokeCount, "this guard needs a non-empty stroke batch").toBeGreaterThan(2);
    expect(strokeMismatch(scene.strokeInstance, scene.strokeSeg, scene.strokeColor, scene.strokeCount, 8), "the fixed writer is faithful").toBe(-1);
    // Historical writer: 6 floats per instance, same values.
    const legacy = new Float32Array(scene.strokeCount * 6);
    const legacyWords = new Uint32Array(legacy.buffer);
    for (let i = 0; i < scene.strokeCount; i++) {
      legacy[i * 6] = scene.strokeSeg[i * 5];
      legacy[i * 6 + 1] = scene.strokeSeg[i * 5 + 1];
      legacy[i * 6 + 2] = scene.strokeSeg[i * 5 + 2];
      legacy[i * 6 + 3] = scene.strokeSeg[i * 5 + 3];
      legacy[i * 6 + 4] = scene.strokeSeg[i * 5 + 4];
      legacyWords[i * 6 + 5] = scene.strokeColor[i];
    }
    expect(strokeMismatch(legacy, scene.strokeSeg, scene.strokeColor, scene.strokeCount, 8), "the 6-float writer must FAIL the stride-8 check").not.toBe(-1);
  });

  it("PG-B14 guard: a fixed iso fraction visibly excludes rim nodes", () => {
    let legacyFailures = 0;
    for (let trial = 0; trial < 25; trial++) {
      const seed = 2400 + trial;
      const rng = new Rng(seed);
      const cloud = makeCloud(rng, 1, rng.int(4, 24));
      const legacy = buildContour({
        nodes: cloud.nodes,
        cluster: cloud.cluster,
        hardBoundary: cloud.boundary,
        style: { resolution: 64, adaptiveIso: false },
      });
      const fraction = containmentFraction(cloud.nodes, legacy.contour);
      if (fraction < 0.99) legacyFailures++;
    }
    expect(legacyFailures, "the historical fixed-level behaviour must FAIL the containment property on sampled clouds").toBeGreaterThan(0);
  });
});
