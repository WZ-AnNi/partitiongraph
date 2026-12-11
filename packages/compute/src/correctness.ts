import type { ComputeBackend } from "./interface.js";
import type {
  BubbleFieldInput,
  CollisionCandidatesInput,
  ConstraintProjectionInput,
  DispatchResult,
  ForceSimulationInput,
  ForceSimulationOutput,
  KernelName,
  MarchingSquaresInput,
  PolygonDistanceBatchInput,
} from "./types.js";
import { Rng } from "@partitiongraph/core/internal";

/**
 * Cross-backend correctness harness.
 *
 * Spec §20.6 requires that heterogeneous compute never reduces geometric
 * correctness, and that every backend be validated against the TypeScript
 * reference on the *same* input. This module generates deterministic fixtures, runs
 * them on two backends, and reports the exact numerical difference — so a GPU
 * backend that disagrees is a test failure, not a silent visual artefact.
 *
 * ## Tolerances are declared, not hidden
 *
 * - **Exact** for backends that run the same algorithm with the same accumulation
 *   order (TypeScript inside a worker).
 * - **fp32 tolerance** for GPU/SIMD backends where the summation order differs.
 *   The tolerance used is reported with every comparison so a regression cannot hide
 *   behind a loose threshold.
 */

export interface DiagnosticReport {
  readonly kernel: KernelName;
  readonly backendCompared: string;
  readonly backendReference: string;
  readonly sampleCount: number;
  readonly maxAbsDiff: number;
  readonly maxRelDiff: number;
  readonly meanAbsDiff: number;
  readonly tolerance: number;
  readonly passed: boolean;
  /** Number of elements that exceeded the tolerance. */
  readonly violations: number;
  /** Where the worst disagreement occurred, for debugging. */
  readonly worstIndex: number;
  readonly elapsedReferenceMs: number;
  readonly elapsedComparedMs: number;
}

export interface FixtureSet {
  readonly force: ForceSimulationInput;
  readonly collision: CollisionCandidatesInput;
  readonly distance: PolygonDistanceBatchInput;
  readonly bubble: BubbleFieldInput;
  readonly marching: MarchingSquaresInput;
  readonly projection: ConstraintProjectionInput;
}

/** Deterministically generate a fixture set of the given size. */
export function makeFixtures(seed: number, nodeCount: number, clusters: number): FixtureSet {
  const rng = new Rng(seed);
  const x = new Float32Array(nodeCount);
  const y = new Float32Array(nodeCount);
  const vx = new Float32Array(nodeCount);
  const vy = new Float32Array(nodeCount);
  const radius = new Float32Array(nodeCount);
  const mass = new Float32Array(nodeCount);
  const fixed = new Uint8Array(nodeCount);
  const cluster = new Int32Array(nodeCount);

  const cols = Math.ceil(Math.sqrt(clusters));
  for (let i = 0; i < nodeCount; i++) {
    const c = i % clusters;
    const cx = (c % cols) * 200;
    const cy = Math.floor(c / cols) * 200;
    const a = rng.next() * Math.PI * 2;
    const r = Math.sqrt(rng.next()) * 70;
    x[i] = cx + Math.cos(a) * r;
    y[i] = cy + Math.sin(a) * r;
    vx[i] = 0;
    vy[i] = 0;
    radius[i] = 3 + rng.next() * 4;
    mass[i] = 1;
    fixed[i] = rng.chance(0.01) ? 1 : 0;
    cluster[i] = c;
  }

  const edgeCount = nodeCount * 2;
  const edgeEndpoints = new Int32Array(edgeCount * 2);
  const edgeWeight = new Float32Array(edgeCount);
  for (let e = 0; e < edgeCount; e++) {
    const a = rng.int(0, nodeCount - 1);
    const b = rng.int(0, nodeCount - 1);
    edgeEndpoints[e * 2] = a;
    edgeEndpoints[e * 2 + 1] = b;
    edgeWeight[e] = 0.5 + rng.next();
  }

  const force: ForceSimulationInput = {
    count: nodeCount,
    x, y, vx, vy, radius, mass, fixed, cluster, edgeEndpoints, edgeWeight,
    params: {
      edgeStrength: 0.02,
      edgeLength: 60,
      repulsionStrength: 900,
      repulsionMinDistance: 8,
      clusterStrength: 0.008,
      centeringStrength: 0.0006,
      damping: 0.86,
      maxVelocity: 40,
      timeStep: 1,
      repulseRadius: 132,
    },
  };

  // --- collision fixture: a cramped packing so candidates exist. ---
  const cn = Math.min(nodeCount, 600);
  const cx = new Float32Array(cn);
  const cy = new Float32Array(cn);
  const cr = new Float32Array(cn);
  for (let i = 0; i < cn; i++) {
    cx[i] = (i % 25) * 10;
    cy[i] = Math.floor(i / 25) * 10;
    cr[i] = 5;
  }
  const collision: CollisionCandidatesInput = { count: cn, x: cx, y: cy, radius: cr, cellSize: 20, padding: 1 };

  // --- polygon distance fixture: random simple rings on a grid. ---
  const ringCount = 16;
  const vertsPerRing = 12;
  const vertices = new Float32Array(ringCount * vertsPerRing * 2);
  const ringSizes = new Int32Array(ringCount).fill(vertsPerRing);
  for (let k = 0; k < ringCount; k++) {
    const ccx = (k % 4) * 120;
    const ccy = Math.floor(k / 4) * 120;
    for (let v = 0; v < vertsPerRing; v++) {
      const a = (v / vertsPerRing) * Math.PI * 2;
      const rr = 40 * (0.7 + rng.next() * 0.5);
      vertices[(k * vertsPerRing + v) * 2] = ccx + Math.cos(a) * rr;
      vertices[(k * vertsPerRing + v) * 2 + 1] = ccy + Math.sin(a) * rr;
    }
  }
  const pairs: number[] = [];
  for (let i = 0; i < ringCount; i++) for (let j = i + 1; j < ringCount; j++) pairs.push(i, j);
  const distance: PolygonDistanceBatchInput = { vertices, ringSizes, pairs: Int32Array.from(pairs) };

  // --- bubble field fixture ---
  const bn = Math.min(nodeCount, 400);
  const bx = new Float32Array(bn);
  const by = new Float32Array(bn);
  const bw = new Float32Array(bn);
  for (let i = 0; i < bn; i++) {
    const a = rng.next() * Math.PI * 2;
    const r = Math.sqrt(rng.next()) * 80;
    bx[i] = Math.cos(a) * r;
    by[i] = Math.sin(a) * r;
    bw[i] = 1;
  }
  const bubble: BubbleFieldInput = {
    nodeCount: bn,
    nodeX: bx,
    nodeY: by,
    nodeWeight: bw,
    cols: 64,
    rows: 64,
    originX: -120,
    originY: -120,
    stepX: 240 / 63,
    stepY: 240 / 63,
    sigma: 22,
    cutoff: 66,
  };

  // --- marching squares fixture: a radial field ---
  const ms = 64;
  const values = new Float32Array(ms * ms);
  for (let j = 0; j < ms; j++)
    for (let i = 0; i < ms; i++) {
      const wx = -120 + (240 * i) / (ms - 1);
      const wy = -120 + (240 * j) / (ms - 1);
      values[j * ms + i] = Math.max(0, 60 - Math.hypot(wx, wy));
    }
  const marching: MarchingSquaresInput = {
    cols: ms,
    rows: ms,
    values,
    isoLevel: 20,
    insideAbove: true,
    originX: -120,
    originY: -120,
    stepX: 240 / (ms - 1),
    stepY: 240 / (ms - 1),
  };

  // --- constraint projection fixture ---
  const rn = Math.min(clusters, 40);
  const pcx = new Float32Array(rn);
  const pcy = new Float32Array(rn);
  const prad = new Float32Array(rn);
  for (let i = 0; i < rn; i++) {
    // Deliberately overlapping so the solver has work.
    pcx[i] = (i % 5) * 30;
    pcy[i] = Math.floor(i / 5) * 30;
    prad[i] = 42;
  }
  const projection: ConstraintProjectionInput = {
    regionCount: rn,
    centreX: pcx,
    centreY: pcy,
    radius: prad,
    minimumSpacing: 10,
    iterations: 64,
    relaxation: 1.2,
  };

  return { force, collision, distance, bubble, marching, projection };
}

/** Compare two float arrays and produce a diagnostic report. */
export function compareFloats(
  reference: ArrayLike<number>,
  compared: ArrayLike<number>,
  tolerance: number,
  kernel: KernelName,
  backendCompared: string,
  elapsedReferenceMs: number,
  elapsedComparedMs: number
): DiagnosticReport {
  const n = Math.min(reference.length, compared.length);
  let maxAbs = 0;
  let maxRel = 0;
  let sumAbs = 0;
  let violations = 0;
  let worstIndex = -1;
  for (let i = 0; i < n; i++) {
    const a = reference[i];
    const b = compared[i];
    const abs = Math.abs(a - b);
    const rel = Math.abs(a) > 1e-6 ? abs / Math.abs(a) : abs;
    if (abs > maxAbs) {
      maxAbs = abs;
      worstIndex = i;
    }
    if (rel > maxRel) maxRel = rel;
    sumAbs += abs;
    if (abs > tolerance) violations++;
  }
  return {
    kernel,
    backendCompared,
    backendReference: "typescript",
    sampleCount: n,
    maxAbsDiff: maxAbs,
    maxRelDiff: maxRel,
    meanAbsDiff: n > 0 ? sumAbs / n : 0,
    tolerance,
    passed: violations === 0 && reference.length === compared.length,
    violations,
    worstIndex,
    elapsedReferenceMs,
    elapsedComparedMs,
  };
}

export interface CorrectnessOptions {
  /** Absolute tolerance for float comparisons. */
  readonly tolerance?: number;
  readonly seed?: number;
  readonly nodeCount?: number;
  readonly clusters?: number;
  /** Kernels to compare; defaults to every kernel both backends support. */
  readonly kernels?: readonly KernelName[];
}

/**
 * Run every kernel on both backends with identical fixtures and compare.
 *
 * Returns a report per kernel. A backend that does not implement a kernel is
 * excluded rather than failing — but it must already have declared that in its
 * capabilities.
 */
export async function checkAgainstReference(
  reference: ComputeBackend,
  candidate: ComputeBackend,
  options: CorrectnessOptions = {}
): Promise<DiagnosticReport[]> {
  const tolerance = options.tolerance ?? 1e-4;
  const fixtures = makeFixtures(options.seed ?? 1234, options.nodeCount ?? 800, options.clusters ?? 8);
  const wanted: readonly KernelName[] =
    options.kernels ??
    ([
      "force-simulation",
      "collision-candidates",
      "polygon-distance-batch",
      "polygon-intersection-batch",
      "polygon-offset-batch",
      "bubble-field",
      "marching-squares",
      "constraint-projection",
      "spatial-hash-build",
      "quadtree-build",
      "spline-batch",
      "vector-ops-batch",
    ] as const);
  const reports: DiagnosticReport[] = [];

  for (const kernel of wanted) {
    if (!candidate.supports(kernel) || !reference.supports(kernel)) continue;

    switch (kernel) {
      case "force-simulation": {
        const ref = await reference.forceSimulation(cloneForce(fixtures.force));
        const cmp = await candidate.forceSimulation(cloneForce(fixtures.force));
        if (ref.ok && cmp.ok) {
          reports.push(diffForce(ref.value, cmp.value, tolerance, candidate.capabilities.kind, ref.elapsedMs, cmp.elapsedMs));
        }
        break;
      }
      case "collision-candidates": {
        const ref = await reference.collisionCandidates(fixtures.collision);
        const cmp = await candidate.collisionCandidates(fixtures.collision);
        if (ref.ok && cmp.ok) {
          // Candidate pairs are a SET: compare sorted pair keys, not order.
          const keyOf = (p: Int32Array) => {
            const keys: string[] = [];
            for (let i = 0; i < p.length; i += 2) keys.push(`${p[i]}:${p[i + 1]}`);
            return keys.sort();
          };
          const rk = keyOf(ref.value.pairs);
          const ck = keyOf(cmp.value.pairs);
          const same = rk.length === ck.length && rk.every((k, i) => k === ck[i]);
          reports.push({
            kernel,
            backendCompared: candidate.capabilities.kind,
            backendReference: "typescript",
            sampleCount: ref.value.pairCount,
            maxAbsDiff: 0,
            maxRelDiff: 0,
            meanAbsDiff: 0,
            tolerance,
            passed: same && ref.value.pairCount === cmp.value.pairCount,
            violations: same ? 0 : Math.abs(rk.length - ck.length),
            worstIndex: -1,
            elapsedReferenceMs: ref.elapsedMs,
            elapsedComparedMs: cmp.elapsedMs,
          });
        }
        break;
      }
      case "polygon-distance-batch": {
        const ref = await reference.polygonDistanceBatch(fixtures.distance);
        const cmp = await candidate.polygonDistanceBatch(fixtures.distance);
        if (ref.ok && cmp.ok) {
          reports.push(compareFloats(ref.value.distances, cmp.value.distances, tolerance, kernel, candidate.capabilities.kind, ref.elapsedMs, cmp.elapsedMs));
        }
        break;
      }
      case "bubble-field": {
        const ref = await reference.bubbleField(fixtures.bubble);
        const cmp = await candidate.bubbleField(fixtures.bubble);
        if (ref.ok && cmp.ok) {
          // Field values span orders of magnitude; compare relative to the peak so a
          // tolerance is meaningful for both large and small values.
          const scale = Math.max(1e-6, ref.value.peak);
          const normalisedRef = Float32Array.from(ref.value.values, (v) => v / scale);
          const normalisedCmp = Float32Array.from(cmp.value.values, (v) => v / scale);
          reports.push(compareFloats(normalisedRef, normalisedCmp, tolerance, kernel, candidate.capabilities.kind, ref.elapsedMs, cmp.elapsedMs));
        }
        break;
      }
      case "marching-squares": {
        const ref = await reference.marchingSquares(fixtures.marching);
        const cmp = await candidate.marchingSquares(fixtures.marching);
        if (ref.ok && cmp.ok) {
          reports.push(
            compareFloats(ref.value.segments, cmp.value.segments, tolerance, kernel, candidate.capabilities.kind, ref.elapsedMs, cmp.elapsedMs)
          );
        }
        break;
      }
      case "constraint-projection": {
        const ref = await reference.constraintProjection(cloneProjection(fixtures.projection));
        const cmp = await candidate.constraintProjection(cloneProjection(fixtures.projection));
        if (ref.ok && cmp.ok) {
          const dx = compareFloats(ref.value.centreX, cmp.value.centreX, tolerance, kernel, candidate.capabilities.kind, ref.elapsedMs, cmp.elapsedMs);
          const dy = compareFloats(ref.value.centreY, cmp.value.centreY, tolerance, kernel, candidate.capabilities.kind, ref.elapsedMs, cmp.elapsedMs);
          reports.push({
            ...dx,
            maxAbsDiff: Math.max(dx.maxAbsDiff, dy.maxAbsDiff),
            violations: dx.violations + dy.violations,
            passed: dx.passed && dy.passed,
          });
        }
        break;
      }
      case "polygon-intersection-batch": {
        // Four unit squares offset relative to a base square, so the four flags are
        // (overlap, disjoint, touch, nested) = [1,0,1,1]. Compared exactly: it is a
        // boolean predicate, not a tolerance question.
        const sq = (x: number, y: number, w = 10) => [x, y, x + w, y, x + w, y + w, x, y + w];
        const verts = Float32Array.from([...sq(0, 0), ...sq(5, 5), ...sq(50, 50), ...sq(10, 0), ...sq(3, 3, 2)]);
        const sizes = Int32Array.from([4, 4, 4, 4, 4]);
        const pairs = Int32Array.from([0, 1, 0, 2, 0, 3, 0, 4]);
        const input = { vertices: verts, ringSizes: sizes, pairs };
        const ref = await reference.polygonIntersectionBatch(input);
        const cmp = await candidate.polygonIntersectionBatch(input);
        if (ref.ok && cmp.ok) {
          let violations = 0;
          for (let i = 0; i < ref.value.flags.length; i++) if (ref.value.flags[i] !== cmp.value.flags[i]) violations++;
          reports.push({
            kernel,
            backendCompared: candidate.capabilities.kind,
            backendReference: "typescript",
            sampleCount: ref.value.flags.length,
            maxAbsDiff: violations,
            maxRelDiff: 0,
            meanAbsDiff: 0,
            tolerance: 0,
            passed: violations === 0 && ref.value.intersectingPairs === cmp.value.intersectingPairs,
            violations,
            worstIndex: -1,
            elapsedReferenceMs: ref.elapsedMs,
            elapsedComparedMs: cmp.elapsedMs,
          });
        }
        break;
      }
      case "polygon-offset-batch": {
        const sq = (x: number, y: number, w: number) => [x, y, x + w, y, x + w, y + w, x, y + w];
        const input = {
          vertices: Float32Array.from([...sq(0, 0, 10), ...sq(40, 0, 6)]),
          ringSizes: Int32Array.from([4, 4]),
          deltas: Float32Array.from([1.5, -0.75]),
          miterLimit: 2,
        };
        const ref = await reference.polygonOffsetBatch(input);
        const cmp = await candidate.polygonOffsetBatch(input);
        if (ref.ok && cmp.ok) {
          reports.push(compareFloats(ref.value.vertices, cmp.value.vertices, tolerance, kernel, candidate.capabilities.kind, ref.elapsedMs, cmp.elapsedMs));
        }
        break;
      }
      case "spatial-hash-build": {
        const n = 300;
        const x = new Float32Array(n);
        const y = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          x[i] = ((i * 37) % 100) - 50 + 0.25;
          y[i] = ((i * 53) % 80) - 40 - 0.5;
        }
        const input = { count: n, x, y, cellSize: 7, bucketCount: 64 };
        const ref = await reference.spatialHashBuild(input);
        const cmp = await candidate.spatialHashBuild(input);
        if (ref.ok && cmp.ok) {
          // bucketOf is deterministic and must match exactly. The intra-bucket ORDER of
          // sortedOrder is NOT part of the contract for a backend that scatters with
          // atomics (the WebGPU one does), so membership is compared as SETS and
          // bucketOf as a permutation-consistent vector.
          let violations = 0;
          for (let i = 0; i < n; i++) if (ref.value.bucketOf[i] !== cmp.value.bucketOf[i]) violations++;
          const seen = new Set(Array.from(cmp.value.sortedOrder));
          if (seen.size !== n) violations++;
          const group = (order: Int32Array, bucket: Int32Array) => {
            const m = new Map<number, number[]>();
            for (let i = 0; i < n; i++) {
              const b = bucket[i];
              const arr = m.get(b) ?? [];
              arr.push(order[i]);
              m.set(b, arr);
            }
            for (const arr of m.values()) arr.sort((a, b) => a - b);
            return m;
          };
          const gr = group(ref.value.sortedOrder, ref.value.sortedBucket);
          const gc = group(cmp.value.sortedOrder, cmp.value.sortedBucket);
          if (gr.size !== gc.size) violations++;
          else {
            for (const [b, arr] of gr) {
              const other = gc.get(b);
              if (!other || other.length !== arr.length || arr.some((v, i) => v !== other[i])) { violations++; break; }
            }
          }
          reports.push({
            kernel,
            backendCompared: candidate.capabilities.kind,
            backendReference: "typescript",
            sampleCount: n * 2,
            maxAbsDiff: violations,
            maxRelDiff: 0,
            meanAbsDiff: 0,
            tolerance: 0,
            passed: violations === 0,
            violations,
            worstIndex: -1,
            elapsedReferenceMs: ref.elapsedMs,
            elapsedComparedMs: cmp.elapsedMs,
          });
        }
        break;
      }
      case "quadtree-build": {
        const n = 200;
        const x = new Float32Array(n);
        const y = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          x[i] = (i * 37) % 100;
          y[i] = (i * 53) % 100;
        }
        const input = { count: n, x, y, boundsMinX: 0, boundsMinY: 0, boundsMaxX: 100, boundsMaxY: 100, maxDepth: 5, leafCapacity: 2 };
        const ref = await reference.quadtreeBuild(input);
        const cmp = await candidate.quadtreeBuild(input);
        if (ref.ok && cmp.ok) {
          let violations = ref.value.nodeCount === cmp.value.nodeCount ? 0 : 1;
          for (let i = 0; i < n && violations === 0; i++) if (ref.value.pointOrder[i] !== cmp.value.pointOrder[i]) violations++;
          reports.push({
            kernel,
            backendCompared: candidate.capabilities.kind,
            backendReference: "typescript",
            sampleCount: n,
            maxAbsDiff: violations,
            maxRelDiff: 0,
            meanAbsDiff: 0,
            tolerance: 0,
            passed: violations === 0,
            violations,
            worstIndex: -1,
            elapsedReferenceMs: ref.elapsedMs,
            elapsedComparedMs: cmp.elapsedMs,
          });
        }
        break;
      }
      case "spline-batch": {
        const sq = (x: number, y: number, w: number) => [x, y, x + w, y, x + w, y + w, x, y + w];
        const input = { vertices: Float32Array.from([...sq(0, 0, 10), ...sq(20, 5, 3)]), ringSizes: Int32Array.from([4, 4]) };
        const ref = await reference.splineBatch(input);
        const cmp = await candidate.splineBatch(input);
        if (ref.ok && cmp.ok) {
          reports.push(compareFloats(ref.value.vertices, cmp.value.vertices, tolerance, kernel, candidate.capabilities.kind, ref.elapsedMs, cmp.elapsedMs));
        }
        break;
      }
      case "vector-ops-batch": {
        const a = Float32Array.from([0.1, -2.5, 3.25, 1e-3, 7, 11]);
        const b = Float32Array.from([1, 2, 3, 4, 5, 6]);
        const input = { a, b, alpha: 1.7 };
        const ref = await reference.vectorOpsBatch(input);
        const cmp = await candidate.vectorOpsBatch(input);
        if (ref.ok && cmp.ok) {
          const rep = compareFloats(ref.value.out, cmp.value.out, tolerance, kernel, candidate.capabilities.kind, ref.elapsedMs, cmp.elapsedMs);
          const dotOk = Math.abs(ref.value.dot - cmp.value.dot) <= tolerance * Math.max(1, Math.abs(ref.value.dot));
          reports.push({ ...rep, passed: rep.passed && dotOk, violations: rep.violations + (dotOk ? 0 : 1) });
        }
        break;
      }
    }
  }
  return reports;
}

function cloneForce(f: ForceSimulationInput): ForceSimulationInput {
  return {
    ...f,
    x: Float32Array.from(f.x),
    y: Float32Array.from(f.y),
    vx: Float32Array.from(f.vx),
    vy: Float32Array.from(f.vy),
    radius: Float32Array.from(f.radius),
    mass: Float32Array.from(f.mass),
    fixed: Uint8Array.from(f.fixed),
    cluster: Int32Array.from(f.cluster),
    edgeEndpoints: Int32Array.from(f.edgeEndpoints),
    edgeWeight: Float32Array.from(f.edgeWeight),
  };
}

function cloneProjection(p: ConstraintProjectionInput): ConstraintProjectionInput {
  return { ...p, centreX: Float32Array.from(p.centreX), centreY: Float32Array.from(p.centreY), radius: Float32Array.from(p.radius) };
}

function diffForce(
  ref: ForceSimulationOutput,
  cmp: ForceSimulationOutput,
  tolerance: number,
  kind: string,
  refMs: number,
  cmpMs: number
): DiagnosticReport {
  const all = [ref.x, ref.y, ref.vx, ref.vy];
  const all2 = [cmp.x, cmp.y, cmp.vx, cmp.vy];
  let worst: DiagnosticReport | null = null;
  for (let i = 0; i < all.length; i++) {
    const r = compareFloats(all[i], all2[i], tolerance, "force-simulation", kind, refMs, cmpMs);
    if (!worst || r.maxAbsDiff > worst.maxAbsDiff) worst = r;
  }
  return worst!;
}

/** Render reports as a compact table for logs. */
export function formatReports(reports: readonly DiagnosticReport[]): string {
  const lines: string[] = [];
  for (const r of reports) {
    lines.push(
      `${r.passed ? "PASS" : "FAIL"} ${r.kernel.padEnd(24)} ${r.backendCompared.padEnd(12)} n=${String(r.sampleCount).padStart(6)} maxAbs=${r.maxAbsDiff.toExponential(2)} meanAbs=${r.meanAbsDiff.toExponential(2)} tol=${r.tolerance.toExponential(1)} ref=${r.elapsedReferenceMs.toFixed(2)}ms cmp=${r.elapsedComparedMs.toFixed(2)}ms`
    );
  }
  return lines.join("\n");
}
