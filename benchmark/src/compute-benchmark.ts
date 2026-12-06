import type { ComputeBackend, KernelName } from "@partitiongraph/compute";
import { makeFixtures } from "@partitiongraph/compute";
import { summarize, type MetricSummary } from "./metrics.js";
import { now } from "./metrics.js";

/**
 * Heterogeneous compute benchmark.
 *
 * Spec §20.7 requires per-algorithm measurement across every backend, with **pure
 * compute time separated from data transfer time**. That separation is the whole
 * point: a GPU kernel can be 20x faster at arithmetic and still lose overall if the
 * upload+readback dominates.
 *
 * Structure per measurement:
 *
 *  ```text
 *  upload   = time to move inputs into the backend (GPU writeBuffer / worker transfer)
 *  compute  = backend-reported kernel time (excludes transfer where measurable)
 *  readback = time to bring results back to JS
 *  total    = wall clock for the whole dispatch
 *  ```
 *
 * A backend that cannot separate these reports `null` for the components it cannot
 * measure, and the aggregate says so. Nothing is inferred.
 */

export interface KernelMeasurement {
  readonly kernel: KernelName;
  readonly backend: string;
  readonly problemSize: number;
  readonly iterations: number;
  readonly uploadMs: MetricSummary | null;
  readonly computeMs: MetricSummary;
  readonly readbackMs: MetricSummary | null;
  readonly totalMs: MetricSummary;
  /** True when this backend reported separate upload/readback figures. */
  readonly transferSeparated: boolean;
  readonly notes: readonly string[];
}

export interface ComputeBenchmarkResult {
  readonly environment: {
    readonly hasWebGPU: boolean;
    readonly webAssemblySimd: boolean;
    readonly webAssemblyThreads: boolean;
    readonly hardwareConcurrency: number;
  };
  readonly measurements: readonly KernelMeasurement[];
  /** Per-kernel winner by total time, when the data supports a comparison. */
  readonly winners: readonly { kernel: KernelName; backend: string; totalMs: number; speedupVsTypescript: number }[];
  readonly notes: readonly string[];
}

export interface ComputeBenchmarkOptions {
  readonly iterations?: number;
  readonly seed?: number;
  readonly nodeCount?: number;
  readonly clusters?: number;
  readonly kernels?: readonly KernelName[];
  /** Time budget per measurement in ms; stops early once exceeded. */
  readonly budgetPerMeasurementMs?: number;
}

/** Measure how long a backend takes to accept its inputs, if it exposes that. */
interface TransferProbe {
  uploadMs(): number | null;
  readbackMs(): number | null;
}

const DEFAULT_KERNELS: readonly KernelName[] = [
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
];

/** Deterministic square ring for the polygon benchmarks. */
function benchSquare(x: number, y: number, w: number): number[] {
  return [x, y, x + w, y, x + w, y + w, x, y + w];
}

/** Small, deterministic fixtures for the extra kernels (sized to stay cheap). */
function extraFixtures() {
  const rings = 64;
  const verts: number[] = [];
  for (let i = 0; i < rings; i++) verts.push(...benchSquare(i * 12, 0, 10));
  const ringSizes = new Int32Array(rings).fill(4);
  const pairs = new Int32Array(rings * 2);
  for (let i = 0; i < rings; i++) {
    pairs[i * 2] = i;
    pairs[i * 2 + 1] = (i + 1) % rings;
  }
  const deltas = new Float32Array(rings).fill(1.5);
  const n = 2_000;
  const hx = new Float32Array(n);
  const hy = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    hx[i] = (i * 37) % 500;
    hy[i] = (i * 53) % 500;
  }
  return {
    intersection: { vertices: Float32Array.from(verts), ringSizes, pairs },
    offset: { vertices: Float32Array.from(verts), ringSizes, deltas, miterLimit: 2 },
    hash: { count: n, x: hx, y: hy, cellSize: 10, bucketCount: 256 },
    quadtree: { count: n, x: hx, y: hy, boundsMinX: 0, boundsMinY: 0, boundsMaxX: 500, boundsMaxY: 500, maxDepth: 6, leafCapacity: 4 },
    spline: { vertices: Float32Array.from(verts), ringSizes },
    vector: { a: hx, b: hy, alpha: 1.5 },
  };
}

/**
 * Run one backend across the requested kernels.
 *
 * Timing methodology:
 *  - one untimed warm-up call per kernel (JIT / shader compilation / wasm instantiation),
 *  - then `iterations` timed calls, each measured with `performance.now()` around the
 *    whole await,
 *  - backend-reported `elapsedMs` is recorded separately as "kernel time" so a
 *    backend's own measurement never silently replaces the wall clock.
 */
export async function benchmarkBackend(
  backend: ComputeBackend,
  options: ComputeBenchmarkOptions = {}
): Promise<readonly KernelMeasurement[]> {
  const iterations = options.iterations ?? 12;
  const seed = options.seed ?? 1234;
  const nodeCount = options.nodeCount ?? 2_000;
  const clusters = options.clusters ?? 8;
  const kernels = options.kernels ?? DEFAULT_KERNELS;
  const fixtures = makeFixtures(seed, nodeCount, clusters);
  const measurements: KernelMeasurement[] = [];
  const extra = extraFixtures();

  await backend.init();

  for (const kernel of kernels) {
    if (!backend.supports(kernel)) continue;

    const invoke = async (): Promise<{ totalMs: number; kernelMs: number }> => {
      const t0 = now();
      let kernelMs = 0;
      switch (kernel) {
        case "force-simulation": {
          const r = await backend.forceSimulation(fixtures.force);
          if (!r.ok) throw new Error(`${kernel} failed: ${r.error.message}`);
          kernelMs = r.elapsedMs;
          break;
        }
        case "collision-candidates": {
          const r = await backend.collisionCandidates(fixtures.collision);
          if (!r.ok) throw new Error(`${kernel} failed: ${r.error.message}`);
          kernelMs = r.elapsedMs;
          break;
        }
        case "polygon-distance-batch": {
          const r = await backend.polygonDistanceBatch(fixtures.distance);
          if (!r.ok) throw new Error(`${kernel} failed: ${r.error.message}`);
          kernelMs = r.elapsedMs;
          break;
        }
        case "bubble-field": {
          const r = await backend.bubbleField(fixtures.bubble);
          if (!r.ok) throw new Error(`${kernel} failed: ${r.error.message}`);
          kernelMs = r.elapsedMs;
          break;
        }
        case "marching-squares": {
          const r = await backend.marchingSquares(fixtures.marching);
          if (!r.ok) throw new Error(`${kernel} failed: ${r.error.message}`);
          kernelMs = r.elapsedMs;
          break;
        }
        case "polygon-intersection-batch": {
          const r = await backend.polygonIntersectionBatch(extra.intersection);
          if (!r.ok) throw new Error(`${kernel} failed: ${r.error.message}`);
          kernelMs = r.elapsedMs;
          break;
        }
        case "polygon-offset-batch": {
          const r = await backend.polygonOffsetBatch(extra.offset);
          if (!r.ok) throw new Error(`${kernel} failed: ${r.error.message}`);
          kernelMs = r.elapsedMs;
          break;
        }
        case "spatial-hash-build": {
          const r = await backend.spatialHashBuild(extra.hash);
          if (!r.ok) throw new Error(`${kernel} failed: ${r.error.message}`);
          kernelMs = r.elapsedMs;
          break;
        }
        case "quadtree-build": {
          const r = await backend.quadtreeBuild(extra.quadtree);
          if (!r.ok) throw new Error(`${kernel} failed: ${r.error.message}`);
          kernelMs = r.elapsedMs;
          break;
        }
        case "spline-batch": {
          const r = await backend.splineBatch(extra.spline);
          if (!r.ok) throw new Error(`${kernel} failed: ${r.error.message}`);
          kernelMs = r.elapsedMs;
          break;
        }
        case "vector-ops-batch": {
          const r = await backend.vectorOpsBatch(extra.vector);
          if (!r.ok) throw new Error(`${kernel} failed: ${r.error.message}`);
          kernelMs = r.elapsedMs;
          break;
        }
        case "constraint-projection": {
          const r = await backend.constraintProjection(fixtures.projection);
          if (!r.ok) throw new Error(`${kernel} failed: ${r.error.message}`);
          kernelMs = r.elapsedMs;
          break;
        }
      }
      return { totalMs: now() - t0, kernelMs };
    };

    const notes: string[] = [];
    try {
      // Warm-up.
      await invoke();

      const totals: number[] = [];
      const kernelTimes: number[] = [];
      let transfer: TransferProbe | null = null;
      for (let i = 0; i < iterations; i++) {
        const r = await invoke();
        totals.push(r.totalMs);
        kernelTimes.push(r.kernelMs);
      }

      // If the backend exposes transfer accounting, read it now (after the run).
      const backendWithTransfer = backend as unknown as Partial<TransferProbe>;
      if (typeof backendWithTransfer.uploadMs === "function") {
        transfer = {
          uploadMs: () => backendWithTransfer.uploadMs!(),
          readbackMs: () => (backendWithTransfer.readbackMs ? backendWithTransfer.readbackMs!() : null),
        };
      }

      const upload = transfer?.uploadMs() ?? null;
      const readback = transfer?.readbackMs() ?? null;
      const transferSeparated = upload !== null || readback !== null;
      if (!transferSeparated) {
        notes.push(
          `${backend.capabilities.kind} does not report separate upload/readback timing; total includes all transfer cost`
        );
      }

      const size = kernelSize(kernel, fixtures);
      measurements.push({
        kernel,
        backend: backend.capabilities.kind,
        problemSize: size,
        iterations,
        uploadMs: upload !== null ? summarize([upload]) : null,
        computeMs: summarize(kernelTimes),
        readbackMs: readback !== null ? summarize([readback]) : null,
        totalMs: summarize(totals),
        transferSeparated,
        notes,
      });
    } catch (err) {
      notes.push(`measurement failed: ${err instanceof Error ? err.message : String(err)}`);
      measurements.push({
        kernel,
        backend: backend.capabilities.kind,
        problemSize: kernelSize(kernel, fixtures),
        iterations: 0,
        uploadMs: null,
        computeMs: summarize([]),
        readbackMs: null,
        totalMs: summarize([]),
        transferSeparated: false,
        notes,
      });
    }
  }
  return measurements;
}

function kernelSize(kernel: KernelName, fixtures: ReturnType<typeof makeFixtures>): number {
  switch (kernel) {
    case "force-simulation":
      return fixtures.force.count;
    case "collision-candidates":
      return fixtures.collision.count;
    case "polygon-distance-batch":
      return fixtures.distance.pairs.length / 2;
    case "bubble-field":
      return fixtures.bubble.cols * fixtures.bubble.rows;
    case "marching-squares":
      return fixtures.marching.cols * fixtures.marching.rows;
    case "constraint-projection":
      return fixtures.projection.regionCount;
    case "polygon-intersection-batch":
      return 64; // ring pairs
    case "polygon-offset-batch":
      return 64; // rings
    case "spatial-hash-build":
      return 2_000; // points
    case "quadtree-build":
      return 2_000; // points
    case "spline-batch":
      return 64; // rings
    case "vector-ops-batch":
      return 2_000; // elements
  }
  // Exhaustive switch on a closed union; this is unreachable.
  return 0;
}

/** Combine per-backend measurements into a comparison with winners. */
export function aggregateComputeResults(
  all: ReadonlyArray<readonly KernelMeasurement[]>,
  environment: ComputeBenchmarkResult["environment"]
): ComputeBenchmarkResult {
  const measurements = all.flat();
  const byKernel = new Map<KernelName, KernelMeasurement[]>();
  for (const m of measurements) {
    if (m.iterations === 0) continue;
    const list = byKernel.get(m.kernel) ?? [];
    list.push(m);
    byKernel.set(m.kernel, list);
  }

  const winners: { kernel: KernelName; backend: string; totalMs: number; speedupVsTypescript: number }[] = [];
  for (const [kernel, list] of byKernel) {
    const reference = list.find((m) => m.backend === "typescript");
    if (!reference) continue;
    const best = list.slice().sort((a, b) => a.totalMs.mean - b.totalMs.mean)[0];
    if (best.backend === "typescript") {
      winners.push({ kernel, backend: "typescript", totalMs: best.totalMs.mean, speedupVsTypescript: 1 });
    } else {
      winners.push({
        kernel,
        backend: best.backend,
        totalMs: best.totalMs.mean,
        speedupVsTypescript: reference.totalMs.mean / Math.max(1e-9, best.totalMs.mean),
      });
    }
  }

  const notes: string[] = [];
  if (!environment.hasWebGPU) notes.push("WebGPU unavailable in this environment; GPU kernels were not measured.");
  if (!environment.webAssemblySimd) notes.push("WASM SIMD unavailable; the SIMD backend was not measured.");
  if (!environment.webAssemblyThreads) notes.push("WASM threads unavailable (needs SharedArrayBuffer + cross-origin isolation).");

  return { environment, measurements, winners, notes };
}

/** Render the compute benchmark as Markdown. */
export function computeToMarkdown(result: ComputeBenchmarkResult): string {
  const lines: string[] = [];
  lines.push("# Heterogeneous Compute Benchmark", "");
  lines.push(`- WebGPU available: ${result.environment.hasWebGPU}`);
  lines.push(`- WASM SIMD: ${result.environment.webAssemblySimd}`);
  lines.push(`- WASM threads: ${result.environment.webAssemblyThreads}`);
  lines.push(`- hardwareConcurrency: ${result.environment.hardwareConcurrency}`);
  lines.push("");

  const kernels = Array.from(new Set(result.measurements.map((m) => m.kernel)));
  for (const kernel of kernels) {
    const rows = result.measurements.filter((m) => m.kernel === kernel && m.iterations > 0);
    if (rows.length === 0) continue;
    lines.push(`## ${kernel}`, "");
    lines.push("| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |");
    lines.push("|---|---:|---:|---:|---:|---:|---:|");
    for (const r of rows) {
      lines.push(
        `| ${r.backend} | ${r.problemSize} | ${r.computeMs.mean.toFixed(3)} | ${r.uploadMs ? r.uploadMs.mean.toFixed(3) : "n/a"} | ${r.readbackMs ? r.readbackMs.mean.toFixed(3) : "n/a"} | ${r.totalMs.mean.toFixed(3)} | ${r.totalMs.p95.toFixed(3)} |`
      );
    }
    lines.push("");
  }

  lines.push("## Winners vs TypeScript reference", "");
  lines.push("| Kernel | Fastest backend | Total ms | Speedup vs TypeScript |");
  lines.push("|---|---|---:|---:|");
  for (const w of result.winners) {
    lines.push(`| ${w.kernel} | ${w.backend} | ${w.totalMs.toFixed(3)} | ${w.speedupVsTypescript.toFixed(2)}x |`);
  }
  lines.push("");
  if (result.notes.length > 0) {
    lines.push("## Notes", "");
    for (const n of result.notes) lines.push(`- ${n}`);
  }
  return lines.join("\n");
}
