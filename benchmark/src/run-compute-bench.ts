import {
  ComputeScheduler,
  TypeScriptBackend,
  WorkerBackend,
  detectEnvironment,
} from "@partitiongraph/compute";
import { WasmBackend, createWasmSimdBackend } from "@partitiongraph/compute-wasm";
import { aggregateComputeResults, benchmarkBackend, computeToMarkdown, type KernelMeasurement } from "./compute-benchmark.js";
import { writeFileSync, mkdirSync, existsSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { Worker } from "node:worker_threads";

/**
 * Compute backend benchmark (Node side).
 *
 * Measures the TypeScript reference and the worker backend. WASM and WebGPU
 * backends are measured by their own harnesses (they need a browser or a built
 * artifact) and merged into the same report shape.
 *
 * Usage:
 *   node --expose-gc packages/benchmark/dist/run-compute-bench.mjs [--iterations N] [--nodes N]
 */

interface Args {
  iterations: number;
  nodes: number;
  clusters: number;
  out: string;
  md: string;
}

function parseArgs(argv: readonly string[]): Args {
  const args: Args = {
    iterations: 12,
    nodes: 2000,
    clusters: 8,
    out: "bench-results/compute-bench.json",
    md: "bench-results/compute-bench.md",
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = argv[i + 1];
    if (a === "--iterations" && next) {
      args.iterations = Number(next);
      i++;
    } else if (a === "--nodes" && next) {
      args.nodes = Number(next);
      i++;
    } else if (a === "--clusters" && next) {
      args.clusters = Number(next);
      i++;
    } else if (a === "--out" && next) {
      args.out = next;
      i++;
    } else if (a === "--md" && next) {
      args.md = next;
      i++;
    }
  }
  return args;
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const env = await detectEnvironment();
  console.log("Heterogeneous compute benchmark (Node)");
  console.log(`environment: webgpu=${env.hasWebGPU} simd=${env.webAssemblySimd} threads=${env.webAssemblyThreads} cores=${env.hardwareConcurrency}`);
  console.log(`fixtures: nodes=${args.nodes} clusters=${args.clusters} iterations=${args.iterations}`);
  console.log("");

  const results: Array<readonly KernelMeasurement[]> = [];

  // 1. TypeScript reference.
  const ts = new TypeScriptBackend();
  const tsMeasurements = await benchmarkBackend(ts, {
    iterations: args.iterations,
    nodeCount: args.nodes,
    clusters: args.clusters,
  });
  results.push(tsMeasurements);
  console.log(`typescript: measured ${tsMeasurements.length} kernels`);

  // 2. Rust/WASM backend (scalar, and SIMD when the artifact supports it).
  for (const [label, backend] of [
    ["wasm-scalar", new WasmBackend()],
    // The SIMD variant refuses to init unless the built artifact has SIMD enabled,
    // so a scalar build reports itself unavailable rather than silently degrading.
    ["wasm-simd", createWasmSimdBackend()],
  ] as const) {
    const initResult = await backend.init();
    if (!initResult.ok) {
      console.log(`${label}: unavailable — ${initResult.error.message}`);
      await backend.dispose();
      continue;
    }
    const measurements = await benchmarkBackend(backend, {
      iterations: args.iterations,
      nodeCount: args.nodes,
      clusters: args.clusters,
    });
    results.push(measurements);
    console.log(`${label}: measured ${measurements.length} kernels`);
    await backend.dispose();
  }

  // 3. Worker backend, using Node's worker_threads adapted to the Worker surface.
  //
  // The compute worker entry is an ESM module that expects the browser Worker
  // message protocol. Node's worker_threads uses `parentPort` instead, so a small
  // adapter module is generated here rather than pretending the two are the same.
  const workerEntry = resolve(dirname(process.argv[1] ?? "."), "compute-worker-adapter.mjs");
  if (!existsSync(workerEntry)) {
    console.warn(`[skip] worker backend: adapter entry not found at ${workerEntry}`);
  } else {
    // Node's worker_threads API differs from the browser Worker API (postMessage /
    // on('message') vs addEventListener). The adapter module bridges the two so the
    // same kernel code runs unmodified in both environments.
    const workerBackend = new WorkerBackend({
      poolSize: Math.max(1, Math.min(4, (env.hardwareConcurrency || 2) - 1)),
      createWorker: () => {
        // Node treats `.mjs` as ESM by extension, so no `type` option is needed.
        const worker = new Worker(workerEntry);
        return {
          // Node's `Transferable` type is narrower than the DOM one (it excludes
          // OffscreenCanvas). At this boundary the values are always ArrayBuffers,
          // which both accept, so the cast is sound and contained.
          postMessage: (message: unknown, transfer?: Transferable[]) =>
            worker.postMessage(message, transfer as unknown as readonly import("node:worker_threads").Transferable[] | undefined),
          terminate: () => void worker.terminate(),
          addEventListener: (type: "message" | "error", listener: (ev: never) => void) => {
            if (type === "message") {
              // Node delivers the RAW message; the browser delivers a MessageEvent
              // with `.data`. Normalise here so the backend's `ev.data` works in both.
              worker.on("message", (data: unknown) => (listener as (e: { data: unknown }) => void)({ data }));
            } else {
              worker.on("error", (err: Error) => (listener as (e: { message?: string }) => void)({ message: err.message }));
            }
          },
        };
      },
    });
    const workerMeasurements = await benchmarkBackend(workerBackend, {
      iterations: args.iterations,
      nodeCount: args.nodes,
      clusters: args.clusters,
    });
    results.push(workerMeasurements);
    console.log(`ts-worker: measured ${workerMeasurements.length} kernels`);
    await workerBackend.dispose();
  }

  const aggregated = aggregateComputeResults(results, {
    hasWebGPU: env.hasWebGPU,
    webAssemblySimd: env.webAssemblySimd,
    webAssemblyThreads: env.webAssemblyThreads,
    hardwareConcurrency: env.hardwareConcurrency,
  });

  const outPath = resolve(args.out);
  const mdPath = resolve(args.md);
  for (const p of [outPath, mdPath]) {
    const d = dirname(p);
    if (!existsSync(d)) mkdirSync(d, { recursive: true });
  }
  writeFileSync(outPath, JSON.stringify(aggregated, null, 2));
  writeFileSync(mdPath, computeToMarkdown(aggregated));

  console.log("");
  for (const m of aggregated.measurements) {
    if (m.iterations === 0) {
      console.log(`  ${m.backend.padEnd(12)} ${m.kernel.padEnd(24)} FAILED ${m.notes.join("; ")}`);
      continue;
    }
    console.log(
      `  ${m.backend.padEnd(12)} ${m.kernel.padEnd(24)} size=${String(m.problemSize).padStart(6)} compute=${m.computeMs.mean.toFixed(3).padStart(8)}ms total=${m.totalMs.mean.toFixed(3).padStart(8)}ms`
    );
  }
  console.log("");
  console.log("Winners vs TypeScript:");
  for (const w of aggregated.winners) {
    console.log(`  ${w.kernel.padEnd(24)} ${w.backend.padEnd(12)} ${w.speedupVsTypescript.toFixed(2)}x`);
  }
  console.log("");
  console.log(`JSON: ${outPath}`);
  console.log(`Markdown: ${mdPath}`);

  await ts.dispose();
  const scheduler = new ComputeScheduler();
  scheduler.register(ts);
  void scheduler;
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
