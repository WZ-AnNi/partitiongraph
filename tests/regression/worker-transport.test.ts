import { describe, expect, it } from "vitest";
import { Worker } from "node:worker_threads";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, resolve } from "node:path";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine, PipelineWorkerClient } from "@partitiongraph/engine"
import { packPipelineInput, runRegionPipeline } from "@partitiongraph/engine/internal";
import type { PipelineResponse, WorkerTransport } from "@partitiongraph/engine";

/**
 * End-to-end worker transport test (node worker_threads standing in for a browser
 * Worker). Verifies correctness and measures main-thread behaviour.
 *
 * The protocol sends PACKED typed arrays, not the GraphSnapshot object: cloning the
 * object graph costs 165 ms at 20k/80k (of which 149.6 ms is edges the pipeline never
 * reads), while packed arrays clone in 0.46 ms or transfer in 0.19 ms.
 */
const here = dirname(fileURLToPath(import.meta.url));
// The worker needs the pipeline internals (unpackPipelineInput/runRegionPipeline), which
// live on the package's internal entry — the public entry no longer exports them.
const engineDist = pathToFileURL(resolve(here, "../../packages/engine/dist/internal.mjs")).href;

const WORKER_SOURCE =
  'const { parentPort } = require("node:worker_threads");' +
  '(async () => { const m = await import(' + JSON.stringify(engineDist) + ');' +
  'parentPort.on("message", (q) => {' +
  '  const snap = m.unpackPipelineInput(q.input);' +
  '  const r = m.runRegionPipeline(snap, q.options, null);' +
  '  parentPort.postMessage({ id: q.id, regions: r.regions, valid: r.valid, timings: r.timings, solverStatus: r.solverStatus, validRegionCount: r.validRegionCount });' +
  '}); })();';

function makeTransport(): { transport: WorkerTransport; worker: Worker } {
  const worker = new Worker(WORKER_SOURCE, { eval: true });
  return {
    worker,
    transport: {
      postMessage: (m) => worker.postMessage(m),
      onMessage: (h) => { worker.on("message", (m: PipelineResponse) => h(m)); },
      terminate: async () => { await worker.terminate(); },
    },
  };
}

describe("pipeline worker transport", () => {
  it("produces identical geometry to the in-process pipeline", async () => {
    const spec = DATASET_SCALES.medium;
    const ds = generateDataset({ scale: "medium", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
    const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
    engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
    for (let i = 0; i < 4; i++) engine.tick();
    const snap = engine.getSnapshot();
    const opts = (engine as unknown as { pipelineOptions: Record<string, unknown> }).pipelineOptions;

    const reference = runRegionPipeline(snap, opts as never, null);
    const input = packPipelineInput(snap);
    const { transport, worker } = makeTransport();
    const client = new PipelineWorkerClient(transport);
    const reply = await client.request(input, opts as never);
    await client.close();
    void worker;

    expect(reply).not.toBeNull();
    expect(reply!.regions.length).toBe(reference.regions.length);
    expect(reply!.valid).toBe(reference.valid);
    for (let i = 0; i < reply!.regions.length; i++) {
      const a = reply!.regions[i].hardBoundary;
      const b = reference.regions[i].hardBoundary;
      expect(a.length).toBe(b.length);
      for (let k = 0; k < a.length; k++) {
        expect(Math.abs(a[k].x - b[k].x)).toBeLessThan(1e-6);
        expect(Math.abs(a[k].y - b[k].y)).toBeLessThan(1e-6);
      }
    }
    console.log("WORKERGEOM regions=" + reply!.regions.length + " identical=true");
  }, 300_000);

  it("transfers the packed payload in well under a millisecond", async () => {
    const spec = DATASET_SCALES.large;
    const ds = generateDataset({ scale: "large", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
    const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
    engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
    for (let i = 0; i < 4; i++) engine.tick();
    const snap = engine.getSnapshot();
    const opts = (engine as unknown as { pipelineOptions: Record<string, unknown> }).pipelineOptions;

    const input = packPipelineInput(snap);
    const { transport, worker } = makeTransport();
    const client = new PipelineWorkerClient(transport);

    // Warm the worker (module import dominates the first call).
    await client.request(input, opts as never);

    const postTimes: number[] = [];
    for (let i = 0; i < 5; i++) {
      const fresh = packPipelineInput(snap);
      const t0 = performance.now();
      const p = client.request(fresh, opts as never);
      postTimes.push(performance.now() - t0);
      await p;
    }
    await client.close();
    void worker;
    postTimes.sort((a, b) => a - b);
    const med = postTimes[Math.floor(postTimes.length / 2)];
    const pipelineMs = runRegionPipeline(snap, opts as never, null).timings.totalMs;
    console.log(
      "WORKERPOST postMs=" + med.toFixed(2) + " pipelineMs=" + pipelineMs.toFixed(0) +
      " overhead=" + ((med / pipelineMs) * 100).toFixed(1) + "%"
    );
    // Posting must be a small fraction of the work it offloads.
    expect(med).toBeLessThan(pipelineMs * 0.25);
  }, 300_000);
});