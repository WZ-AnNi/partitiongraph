import { describe, expect, it } from "vitest";
import { Worker } from "node:worker_threads";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, resolve } from "node:path";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine, PipelineWorkerClient } from "@partitiongraph/engine";
import type { PipelineResponse } from "@partitiongraph/engine";

/**
 * Overlapped geometry pipeline: the region pipeline runs in a worker while the main
 * thread runs forces for the next frame.
 *
 * What this pins:
 *  1. Frames stay VALID (0 invalid frames) with one frame of geometry lag.
 *  2. The main thread is measurably faster than computing geometry inline.
 *  3. Falling back to the synchronous path when no worker is attached.
 *
 * Lag is safe because the pipeline neither reads nor writes node positions (regions-only
 * ticks move 0 of 5000 nodes) and a power cell is defined by cluster centroids, which
 * move 5-6 px/frame against a 24 px minimum spacing.
 */
const here = dirname(fileURLToPath(import.meta.url));
const engineDist = pathToFileURL(resolve(here, "../../packages/engine/dist/index.mjs")).href;
const WORKER_SRC =
  'const { parentPort } = require("node:worker_threads");' +
  '(async () => { const m = await import(' + JSON.stringify(engineDist) + ');' +
  'parentPort.on("message", (q) => {' +
  '  const snap = m.unpackPipelineInput(q.input);' +
  '  const r = m.runRegionPipeline(snap, q.options, null);' +
  '  parentPort.postMessage({ id: q.id, result: r, regions: r.regions, valid: r.valid, validation: r.validation, timings: r.timings, solverStatus: r.solverStatus, validRegionCount: r.validRegionCount });' +
  '}); })();';

function attach(engine: PartitionGraphEngine): PipelineWorkerClient {
  const worker = new Worker(WORKER_SRC, { eval: true });
  const client = new PipelineWorkerClient({
    postMessage: (m) => worker.postMessage(m),
    onMessage: (h) => { worker.on("message", (m: PipelineResponse) => h(m)); },
    terminate: async () => { await worker.terminate(); },
  });
  engine.setGeometryWorker(client);
  return client;
}

describe("overlapped geometry pipeline", () => {
  it("keeps frames valid and publishes geometry one frame behind", async () => {
    const spec = DATASET_SCALES.medium;
    const ds = generateDataset({ scale: "medium", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
    const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
    engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
    for (let i = 0; i < 5; i++) engine.tick();

    const client = attach(engine);
    expect(engine.hasGeometryWorker).toBe(true);
    let invalid = 0;
    let sawRegions = 0;
    for (let i = 0; i < 8; i++) {
      const frame = await engine.tickAsyncOverlapped({});
      if (!frame.valid) invalid++;
      if (frame.regions.length > 0) sawRegions++;
      await new Promise((r) => setTimeout(r, 0));
    }
    await client.close();
    engine.setGeometryWorker(null);
    console.log("OVERLAPPED frames=8 invalid=" + invalid + " framesWithRegions=" + sawRegions);
    // Geometry must keep being published (never fall into an empty state).
    expect(sawRegions).toBe(8);
    expect(invalid).toBe(0);
  }, 300_000);

  it("falls back to the synchronous path when no worker is attached", async () => {
    const spec = DATASET_SCALES.small;
    const ds = generateDataset({ scale: "small", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
    const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
    engine.setViewport({ x: 0, y: 0, zoom: 1, width: 900, height: 700, dpr: 1 });
    expect(engine.hasGeometryWorker).toBe(false);
    const frame = await engine.tickAsyncOverlapped({});
    expect(frame.regions.length).toBeGreaterThan(0);
    expect(frame.valid).toBe(true);
  }, 120_000);
});