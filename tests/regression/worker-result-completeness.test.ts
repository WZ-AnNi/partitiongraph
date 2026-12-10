import { describe, expect, it } from "vitest";
import { Worker } from "node:worker_threads";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, resolve } from "node:path";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine, PipelineWorkerClient } from "@partitiongraph/engine";
import type { PipelineResponse } from "@partitiongraph/engine";

/**
 * Regression: the worker must return the COMPLETE PipelineResult.
 *
 * An earlier protocol shipped only { regions, valid, timings } and cast the reply to
 * PipelineResult. The cast hid the missing fields, and the very next frame crashed in
 * clusterVersionsChanged() reading an undefined clusterVersions map.
 *
 * This test runs several overlapped frames and asserts the engine survives them --
 * i.e. that the incremental path can read everything it needs from the worker result.
 */
const here = dirname(fileURLToPath(import.meta.url));
const engineDist = pathToFileURL(resolve(here, "../../packages/engine/dist/index.mjs")).href;
const SRC =
  'const { parentPort } = require("node:worker_threads");' +
  '(async () => { const m = await import(' + JSON.stringify(engineDist) + ');' +
  'parentPort.on("message", (q) => {' +
  '  const snap = m.unpackPipelineInput(q.input);' +
  '  const r = m.runRegionPipeline(snap, q.options, null);' +
  '  parentPort.postMessage({ id: q.id, result: r, regions: r.regions, valid: r.valid, validation: r.validation, timings: r.timings, solverStatus: r.solverStatus, validRegionCount: r.validRegionCount });' +
  '}); })();';

describe("worker result completeness", () => {
  it("survives repeated overlapped frames (incremental path readable)", async () => {
    const spec = DATASET_SCALES.small;
    const ds = generateDataset({ scale: "small", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
    const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
    engine.setViewport({ x: 0, y: 0, zoom: 1, width: 900, height: 700, dpr: 1 });
    for (let i = 0; i < 5; i++) engine.tick();

    const worker = new Worker(SRC, { eval: true });
    const client = new PipelineWorkerClient({
      postMessage: (m) => worker.postMessage(m),
      onMessage: (h) => { worker.on("message", (m: any) => h(m as PipelineResponse)); },
      terminate: async () => { await worker.terminate(); },
    });
    engine.setGeometryWorker(client);

    let frames = 0;
    for (let i = 0; i < 10; i++) {
      // A missing clusterVersions would throw here, from the second frame onward.
      const frame = await engine.tickAsyncOverlapped({});
      expect(frame.regions.length).toBeGreaterThan(0);
      expect(Number.isFinite(frame.timings.totalMs)).toBe(true);
      frames++;
      await new Promise((r) => setTimeout(r, 0));
    }
    await client.close();
    engine.setGeometryWorker(null);
    console.log("COMPLETE frames=" + frames + " survived=true");
    expect(frames).toBe(10);
  }, 120_000);
});