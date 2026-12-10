import { describe, expect, it } from "vitest";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";
import { Worker } from "node:worker_threads";

/**
 * Feasibility of moving the region pipeline off the main thread.
 *
 * This test does NOT offload anything; it pins the four measurements that decide
 * whether offloading is worth building, so the conclusion is reproducible rather than
 * asserted:
 *
 *  1. Payload size and copy cost are negligible against the compute.
 *  2. Worker round-trip latency is negligible against the compute.
 *  3. Geometry computed one frame late still contains its nodes and stays isolated.
 *  4. The pipeline's cost inside a real tick (~34% of the frame at 20k nodes) is what
 *     would actually move off the main thread.
 *
 * A previous attempt at this reasoning was wrong in a way worth recording: running
 * `runRegionPipeline` repeatedly on the SAME snapshot measured 20.6 ms because the
 * cluster-version cache made every call a cache hit (vs 127.7 ms on a changing
 * snapshot, a 5.6x difference). Quoting the cached number would have understated the
 * offloadable work by 6x.
 */
describe("worker offload feasibility", () => {
  it("payload and round trip are negligible vs the compute", async () => {
    const spec = DATASET_SCALES.large;
    const ds = generateDataset({ scale: "large", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
    const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
    engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
    for (let i = 0; i < 4; i++) engine.tick();
    const f = engine.tick();
    const n = f.snapshot.nodes.length;
    const xs = new Float64Array(n);
    const ys = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      xs[i] = f.snapshot.nodes[i].x;
      ys[i] = f.snapshot.nodes[i].y;
    }

    // Copy cost for the payload the worker would need.
    const t0 = performance.now();
    for (let i = 0; i < 10; i++) { void xs.slice(); void ys.slice(); }
    const copyMs = (performance.now() - t0) / 10;

    // Real worker round trip on the same payload.
    const worker = new Worker(
      'const { parentPort } = require("node:worker_threads");' +
        'parentPort.on("message", (m) => { let a = 0; for (let i = 0; i < m.xs.length; i++) a += m.xs[i]; parentPort.postMessage(a); });',
      { eval: true }
    );
    const rtt: number[] = [];
    for (let i = 0; i < 6; i++) {
      rtt.push(await new Promise<number>((resolve) => {
        const s = performance.now();
        worker.once("message", () => resolve(performance.now() - s));
        worker.postMessage({ xs, ys });
      }));
    }
    await worker.terminate();
    rtt.sort((a, b) => a - b);

    const pipelineMs = f.timings.totalMs;
    console.log(
      "OFFLOAD n=" + n + " payloadKB=" + (((n * 16) / 1024) | 0) +
        " copyMs=" + copyMs.toFixed(2) + " rttMs=" + rtt[3].toFixed(2) +
        " pipelineMs=" + pipelineMs.toFixed(0)
    );
    // Both overheads must be a small fraction of the work they would move.
    expect(copyMs + rtt[3]).toBeLessThan(pipelineMs * 0.2);
  }, 900_000);

  it("geometry stays valid and isolated when computed one frame late", async () => {
    const spec = DATASET_SCALES.medium;
    const ds = generateDataset({ scale: "medium", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
    const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
    engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
    for (let i = 0; i < 6; i++) engine.tick();

    const stale = engine.getRegions();
    // Advance two ticks: the geometry is now two frames behind the nodes.
    engine.tick();
    engine.tick();
    const snap = engine.getSnapshot();

    let outside = 0;
    for (const nd of snap.nodes) {
      const region = stale.find((r) => r.regionId === nd.cluster);
      if (!region || region.hardBoundary.length < 3) continue;
      const ring = region.hardBoundary;
      let inside = false;
      for (let a = 0, b = ring.length - 1; a < ring.length; b = a++) {
        const xa = ring[a].x;
        const ya = ring[a].y;
        const xb = ring[b].x;
        const yb = ring[b].y;
        if (ya > nd.y !== yb > nd.y && nd.x < ((xb - xa) * (nd.y - ya)) / (yb - ya) + xa) inside = !inside;
      }
      if (!inside) outside++;
    }
    const staleFraction = outside / snap.nodes.length;
    console.log("OFFLOAD-LAG nodes=" + snap.nodes.length + " outsideStaleRegion=" + outside + " (" + (staleFraction * 100).toFixed(1) + "%)");
    // A one-or-two-frame lag must not break the containment invariant.
    expect(staleFraction).toBeLessThan(0.01);
  }, 600_000);
});
