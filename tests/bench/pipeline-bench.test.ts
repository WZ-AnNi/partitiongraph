import { describe, it } from "vitest";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine"
import { runRegionPipeline } from "@partitiongraph/engine/internal";

/** Where does the pipeline spend its time? Interleaved, warm-up discarded. */
const WARMUP = 2;
const ROUNDS = 7;

function med(a: number[]) { const s = a.slice().sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; }

describe("pipeline internals", () => {
  it("splits envelope vs contour vs validate", () => {
    const spec = DATASET_SCALES.large;
    const ds = generateDataset({ scale: "large", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
    const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
    engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
    for (let i = 0; i < 8; i++) engine.tick();

    const opts = (engine as any).pipelineOptions;
    const envelope: number[] = [];
    const contour: number[] = [];
    const validate: number[] = [];
    const total: number[] = [];
    let prev: any = null;
    for (let r = 0; r < WARMUP + ROUNDS; r++) {
      engine.tick({ regions: false });
      const snap = engine.getSnapshot();
      const t0 = performance.now();
      prev = runRegionPipeline(snap, { ...opts, zoom: 1 }, prev);
      const dt = performance.now() - t0;
      if (r >= WARMUP) {
        total.push(dt);
        envelope.push(prev.timings.envelopeMs ?? 0);
        contour.push(prev.timings.contourMs ?? 0);
        validate.push(prev.timings.validateMs ?? 0);
      }
    }
    console.log(
      "PIPEINTERN total=" + med(total).toFixed(0) + "ms envelope=" + med(envelope).toFixed(0) +
      "ms contour=" + med(contour).toFixed(0) + "ms validate=" + med(validate).toFixed(0) + "ms"
    );
  }, 1_500_000);
});