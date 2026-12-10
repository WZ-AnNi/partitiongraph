import { describe, it } from "vitest";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";

/** Cost and containment at several DEFAULT contour resolutions. */
describe("default resolution tradeoff", () => {
  it("measures cost and containment", () => {
    for (const res of [36, 48, 64, 72]) {
      const spec = DATASET_SCALES.large;
      const ds = generateDataset({ scale: "large", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
      const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24, pipeline: { contourResolution: res } });
      engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
      for (let i = 0; i < 8; i++) engine.tick();
      const times: number[] = [];
      let invalid = 0;
      let minSpacing = Infinity;
      for (let i = 0; i < 6; i++) {
        const t0 = performance.now();
        const f = engine.tick();
        times.push(performance.now() - t0);
        if (!f.valid) invalid++;
        if (Number.isFinite(f.validation.minimumObservedSpacing)) minSpacing = Math.min(minSpacing, f.validation.minimumObservedSpacing);
      }
      times.sort((a, b) => a - b);
      console.log(
        "RESCOST res=" + String(res).padStart(2) + " medianTick=" + times[3].toFixed(0) + "ms invalid=" + invalid + "/6" +
        " minSpacing=" + (Number.isFinite(minSpacing) ? minSpacing.toFixed(3) : "n/a")
      );
    }
  }, 1_500_000);
});