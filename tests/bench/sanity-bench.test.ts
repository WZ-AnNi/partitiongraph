import { describe, it } from "vitest";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";

/** Sanity: are the two ring sets actually different lengths? */
describe("sanity check", () => {
  it("compares vertex counts", () => {
    const spec = DATASET_SCALES.medium;
    for (const sub of [1, 2]) {
      const ds = generateDataset({ scale: "medium", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
      const engine = new PartitionGraphEngine(ds.graph, {
        isolationMode: "strict-envelope", minimumSpacing: 24, pipeline: { subdivisions: sub, contourResolution: 48 },
      });
      engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
      for (let i = 0; i < 8; i++) engine.tick();
      const regions = engine.getRegions();
      const lens = regions.map((r: any) => r.visualContour.length);
      const spline = (regions[0] as any).splineUsed;
      console.log("SANITY sub=" + sub + " firstRingLen=" + lens[0] + " totalVerts=" + lens.reduce((a: number, b: number) => a + b, 0) + " splineUsed=" + spline);
    }
  }, 600_000);
});