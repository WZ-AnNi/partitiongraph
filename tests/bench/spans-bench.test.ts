import { describe, it } from "vitest";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";

/** Cluster on-screen spans at zoom 1: how much resolution is actually needed? */
describe("cluster screen sizes", () => {
  it("reports span distribution", () => {
    for (const scale of ["medium", "large"] as const) {
      const spec = DATASET_SCALES[scale];
      const ds = generateDataset({ scale, nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
      const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
      engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
      for (let i = 0; i < 8; i++) engine.tick();
      const snap = engine.getSnapshot();
      const spans = snap.clusters.map((c: any) => Math.max(c.bounds.maxX - c.bounds.minX, c.bounds.maxY - c.bounds.minY));
      spans.sort((a: number, b: number) => a - b);
      const p = (q: number) => spans[Math.floor(spans.length * q)];
      console.log(
        "SPANS " + scale.padEnd(7) + " min=" + spans[0].toFixed(0) + " p25=" + p(0.25).toFixed(0) +
        " median=" + p(0.5).toFixed(0) + " p75=" + p(0.75).toFixed(0) + " max=" + spans[spans.length - 1].toFixed(0) + " px"
      );
    }
  }, 600_000);
});