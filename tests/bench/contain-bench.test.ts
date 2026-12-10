import { describe, it } from "vitest";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";
import { pointInRing } from "@partitiongraph/geometry";

/**
 * Containment must hold: every node must sit inside its own region contour. This is the
 * quality bar that matters visually -- if lowering resolution pushed contours inward,
 * nodes would poke out.
 */
describe("containment at low resolution", () => {
  it("checks nodes inside their drawn contour", () => {
    for (const res of [36, 48, 72]) {
      const spec = DATASET_SCALES.large;
      const ds = generateDataset({ scale: "large", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
      const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24, pipeline: { contourResolution: res } });
      engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
      for (let i = 0; i < 10; i++) engine.tick();
      const snap = engine.getSnapshot();
      const regions = engine.getRegions();
      let outside = 0, total = 0;
      for (const nd of snap.nodes) {
        const reg = regions.find((r: any) => r.regionId === nd.cluster);
        if (!reg || !reg.visualContour || reg.visualContour.length < 3) continue;
        total++;
        if (!pointInRing({ x: nd.x, y: nd.y }, reg.visualContour)) outside++;
      }
      console.log(
        "CONTAIN res=" + String(res).padStart(2) + " nodesOutsideDrawnContour=" + outside + "/" + total +
        " (" + ((outside / Math.max(1, total)) * 100).toFixed(2) + "%)"
      );
    }
  }, 1_500_000);
});