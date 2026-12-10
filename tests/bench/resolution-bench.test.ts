import { describe, it } from "vitest";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";

/** What resolution actually gets used per cluster at zoom 1, and at what cost? */
describe("actual contour resolution", () => {
  it("reports resolution chosen per cluster", () => {
    const spec = DATASET_SCALES.large;
    const ds = generateDataset({ scale: "large", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
    const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
    engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
    for (let i = 0; i < 8; i++) engine.tick();
    const snap = engine.getSnapshot();
    const res: number[] = [];
    for (const c of snap.clusters) {
      const span = Math.max(c.bounds.maxX - c.bounds.minX, c.bounds.maxY - c.bounds.minY);
      const screenPx = span * 1;
      const wanted = Math.round(screenPx / 3);
      res.push(Math.max(24, Math.min(72, wanted)));
    }
    res.sort((a, b) => a - b);
    const clampedHigh = res.filter((r) => r >= 72).length;
    const clampedLow = res.filter((r) => r <= 24).length;
    console.log(
      "RESOLUTION min=" + res[0] + " median=" + res[Math.floor(res.length / 2)] +
      " max=" + res[res.length - 1] + " atMax=" + clampedHigh + "/" + res.length + " atMin=" + clampedLow
    );
    // what would fixed 72 cost vs actual?
    const actualCells = res.reduce((a, r) => a + r * r, 0);
    const fixedCells = res.length * 72 * 72;
    console.log("RESOLUTION cellsActual=" + actualCells + " cellsAtFixed72=" + fixedCells + " saving=" + ((1 - actualCells / fixedCells) * 100).toFixed(0) + "%");
  }, 600_000);
});