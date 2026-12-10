import { describe, it } from "vitest";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";
import { pointInRing } from "@partitiongraph/geometry";

/**
 * Does subdivisions=2 buy shape accuracy? Compare drawn contour deviation and cost for
 * subdivisions 1, 2 and 3 at a fixed resolution.
 */
function med(a: number[]) { const s = a.slice().sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; }

describe("subdivisions accuracy vs cost", () => {
  it("measures per-subdivision timing and deviation", () => {
    const spec = DATASET_SCALES.large;
    const results: any[] = [];
    for (const sub of [1, 2, 3]) {
      const ds = generateDataset({ scale: "large", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
      const engine = new PartitionGraphEngine(ds.graph, {
        isolationMode: "strict-envelope",
        minimumSpacing: 24,
        pipeline: { subdivisions: sub },
      });
      engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
      for (let i = 0; i < 8; i++) engine.tick();
      const times: number[] = [];
      let invalid = 0;
      for (let i = 0; i < 6; i++) {
        const t0 = performance.now();
        const f = engine.tick();
        times.push(performance.now() - t0);
        if (!f.valid) invalid++;
      }
      // Vertex count of drawn contours: subdivisions multiplies this.
      const snap = engine.getSnapshot();
      const regions = engine.getRegions();
      let pts = 0;
      let outside = 0;
      for (const r of regions) pts += r.visualContour.length;
      for (const nd of snap.nodes) {
        const reg = regions.find((r: any) => r.regionId === nd.cluster);
        if (!reg || reg.visualContour.length < 3) continue;
        if (!pointInRing({ x: nd.x, y: nd.y }, reg.visualContour)) outside++;
      }
      results.push({ sub, median: med(times), invalid, pts, outside });
    }
    for (const r of results) {
      console.log(
        "SUBDIV sub=" + r.sub + " medianTick=" + r.median.toFixed(0) + "ms invalid=" + r.invalid +
        " contourVerts=" + r.pts + " nodesOutside=" + r.outside
      );
    }
  }, 1_500_000);
});