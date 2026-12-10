import { describe, it } from "vitest";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";
import { pointInRing } from "@partitiongraph/geometry";

/**
 * Visual smoothness proxy: mean turn angle between consecutive contour segments, and
 * maximum segment length. A rougher polyline has larger turn angles and longer segments.
 * Compare sub=1 vs sub=2 to see whether halving vertices is visible.
 */
function polyStats(ring: readonly { x: number; y: number }[]) {
  if (ring.length < 3) return { meanTurn: NaN, maxSeg: NaN };
  let turnSum = 0, maxSeg = 0, count = 0;
  for (let i = 0; i < ring.length; i++) {
    const a = ring[i], b = ring[(i + 1) % ring.length], c = ring[(i + 2) % ring.length];
    const v1x = b.x - a.x, v1y = b.y - a.y;
    const v2x = c.x - b.x, v2y = c.y - b.y;
    const l1 = Math.hypot(v1x, v1y), l2 = Math.hypot(v2x, v2y);
    if (l1 > maxSeg) maxSeg = l1;
    if (l1 > 1e-9 && l2 > 1e-9) {
      const dot = (v1x * v2x + v1y * v2y) / (l1 * l2);
      turnSum += Math.acos(Math.max(-1, Math.min(1, dot)));
      count++;
    }
  }
  return { meanTurn: count ? (turnSum / count) * (180 / Math.PI) : NaN, maxSeg };
}

describe("contour visual smoothness", () => {
  it("compares turn angles across subdivisions", () => {
    for (const sub of [1, 2]) {
      const spec = DATASET_SCALES.medium;
      const ds = generateDataset({ scale: "medium", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
      const engine = new PartitionGraphEngine(ds.graph, {
        isolationMode: "strict-envelope", minimumSpacing: 24, pipeline: { subdivisions: sub },
      });
      engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
      for (let i = 0; i < 8; i++) engine.tick();
      const regions = engine.getRegions();
      const turns: number[] = [];
      const segs: number[] = [];
      for (const r of regions) {
        const s = polyStats(r.visualContour);
        if (Number.isFinite(s.meanTurn)) turns.push(s.meanTurn);
        if (Number.isFinite(s.maxSeg)) segs.push(s.maxSeg);
      }
      turns.sort((a, b) => a - b); segs.sort((a, b) => a - b);
      console.log(
        "SMOOTH sub=" + sub + " medianMeanTurn=" + turns[Math.floor(turns.length / 2)].toFixed(2) +
        "deg maxSegment=" + segs[segs.length - 1].toFixed(2) + "px"
      );
    }
  }, 900_000);
});