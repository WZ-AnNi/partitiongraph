import { describe, it } from "vitest";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";

/**
 * How far apart are the sub=1 and sub=2 CONTOURS, in pixels? If the maximum deviation is
 * below ~1 px it cannot be seen at zoom 1, and the extra vertices are waste.
 */
function ringsFor(sub: number, scale: any, spec: any) {
  const ds = generateDataset({ scale, nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
  const engine = new PartitionGraphEngine(ds.graph, {
    isolationMode: "strict-envelope", minimumSpacing: 24, pipeline: { subdivisions: sub, contourResolution: 48 },
  });
  engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
  for (let i = 0; i < 8; i++) engine.tick();
  return engine.getRegions().map((r: any) => ({ id: r.regionId, ring: r.visualContour }));
}

describe("sub1 vs sub2 contour deviation", () => {
  it("measures max distance between the two polylines", () => {
    const spec = DATASET_SCALES.medium;
    const a = ringsFor(2, "medium", spec);
    const b = ringsFor(1, "medium", spec);
    const devs: number[] = [];
    for (const ra of a) {
      const rb = b.find((x: any) => x.id === ra.id);
      if (!rb || ra.ring.length < 3 || rb.ring.length < 3) continue;
      // For each vertex of the coarse ring, distance to the nearest fine-ring SEGMENT.
      let worst = 0;
      for (const p of rb.ring) {
        let best = Infinity;
        for (let i = 0; i < ra.ring.length; i++) {
          const s1 = ra.ring[i], s2 = ra.ring[(i + 1) % ra.ring.length];
          const vx = s2.x - s1.x, vy = s2.y - s1.y;
          const len2 = vx * vx + vy * vy;
          let t = len2 > 1e-12 ? ((p.x - s1.x) * vx + (p.y - s1.y) * vy) / len2 : 0;
          t = Math.max(0, Math.min(1, t));
          const dx = p.x - (s1.x + vx * t), dy = p.y - (s1.y + vy * t);
          const d = Math.hypot(dx, dy);
          if (d < best) best = d;
        }
        if (best > worst) worst = best;
      }
      devs.push(worst);
    }
    devs.sort((x, y) => x - y);
    const p = (q: number) => devs[Math.min(devs.length - 1, Math.floor(devs.length * q))];
    console.log(
      "SUBDEV median=" + p(0.5).toFixed(2) + "px p90=" + p(0.9).toFixed(2) + "px max=" + devs[devs.length - 1].toFixed(2) + "px"
    );
  }, 900_000);
});