import { describe, it } from "vitest";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";
import { buildBubbleField, marchingSquares } from "@partitiongraph/shape";

/**
 * Cost vs resolution, and how much the contour actually MOVES when resolution is halved.
 * If a 36-cell field produces a contour within a fraction of a pixel of the 72-cell one,
 * the higher resolution is wasted.
 */
function maxContourDeviation(snap: any, cluster: any, resLo: number, resHi: number): number {
  const hi = buildBubbleField(snap.nodes, cluster, { resolution: resHi, members: cluster.members ? undefined : undefined });
  const hs = marchingSquares(hi.field, { isoLevel: hi.isoLevel });
  const lo = buildBubbleField(snap.nodes, cluster, { resolution: resLo });
  const ls = marchingSquares(lo.field, { isoLevel: lo.isoLevel });
  const hiRing = hs.outers[0] ?? [];
  const loRing = ls.outers[0] ?? [];
  if (hiRing.length === 0 || loRing.length === 0) return NaN;
  // For each low-res vertex, distance to nearest high-res vertex.
  let worst = 0;
  for (const p of loRing) {
    let best = Infinity;
    for (const q of hiRing) {
      const d = Math.hypot(p.x - q.x, p.y - q.y);
      if (d < best) best = d;
    }
    if (best > worst) worst = best;
  }
  return worst;
}

describe("resolution vs accuracy", () => {
  it("compares contour deviation across resolutions", () => {
    const spec = DATASET_SCALES.medium;
    const ds = generateDataset({ scale: "medium", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
    const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
    engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
    for (let i = 0; i < 8; i++) engine.tick();
    const snap = engine.getSnapshot();
    for (const lo of [18, 24, 36, 48]) {
      const devs: number[] = [];
      const costs: number[] = [];
      for (const cluster of snap.clusters.slice(0, 12)) {
        const t0 = performance.now();
        const d = maxContourDeviation(snap, cluster, lo, 96);
        costs.push(performance.now() - t0);
        if (Number.isFinite(d)) devs.push(d);
      }
      devs.sort((a, b) => a - b);
      console.log(
        "RESDEV lo=" + String(lo).padStart(2) + " medianMaxDeviation=" + (devs[Math.floor(devs.length / 2)] ?? NaN).toFixed(2) +
        "px p90=" + (devs[Math.floor(devs.length * 0.9)] ?? NaN).toFixed(2) + "px"
      );
    }
  }, 900_000);
});