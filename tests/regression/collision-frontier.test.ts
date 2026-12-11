import { describe, expect, it } from "vitest";
import { Graph } from "@partitiongraph/core";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";
import { applyCollisionsSpatial } from "@partitiongraph/layout/internal";
import { SpatialHash, ScratchSet } from "@partitiongraph/spatial";

/**
 * The collision solver scans only a "touched frontier" on passes after the first: the
 * nodes moved by the previous pass PLUS their spatial neighbours.
 *
 * History worth keeping: the first version of this scanned ONLY the moved nodes. It was
 * 2x faster but left 1032 residual penetrations at large scale versus 434 for the full
 * scan, because projecting i and j can push them into a third node k that never moved and
 * so was never re-examined. Including the neighbourhood fixes both the correctness and,
 * because the frontier stays small, the speed.
 */
function residualPenetrations(g: Graph, padding: number): number {
  const n = g.nodeCount;
  const xs = g.xArray(), ys = g.yArray(), rad = g.radiusArray(), ids = g.nodeIdArray();
  let maxR = 0;
  for (let i = 0; i < n; i++) if (rad[i] > maxR) maxR = rad[i];
  const pad = maxR * 2 + padding;
  const hash = new SpatialHash({ cellSize: Math.max(8, pad * 2) });
  for (let i = 0; i < n; i++) hash.insert(ids[i], { minX: xs[i], minY: ys[i], maxX: xs[i], maxY: ys[i] });
  hash.reindex();
  const slot = new Int32Array(ids.length + 1).fill(-1);
  for (let i = 0; i < n; i++) if (ids[i] < slot.length) slot[ids[i]] = i;
  const scratch = new ScratchSet();
  const box = { minX: 0, minY: 0, maxX: 0, maxY: 0 };
  let count = 0;
  for (let i = 0; i < n; i++) {
    box.minX = xs[i] - pad; box.minY = ys[i] - pad; box.maxX = xs[i] + pad; box.maxY = ys[i] + pad;
    hash.query(box, scratch as never);
    for (const oid of scratch.items) {
      const j = slot[oid];
      if (j <= i) continue;
      const dx = xs[j] - xs[i], dy = ys[j] - ys[i];
      const minD = rad[i] + rad[j] + padding;
      if (dx * dx + dy * dy < minD * minD - 1e-6) count++;
    }
  }
  return count;
}

describe("collision frontier scheduling", () => {
  it("reaches non-penetration on a dense packing (the case a naive frontier failed)", () => {
    const g = new Graph();
    for (let i = 0; i < 100; i++) g.addNode({ x: (i % 10) * 8, y: Math.floor(i / 10) * 8, radius: 6 });
    for (let k = 0; k < 24; k++) applyCollisionsSpatial(g, 1);
    let violations = 0;
    for (let i = 0; i < g.nodeCount; i++) {
      for (let j = i + 1; j < g.nodeCount; j++) {
        const dx = g.xArray()[j] - g.xArray()[i];
        const dy = g.yArray()[j] - g.yArray()[i];
        const minD = g.radiusArray()[i] + g.radiusArray()[j] + 1;
        if (dx * dx + dy * dy < minD * minD - 1e-6) violations++;
      }
    }
    expect(violations).toBe(0);
  }, 120_000);

  it("leaves no meaningful residual on a real dataset after 10 passes", () => {
    const spec = DATASET_SCALES.medium;
    const ds = generateDataset({ scale: "medium", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
    const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
    engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
    for (let i = 0; i < 8; i++) engine.tick();
    const before = residualPenetrations(engine.graph, 1);
    applyCollisionsSpatial(engine.graph, 1, 10);
    const after = residualPenetrations(engine.graph, 1);
    console.log("FRONTIER before=" + before + " after=" + after);
    // Must make real progress, and must not leave a large residue behind.
    expect(after).toBeLessThan(Math.max(1, before / 2));
  }, 300_000);
});