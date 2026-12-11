import { describe, it } from "vitest";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";
import {  } from "@partitiongraph/shape"
import { buildBubbleField, marchingSquares, adaptiveResample } from "@partitiongraph/shape/internal";

/** Split contour (94ms) into field build / marching squares / resample. */
function med(a: number[]) { const s = a.slice().sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; }

describe("contour internals", () => {
  it("times each stage", () => {
    const spec = DATASET_SCALES.large;
    const ds = generateDataset({ scale: "large", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
    const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
    engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
    for (let i = 0; i < 8; i++) engine.tick();
    const snap = engine.getSnapshot();
    const opts = (engine as any).pipelineOptions;

    const fieldT: number[] = [];
    const msT: number[] = [];
    const resampleT: number[] = [];
    const points: number[] = [];
    for (let r = 0; r < 9; r++) {
      let f = 0, m = 0, rs2 = 0, pts = 0;
      for (const cluster of snap.clusters) {
        const t0 = performance.now();
        const bubble = buildBubbleField(snap.nodes, cluster, {
          resolution: (opts as any).contourResolution ?? 72,
        });
        const t1 = performance.now();
        const ms = marchingSquares(bubble.field, { isoLevel: bubble.isoLevel });
        const t2 = performance.now();
        pts += ms.outers.reduce((acc, ring) => acc + ring.length, 0);
        if (ms.outers.length > 0 && ms.outers[0].length > 1) adaptiveResample(ms.outers[0], 18);
        const t3 = performance.now();
        f += t1 - t0; m += t2 - t1; rs2 += t3 - t2;
      }
      if (r > 1) { fieldT.push(f); msT.push(m); resampleT.push(rs2); points.push(pts); }
    }
    console.log(
      "CONTOUR fieldBuild=" + med(fieldT).toFixed(0) + "ms marchingSquares=" + med(msT).toFixed(0) +
      "ms resample=" + med(resampleT).toFixed(0) + "ms contourPts=" + med(points)
    );
  }, 1_500_000);
});