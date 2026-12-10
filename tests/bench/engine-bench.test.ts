import { describe, it } from "vitest";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";

/**
 * Interleaved arms: both arms run in the same round, so slow periods hit both equally.
 * Warm-up rounds are discarded. Median and spread are both reported -- a wide spread means
 * the number is not trustworthy and must not be quoted.
 */
const WARMUP = 3;
const ROUNDS = 9;

function stats(samples: number[]) {
  const s = samples.slice().sort((a, b) => a - b);
  const median = s[Math.floor(s.length / 2)];
  const p10 = s[Math.floor(s.length * 0.1)];
  const p90 = s[Math.floor(s.length * 0.9)];
  return { median, p10, p90, spread: median > 0 ? (p90 - p10) / median : 0 };
}

function makeEngine(scale: string, spec: any) {
  const ds = generateDataset({ scale: scale as never, nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
  const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
  engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
  for (let i = 0; i < 8; i++) engine.tick();
  return engine;
}

describe("engine benchmark", () => {
  it("reports interleaved medians with spread", () => {
    for (const scale of ["small", "medium", "large"] as const) {
      const spec = DATASET_SCALES[scale];
      const withRegions: number[] = [];
      const withoutRegions: number[] = [];
      const e1 = makeEngine(scale, spec);
      const e2 = makeEngine(scale, spec);
      for (let r = 0; r < WARMUP + ROUNDS; r++) {
        let t0 = performance.now();
        e1.tick();
        const a = performance.now() - t0;
        t0 = performance.now();
        e2.tick({ regions: false });
        const b = performance.now() - t0;
        if (r >= WARMUP) { withRegions.push(a); withoutRegions.push(b); }
      }
      const full = stats(withRegions);
      const layoutOnly = stats(withoutRegions);
      const pipeline = full.median - layoutOnly.median;
      const flag = full.spread > 0.25 ? " NOISY" : "";
      console.log(
        "BENCH " + scale.padEnd(7) +
        " full=" + full.median.toFixed(0) + "ms [" + full.p10.toFixed(0) + "-" + full.p90.toFixed(0) + "]" +
        " layoutOnly=" + layoutOnly.median.toFixed(0) + "ms" +
        " pipeline~=" + pipeline.toFixed(0) + "ms" +
        " spread=" + (full.spread * 100).toFixed(0) + "%" + flag
      );
    }
  }, 1_800_000);
});