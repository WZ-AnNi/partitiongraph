import { describe, expect, it } from "vitest";
import { generateDataset } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";

/**
 * Core-cost stage benchmark.
 *
 * This is a *measurement*, not a regression gate with a tight budget: CI machines
 * differ too much for a tight threshold to be honest. It asserts only the
 * structural contract (frames remain valid) plus a generous ceiling that catches
 * order-of-magnitude regressions. The printed JSON is the number to compare
 * between commits — the printed stage timings are the recorded baseline.
 *
 * Run alone:
 *   npx vitest run tests/bench/core-stages.test.ts
 */

function median(a: readonly number[]): number {
  const s = a.slice().sort((x, y) => x - y);
  return s[Math.floor(s.length / 2)];
}

describe("core stage benchmark (5k nodes / 30 clusters)", () => {
  it("reports per-stage medians and stays valid", () => {
    const ds = generateDataset({ nodes: 5000, edges: 15000, clusters: 30, seed: 12345 });
    const engine = new PartitionGraphEngine(ds.graph, {
      isolationMode: "strict-envelope",
      minimumSpacing: 24,
    });
    const WARM = 10;
    const FRAMES = 40;
    for (let i = 0; i < WARM; i++) engine.tick();

    const t = {
      total: [] as number[],
      force: [] as number[],
      cluster: [] as number[],
      pipeline: [] as number[],
      envelope: [] as number[],
      contour: [] as number[],
      validate: [] as number[],
    };
    let valid = true;
    for (let i = 0; i < FRAMES; i++) {
      const f = engine.tick();
      valid = valid && f.valid;
      t.total.push(f.stats.totalMs);
      t.force.push(f.stats.nodeForceMs);
      t.cluster.push(f.stats.clusterLayoutMs);
      t.pipeline.push(f.stats.pipelineMs);
      t.envelope.push(f.timings.envelopeMs);
      t.contour.push(f.timings.contourMs);
      t.validate.push(f.timings.validateMs);
    }

    const result = {
      nodes: 5000,
      clusters: 30,
      valid,
      totalMs: +median(t.total).toFixed(2),
      forceMs: +median(t.force).toFixed(2),
      clusterMs: +median(t.cluster).toFixed(2),
      pipelineMs: +median(t.pipeline).toFixed(2),
      envelopeMs: +median(t.envelope).toFixed(2),
      contourMs: +median(t.contour).toFixed(2),
      validateMs: +median(t.validate).toFixed(2),
      fps: +(1000 / median(t.total)).toFixed(1),
    };
    console.log("CORE_STAGE_BENCH " + JSON.stringify(result));

    expect(valid).toBe(true);
    // Generous ceiling: this machine measures ~43 ms; 500 ms is an order of
    // magnitude away and only fires on a real algorithmic regression.
    expect(result.totalMs).toBeLessThan(500);
  }, 120_000);
});
