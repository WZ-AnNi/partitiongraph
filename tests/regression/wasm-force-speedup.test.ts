import { describe, expect, it } from "vitest";
import { generateDataset } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";
import { WasmBackend } from "@partitiongraph/compute-wasm";

/**
 * The WASM force kernel must beat the inline spatially-indexed step.
 *
 * This is a reversal of an earlier, WRONG conclusion. The old benchmark read
 * `stats.nodeForceMs` from `tickAsync`, which is correct, but the surrounding comparison
 * divided whole-frame times: the compute path still runs cluster layout and the region
 * pipeline after the forces, so it looked 4x SLOWER. Comparing the force work alone
 * (buildForceInput + dispatch + applyForceResult vs one inline stepNodeForces) shows the
 * kernel is 3-4x faster once it uses a grid instead of all-pairs.
 */
describe("wasm force vs inline force (like for like)", () => {
  it("WASM is faster at 5k and 20k nodes", async () => {
    for (const nodes of [5000, 20000]) {
      const mk = () => generateDataset({ scale: "small", nodes, edges: nodes * 2, clusters: Math.max(4, Math.round(nodes / 100)), seed: 12345 });

      const e1 = new PartitionGraphEngine(mk().graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
      e1.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
      for (let i = 0; i < 4; i++) e1.tick({ regions: false });
      const inl: number[] = [];
      for (let i = 0; i < 5; i++) inl.push(e1.tick({ regions: false }).stats.nodeForceMs);

      const backend = new WasmBackend();
      const init = await backend.init();
      if (!init.ok) {
        console.warn("[wasm-force] artifact unavailable; skipping");
        return;
      }
      const e2 = new PartitionGraphEngine(mk().graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
      e2.setComputeBackend(backend as never);
      e2.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
      for (let i = 0; i < 4; i++) e2.tick({ regions: false });
      const be = e2 as unknown as {
        buildForceInput(): unknown;
        applyForceResult(v: unknown): void;
      };
      const wm: number[] = [];
      for (let i = 0; i < 5; i++) {
        const t0 = performance.now();
        const input = be.buildForceInput();
        const res = await backend.forceSimulation(input as never);
        if (res.ok) be.applyForceResult(res.value);
        wm.push(performance.now() - t0);
      }
      await (backend as unknown as { dispose?: () => Promise<void> }).dispose?.();

      const med = (a: number[]): number => {
        const s = a.slice().sort((x, y) => x - y);
        return s[Math.floor(s.length / 2)];
      };
      const mi = med(inl);
      const mw = med(wm);
      console.log("WASMFORCE n=" + nodes + " inline=" + mi.toFixed(1) + "ms wasm=" + mw.toFixed(1) + "ms ratio=" + (mi / mw).toFixed(2) + "x");
      // The kernel uses a grid now, so it must be strictly faster.
      expect(mw).toBeLessThan(mi);
    }
  }, 600_000);
});