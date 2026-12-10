import { describe, expect, it } from "vitest";
import { generateDataset } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";
import { WasmBackend } from "@partitiongraph/compute-wasm";

/**
 * Pins the measured fact that decides how force-simulation is routed: on THIS engine the
 * WASM backend is slower than the inline step at every size tested, because the kernel is
 * O(n^2) while the inline step is spatial-indexed (measured: 200M pairs vs 1.17M pairs at
 * 20k nodes -- a 171x difference in work).
 *
 * This guards a documentation claim as much as the code: an earlier report advertised
 * "WASM force-simulation 1.51x faster", which was true only against the deliberately
 * naive TypeScript reference kernel, never against the engine itself.
 *
 * Skips honestly (with a warning) when the WASM artifact is not built.
 */
describe("compute backend crossover (engine, not reference)", () => {
  it("WASM force-simulation is slower than the inline indexed step", async () => {
    const backend = new WasmBackend();
    const init = await backend.init();
    if (!init.ok) {
      console.warn("[crossover] WASM artifact unavailable; skipping");
      return;
    }
    const nodes = 2000;
    const mk = () => generateDataset({ scale: "small", nodes, edges: nodes * 2, clusters: 20, seed: 12345 });

    const ds = mk();
    const e1 = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
    e1.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
    for (let i = 0; i < 4; i++) e1.tick();
    const inline: number[] = [];
    for (let i = 0; i < 5; i++) inline.push(e1.tick().stats.nodeForceMs);

    const ds2 = mk();
    const e2 = new PartitionGraphEngine(ds2.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
    e2.setComputeBackend(backend as never);
    e2.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
    for (let i = 0; i < 4; i++) await e2.tickAsync({});
    const wasm: number[] = [];
    for (let i = 0; i < 5; i++) wasm.push((await e2.tickAsync({})).stats.nodeForceMs);

    const med = (a: number[]): number => {
      const s = a.slice().sort((x, y) => x - y);
      return s[Math.floor(s.length / 2)];
    };
    const mi = med(inline);
    const mw = med(wasm);
    console.log("CROSSOVER n=" + nodes + " inline=" + mi.toFixed(1) + "ms wasm=" + mw.toFixed(1) + "ms ratio=" + (mi / mw).toFixed(2) + "x");
    await (backend as { dispose?: () => Promise<void> }).dispose?.();
    // If the WASM path ever becomes faster here, the routing policy in docs/compute.md
    // needs revisiting -- which is exactly the notification we want.
    expect(mw).toBeGreaterThan(mi);
  }, 600_000);
});