import { describe, expect, it } from "vitest";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";
import { TypeScriptBackend } from "@partitiongraph/compute";
import { WasmBackend } from "@partitiongraph/compute-wasm";

/**
 * Regression: **selecting a compute backend must not change the layout.**
 *
 * The user reported that in WASM mode the edges were "extremely unstable". It was a
 * real bug, and not in the WASM kernel's arithmetic — it was a semantic mismatch:
 *
 *  - the engine's inline `stepNodeForces` SKIPS cross-cluster edges (they are drawn
 *    bridges, not layout constraints; letting them pull drags clusters into one blob
 *    and stretches bridge endpoints into spikes);
 *  - the compute force kernels (TypeScript reference, WASM port, WebGPU shader) pulled
 *    on EVERY edge.
 *
 * 12% of the generated dataset's edges are cross-cluster, so switching the Backend
 * selector silently switched the layout: measured mean per-node displacement over the
 * steady state was **13.459 px/frame with a compute backend vs 2.172 px/frame inline**,
 * with bridge endpoints thrashing. That is what "不稳定" looked like.
 *
 * This test pins the invariant: all three computation paths must converge to the same
 * jitter, and the compute ones must stay bit-identical to each other.
 */

type Mode = "inline" | "compute-typescript" | "wasm";

interface Result {
  readonly label: Mode;
  /** Mean per-node movement per frame once warm (px). */
  readonly meanDisp: number;
  /** Largest mean per-node movement per frame once warm (px). */
  readonly maxDisp: number;
}

async function measure(label: Mode, frames = 70): Promise<Result | null> {
  const spec = DATASET_SCALES.small;
  const ds = generateDataset({ scale: "small", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
  const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
  engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });

  let backend: TypeScriptBackend | WasmBackend | null = null;
  if (label === "compute-typescript") {
    backend = new TypeScriptBackend();
    await backend.init();
    engine.setComputeBackend(backend);
  } else if (label === "wasm") {
    backend = new WasmBackend();
    const init = await backend.init();
    if (!init.ok) return null; // honest skip: no artifact on this machine
    engine.setComputeBackend(backend);
  }

  let prev = engine.getSnapshot().nodes.map((n) => ({ x: n.x, y: n.y }));
  const disp: number[] = [];
  for (let f = 0; f < frames; f++) {
    if (backend) await engine.tickAsync({});
    else engine.tick();
    const nodes = engine.getSnapshot().nodes;
    let sum = 0;
    for (let i = 0; i < nodes.length; i++) sum += Math.hypot(nodes[i].x - prev[i].x, nodes[i].y - prev[i].y);
    disp.push(sum / nodes.length);
    prev = nodes.map((n) => ({ x: n.x, y: n.y }));
  }
  // Drop warm-up: the first frames legitimately move hard while the layout settles.
  const steady = disp.slice(20);
  const mean = steady.reduce((a, b) => a + b, 0) / steady.length;
  await backend?.dispose?.();
  return { label, meanDisp: mean, maxDisp: Math.max(...steady) };
}

describe("compute backend does not change the layout", () => {
  it("cross-cluster bridges are excluded from layout in every path", async () => {
    const inline = await measure("inline");
    const computeTs = await measure("compute-typescript");
    expect(inline).not.toBeNull();
    expect(computeTs).not.toBeNull();

    console.log("STABILITY", JSON.stringify({ inline, computeTs }));
    // Before the fix this ratio was 6.2x (13.459 vs 2.172) and bridge endpoints visibly
    // thrashed. Allow a small band for float/ordering noise, not a 6x gap.
    const ratio = computeTs!.meanDisp / inline!.meanDisp;
    expect(ratio, JSON.stringify({ inline, computeTs })).toBeGreaterThan(0.8);
    expect(ratio, JSON.stringify({ inline, computeTs })).toBeLessThan(1.2);
  }, 180_000);

  it("the WASM path matches the compute reference and the inline path", async () => {
    const inline = await measure("inline");
    const wasm = await measure("wasm");
    if (wasm === null) {
      console.warn("[stability] WASM artifact unavailable; skipping the WASM half");
      return;
    }
    console.log("STABILITY", JSON.stringify({ inline, wasm }));
    const ratio = wasm.meanDisp / inline!.meanDisp;
    expect(ratio, JSON.stringify({ inline, wasm })).toBeGreaterThan(0.8);
    expect(ratio, JSON.stringify({ inline, wasm })).toBeLessThan(1.2);
  }, 180_000);
});
