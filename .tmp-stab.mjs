import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";
import { WasmBackend } from "@partitiongraph/compute-wasm";

function stats(engine) {
  const snap = engine.getSnapshot();
  const xs = snap.nodes.map(n => n.x), ys = snap.nodes.map(n => n.y);
  const cx = xs.reduce((a,b)=>a+b,0)/xs.length, cy = ys.reduce((a,b)=>a+b,0)/ys.length;
  // edge length distribution
  const lens = [];
  const byId = new Map(snap.nodes.map(n => [n.id, n]));
  for (const e of snap.edges) {
    const a = byId.get(e.source), b = byId.get(e.target);
    if (a && b) lens.push(Math.hypot(a.x-b.x, a.y-b.y));
  }
  lens.sort((a,b)=>a-b);
  const p = (q) => lens[Math.floor(lens.length*q)];
  const vels = snap.nodes.map(n => Math.hypot(n.id >= 0 ? 0 : 0, 0));
  return {
    center: [cx.toFixed(1), cy.toFixed(1)],
    edgeLen: { p50: p(0.5).toFixed(1), p95: p(0.95).toFixed(1), p99: p(0.99).toFixed(1), max: lens[lens.length-1].toFixed(1) },
    spread: Math.max(...xs.map(x=>Math.abs(x-cx))).toFixed(0),
  };
}

async function run(label, useWasm) {
  const spec = DATASET_SCALES.small;
  const ds = generateDataset({ scale: "small", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
  const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
  engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
  let backend = null;
  if (useWasm) {
    backend = new WasmBackend();
    const init = await backend.init();
    if (!init.ok) { console.log(label, "INIT FAILED", init.error.message); return; }
    engine.setComputeBackend(backend);
  }
  console.log("===", label, "===");
  for (let f = 0; f < 120; f++) {
    if (backend) await engine.tickAsync({}); else engine.tick();
    if (f % 20 === 19) console.log(" frame", f+1, JSON.stringify(stats(engine)), "backend:", engine.forceBackend);
  }
  if (backend) await backend.dispose?.();
}

await run("typescript", false);
await run("wasm", true);
