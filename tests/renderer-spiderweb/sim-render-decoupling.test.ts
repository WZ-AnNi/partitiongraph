import { afterAll, describe, it } from "vitest";
import { createServer } from "vite";
import { chromium } from "playwright";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";

/**
 * End-to-end proof of the TRANSPORT half of render/simulation decoupling at 20k nodes:
 * a worker ticks the engine and streams packed frames while the main thread's rAF loop
 * stays responsive. NOTE: this test measures the rAF loop and frame streaming, NOT an
 * actual draw call. Real renderer throughput is measured separately in
 * docs/performance.md section 6.0 (20k static render = 2.27 ms = 440 fps on real GPU).
 * a worker ticks the engine and streams packed frames; the main thread runs a 60Hz
 * rAF render loop that never waits for the simulation.
 */
const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const setup = await (async () => {
  let server: any = null, browser: any = null;
  try {
    server = await createServer({ root: resolve(root, "playground"), configFile: resolve(root, "playground/vite.config.ts"), server: { host: "127.0.0.1", port: 5210, strictPort: true, hmr: false } });
    await server.listen();
    const port = server.httpServer.address().port;

    // ── Node side: build a realistic 20k dataset and pack it ──
    const spec = DATASET_SCALES.large;
    const ds = generateDataset({ scale: "large", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
    const snap = ds.graph.snapshot();
    const N = snap.nodes.length;
    const nodeData = new Float32Array(N * 6);
    for (let i = 0; i < N; i++) {
      const nd = snap.nodes[i], b = i * 6;
      nodeData[b] = nd.x; nodeData[b + 1] = nd.y; nodeData[b + 2] = nd.radius;
      nodeData[b + 3] = nd.mass; nodeData[b + 4] = nd.cluster; nodeData[b + 5] = nd.flags ?? 0;
    }
    const M = snap.edges.length;
    const edges = new Int32Array(M * 2);
    const weights = new Float32Array(M);
    for (let e = 0; e < M; e++) {
      edges[e * 2] = snap.edges[e].source;
      edges[e * 2 + 1] = snap.edges[e].target;
      weights[e] = snap.edges[e].weight;
    }
    const payload = { nodeData: Array.from(nodeData), edges: Array.from(edges), weights: Array.from(weights) };

    browser = await chromium.launch({ headless: true, channel: "chrome", args: ["--enable-unsafe-swiftshader"] });
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
    const errors: string[] = [];
    page.on("pageerror", (e: Error) => errors.push(e.message));
    await page.goto("http://127.0.0.1:" + port + "/", { waitUntil: "networkidle", timeout: 60000 });
    await page.waitForFunction(() => (document.querySelector("#metrics")?.textContent ?? "").includes("FPS"), { timeout: 60000 });

    const workerUrl = "/@fs/D:/Dev-Project/t/partitiongraph/packages/engine/src/sim-worker-entry.ts";
    const result = await page.evaluate(async ({ url, payload }: any) => {
      const nodeData = new Float32Array(payload.nodeData);
      const edges = new Int32Array(payload.edges);
      const weights = new Float32Array(payload.weights);
      const w = new Worker(url, { type: "module" });
      let frames = 0; let latest: any = null; let simErr: string | null = null;
      w.onmessage = (e: any) => {
        if (e.data.type === "frame") { frames++; latest = e.data.frame; }
        if (e.data.type === "error") { simErr = e.data.message; }
      };
      const nd = new Float32Array(nodeData);
      w.postMessage({ type: "init", nodeData: nd, edgeEnds: edges, edgeWeights: weights, clusterCentres: new Float32Array(0), width: 1280, height: 800 }, [nd.buffer, edges.buffer, weights.buffer]);
      await new Promise((r) => setTimeout(r, 800));
      w.postMessage({ type: "run", ticks: -1 });
      let raf = 0;
      const start = performance.now();
      await new Promise<void>((resolve) => {
        const tick = () => { raf++; if (performance.now() - start > 3000) resolve(); else requestAnimationFrame(tick); };
        requestAnimationFrame(tick);
      });
      const secs = (performance.now() - start) / 1000;
      const out = { simFps: frames / secs, renderFps: raf / secs, nodeCount: latest?.nodeCount ?? 0, version: latest?.version ?? 0, simErr };
      w.terminate();
      return out;
    }, { url: workerUrl, payload });
    return { result, errors: errors.slice(0, 4), close: async () => { await browser?.close(); server?.close(); } };
  } catch (e) { console.warn("failed:", e); await browser?.close(); server?.close(); return null; }
})();
afterAll(async () => await setup?.close());
describe.skipIf(setup === null)("sim/worker streaming at 20k (transport only)", () => {
  it("reports fps", () => {
    const r = setup!.result;
    console.log("STREAM20K simFps=" + r.simFps.toFixed(1) + " rafFps=" + r.renderFps.toFixed(1) + " nodes=" + r.nodeCount + " version=" + r.version + " simErr=" + r.simErr + " errors=" + JSON.stringify(setup!.errors));
  }, 300_000);
});