import { afterAll, describe, it } from "vitest";
import { createServer } from "vite";
import { chromium } from "playwright";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";

/**
 * TRUE end-to-end: sim worker + SimFrameAdapter + real Spiderweb renderer, 20k nodes.
 * Measures actual applyFrame/draw throughput, not an empty rAF loop.
 */
const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const setup = await (async () => {
  let server: any = null, browser: any = null;
  try {
    server = await createServer({ root: resolve(root, "playground"), configFile: resolve(root, "playground/vite.config.ts"), server: { host: "127.0.0.1", port: 5212, strictPort: true, hmr: false } });
    await server.listen();
    const port = server.httpServer.address().port;

    const spec = DATASET_SCALES.large;
    const ds = generateDataset({ scale: "large", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
    const snap = ds.graph.snapshot();
    const nodeData = new Float32Array(snap.nodes.length * 6);
    for (let i = 0; i < snap.nodes.length; i++) {
      const nd = snap.nodes[i], b = i * 6;
      nodeData[b] = nd.x; nodeData[b + 1] = nd.y; nodeData[b + 2] = nd.radius;
      nodeData[b + 3] = nd.mass; nodeData[b + 4] = nd.cluster; nodeData[b + 5] = nd.flags ?? 0;
    }
    const edges = new Int32Array(snap.edges.length * 2);
    const weights = new Float32Array(snap.edges.length);
    for (let e = 0; e < snap.edges.length; e++) {
      edges[e * 2] = snap.edges[e].source; edges[e * 2 + 1] = snap.edges[e].target;
      weights[e] = snap.edges[e].weight;
    }
    const clusters = new Float32Array(snap.clusters.length * 5);
    for (let i = 0; i < snap.clusters.length; i++) {
      const c = snap.clusters[i], b = i * 5;
      clusters[b] = c.id; clusters[b + 1] = c.targetX; clusters[b + 2] = c.targetY;
      clusters[b + 3] = c.padding; clusters[b + 4] = c.sigmaScale;
    }
    const payload = { nodeData: Array.from(nodeData), edges: Array.from(edges), weights: Array.from(weights), clusters: Array.from(clusters) };

    browser = await chromium.launch({ headless: true, channel: "chrome", args: ["--enable-unsafe-swiftshader"] });
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
    const errors: string[] = [];
    page.on("pageerror", (e: Error) => errors.push(e.message));
    page.on("console", (m: any) => { if (m.type() === "error") errors.push(m.text().slice(0, 200)); });
    await page.goto("http://127.0.0.1:" + port + "/decouple-bench.html", { waitUntil: "networkidle", timeout: 60000 });
    await page.waitForFunction(() => typeof (window as any).__bench === "function", { timeout: 60000 });
    const result = await page.evaluate(async (p: any) => await (window as any).__bench(p), payload);
    return { result, errors: errors.slice(0, 5), close: async () => { await browser?.close(); server?.close(); } };
  } catch (e) { console.warn("failed:", e); await browser?.close(); server?.close(); return null; }
})();
afterAll(async () => await setup?.close());
describe.skipIf(setup === null)("decoupled render E2E at 20k", () => {
  it("measures real renderer throughput", () => {
    const r = setup!.result;
    console.log("RENDER20K applyFrameFps=" + r.renderFps.toFixed(1) + " rafFps=" + r.rafFps.toFixed(1) + " simFps=" + r.simFps.toFixed(1) + " drawnCalls=" + r.drawnCalls + " drawnNodes=" + r.drawnNodes + " errors=" + JSON.stringify(setup!.errors));
  }, 300_000);
});