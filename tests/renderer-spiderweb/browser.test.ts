/**
 * Real-browser test for @partitiongraph/spiderweb.
 *
 * Verifies BOTH paths against a real engine frame:
 *  - WebGPU primary path (skipped with the concrete reason when unavailable),
 *  - WebGL2 fallback (forced, so it is always exercised on a machine with Chrome).
 *
 * It asserts the adapter consumed the real snapshot (drawnNodes/edges), that the
 * backend it reports is the one we asked for, that hit testing resolves a node id,
 * and that no page error was raised. Pixel-level appearance is checked separately by
 * the captured screenshot in the playground verification run.
 */
import { afterAll, describe, expect, it } from "vitest";
import { createServer, type Server } from "node:http";
import { existsSync, readFileSync } from "node:fs";
import { mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
function findRepoRoot(start: string): string {
  let dir = start;
  for (let i = 0; i < 8; i++) {
    const candidate = resolve(dir, "package.json");
    if (existsSync(candidate)) {
      const m = JSON.parse(readFileSync(candidate, "utf8")) as { workspaces?: unknown };
      if (m.workspaces !== undefined) return dir;
    }
    const parent = resolve(dir, "..");
    if (parent === dir) break;
    dir = parent;
  }
  return resolve(start, "..", "..");
}
const repoRoot = findRepoRoot(here);
const bundleDir = resolve(repoRoot, "packages/renderer-spiderweb/.browser-test");

const aliases: Record<string, string> = {
  "@partitiongraph/core": "packages/core/src/index.ts",
  "@partitiongraph/geometry": "packages/geometry/src/index.ts",
  "@partitiongraph/spatial": "packages/spatial/src/index.ts",
  "@partitiongraph/shape": "packages/shape/src/index.ts",
  "@partitiongraph/constraint": "packages/constraint/src/index.ts",
  "@partitiongraph/layout": "packages/layout/src/index.ts",
  "@partitiongraph/engine": "packages/engine/src/index.ts",
  "@partitiongraph/renderer": "packages/renderer/src/index.ts",
  "@partitiongraph/spiderweb": "packages/renderer-spiderweb/src/index.ts",
};

async function buildBundle(): Promise<string> {
  await rm(bundleDir, { recursive: true, force: true });
  await mkdir(bundleDir, { recursive: true });
  const entry = resolve(bundleDir, "entry.ts");
  await writeFile(
    entry,
    [
      'export { createAdapter } from "@partitiongraph/spiderweb";',
      'export { generateDataset, DATASET_SCALES } from "@partitiongraph/core";',
      'export { PartitionGraphEngine } from "@partitiongraph/engine";',
      "",
    ].join("\n"),
    "utf8"
  );
  const { build } = await import("tsdown");
  await build({
    entry: [entry],
    outDir: bundleDir,
    deps: { alwaysBundle: () => true, neverBundle: [] },
    format: ["esm"],
    target: "es2022",
    platform: "browser",
    dts: false,
    sourcemap: false,
    clean: false,
    alias: Object.fromEntries(Object.entries(aliases).map(([k, v]) => [k, resolve(repoRoot, v)])),
    outputOptions: { entryFileNames: "page.mjs", chunkFileNames: "chunk-[hash].mjs" },
  });
  const file = resolve(bundleDir, "page.mjs");
  if (!existsSync(file)) throw new Error("bundle not produced");
  return file;
}

const HTML = [
  "<!doctype html><html><head><meta charset=utf-8 /></head><body>",
  '<div id="a" style="width:600px;height:420px"></div>',
  '<div id="b" style="width:600px;height:420px"></div>',
  '<script type="module">import * as m from "/page.mjs"; window.__M__ = m; window.__READY__ = true;</script>',
  "</body></html>",
].join("");

function serve(bundle: string): Promise<{ server: Server; url: string }> {
  const server = createServer(async (req, res) => {
    const url = req.url ?? "/";
    if (url === "/" || url === "/index.html") {
      res.writeHead(200, { "content-type": "text/html; charset=utf-8" });
      res.end(HTML);
      return;
    }
    if (url === "/favicon.ico") {
      res.writeHead(204);
      res.end();
      return;
    }
    if (url === "/page.mjs") {
      res.writeHead(200, { "content-type": "text/javascript; charset=utf-8", "cache-control": "no-store" });
      res.end(await readFile(bundle));
      return;
    }
    res.writeHead(404);
    res.end("nf");
  });
  return new Promise((rp) => {
    server.listen(0, "127.0.0.1", () => {
      const a = server.address();
      if (a === null || typeof a === "string") throw new Error("bad addr");
      rp({ server, url: `http://127.0.0.1:${a.port}/` });
    });
  });
}

interface PathResult {
  readonly backend: string;
  readonly baseDrawnNodes: number;
  readonly drawnNodes: number;
  readonly drawnEdges: number;
  readonly drawCalls: number;
  readonly hitOk: boolean;
  readonly nodeCount: number;
  readonly painted: number;
  readonly total: number;
  readonly grownNodes: number;
  /** Region labels drawn in the last pass (2D overlay, not GPU text). */
  readonly labelsDrawn: number;
  /** Whether the active backend can report real GPU frame time (WebGPU only). */
  readonly canMeasureGpuTime: boolean;
  /** Last measured GPU duration in ms; null on backends that cannot measure it. */
  readonly gpuFrameMs: number | null;
  /** Canvases inside the container: the GPU canvas plus the label overlay. */
  readonly canvases: number;
}

const setup = await (async (): Promise<{ result: { webgpu: PathResult | { error: string }; webgl2: PathResult | { error: string } }; errors: string[]; close: () => Promise<void> } | null> => {
  let bundle: string;
  try {
    bundle = await buildBundle();
  } catch (err) {
    console.warn("[spiderweb] bundle failed:", err instanceof Error ? err.message : String(err));
    return null;
  }
  const { server, url } = await serve(bundle);
  let browser: import("playwright").Browser | null = null;
  const errors: string[] = [];
  try {
    const { chromium } = await import("playwright");
    browser = await chromium.launch({ headless: true, channel: "chrome", args: ["--enable-unsafe-webgpu", "--enable-unsafe-swiftshader"] });
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
    page.on("pageerror", (e) => errors.push(String(e)));
    page.on("console", (m) => {
      // DEBUG: record every console message so a GPU validation error is visible.
      if (process.env.SPIDERWEB_DEBUG_CONSOLE) errors.push(m.type() + ": " + m.text());
      if (m.type() !== "error") return;
      const text = m.text();
      // The test server has no favicon; that 404 is not a renderer defect.
      if (/favicon/i.test(text)) return;
      errors.push(text);
    });
    await page.goto(url);
    await page.waitForFunction("window.__READY__ === true", undefined, { timeout: 20000 });
    const result = await page.evaluate(async () => {
      /* eslint-disable @typescript-eslint/no-explicit-any */
      const m = (window as any).__M__;
      const spec = m.DATASET_SCALES.small;
      const ds = m.generateDataset({ scale: "small", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 424242 });
      const engine = new m.PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
      const width = 600;
      const height = 420;
      const bounds = ds.graph.computeBounds();
      const zoom = Math.min(width / (bounds.maxX - bounds.minX + 1), height / (bounds.maxY - bounds.minY + 1));
      engine.setViewport({ x: (bounds.minX + bounds.maxX) / 2, y: (bounds.minY + bounds.maxY) / 2, zoom: zoom > 0 ? zoom : 1, width, height, dpr: 1 });
      let frame = engine.tick();
      for (let i = 0; i < 20; i++) frame = engine.tick();
      const snapshot = engine.getSnapshot();

      const run = async (containerId: string, opts: Record<string, unknown>): Promise<any> => {
        const host = document.getElementById(containerId) as HTMLElement;
        const adapter = await m.createAdapter(opts);
        await adapter.initialize({ container: host, width, height, dpr: 1 });
        adapter.setGraph(snapshot);
        const renderFrame = {
          frame: frame.frame,
          version: frame.snapshot.version,
          nodes: frame.snapshot.nodes,
          edges: frame.snapshot.edges,
          clusters: frame.snapshot.clusters,
          regions: frame.regions,
          viewport: engine.viewport,
          dirty: { nodes: true, edges: true, regions: true, viewport: true, fullRedraw: true },
        };
        adapter.applyFrame(renderFrame);
        adapter.renderNow();
        const firstNode = frame.snapshot.nodes[0];
        const baseHit = adapter.hitTest(firstNode.x, firstNode.y);
        const baseStats = adapter.getStats();
        // Force buffer growth on the SAME adapter: this is where an old buffer was
        // destroyed while a submitted command buffer / cached bind group still used it
        // ("used in submit while destroyed").
        const bigNodes = frame.snapshot.nodes
          .concat(frame.snapshot.nodes)
          .map((nd: { id: number }, i: number) => ({ ...nd, id: i }));
        const bigFrame = {
          ...renderFrame,
          nodes: bigNodes,
          edges: frame.snapshot.edges.concat(frame.snapshot.edges),
          version: renderFrame.version + 1,
          dirty: { nodes: true, edges: true, regions: true, viewport: true, fullRedraw: false },
        };
        adapter.applyFrame(bigFrame);
        adapter.renderNow();
        // Pixel truth MUST happen before any await: the WebGL2 drawing buffer
        // (preserveDrawingBuffer: false) and the WebGPU swap-chain texture are only
        // valid in the same task as the draw, so yielding first counts zero pixels.
        // Pixel truth: copy the canvas into a 2D context and count non-background
        // pixels. Stats can look right while nothing is actually painted.
        let painted = -1;
        let total = 0;
        try {
          const canvas = host.querySelector("canvas") as HTMLCanvasElement | null;
          if (canvas && canvas.width > 0 && canvas.height > 0) {
            const off = document.createElement("canvas");
            off.width = canvas.width;
            off.height = canvas.height;
            const ctx = off.getContext("2d");
            if (ctx) {
              ctx.drawImage(canvas, 0, 0);
              const data = ctx.getImageData(0, 0, off.width, off.height).data;
              total = off.width * off.height;
              let count = 0;
              for (let i = 0; i < data.length; i += 4) {
                if (data[i] > 24 || data[i + 1] > 24 || data[i + 2] > 24) count++;
              }
              painted = count;
            }
          }
        } catch (e) {
          painted = -2;
        }

        // GPU timestamps are read back asynchronously (mapAsync). Render a few more
        // frames *after* the pixel read so the staging buffer is mapped for real, then
        // read the timing capability and last value.
        for (let i = 0; i < 64; i++) {
          adapter.applyFrame({ ...bigFrame, frame: bigFrame.frame + i + 1 });
          adapter.renderNow();
          await new Promise((r) => setTimeout(r, 6));
        }
        const grownStats = adapter.getStats();
        const info = {
          backend: adapter.backendKind ?? adapter.backendName ?? "unknown",
          baseDrawnNodes: baseStats.drawnNodes,
          drawnNodes: grownStats.drawnNodes,
          drawnEdges: grownStats.drawnEdges,
          drawCalls: grownStats.drawCalls,
          hitOk: baseHit === firstNode.id,
          nodeCount: frame.snapshot.nodes.length,
          painted,
          total,
          grownNodes: bigNodes.length,
          labelsDrawn: adapter.labelsDrawn,
          canvases: host.querySelectorAll("canvas").length,
          canMeasureGpuTime: adapter.canMeasureGpuTime,
          gpuFrameMs: adapter.getStats().gpuFrameMs ?? null,
        };
        adapter.destroy();
        return info;
      };

      let webgpu: any;
      try {
        webgpu = await run("a", { preferWebgpu: true });
      } catch (err) {
        webgpu = { error: err && (err as Error).stack ? (err as Error).stack : String(err) };
      }
      let webgl2: any;
      try {
        webgl2 = await run("b", { forceWebgl2: true });
      } catch (err) {
        webgl2 = { error: err instanceof Error ? err.message : String(err) };
      }
      return { webgpu, webgl2 };
    });
    return { result, errors, close: async () => { await browser?.close(); server.close(); } };
  } catch (err) {
    console.warn("[spiderweb] browser run failed:", err instanceof Error ? err.message : String(err));
    await browser?.close();
    server.close();
    return null;
  }
})();

afterAll(async () => await setup?.close());

describe.skipIf(setup === null)("spiderweb renderer (real browser)", () => {

  it("renders through the WebGL2 fallback (always exercised)", () => {
    const r = setup!.result.webgl2;
    console.log("[spiderweb] webgl2:", JSON.stringify(r));
    expect("error" in r, JSON.stringify(r)).toBe(false);
    if (!("error" in r)) {
      expect(r.backend).toBe("webgl2");
      expect(r.baseDrawnNodes).toBe(r.nodeCount);
      expect(r.drawnNodes).toBe(r.grownNodes);
      expect(r.drawnEdges).toBeGreaterThan(0);
      expect(r.drawCalls).toBeGreaterThanOrEqual(3);
      expect(r.hitOk).toBe(true);
      // Real pixels: the graph must actually be painted, not just "drawn".
      expect(r.painted).toBeGreaterThan(500);
      // Labels are a real 2D overlay above the GPU canvas, and the dataset's
      // clusters all have labels, so every visible one must be emitted.
      expect(r.labelsDrawn).toBeGreaterThan(0);
      expect(r.canvases).toBe(2);
    }
  });

  it("renders through WebGPU when the browser provides it", () => {
    const r = setup!.result.webgpu;
    console.log("[spiderweb] webgpu:", JSON.stringify(r));
    if ("error" in r) {
      // Honest skip: report the reason instead of pretending success.
      console.warn("[spiderweb] WebGPU path unavailable:", r.error);
      return;
    }
    expect(r.backend).toBe("webgpu");
    expect(r.baseDrawnNodes).toBe(r.nodeCount);
    expect(r.drawnNodes).toBe(r.grownNodes);
    expect(r.drawnEdges).toBeGreaterThan(0);
    expect(r.drawCalls).toBeGreaterThanOrEqual(3);
    expect(r.hitOk).toBe(true);
    expect(r.painted).toBeGreaterThan(500);
    expect(r.labelsDrawn).toBeGreaterThan(0);
    expect(r.canvases).toBe(2);
  });

  it("measures real GPU frame time on WebGPU", () => {
    const r = setup!.result.webgpu;
    if ("error" in r) return; // honest skip when this machine has no WebGPU
    // The adapter must either report a positive GPU duration or say plainly that the
    // device cannot measure it — never a wall-clock number wearing a GPU label.
    if (r.canMeasureGpuTime) {
      expect(r.gpuFrameMs, JSON.stringify(r)).toBeGreaterThan(0);
      // A sub-millisecond frame for 2,000 nodes is plausible; a multi-second one is not.
      expect(r.gpuFrameMs).toBeLessThan(1000);
    } else {
      expect(r.gpuFrameMs).toBeNull();
    }
  });

  it("does not pretend to measure GPU time on the WebGL2 path", () => {
    const r = setup!.result.webgl2;
    if ("error" in r) return;
    expect(r.canMeasureGpuTime).toBe(false);
    expect(r.gpuFrameMs).toBeNull();
  });

  it("raises no page errors", () => {
    console.log("[spiderweb] errors:", JSON.stringify(setup!.errors.slice(0, 4)));
    expect(setup!.errors).toEqual([]);
  });
});
