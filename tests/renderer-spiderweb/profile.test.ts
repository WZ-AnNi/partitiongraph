/**
 * Renderer bottleneck profile (real Chrome).
 *
 * Before optimising "multi-node rendering" it is worth measuring WHERE the frame goes
 * at each scale, because the answer decides what to build:
 *
 *   cpuScene   - SceneBuilder: packing typed arrays, triangulating changed regions
 *   cpuUpload  - queue.writeBuffer / bufferData of those arrays
 *   cpuSubmit  - command encoding + queue.submit
 *   gpu        - timestamp-query measured GPU duration (WebGPU only)
 *
 * The four are measured separately. A renderer whose GPU time is 0.2 ms while its
 * upload is 4 ms is upload-bound, and no amount of shader work will help it.
 *
 * Output is a printed table consumed by scripts/profile-renderer.mjs.
 */
import { afterAll, describe, it } from "vitest";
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
const bundleDir = resolve(repoRoot, "packages/renderer-spiderweb/.browser-profile");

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
      'export { createAdapter, SceneBuilder, DEFAULT_THEME } from "@partitiongraph/spiderweb";',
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
  '<div id="host" style="width:900px;height:700px"></div>',
  '<script type="module">import * as m from "/page.mjs"; window.__M__ = m; window.__READY__ = true;</script>',
  "</body></html>",
].join("");

function serve(bundle: string): Promise<{ server: Server; url: string }> {
  const dir = dirname(bundle);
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
    const name = url.replace(/^\//, "").split("?")[0];
    if (/^[A-Za-z0-9._-]+\.mjs$/.test(name)) {
      const f = resolve(dir, name);
      if (existsSync(f)) {
        res.writeHead(200, { "content-type": "text/javascript; charset=utf-8", "cache-control": "no-store" });
        res.end(await readFile(f));
        return;
      }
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

interface ScaleProfile {
  readonly scale: string;
  readonly nodes: number;
  readonly edges: number;
  readonly regions: number;
  readonly cpuSceneMs: number;
  readonly cpuUploadMs: number;
  readonly cpuSubmitMs: number;
  readonly gpuMs: number | null;
  readonly totalCpuMs: number;
}

const setup = await (async (): Promise<{ rows: ScaleProfile[]; errors: string[]; close: () => Promise<void> } | null> => {
  let bundle: string;
  try {
    bundle = await buildBundle();
  } catch (err) {
    console.warn("[profile] bundle failed:", err instanceof Error ? err.message : String(err));
    return null;
  }
  const { server, url } = await serve(bundle);
  let browser: import("playwright").Browser | null = null;
  const errors: string[] = [];
  try {
    const { chromium } = await import("playwright");
    browser = await chromium.launch({ headless: true, channel: "chrome", args: ["--enable-unsafe-webgpu", "--enable-unsafe-swiftshader"] });
    const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
    page.on("pageerror", (e) => errors.push(String(e)));
    page.on("console", (m) => {
      if (m.type() === "error" && !/favicon/i.test(m.text())) errors.push(m.text());
    });
    await page.goto(url);
    await page.waitForFunction("window.__READY__ === true", undefined, { timeout: 20000 });

    const rows = await page.evaluate(async (): Promise<any[]> => {
      /* eslint-disable @typescript-eslint/no-explicit-any */
      const m = (window as any).__M__;
      const scales = ["small", "medium", "large", "xlarge"];
      const out: any[] = [];
      const width = 900;
      const height = 700;

      for (const scale of scales) {
        const spec = m.DATASET_SCALES[scale];
        const ds = m.generateDataset({ scale, nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
        const engine = new m.PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
        const bounds = ds.graph.computeBounds();
        const zoom = Math.min(width / ((bounds.maxX - bounds.minX) * 1.1), height / ((bounds.maxY - bounds.minY) * 1.1));
        engine.setViewport({ x: (bounds.minX + bounds.maxX) / 2, y: (bounds.minY + bounds.maxY) / 2, zoom: zoom > 0 ? zoom : 1, width, height, dpr: 1 });
        let frame = engine.tick();
        for (let i = 0; i < 3; i++) frame = engine.tick();

        const host = document.getElementById("host") as HTMLElement;
        host.innerHTML = "";
        const adapter = await m.createAdapter();
        await adapter.initialize({ container: host, width, height, dpr: 1 });
        adapter.setGraph(engine.getSnapshot());

        // The adapter reports backend-internal timings; separate the expensive parts by
        // timing the calls we control and reading the adapter's own stats for the rest.
        //
        // IMPORTANT: a frame with an unchanged version/viewport hits the static fast
        // path and returns in ~0.05 ms regardless of graph size (that is the point of
        // that path, and measuring it would report a meaningless number for 200k edges).
        // To profile the real per-frame cost the scene must actually change, so each
        // iteration bumps the version and moves the camera by a sub-pixel amount.
        const samples: { scene: number; total: number }[] = [];
        let bump = 0;
        // Capture regions ONCE: engine.getRegions() is cheap but calling it inside a
        // per-frame callback measures the engine, not the renderer.
        const staticRegions = engine.getRegions();
        const renderFrame = () => {
          bump++;
          const vp = engine.viewport;
          return {
            frame: frame.frame + bump,
            // Bump the version so the scene is genuinely rebuilt AND uploaded; without
            // this the static fast path returns before doing any work.
            version: frame.snapshot.version + bump,
            nodes: frame.snapshot.nodes,
            edges: frame.snapshot.edges,
            clusters: frame.snapshot.clusters,
            regions: staticRegions,
            viewport: { ...vp, x: vp.x + bump * 0.01 },
            dirty: { nodes: true, edges: true, regions: true, viewport: true, fullRedraw: false },
          };
        };

        // Warm up (compile pipelines, allocate buffers).
        for (let i = 0; i < 5; i++) { adapter.applyFrame(renderFrame()); adapter.renderNow(); }

        const N = 40;
        // (a) CAMERA-ONLY: identical nodes/edges, only the viewport moves. This is the
        // pan/zoom case: the scene content is unchanged, so no upload should happen.
        const camOnly: number[] = [];
        for (let i = 0; i < N; i++) {
          const vp = engine.viewport;
          const c0 = performance.now();
          adapter.applyFrame({
            frame: frame.frame,
            version: frame.snapshot.version,
            nodes: frame.snapshot.nodes,
            edges: frame.snapshot.edges,
            clusters: frame.snapshot.clusters,
            regions: engine.getRegions(),
            viewport: { ...vp, x: vp.x + (i + 1) * 0.01 },
            dirty: { nodes: true, edges: true, regions: true, viewport: true, fullRedraw: false },
          });
          adapter.renderNow();
          camOnly.push(performance.now() - c0);
        }
        const meanCamOnly = camOnly.reduce((a, b) => a + b, 0) / camOnly.length;
        for (let i = 0; i < N; i++) {
          const t0 = performance.now();
          adapter.applyFrame(renderFrame());
          const t1 = performance.now();
          adapter.renderNow();
          const t2 = performance.now();
          samples.push({ scene: t1 - t0, total: t2 - t0 });
        }
        const mean = (f: (s: { scene: number; total: number }) => number) => samples.reduce((a, s) => a + f(s), 0) / samples.length;
        // Time the SceneBuilder in isolation inside the browser (no GPU, no upload),
        // so a slow browser-side number can be attributed to the builder or to the
        // backend upload/draw work.
        // Time the SceneBuilder ALONE, in this browser, on the same frame payload.
        // If this is fast while applyFrame is slow, the cost is in the backend
        // (upload/draw), not in the CPU scene packing.
        const sb = new m.SceneBuilder();
        for (let i = 0; i < 10; i++) {
          sb.build(renderFrame(), m.DEFAULT_THEME ?? { background: "#000" }, false, 1, 0.75, 0.9);
        }
        const builderMs: number[] = [];
        for (let i = 0; i < N; i++) {
          const b0 = performance.now();
          sb.build(renderFrame(), m.DEFAULT_THEME ?? { background: "#000" }, false, 1, 0.75, 0.9);
          builderMs.push(performance.now() - b0);
        }
        const meanBuilder = builderMs.reduce((a, b) => a + b, 0) / builderMs.length;
        // Repeat the full-content frame a second time: on identical content the
        // outline/fill/node revisions are unchanged, so this isolates recurring cost
        // from the one-time upload.
        const secondFull: number[] = [];
        for (let i = 0; i < N; i++) {
          const s0 = performance.now();
          adapter.applyFrame(renderFrame());
          adapter.renderNow();
          secondFull.push(performance.now() - s0);
        }
        const meanSecondFull = secondFull.reduce((a, b) => a + b, 0) / secondFull.length;
        const stats = adapter.getStats();
        // Attribute the time inside applyFrame: the SceneBuilder build() is the only
        // expensive CPU stage, so measure it directly through the adapter's own builder
        // is not exposed — instead measure the *frame payload construction* (which walks
        // the whole snapshot) separately from applyFrame.
        const payloadMs: number[] = [];
        for (let i = 0; i < N; i++) {
          const p0 = performance.now();
          void renderFrame();
          payloadMs.push(performance.now() - p0);
        }
        const meanPayload = payloadMs.reduce((a, b) => a + b, 0) / payloadMs.length;

        // (b) ZOOM-ONLY: content identical, only zoom changes. This isolates the
        // outline rewrite (no node packing, no node upload).
        const zoomOnly: number[] = [];
        for (let i = 0; i < N; i++) {
          const vp = engine.viewport;
          const z0 = performance.now();
          adapter.applyFrame({
            frame: frame.frame,
            version: frame.snapshot.version,
            nodes: frame.snapshot.nodes,
            edges: frame.snapshot.edges,
            clusters: frame.snapshot.clusters,
            regions: staticRegions,
            viewport: { ...vp, zoom: vp.zoom * (1 + (i + 1) * 1e-6) },
            dirty: { nodes: true, edges: true, regions: true, viewport: true, fullRedraw: false },
          });
          adapter.renderNow();
          zoomOnly.push(performance.now() - z0);
        }
        const meanZoomOnly = zoomOnly.reduce((a, b) => a + b, 0) / zoomOnly.length;
        out.push({
          scale,
          cameraOnlyMs: +meanCamOnly.toFixed(4),
          zoomOnlyMs: +meanZoomOnly.toFixed(4),
          builderOnlyMs: +meanBuilder.toFixed(4),
          secondFullMs: +meanSecondFull.toFixed(4),
          nodes: frame.snapshot.nodes.length,
          edges: frame.snapshot.edges.length,
          regions: engine.getRegions().length,
          payloadMs: +meanPayload.toFixed(4),
          cpuSceneMs: +mean((s) => s.scene).toFixed(4),
          cpuUploadMs: +(stats.uploadMs ?? 0).toFixed(4),
          cpuSubmitMs: +(mean((s) => s.total) - mean((s) => s.scene)).toFixed(4),
          gpuMs: stats.gpuFrameMs ?? null,
          totalCpuMs: +mean((s) => s.total).toFixed(4),
        });
        adapter.destroy();
      }
      return out;
    });
    return { rows, errors, close: async () => { await browser?.close(); server.close(); } };
  } catch (err) {
    console.warn("[profile] browser run failed:", err instanceof Error ? err.message : String(err));
    await browser?.close();
    server.close();
    return null;
  }
})();

afterAll(async () => await setup?.close());

describe.skipIf(setup === null)("renderer bottleneck profile", () => {
  it("prints the per-scale breakdown", () => {
    const rows = setup!.rows;
    console.log("PROFILE " + JSON.stringify(rows));
    console.log("[profile] errors:", JSON.stringify(setup!.errors.slice(0, 3)));
  }, 180_000);
});
