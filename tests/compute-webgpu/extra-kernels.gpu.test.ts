/**
 * GPU correctness test for the extra WebGPU kernels (vector ops, Chaikin spline,
 * polygon offset). Mirrors the bubble-field GPU test's philosophy: build a real
 * page bundle, serve it over http://127.0.0.1 (a secure context, so navigator.gpu
 * exists), drive real Chrome, and compare the GPU result against the TypeScript
 * reference computed in that same page on the same input.
 *
 * f32 vs f64: the GPU is f32, the reference is f64, so a small *relative* tolerance
 * is declared and asserted rather than bit-equality.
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
      const manifest = JSON.parse(readFileSync(candidate, "utf8")) as { workspaces?: unknown };
      if (manifest.workspaces !== undefined) return dir;
    }
    const parent = resolve(dir, "..");
    if (parent === dir) break;
    dir = parent;
  }
  return resolve(start, "..", "..");
}
const repoRoot = findRepoRoot(here);
const bundleDir = resolve(repoRoot, "packages/compute-webgpu/.gpu-test-bundle-extra");

const aliases: Record<string, string> = {
  "@partitiongraph/core": "packages/core/src/index.ts",
  "@partitiongraph/geometry": "packages/geometry/src/index.ts",
  "@partitiongraph/spatial": "packages/spatial/src/index.ts",
  "@partitiongraph/shape": "packages/shape/src/index.ts",
  "@partitiongraph/constraint": "packages/constraint/src/index.ts",
  "@partitiongraph/layout": "packages/layout/src/index.ts",
  "@partitiongraph/engine": "packages/engine/src/index.ts",
  "@partitiongraph/renderer": "packages/renderer/src/index.ts",
  "@partitiongraph/compute": "packages/compute/src/index.ts",
  "@partitiongraph/compute-webgpu": "packages/compute-webgpu/src/index.ts",
};

async function buildPageBundle(): Promise<string> {
  await rm(bundleDir, { recursive: true, force: true });
  await mkdir(bundleDir, { recursive: true });
  const entry = resolve(bundleDir, "entry.ts");
  await writeFile(
    entry,
    ['export { WebGpuBackend } from "@partitiongraph/compute-webgpu";', 'export { TypeScriptBackend } from "@partitiongraph/compute";', ""].join("\n"),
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
    outputOptions: { entryFileNames: "page-bundle.mjs", chunkFileNames: "page-chunk-[hash].mjs" },
  });
  const file = resolve(bundleDir, "page-bundle.mjs");
  if (!existsSync(file)) throw new Error("bundle not produced");
  return file;
}

const PAGE_HTML = [
  "<!doctype html><html><head><meta charset=utf-8 /></head><body>",
  '<script type="module">import * as mod from "/page-bundle.mjs"; window.__MODULE__ = mod; window.__READY__ = true;</script>',
  "</body></html>",
].join("");

function createPageServer(bundlePath: string): Promise<{ server: Server; url: string }> {
  const server = createServer(async (req, res) => {
    const url = req.url ?? "/";
    if (url === "/" || url === "/index.html") {
      res.writeHead(200, { "content-type": "text/html; charset=utf-8", "cache-control": "no-store" });
      res.end(PAGE_HTML);
      return;
    }
    if (url === "/page-bundle.mjs") {
      const code = await readFile(bundlePath);
      res.writeHead(200, { "content-type": "text/javascript; charset=utf-8", "cache-control": "no-store" });
      res.end(code);
      return;
    }
    res.writeHead(404);
    res.end("not found");
  });
  return new Promise((rp) => {
    server.listen(0, "127.0.0.1", () => {
      const a = server.address();
      if (a === null || typeof a === "string") throw new Error("bad address");
      rp({ server, url: `http://127.0.0.1:${a.port}/` });
    });
  });
}

interface Outcome {
  readonly ok: boolean;
  readonly skipReason?: string;
  readonly kernels?: string[];
  readonly vector?: { maxAbs: number; dotRel: number; ok: boolean };
  readonly spline?: { maxAbs: number; sizesMatch: boolean; ok: boolean };
  readonly offset?: { maxAbs: number; ok: boolean };
  readonly distance?: { maxAbs: number; ok: boolean };
  readonly intersection?: { flagsMatch: boolean; countsMatch: boolean; ok: boolean };
  readonly spatialHash?: { bucketOfMatch: boolean; membershipMatch: boolean; permutation: boolean; ok: boolean };
}

const setup = await (async (): Promise<{ outcome: Outcome; close: () => Promise<void> } | null> => {
  let bundlePath: string;
  try {
    bundlePath = await buildPageBundle();
  } catch (err) {
    console.warn("[gpu-extra] bundle build failed:", err instanceof Error ? err.message : String(err));
    return null;
  }
  const { server, url } = await createPageServer(bundlePath);
  let browser: import("playwright").Browser | null = null;
  try {
    const { chromium } = await import("playwright");
    browser = await chromium.launch({ headless: true, channel: "chrome", args: ["--enable-unsafe-webgpu", "--enable-unsafe-swiftshader"] });
    const page = await browser.newPage();
    await page.goto(url);
    await page.waitForFunction("window.__READY__ === true", undefined, { timeout: 20_000 });
    const outcome = (await page.evaluate(async () => {
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const mod = (window as any).__MODULE__;
      const { WebGpuBackend, TypeScriptBackend } = mod;
      const gpu = new WebGpuBackend();
      const init = await gpu.init();
      if (!init.ok) return { ok: false, skipReason: "WebGPU unavailable: " + init.error.code };
      const ref = new TypeScriptBackend();
      const kernels = Array.from(gpu.capabilities.kernels) as string[];

      const square = (x: number, y: number, w: number) => [x, y, x + w, y, x + w, y + w, x, y + w];

      // vector-ops-batch
      const va = new Float32Array(512), vb = new Float32Array(512);
      for (let i = 0; i < 512; i++) { va[i] = Math.sin(i) * 3; vb[i] = Math.cos(i * 0.7) * 2; }
      const vIn = { a: va, b: vb, alpha: 1.7 };
      const vRef = await ref.vectorOpsBatch(vIn);
      const vGpu = await gpu.vectorOpsBatch(vIn);
      let vMaxAbs = 0;
      if (vRef.ok && vGpu.ok) for (let i = 0; i < va.length; i++) vMaxAbs = Math.max(vMaxAbs, Math.abs(vRef.value.out[i] - vGpu.value.out[i]));
      const dotRel = vRef.ok && vGpu.ok ? Math.abs(vRef.value.dot - vGpu.value.dot) / Math.max(1, Math.abs(vRef.value.dot)) : Infinity;

      // spline-batch
      const rings: number[] = [];
      for (let i = 0; i < 16; i++) rings.push(...square(i * 12, (i % 3) * 9, 8));
      const sIn = { vertices: Float32Array.from(rings), ringSizes: new Int32Array(16).fill(4) };
      const sRef = await ref.splineBatch(sIn);
      const sGpu = await gpu.splineBatch(sIn);
      let sMaxAbs = 0;
      let sizesMatch = false;
      if (sRef.ok && sGpu.ok) {
        for (let i = 0; i < sRef.value.vertices.length; i++) sMaxAbs = Math.max(sMaxAbs, Math.abs(sRef.value.vertices[i] - sGpu.value.vertices[i]));
        sizesMatch = sRef.value.ringSizes.length === sGpu.value.ringSizes.length && sRef.value.ringSizes.every((v: number, i: number) => v === sGpu.value.ringSizes[i]);
      }

      // polygon-offset-batch
      const oIn = { vertices: Float32Array.from(rings), ringSizes: new Int32Array(16).fill(4), deltas: new Float32Array(16).fill(1.5), miterLimit: 2 };
      const oRef = await ref.polygonOffsetBatch(oIn);
      const oGpu = await gpu.polygonOffsetBatch(oIn);
      let oMaxAbs = 0;
      if (oRef.ok && oGpu.ok) for (let i = 0; i < oRef.value.vertices.length; i++) oMaxAbs = Math.max(oMaxAbs, Math.abs(oRef.value.vertices[i] - oGpu.value.vertices[i]));

      // polygon-distance-batch and polygon-intersection-batch over the same rings.
      const pdIn = { vertices: Float32Array.from(rings), ringSizes: new Int32Array(16).fill(4), pairs: (() => { const p = new Int32Array(32); for (let i = 0; i < 16; i++) { p[i*2] = i; p[i*2+1] = (i + 2) % 16; } return p; })() };
      const pdRef = await ref.polygonDistanceBatch(pdIn);
      const pdGpu = await gpu.polygonDistanceBatch(pdIn);
      let pdMaxAbs = 0;
      if (pdRef.ok && pdGpu.ok) for (let i = 0; i < pdRef.value.distances.length; i++) pdMaxAbs = Math.max(pdMaxAbs, Math.abs(pdRef.value.distances[i] - pdGpu.value.distances[i]));

      const piIn = { vertices: Float32Array.from(rings), ringSizes: new Int32Array(16).fill(4), pairs: pdIn.pairs };
      const piRef = await ref.polygonIntersectionBatch(piIn);
      const piGpu = await gpu.polygonIntersectionBatch(piIn);
      let flagsMatch = false, countsMatch = false;
      if (piRef.ok && piGpu.ok) {
        flagsMatch = piRef.value.flags.length === piGpu.value.flags.length && piRef.value.flags.every((v: number, i: number) => v === piGpu.value.flags[i]);
        countsMatch = piRef.value.intersectingPairs === piGpu.value.intersectingPairs;
      }

      // spatial-hash-build: bucketOf is deterministic; intra-bucket ORDER is not
      // (atomic scatter), so compare bucketOf exactly and membership as SETS.
      const shn = 1000;
      const shx = new Float32Array(shn), shy = new Float32Array(shn);
      for (let i = 0; i < shn; i++) { shx[i] = (i * 37) % 500 - 250; shy[i] = (i * 53) % 400 - 200; }
      const shIn = { count: shn, x: shx, y: shy, cellSize: 10, bucketCount: 128 };
      const shRef = await ref.spatialHashBuild(shIn);
      const shGpu = await gpu.spatialHashBuild(shIn);
      let bucketOfMatch = false, membershipMatch = false, permutation = false;
      if (shRef.ok && shGpu.ok) {
        bucketOfMatch = shRef.value.bucketOf.every((v: number, i: number) => v === shGpu.value.bucketOf[i]);
        const seen = new Set(shGpu.value.sortedOrder);
        permutation = seen.size === shn;
        const group = (res: any) => {
          const m = new Map<number, number[]>();
          for (let i = 0; i < shn; i++) {
            const b = res.value.sortedBucket[i];
            if (!m.has(b)) m.set(b, []);
            m.get(b)!.push(res.value.sortedOrder[i]);
          }
          for (const arr of m.values()) arr.sort((a: number, b: number) => a - b);
          return m;
        };
        const gr = group(shRef), gg = group(shGpu);
        membershipMatch = gr.size === gg.size;
        if (membershipMatch) {
          for (const [b, arr] of gr) {
            const other = gg.get(b);
            if (!other || other.length !== arr.length || arr.some((v, i) => v !== other[i])) { membershipMatch = false; break; }
          }
        }
      }

      return {
        ok: true,
        kernels,
        spatialHash: { bucketOfMatch, membershipMatch, permutation, ok: shRef.ok && shGpu.ok && bucketOfMatch && membershipMatch && permutation },
        distance: { maxAbs: pdMaxAbs, ok: pdRef.ok && pdGpu.ok && pdMaxAbs < 1e-3 },
        intersection: { flagsMatch, countsMatch, ok: piRef.ok && piGpu.ok && flagsMatch && countsMatch },
        vector: { maxAbs: vMaxAbs, dotRel, ok: vRef.ok && vGpu.ok && vMaxAbs < 1e-3 && dotRel < 1e-4 },
        spline: { maxAbs: sMaxAbs, sizesMatch, ok: sRef.ok && sGpu.ok && sMaxAbs < 1e-3 && sizesMatch },
        offset: { maxAbs: oMaxAbs, ok: oRef.ok && oGpu.ok && oMaxAbs < 1e-3 },
      };
    })) as Outcome;
    return {
      outcome,
      close: async () => {
        await browser?.close();
        server.close();
      },
    };
  } catch (err) {
    console.warn("[gpu-extra] browser run failed:", err instanceof Error ? err.message : String(err));
    await browser?.close();
    server.close();
    return null;
  }
})();

afterAll(async () => {
  await setup?.close();
});

const skipReason = setup === null ? "browser/GPU unavailable in this environment" : setup.outcome.ok ? undefined : setup.outcome.skipReason;

describe.skipIf(setup === null || skipReason !== undefined)(`WebGPU extra kernels${skipReason ? " (" + skipReason + ")" : ""}`, () => {
  it("advertises the extra kernels", () => {
    const k = setup?.outcome.kernels ?? [];
    for (const name of ["vector-ops-batch", "spline-batch", "polygon-offset-batch", "polygon-distance-batch", "polygon-intersection-batch", "spatial-hash-build"]) expect(k).toContain(name);
  });
  it("vector-ops-batch matches the reference", () => {
    const r = setup!.outcome.vector!;
    console.log("[gpu-extra] vector:", JSON.stringify(r));
    expect(r.ok, `maxAbs=${r.maxAbs} dotRel=${r.dotRel}`).toBe(true);
  });
  it("spline-batch matches the reference", () => {
    const r = setup!.outcome.spline!;
    console.log("[gpu-extra] spline:", JSON.stringify(r));
    expect(r.ok, `maxAbs=${r.maxAbs} sizesMatch=${r.sizesMatch}`).toBe(true);
  });
  it("spatial-hash-build matches the reference (bucketOf exact, membership as sets)", () => {
    const r = setup!.outcome.spatialHash!;
    console.log("[gpu-extra] spatialHash:", JSON.stringify(r));
    expect(r.ok, JSON.stringify(r)).toBe(true);
  });
  it("polygon-distance-batch matches the reference", () => {
    const r = setup!.outcome.distance!;
    console.log("[gpu-extra] distance:", JSON.stringify(r));
    expect(r.ok, `maxAbs=${r.maxAbs}`).toBe(true);
  });
  it("polygon-intersection-batch matches the reference", () => {
    const r = setup!.outcome.intersection!;
    console.log("[gpu-extra] intersection:", JSON.stringify(r));
    expect(r.ok, `flagsMatch=${r.flagsMatch} countsMatch=${r.countsMatch}`).toBe(true);
  });
  it("polygon-offset-batch matches the reference", () => {
    const r = setup!.outcome.offset!;
    console.log("[gpu-extra] offset:", JSON.stringify(r));
    expect(r.ok, `maxAbs=${r.maxAbs}`).toBe(true);
  });
});
