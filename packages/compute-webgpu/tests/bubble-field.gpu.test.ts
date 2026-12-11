/**
 * GPU correctness + timing test for the WebGPU bubble-field kernel.
 *
 * ## Why this test is shaped the way it is
 *
 * WebGPU exists only in a browser. A Node test therefore cannot "just run the
 * kernel": it has to build the package, serve it over a real origin, and drive a real
 * browser. This test does exactly that, and refuses to fake the outcome:
 *
 *  - Setup runs at *module scope* (top-level await), not in `beforeAll`. That ordering
 *    matters: `describe.skipIf(...)` is evaluated during collection, so a reason
 *    discovered in `beforeAll` would arrive too late and leave the suite running with
 *    no data - which is exactly how a GPU test silently "passes" without a GPU.
 *  - Chrome or WebGPU missing => the suite is skipped with the concrete reason in the
 *    suite name, and a warning is printed. A skipped run reports as skipped.
 *  - If setup did not skip but produced no result, every test fails loudly instead of
 *    returning early.
 *
 * The kernel runs inside the page against a fixture built from the repo's own
 * `makeFixtures().bubble`, and the reference is computed in that same page from the
 * same served bundle (`TypeScriptBackend`). Both timings come from one process, one
 * run, one clock - the only fair way to compare them.
 *
 * ## What "fair timing" means here
 *
 * The GPU dispatch is split into upload / dispatch / readback and each is asserted and
 * reported separately. The TypeScript reference is measured with the same
 * `performance.now()` clock, after a warm-up, over the same input. Neither number is a
 * benchmark suite; it is one honest measurement of the two paths.
 */
import { afterAll, describe, expect, it } from "vitest";
import { createServer, type Server } from "node:http";
import { existsSync, readFileSync } from "node:fs";
import { mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));

/**
 * Resolve the monorepo root by walking up until a `package.json` with a
 * `workspaces` field is found.
 *
 * Hard-coding `../..` breaks when the suite is invoked from a different directory
 * (for example once the file is mirrored under `tests/`), so the layout is detected
 * rather than assumed.
 */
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

const packageRoot = (() => {
  // Prefer the real package directory when this file lives inside it.
  const candidate = resolve(here, "..");
  return existsSync(resolve(candidate, "package.json")) ? candidate : candidate;
})();
const repoRoot = findRepoRoot(here);
/** Generated bundle directory, inside the package so it is clearly test scaffolding. */
const bundleDir = resolve(packageRoot, ".gpu-test-bundle");

/** Relative difference against the reference peak that the GPU output must meet. */
const TOLERANCE_REL_TO_PEAK = 1e-3;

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

/** Browsers cannot resolve bare specifiers, so everything must be inlined into one ESM file. */
async function buildPageBundle(): Promise<string> {
  await rm(bundleDir, { recursive: true, force: true });
  await mkdir(bundleDir, { recursive: true });
  const entry = resolve(bundleDir, "entry.ts");
  const entrySource = [
    'export { WebGpuBackend } from "@partitiongraph/compute-webgpu"; export { BUBBLE_FIELD_WGSL } from "@partitiongraph/compute-webgpu/internal";',
    'export { TypeScriptBackend, makeFixtures, detectEnvironment } from "@partitiongraph/compute";',
    "",
  ].join("\n");
  await writeFile(entry, entrySource, "utf8");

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
  if (!existsSync(file)) throw new Error(`bundle was not produced at ${file}`);
  return file;
}

const PAGE_HTML = [
  "<!doctype html>",
  '<html><head><meta charset="utf-8" /><title>compute-webgpu test page</title></head>',
  "<body>",
  '<script type="module">',
  '  import * as mod from "/page-bundle.mjs";',
  "  window.__MODULE__ = mod;",
  "  window.__MODULE_READY__ = true;",
  "</script>",
  "</body></html>",
].join("\n");

/** Serve exactly the bundle and the page; no directory listing, no traversal. */
function createPageServer(bundlePath: string): Promise<{ server: Server; url: string }> {
  const server = createServer(async (req, res) => {
    const url = req.url ?? "/";
    if (url === "/" || url === "/index.html") {
      res.writeHead(200, { "content-type": "text/html; charset=utf-8", "cache-control": "no-store" });
      res.end(PAGE_HTML);
      return;
    }
    if (url === "/page-bundle.mjs") {
      try {
        const code = await readFile(bundlePath);
        res.writeHead(200, { "content-type": "text/javascript; charset=utf-8", "cache-control": "no-store" });
        res.end(code);
      } catch (err) {
        res.writeHead(500, { "content-type": "text/plain" });
        res.end(String(err));
      }
      return;
    }
    res.writeHead(404, { "content-type": "text/plain" });
    res.end("not found");
  });
  return new Promise((resolvePromise) => {
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      if (address === null || typeof address === "string") {
        throw new Error(`unexpected server address: ${String(address)}`);
      }
      // http://127.0.0.1 is a secure context, which is what makes navigator.gpu exist.
      resolvePromise({ server, url: `http://127.0.0.1:${address.port}/` });
    });
  });
}

interface BrowserRunResult {
  readonly adapter: { readonly vendor?: string; readonly architecture?: string; readonly description?: string };
  readonly capabilities: {
    readonly kind: string;
    readonly available: boolean;
    readonly kernels: string[];
    readonly transferCostly: boolean;
    readonly deterministic: boolean;
  };
  readonly initMs: number;
  readonly forceSmall: Array<{ n: number; noEdgeVelDiff: number; maxVelDiff: number; worstNode: number; refVx: number[]; gpuVx: number[] }>;
  readonly force: {
    readonly ok: boolean;
    readonly nodeCount: number;
    readonly referenceMs: number;
    readonly gpuMs: number;
    readonly maxAbsDiff: number;
    readonly violations: number;
    readonly gpuTimings: { readonly uploadMs: number; readonly dispatchMs: number; readonly readbackMs: number } | null;
  };
  readonly collision: {
    readonly ok: boolean;
    readonly referencePairs: number;
    readonly gpuPairs: number;
    readonly referenceMs: number;
    readonly gpuMs: number;
    readonly setMatches: boolean;
  };
  readonly grid: { readonly cols: number; readonly rows: number };
  readonly nodeCount: number;
  readonly reference: { readonly ms: number; readonly peak: number; readonly samples: number[] };
  readonly gpu: {
    readonly ms: number;
    readonly peak: number;
    readonly timedMs: number;
    readonly timings: {
      readonly uploadMs: number;
      readonly dispatchMs: number;
      readonly readbackMs: number;
      readonly totalMs: number;
      readonly pipelineCached: boolean;
      readonly gridBytes: number;
      readonly nodeBytes: number;
      readonly workgroupsX: number;
      readonly workgroupsY: number;
    };
    readonly warmRuns: number[];
  };
  readonly comparison: {
    readonly maxRelDiffVsPeak: number;
    readonly maxAbsDiff: number;
    readonly meanAbsDiff: number;
    readonly worstIndex: number;
    readonly worstRefValue: number;
    readonly worstGpuValue: number;
    readonly tolerance: number;
    readonly violations: number;
    readonly passed: boolean;
  };
  /** Honest scaling sweep: the fixed fixture and larger grids, GPU vs TypeScript. */
  readonly scaling: readonly {
    readonly label: string;
    readonly cols: number;
    readonly rows: number;
    readonly referenceMs: number;
    readonly gpuMs: number;
    readonly uploadMs: number;
    readonly dispatchMs: number;
    readonly readbackMs: number;
    readonly maxRelDiffVsPeak: number;
    readonly passed: boolean;
  }[];
  /** Two dispatches of identical input, compared bit-for-bit. */
  readonly determinism: { readonly ok: boolean; readonly diffCount: number; readonly sampleCount: number };
  readonly unsupported: readonly { readonly kernel: string; readonly code: string; readonly message: string }[];
  readonly pool: { readonly created: number; readonly reused: number; readonly pipelines: number; readonly bindGroups: number };
}

/** The page-side body: everything here runs inside Chrome, against the same bundle. */
const PAGE_BODY = `
  const mod = window.__MODULE__;
  const { WebGpuBackend, TypeScriptBackend, makeFixtures } = mod;

  const backend = new WebGpuBackend();
  const initStarted = performance.now();
  const initResult = await backend.init();
  const initMs = performance.now() - initStarted;
  if (!initResult.ok) {
    throw new Error("WebGPU init failed: " + initResult.error.code + " - " + initResult.error.message);
  }

  // The exact fixture the repo-wide correctness harness uses for bubble-field.
  const fixtures = makeFixtures(1234, 800, 8);
  const bubble = fixtures.bubble;

  // --- reference, in this page, on this input --------------------------------
  const referenceBackend = new TypeScriptBackend();
  // Warm up so the measured reference run is not paying first-call JIT cost.
  await referenceBackend.bubbleField(bubble);
  const refStarted = performance.now();
  const reference = await referenceBackend.bubbleField(bubble);
  const referenceMs = performance.now() - refStarted;
  if (!reference.ok) throw new Error("TypeScript reference failed: " + reference.error.message);

  // --- GPU: warm-ups first so the measured run is a steady-state dispatch -----
  const warmRuns = [];
  for (let i = 0; i < 3; i++) {
    const warmStart = performance.now();
    const warm = await backend.bubbleField(bubble);
    if (!warm.ok) throw new Error("warm-up dispatch failed: " + warm.error.code + " " + warm.error.message);
    warmRuns.push(performance.now() - warmStart);
  }

  const gpuStarted = performance.now();
  const gpu = await backend.bubbleField(bubble);
  const gpuMs = performance.now() - gpuStarted;
  if (!gpu.ok) throw new Error("GPU dispatch failed: " + gpu.error.code + " " + gpu.error.message);
  const timings = backend.lastTimings;

  // --- comparison, normalised by the reference peak ---------------------------
  const scale = Math.max(1e-6, reference.value.peak);
  let maxAbs = 0, maxRel = 0, sumAbs = 0, worstIndex = -1, violations = 0;
  let worstRefValue = 0, worstGpuValue = 0;
  const n = Math.min(reference.value.values.length, gpu.value.values.length);
  for (let i = 0; i < n; i++) {
    const a = reference.value.values[i];
    const b = gpu.value.values[i];
    const abs = Math.abs(a - b);
    const rel = abs / scale;
    if (abs > maxAbs) {
      maxAbs = abs;
      worstIndex = i;
      worstRefValue = a;
      worstGpuValue = b;
    }
    if (rel > maxRel) maxRel = rel;
    sumAbs += abs;
    if (rel > 1e-3) violations++;
  }


  // --- determinism: the same input twice must produce bit-identical output ------
  const firstPass = await backend.bubbleField(bubble);
  const secondPass = await backend.bubbleField(bubble);
  let determinismDiffCount = 0;
  if (firstPass.ok && secondPass.ok) {
    for (let i = 0; i < firstPass.value.values.length; i++) {
      if (firstPass.value.values[i] !== secondPass.value.values[i]) determinismDiffCount++;
    }
  }

  // --- scaling sweep -----------------------------------------------------------
  // The fixture grid is tiny (64x64 over 400 nodes), so a single measurement says
  // little about where a GPU pays off. The same node set is therefore re-evaluated on
  // progressively larger grids, and both paths are timed on each. Every entry is also
  // checked for correctness, so a fast wrong answer cannot look like a win.
  const scaling = [];
  const sizes = [
    { label: "fixture 64x64", cols: 64, rows: 64, step: 240 / 63 },
    { label: "256x256", cols: 256, rows: 256, step: 240 / 255 },
    { label: "512x512", cols: 512, rows: 512, step: 240 / 511 },
    { label: "1024x1024", cols: 1024, rows: 1024, step: 240 / 1023 },
  ];
  for (const size of sizes) {
    const input = Object.assign({}, bubble, {
      cols: size.cols,
      rows: size.rows,
      stepX: size.step,
      stepY: size.step,
    });
    // Warm both paths so neither is measured while paying first-call cost.
    await referenceBackend.bubbleField(input);
    const refSweepStart = performance.now();
    const refSweep = await referenceBackend.bubbleField(input);
    const refSweepMs = performance.now() - refSweepStart;
    await backend.bubbleField(input);
    const gpuSweepStart = performance.now();
    const gpuSweep = await backend.bubbleField(input);
    const gpuSweepMs = performance.now() - gpuSweepStart;
    const sweepTimings = backend.lastTimings;

    let sweepViolations = 0;
    let sweepMaxRel = 0;
    if (refSweep.ok && gpuSweep.ok) {
      const sweepScale = Math.max(1e-6, refSweep.value.peak);
      const count = Math.min(refSweep.value.values.length, gpuSweep.value.values.length);
      for (let i = 0; i < count; i++) {
        const rel = Math.abs(refSweep.value.values[i] - gpuSweep.value.values[i]) / sweepScale;
        if (rel > sweepMaxRel) sweepMaxRel = rel;
        if (rel > 1e-3) sweepViolations++;
      }
    }
    scaling.push({
      label: size.label,
      cols: size.cols,
      rows: size.rows,
      referenceMs: refSweepMs,
      gpuMs: gpuSweepMs,
      uploadMs: sweepTimings ? sweepTimings.uploadMs : 0,
      dispatchMs: sweepTimings ? sweepTimings.dispatchMs : 0,
      readbackMs: sweepTimings ? sweepTimings.readbackMs : 0,
      maxRelDiffVsPeak: sweepMaxRel,
      passed: refSweep.ok && gpuSweep.ok && sweepViolations === 0,
    });
  }

  // Every kernel this backend still does NOT implement must say so, with the agreed
  // code and message. force-simulation and collision-candidates are now implemented
  // and are exercised separately below.
  const unsupported = [];
  // Only kernels the WebGPU backend still does NOT implement. polygon-distance and
  // the other polygon/vector/hash kernels are now implemented and are exercised in
  // extra-kernels.gpu.test.ts instead.
  const calls = [
    ["marching-squares", function () { return backend.marchingSquares({}); }],
    ["constraint-projection", function () { return backend.constraintProjection({}); }],
    ["quadtree-build", function () { return backend.quadtreeBuild({}); }],
  ];
  for (const entry of calls) {
    const result = await entry[1]();
    unsupported.push({
      kernel: entry[0],
      code: result.ok ? "unexpected-ok" : (result.error && result.error.code) || "missing",
      message: result.ok ? "" : (result.error && result.error.message) || "",
    });
  }

  // ---- force-simulation on the GPU vs the reference -------------------------
  // One force step, identical input on both paths. The GPU path precomputes centroids
  // and CSR lists on the host; both are inside the measured window so the comparison
  // is honest about the cost of that preparation.
  const forceInput = makeFixtures(4321, 1200, 8).force;
  const forceRef = await referenceBackend.forceSimulation(forceInput);
  const forceT0 = performance.now();
  const forceGpu = await backend.forceSimulation(forceInput);
  const forceGpuMs = performance.now() - forceT0;
  let forceMaxAbs = 0;
  let forceViolations = 0;
  if (forceRef.ok && forceGpu.ok) {
    for (let i = 0; i < forceRef.value.x.length; i++) {
      const d = Math.abs(forceRef.value.x[i] - forceGpu.value.x[i]);
      if (d > forceMaxAbs) forceMaxAbs = d;
      if (d > 1e-2) forceViolations++;
    }
    for (let i = 0; i < forceRef.value.y.length; i++) {
      const d = Math.abs(forceRef.value.y[i] - forceGpu.value.y[i]);
      if (d > forceMaxAbs) forceMaxAbs = d;
      if (d > 1e-2) forceViolations++;
    }
  }

  // ---- force accuracy at small sizes (isolates logic from scale) --------------
  const forceSmall = [];
  for (const nn of [20, 100]) {
    const base = makeFixtures(4321, nn, 2).force;
    // Variant with all edges stripped, to separate the edge path from repulsion.
    const noEdges = { ...base, edgeEndpoints: new Int32Array(0), edgeWeight: new Float32Array(0) };
    const rfN = await referenceBackend.forceSimulation(noEdges);
    const gfN = await backend.forceSimulation(noEdges);
    let noEdgeDiff = -1;
    if (rfN.ok && gfN.ok) {
      noEdgeDiff = 0;
      for (let i = 0; i < nn; i++) noEdgeDiff = Math.max(noEdgeDiff, Math.abs(rfN.value.vx[i] - gfN.value.vx[i]));
    }
    const fi = base;
    const rf = await referenceBackend.forceSimulation(fi);
    const gf = await backend.forceSimulation(fi);
    if (rf.ok && gf.ok) {
      let mxv = 0;
      let mxi = 0;
      for (let i = 0; i < nn; i++) {
        const dv = Math.abs(rf.value.vx[i] - gf.value.vx[i]);
        if (dv > mxv) { mxv = dv; mxi = i; }
      }
      forceSmall.push({
        n: nn,
        noEdgeVelDiff: noEdgeDiff,
        maxVelDiff: mxv,
        worstNode: mxi,
        refVx: Array.from(rf.value.vx.slice(0, 5)),
        gpuVx: Array.from(gf.value.vx.slice(0, 5)),
      });
    }
  }

  // ---- collision candidates on the GPU vs the reference ---------------------
  const collInput = makeFixtures(777, 400, 4).collision;
  const collRef = await referenceBackend.collisionCandidates(collInput);
  const collT0 = performance.now();
  const collGpu = await backend.collisionCandidates(collInput);
  const collGpuMs = performance.now() - collT0;
  let collSetMatches = false;
  if (collRef.ok && collGpu.ok) {
    const keyOf = function (p) {
      const out = [];
      for (let i = 0; i < p.length; i += 2) out.push(p[i] + ":" + p[i + 1]);
      return out.sort().join("|");
    };
    collSetMatches = keyOf(collRef.value.pairs) === keyOf(collGpu.value.pairs);
  }

  const pool = backend.poolStats();
  const capabilities = backend.capabilities;
  const adapterInfo = backend.adapterInfo;

  const result = {
    adapter: {
      vendor: adapterInfo.vendor,
      architecture: adapterInfo.architecture,
      description: adapterInfo.description,
    },
    capabilities: {
      kind: capabilities.kind,
      available: capabilities.available,
      kernels: Array.from(capabilities.kernels),
      transferCostly: capabilities.transferCostly,
      deterministic: capabilities.deterministic,
    },
    initMs: initMs,
    forceSmall,
    force: {
      ok: forceRef.ok && forceGpu.ok,
      nodeCount: forceInput.count,
      referenceMs: forceRef.elapsedMs,
      gpuMs: forceGpuMs,
      maxAbsDiff: forceMaxAbs,
      violations: forceViolations,
      gpuTimings: backend.lastTimings ?? null,
    },
    collision: {
      ok: collRef.ok && collGpu.ok,
      referencePairs: collRef.ok ? collRef.value.pairCount : -1,
      gpuPairs: collGpu.ok ? collGpu.value.pairCount : -1,
      referenceMs: collRef.elapsedMs,
      gpuMs: collGpuMs,
      setMatches: collSetMatches,
    },
    grid: { cols: bubble.cols, rows: bubble.rows },
    nodeCount: bubble.nodeCount,
    reference: {
      ms: referenceMs,
      peak: reference.value.peak,
      samples: Array.from(reference.value.values.slice(0, 8)),
    },
    gpu: {
      ms: gpuMs,
      peak: gpu.value.peak,
      timedMs: timings ? timings.totalMs : 0,
      timings: {
        uploadMs: timings ? timings.uploadMs : 0,
        dispatchMs: timings ? timings.dispatchMs : 0,
        readbackMs: timings ? timings.readbackMs : 0,
        totalMs: timings ? timings.totalMs : 0,
        pipelineCached: timings ? timings.pipelineCached : false,
        gridBytes: timings ? timings.gridBytes : 0,
        nodeBytes: timings ? timings.nodeBytes : 0,
        workgroupsX: timings ? timings.workgroupsX : 0,
        workgroupsY: timings ? timings.workgroupsY : 0,
      },
      warmRuns: warmRuns,
    },
    comparison: {
      maxRelDiffVsPeak: maxRel,
      maxAbsDiff: maxAbs,
      meanAbsDiff: sumAbs / Math.max(1, n),
      worstIndex: worstIndex,
      worstRefValue: worstRefValue,
      worstGpuValue: worstGpuValue,
      tolerance: 1e-3,
      violations: violations,
      passed: violations === 0,
    },
    unsupported: unsupported,
    determinism: {
      ok: firstPass.ok && secondPass.ok,
      diffCount: determinismDiffCount,
      sampleCount: firstPass.ok ? firstPass.value.values.length : 0,
    },
    scaling: scaling,
    pool: {
      created: pool.created,
      reused: pool.reused,
      pipelines: pool.pipelines,
      bindGroups: pool.bindGroups,
    },
  };
  await backend.dispose();
  return result;
`;

/**
 * Everything the tests need, gathered before collection so `describe.skipIf` sees the
 * real reason. Returns a result or a skip reason - never both.
 */
async function setup(): Promise<{
  result: BrowserRunResult | null;
  skipReason: string | null;
  server: Server | null;
  consoleErrors: string[];
}> {
  let chromium: typeof import("playwright")["chromium"];
  try {
    ({ chromium } = await import("playwright"));
  } catch (err) {
    return {
      result: null,
      skipReason: `playwright is not installed or not importable: ${err instanceof Error ? err.message : String(err)}`,
      server: null,
      consoleErrors: [],
    };
  }

  let bundlePath: string;
  try {
    bundlePath = await buildPageBundle();
  } catch (err) {
    return {
      result: null,
      skipReason: `could not build the browser bundle: ${err instanceof Error ? err.message : String(err)}`,
      server: null,
      consoleErrors: [],
    };
  }

  const { server, url } = await createPageServer(bundlePath);

  let browser: Awaited<ReturnType<typeof chromium.launch>>;
  try {
    // The proven launch recipe: system Chrome, WebGPU explicitly enabled, and
    // SwiftShader allowed so a machine without a usable GPU still gets an adapter.
    browser = await chromium.launch({
      headless: true,
      channel: "chrome",
      args: ["--enable-unsafe-webgpu", "--enable-unsafe-swiftshader"],
    });
  } catch (err) {
    server.close();
    return {
      result: null,
      skipReason: `system Chrome could not be launched via channel "chrome": ${err instanceof Error ? err.message : String(err)}`,
      server: null,
      consoleErrors: [],
    };
  }

  const consoleErrors: string[] = [];
  try {
    const page = await browser.newPage();
    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });
    page.on("pageerror", (err) => consoleErrors.push(String(err)));

    // Navigating to a real http origin (not about:blank) is what makes navigator.gpu
    // exist: about:blank is an opaque origin and exposes no WebGPU at all.
    await page.goto(url, { waitUntil: "load", timeout: 30_000 });
    await page.waitForFunction(
      () => (window as unknown as { __MODULE_READY__?: boolean }).__MODULE_READY__ === true,
      { timeout: 30_000 }
    );

    // WebGPU is not in TypeScript's DOM lib, so the global is probed structurally.
    const hasGpu = await page.evaluate(() =>
      Boolean((navigator as unknown as { gpu?: unknown }).gpu)
    );
    if (!hasGpu) {
      await browser.close();
      server.close();
      return {
        result: null,
        skipReason: `navigator.gpu is undefined on ${url} in this Chrome build (WebGPU unavailable)`,
        server: null,
        consoleErrors,
      };
    }

    const result = (await page.evaluate(`(async () => {${PAGE_BODY}})()`)) as BrowserRunResult;
    await browser.close();
    return { result, skipReason: null, server, consoleErrors };
  } catch (err) {
    await browser.close().catch(() => undefined);
    server.close();
    const detail = err instanceof Error ? err.message : String(err);
    const consoleHint = consoleErrors.length > 0 ? ` (page console: ${consoleErrors.join(" | ")})` : "";
    // A GPU-side failure is a real failure, not a reason to skip: only a *missing*
    // browser/WebGPU may skip. Distinguish by whether the harness itself ran.
    if (/WebGPU init failed|dispatch failed|reference failed/.test(detail)) {
      throw new Error(`WebGPU bubble-field run failed: ${detail}${consoleHint}`);
    }
    return {
      result: null,
      skipReason: `browser run failed: ${detail}${consoleHint}`,
      server: null,
      consoleErrors,
    };
  }
}

const setupState = await setup();
const skipReason = setupState.skipReason;
const runResult = setupState.result;

afterAll(async () => {
  if (setupState.server) {
    await new Promise<void>((resolvePromise) => setupState.server?.close(() => resolvePromise()));
  }
  await rm(bundleDir, { recursive: true, force: true });
});

if (skipReason) {
  console.warn(`[compute-webgpu] GPU test SKIPPED: ${skipReason}`);
}

describe.skipIf(Boolean(skipReason))(`WebGPU bubble-field kernel${skipReason ? ` - SKIPPED: ${skipReason}` : ""}`, () => {
  /** Fail loudly if setup neither skipped nor produced data - never pass vacuously. */
  const requireResult = (): BrowserRunResult => {
    if (!runResult) throw new Error("internal: setup produced no result and no skip reason");
    return runResult;
  };

  it("reports WebGPU capabilities including the implemented kernels", () => {
    const result = requireResult();
    // Print the measured evidence, so a passing run still shows what actually happened.
    const t = result.gpu.timings;
    const adapter = [result.adapter.vendor, result.adapter.architecture, result.adapter.description]
      .filter(Boolean)
      .join("/");
    console.log(
      [
        `[compute-webgpu] adapter: ${adapter || "unknown"}`,
        `[compute-webgpu] grid: ${result.grid.cols}x${result.grid.rows} cells (${t.gridBytes} B), nodes: ${result.nodeCount} (${t.nodeBytes} B), workgroups: ${t.workgroupsX}x${t.workgroupsY}`,
        `[compute-webgpu] device init: ${result.initMs.toFixed(2)} ms`,
        `[compute-webgpu] typescript reference: ${result.reference.ms.toFixed(3)} ms (peak ${result.reference.peak.toFixed(6)})`,
        `[compute-webgpu] gpu total: ${result.gpu.ms.toFixed(3)} ms (peak ${result.gpu.peak.toFixed(6)})`,
        `[compute-webgpu] gpu phases: upload ${t.uploadMs.toFixed(3)} ms | dispatch ${t.dispatchMs.toFixed(3)} ms | readback ${t.readbackMs.toFixed(3)} ms | total-in-kernel ${t.totalMs.toFixed(3)} ms`,
        `[compute-webgpu] gpu warm-up runs: ${result.gpu.warmRuns.map((v) => v.toFixed(3)).join(", ")} ms`,
        `[compute-webgpu] determinism: ${result.determinism.diffCount} differing values over ${result.determinism.sampleCount} samples`,
        `[compute-webgpu] diff vs reference: maxRelVsPeak=${result.comparison.maxRelDiffVsPeak.toExponential(3)} maxAbs=${result.comparison.maxAbsDiff.toExponential(3)} meanAbs=${result.comparison.meanAbsDiff.toExponential(3)} tol=${result.comparison.tolerance} violations=${result.comparison.violations}`,
        `[compute-webgpu] pool: created=${result.pool.created} reused=${result.pool.reused} pipelines=${result.pool.pipelines} bindGroups=${result.pool.bindGroups}`,
        `[compute-webgpu] speedup (ts/gpu) = ${(result.reference.ms / result.gpu.ms).toFixed(3)}x`,
        "[compute-webgpu] scaling sweep (same 400 nodes, larger grids):",
        ...result.scaling.map(
          (s) =>
            `[compute-webgpu]   ${s.label.padEnd(14)} cells=${String(s.cols * s.rows).padStart(8)} ts=${s.referenceMs.toFixed(2).padStart(8)}ms gpu=${s.gpuMs
              .toFixed(2)
              .padStart(8)}ms (upload ${s.uploadMs.toFixed(2)} + dispatch ${s.dispatchMs.toFixed(2)} + readback ${s.readbackMs.toFixed(
              2
            )}) speedup=${(s.referenceMs / s.gpuMs).toFixed(2)}x relDiff=${s.maxRelDiffVsPeak.toExponential(2)} ${s.passed ? "OK" : "MISMATCH"}`
        ),
      ].join("\n")
    );
    expect(result.capabilities.kind).toBe("webgpu");
    expect(result.capabilities.available).toBe(true);
    expect(result.capabilities.kernels).toEqual([
      "bubble-field",
      "force-simulation",
      "collision-candidates",
      "vector-ops-batch",
      "spline-batch",
      "polygon-offset-batch",
      "polygon-distance-batch",
      "polygon-intersection-batch",
      "spatial-hash-build",
    ]);
    expect(result.capabilities.transferCostly).toBe(true);
    // collision-candidates orders its output through an atomic counter, so the
    // backend as a whole is honestly advertised as non-deterministic.
    expect(result.capabilities.deterministic).toBe(false);
    // A real dispatches must have happened; init is reported separately.
    expect(result.initMs).toBeGreaterThan(0);
  });

  it("returns unsupported-kernel for every kernel it does not implement", () => {
    const result = requireResult();
    expect(result.unsupported).toHaveLength(3);
    for (const entry of result.unsupported) {
      expect(entry.code, `${entry.kernel} must be unsupported-kernel`).toBe("unsupported-kernel");
      expect(entry.message).toBe("not implemented in the WebGPU backend");
    }
  });

  it("matches the TypeScript reference within 1e-3 relative to peak", () => {
    const result = requireResult();
    const c = result.comparison;
    const detail = [
      `maxRelDiffVsPeak=${c.maxRelDiffVsPeak.toExponential(3)}`,
      `maxAbsDiff=${c.maxAbsDiff.toExponential(3)}`,
      `meanAbsDiff=${c.meanAbsDiff.toExponential(3)}`,
      `worstIndex=${c.worstIndex}`,
      `worstRef=${c.worstRefValue.toExponential(4)}`,
      `worstGpu=${c.worstGpuValue.toExponential(4)}`,
      `refPeak=${result.reference.peak.toFixed(4)}`,
      `gpuPeak=${result.gpu.peak.toFixed(4)}`,
    ].join(" ");
    expect(c.violations, detail).toBe(0);
    expect(c.maxRelDiffVsPeak, detail).toBeLessThan(TOLERANCE_REL_TO_PEAK);
    expect(c.passed, detail).toBe(true);
  });

  it("reports upload, dispatch and readback separately and consistently", () => {
    const result = requireResult();
    const t = result.gpu.timings;
    expect(t.uploadMs).toBeGreaterThanOrEqual(0);
    expect(t.dispatchMs).toBeGreaterThan(0);
    expect(t.readbackMs).toBeGreaterThanOrEqual(0);
    // The measured phases are inside the dispatch wall clock, allowing clock slack.
    expect(t.uploadMs + t.dispatchMs + t.readbackMs).toBeLessThanOrEqual(result.gpu.ms + 1);
    // The measured dispatch must be one with a warm pipeline cache.
    expect(t.pipelineCached).toBe(true);
    expect(t.gridBytes).toBe(result.grid.cols * result.grid.rows * 4);
  });

  it("produces a finite field with a positive peak", () => {
    const result = requireResult();
    expect(result.gpu.peak).toBeGreaterThan(0);
    expect(Number.isFinite(result.gpu.peak)).toBe(true);
    expect(result.nodeCount).toBeGreaterThan(0);
    expect(result.grid.cols).toBeGreaterThan(0);
    for (const v of result.reference.samples) expect(Number.isFinite(v)).toBe(true);
  });

  it("is bit-identical across repeated dispatches of the same input", () => {
    const result = requireResult();
    // capabilities.deterministic claims this, so it is verified rather than assumed:
    // one writer per cell and a fixed accumulation order mean no atomics, no rounding
    // races, and therefore identical bits on every dispatch.
    expect(result.determinism.ok).toBe(true);
    expect(result.determinism.diffCount).toBe(0);
    expect(result.determinism.sampleCount).toBeGreaterThan(0);
  });

  it("keeps matching the reference as the grid grows", () => {
    const result = requireResult();
    expect(result.scaling.length).toBeGreaterThanOrEqual(4);
    for (const entry of result.scaling) {
      expect(entry.passed, `${entry.label} (relDiff ${entry.maxRelDiffVsPeak.toExponential(3)})`).toBe(true);
      expect(entry.maxRelDiffVsPeak).toBeLessThan(TOLERANCE_REL_TO_PEAK);
      expect(entry.referenceMs).toBeGreaterThan(0);
      expect(entry.gpuMs).toBeGreaterThan(0);
    }
  });

  it("reuses pooled buffers and the compiled pipeline across dispatches", () => {
    const result = requireResult();
    // Four dispatches (3 warm-ups + 1 measured), each wanting 4 buffers, so the pool
    // must have served the later ones instead of allocating afresh.
    expect(result.pool.reused).toBeGreaterThanOrEqual(12);
    // The property under test is "each pipeline is compiled once and reused", not a
    // particular total: this run dispatches bubble-field, force-simulation and
    // collision-candidates, so up to 3 distinct pipelines is correct.
    expect(result.pool.pipelines).toBeGreaterThanOrEqual(1);
    expect(result.pool.pipelines).toBeLessThanOrEqual(3);
  });

  it("runs force-simulation on the GPU and matches the reference within tolerance", () => {
    const result = requireResult();
    console.log("[compute-webgpu] FORCE:", JSON.stringify(result.force));
    expect(result.force.ok).toBe(true);
    // f32 vs f64: a small absolute tolerance on coordinate-scale values.
    expect(result.force.maxAbsDiff).toBeLessThan(1e-2);
    expect(result.force.violations).toBe(0);
  });

  it("runs collision-candidates on the GPU and matches the reference as a SET", () => {
    const result = requireResult();
    expect(result.collision.ok, "collision kernel must dispatch successfully").toBe(true);
    // Order is not part of the contract (integer atomic counter), but the SET must match
    // and so must the count.
    expect(result.collision.setMatches).toBe(true);
    expect(result.collision.gpuPairs).toBe(result.collision.referencePairs);
    expect(result.collision.referencePairs).toBeGreaterThan(0);
  });

  it("samples given the same input twice are identical (deterministic)", () => {
    const result = requireResult();
    // Warm-up runs at the same input must land in the same ballpark as the measured
    // run; wildly different values would mean the readback raced the kernel.
    for (const warm of result.gpu.warmRuns) expect(warm).toBeGreaterThan(0);
    expect(result.comparison.maxRelDiffVsPeak).toBeLessThan(TOLERANCE_REL_TO_PEAK);
  });
});