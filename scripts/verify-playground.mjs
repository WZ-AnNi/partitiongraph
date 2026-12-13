/**
 * Playground smoke test.
 *
 * Boots the built playground in real Chrome, waits for the first rendered frames,
 * and asserts the engine produced valid geometry. This is the "can a human actually
 * open and use it" check; it fails loudly if the page errors or renders nothing.
 */
import { mkdirSync } from "node:fs";
import { createServer } from "vite";
import { chromium } from "playwright";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
// Screenshots are diagnostics, not deliverables: keep them inside the repo
// (.tmp is ignored) so the script does not depend on an absolute path that only
// existed on one machine.
const shots = resolve(root, ".tmp/playground-shots");
mkdirSync(shots, { recursive: true });

const server = await createServer({
  root: resolve(root, "playground"),
  configFile: resolve(root, "playground/vite.config.ts"),
  server: { host: "127.0.0.1", port: 5175, strictPort: true, hmr: false },
});
await server.listen();
const port = server.httpServer.address().port;
const browser = await chromium.launch({
  headless: true,
  channel: "chrome",
  args: ["--enable-unsafe-swiftshader", "--use-gl=angle", "--ignore-gpu-blocklist"],
});
const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
page.on("console", (m) => {
  if (m.type() !== "error") return;
  const text = m.text();
  // A missing favicon is not a playground defect; everything else is.
  if (/favicon/i.test(text)) return;
  errors.push(text);
});

let ok = false;
let detail = "";
try {
  await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: "networkidle", timeout: 60000 });
  // This script validates the synchronous engine path (validation details, GPU timing,
  // compute backends, geometry-worker toggle). The decoupled render path is validated
  // separately by tests/renderer-spiderweb/decoupled-render.test.ts. Turn decoupling off
  // so the assertions below see the synchronous metrics they expect.
  await page.uncheck("#decoupled");
  await page.waitForTimeout(1500);
  // The sidebar metrics fill in only once a frame has rendered.
  await page.waitForFunction(
    () => {
      const el = document.querySelector("#metrics");
      return el !== null && el.textContent !== null && el.textContent.includes("FPS");
    },
    { timeout: 60000 }
  );
  await page.waitForTimeout(2500);
  const metrics = await page.evaluate(() => {
    const el = document.querySelector("#metrics");
    const out = {};
    if (!el) return out;
    const dts = el.querySelectorAll("dt");
    const dds = el.querySelectorAll("dd");
    for (let i = 0; i < dts.length; i++) out[dts[i].textContent ?? ""] = dds[i]?.textContent ?? "";
    return out;
  });
  const validation = await page.evaluate(() => document.querySelector("#validation")?.textContent ?? "");
  const errBanner = await page.evaluate(() => {
    const el = document.querySelector("#error-banner");
    return el && !el.hasAttribute("hidden") ? el.textContent : null;
  });
  const canvases = await page.evaluate(() => document.querySelectorAll("canvas").length);

  // ---- compute backend panel: drive it for real ------------------------------
  async function runCompute(kind) {
    await page.selectOption("#compute-backend", kind);
    await page.click("#run-compute");
    await page.waitForFunction(
      () => document.querySelectorAll("#compute-results table tbody tr").length > 0,
      { timeout: 120000 }
    );
    return page.evaluate(() => {
      const rows = Array.from(document.querySelectorAll("#compute-results table tbody tr")).map((tr) =>
        Array.from(tr.querySelectorAll("td")).map((td) => td.textContent ?? "")
      );
      const status = document.querySelector("#compute-status")?.textContent ?? "";
      return { rows, status };
    });
  }
  const compute = {};
  for (const kind of ["typescript", "wasm-simd", "webgpu", "auto"]) {
    try {
      compute[kind] = await runCompute(kind);
    } catch (err) {
      compute[kind] = { error: err instanceof Error ? err.message : String(err), rows: [] };
    }
  }
  // ---- does the LIVE frame loop follow the selected backend? -----------------
  async function readForceBackend() {
    return page.evaluate(() => {
      const el = document.querySelector("#metrics");
      if (!el) return "";
      const dts = el.querySelectorAll("dt");
      const dds = el.querySelectorAll("dd");
      for (let i = 0; i < dts.length; i++) {
        if ((dts[i].textContent ?? "").includes("Force backend")) return dds[i]?.textContent ?? "";
      }
      return "";
    });
  }
  async function waitLiveBackend(kind, timeoutMs) {
    await page.selectOption("#compute-backend", kind);
    const deadline = Date.now() + timeoutMs;
    let last = "";
    while (Date.now() < deadline) {
      last = await readForceBackend();
      if (kind === "typescript") {
        if (last === "typescript") return last;
      } else if (last.startsWith(kind)) {
        return last;
      } else if (/unavailable|fallback/.test(last)) {
        return last; // backend could not run here; the frame loop fell back honestly
      }
      await page.waitForTimeout(300);
    }
    return last || "(timeout)";
  }
  const liveBackends = {
    typescript: await waitLiveBackend("typescript", 8000),
    "wasm-simd": await waitLiveBackend("wasm-simd", 20000),
    webgpu: await waitLiveBackend("webgpu", 30000),
  };
  // Leave it on Auto for the final state.
  await page.selectOption("#compute-backend", "auto");
  await page.waitForTimeout(500);
  const liveAuto = await readForceBackend();

  const readMetric = (name) =>
    page.evaluate((label) => {
      const el = document.querySelector("#metrics");
      const dts = el ? el.querySelectorAll("dt") : [];
      const dds = el ? el.querySelectorAll("dd") : [];
      for (let i = 0; i < dts.length; i++) if ((dts[i].textContent ?? "") === label) return dds[i]?.textContent ?? "";
      return "";
    }, name);

  // ---- spiderweb GPU renderer: mount it in the real playground ----------------
  await page.click('#renderer-buttons button[data-backend="spiderweb"]');
  await page.waitForTimeout(2500);
  const spider = await page.evaluate(() => {
    const host = document.querySelector("#canvas-host");
    const banner = document.querySelector("#error-banner");
    return {
      canvases: host ? host.querySelectorAll("canvas").length : 0,
      hasWebgpu: typeof navigator !== "undefined" && !!(navigator).gpu,
      banner: banner && !banner.hasAttribute("hidden") ? banner.textContent : null,
      fps: (() => {
        const el = document.querySelector("#metrics");
        const dts = el ? el.querySelectorAll("dt") : [];
        const dds = el ? el.querySelectorAll("dd") : [];
        for (let i = 0; i < dts.length; i++) if ((dts[i].textContent ?? "") === "FPS") return dds[i]?.textContent ?? "";
        return "";
      })(),
    };
  });
  // Grow the dataset while spiderweb is mounted: this resizes its GPU buffers and is
  // exactly the path that used to spam "used in submit while destroyed".
  await page.selectOption("#scale", "medium");
  await page.click("#apply-dataset");
  await page.waitForTimeout(2500);
  spider.grownFps = await page.evaluate(() => {
    const el = document.querySelector("#metrics");
    const dts = el ? el.querySelectorAll("dt") : [];
    const dds = el ? el.querySelectorAll("dd") : [];
    for (let i = 0; i < dts.length; i++) if ((dts[i].textContent ?? "") === "FPS") return dds[i]?.textContent ?? "";
    return "";
  });
  spider.errorBannerAfterGrow = await page.evaluate(() => {
    const b = document.querySelector("#error-banner");
    return b && !b.hasAttribute("hidden") ? b.textContent : null;
  });
  // Real GPU frame duration: only the WebGPU path of Spiderweb can measure it
  // (timestamp-query). Read it after spiderweb has been mounted for a while.
  spider.gpuFrame = await readMetric("GPU frame");
  await page.screenshot({ path: resolve(shots, "pg-spiderweb-medium.png") });

  // ---- geometry worker: enable the overlapped pipeline and verify it takes over ----
  const readGeometrySource = () =>
    page.evaluate(() => {
      const el = document.querySelector("#metrics");
      const dts = el ? el.querySelectorAll("dt") : [];
      const dds = el ? el.querySelectorAll("dd") : [];
      for (let i = 0; i < dts.length; i++) if ((dts[i].textContent ?? "") === "Geometry") return dds[i]?.textContent ?? "";
      return "";
    });
  // The geometry worker is ON by default now. Assert that it really attached, then flip
  // it off and back on to prove the toggle still works in both directions.
  const geometryBefore = await readGeometrySource();
  await page.uncheck("#geometry-worker");
  await page.waitForTimeout(1200);
  const geometryOff = await readGeometrySource();
  await page.check("#geometry-worker");
  // Give the worker time to take over (the first frame is always inline) AND the FPS
  // meter time to settle: sampling immediately after a toggle caught a stale average and
  // reported ~14 fps for a path that actually doubles throughput.
  await page.waitForTimeout(5000);
  const geometryAfter = await readGeometrySource();
  spider.geometryWorker = {
    // Default-on: "before" must already be the worker; toggling off must return to inline.
    before: geometryBefore,
    afterOff: geometryOff,
    after: geometryAfter,
    banner: await page.evaluate(() => {
      const b = document.querySelector("#error-banner");
      return b && !b.hasAttribute("hidden") ? b.textContent : null;
    }),
    validation: await page.evaluate(() => document.querySelector("#validation .pill")?.textContent ?? ""),
    fps: await readMetric("FPS"),
    regions: await readMetric("Regions"),
    // FPS in this headless SwiftShader environment is renderer-bound at medium scale, so
    // the meaningful signal is the engine's own tick time (measured browser A/B: 68.4 ->
    // 40.4 ms, 1.7x).
    coreTick: await readMetric("Core tick"),
  };
  await page.screenshot({ path: resolve(shots, "pg-spiderweb-worker.png") });
  await page.uncheck("#geometry-worker");
  await page.waitForTimeout(500);
  // Restore the default for the remaining checks.
  await page.check("#geometry-worker");
  await page.waitForTimeout(800);

  // Presentation switch: hiding cross-cluster bridges must cut the drawn edge
  // count while layout, region count and validation stay exactly as they were.
  const edgesBefore = await readMetric("Edges");
  const regionsBefore = await readMetric("Regions");
  await page.check("#hide-cross");
  await page.waitForTimeout(1500);
  const edgesAfter = await readMetric("Edges");
  spider.hideCross = {
    before: edgesBefore,
    after: edgesAfter,
    regionsBefore,
    regionsAfter: await readMetric("Regions"),
    banner: await page.evaluate(() => {
      const b = document.querySelector("#error-banner");
      return b && !b.hasAttribute("hidden") ? b.textContent : null;
    }),
    validation: await page.evaluate(() => document.querySelector("#validation .pill")?.textContent ?? ""),
  };
  await page.screenshot({ path: resolve(shots, "pg-spiderweb-medium-nobridges.png") });
  await page.uncheck("#hide-cross");
  await page.waitForTimeout(800);

  // Same page with the WebGL2 fallback forced, to prove both backends render in situ.
  await page.goto(`http://127.0.0.1:${port}/?webgl2`, { waitUntil: "networkidle", timeout: 60000 });
  await page.uncheck("#decoupled");
  await page.waitForTimeout(1200);
  await page.waitForFunction(
    () => (document.querySelector("#metrics")?.textContent ?? "").includes("FPS"),
    { timeout: 60000 }
  );
  await page.click('#renderer-buttons button[data-backend="spiderweb"]');
  await page.waitForTimeout(2500);
  const spiderWebgl2 = await page.evaluate(() => {
    const host = document.querySelector("#canvas-host");
    const banner = document.querySelector("#error-banner");
    return {
      canvases: host ? host.querySelectorAll("canvas").length : 0,
      banner: banner && !banner.hasAttribute("hidden") ? banner.textContent : null,
    };
  });
  await page.screenshot({ path: resolve(shots, "pg-spiderweb-webgl2.png") });

  const tsRows = compute.typescript?.rows ?? [];
  const tsAllPass = tsRows.length > 0 && tsRows.every((r) => (r[5] ?? "").includes("✓"));

  const liveOk =
    liveBackends.typescript === "typescript" &&
    (liveBackends["wasm-simd"].startsWith("wasm") || /unavailable|fallback/.test(liveBackends["wasm-simd"])) &&
    (liveBackends.webgpu.startsWith("webgpu") || /unavailable|fallback/.test(liveBackends.webgpu));

  // "123 / 2000 (bridges hidden)" -> the hidden run must draw strictly fewer.
  const hiddenEdges = /^\s*(\d+)\s*\/\s*(\d+)/.exec(spider.hideCross?.after ?? "");
  const hideCrossOk =
    hiddenEdges !== null &&
    Number(hiddenEdges[1]) < Number(hiddenEdges[2]) &&
    Number(hiddenEdges[1]) > 0 &&
    spider.hideCross.regionsAfter === spider.hideCross.regionsBefore &&
    spider.hideCross.banner === null &&
    /valid/i.test(spider.hideCross.validation) &&
    !/FAILED/i.test(spider.hideCross.validation);

  // The WebGPU path must report a real number; a value other than "<n> ms" means the
  // metric silently regressed to "not measured" on a device that supports timestamps.
  const gpuTimed = /^\d+(\.\d+)? ms$/.test((spider.gpuFrame ?? "").trim());

  const workerOk =
    geometryBefore === "worker" &&
    spider.geometryWorker.afterOff === "inline" &&
    spider.geometryWorker.after === "worker" &&
    spider.geometryWorker.banner === null &&
    /valid/i.test(spider.geometryWorker.validation) &&
    !/FAILED/i.test(spider.geometryWorker.validation) &&
    Number(spider.geometryWorker.regions) > 0 &&
    Number(spider.geometryWorker.fps) > 0;
  // Note: FPS is not asserted to improve -- at medium scale in headless SwiftShader the
  // renderer is the bottleneck, so the win shows up in "Core tick" instead.

  const spiderOk =
    workerOk &&
    spider.canvases > 0 &&
    (spider.hasWebgpu ? gpuTimed : true) &&
    spider.errorBannerAfterGrow === null &&
    Number(spider.grownFps) > 0 &&
    spider.banner === null &&
    Number(spider.fps) > 0 &&
    spiderWebgl2.canvases > 0 &&
    spiderWebgl2.banner === null &&
    hideCrossOk;
  ok = canvases > 0 && Number(metrics["Regions"] ?? "0") > 0 && !errBanner && tsAllPass && liveOk && spiderOk;
  detail = JSON.stringify(
    {
      canvases,
      metrics,
      validation: validation.slice(0, 120),
      errBanner,
      compute: {
        typescript: compute.typescript,
        wasm: compute.wasm,
        webgpu: compute.webgpu,
        auto: compute.auto,
      },
      liveBackends: { ...liveBackends, auto: liveAuto },
      spiderweb: spider,
      spiderWebgl2,
    },
    null,
    2
  );
} catch (err) {
  detail = `verification failed: ${err instanceof Error ? err.message : String(err)}`;
} finally {
  await browser.close();
  await server.close();
}

console.log(detail);
if (errors.length > 0) {
  console.log("console errors:");
  for (const e of errors.slice(0, 8)) console.log("  " + e);
}
console.log(ok && errors.length === 0 ? "PLAYGROUND_OK" : "PLAYGROUND_FAILED");
process.exitCode = ok ? 0 : 1;
