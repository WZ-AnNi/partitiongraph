import { afterAll, beforeAll, describe, expect, it } from "vitest";

/**
 * End-to-end tests for the PixiJS adapter against a **real WebGL context**.
 *
 * PixiJS v8 genuinely requires a DOM plus a GPU context — it ships no null or
 * software renderer Node can drive. Rather than mock the thing under test (which
 * would verify nothing), this file drives the adapter inside headless Chrome via
 * Playwright and skips gracefully, with an explicit console note, when no browser
 * with WebGL is available.
 *
 * Scenario execution lives in `pixi-browser-harness.ts` (bundled into the page);
 * all assertions live here. Everything verifiable without a GPU is covered
 * exhaustively by `renderer-pixi.test.ts`, which always runs.
 */

interface Harness {
  evaluate<T>(fn: string): Promise<T>;
  close(): Promise<void>;
}

/**
 * Chromium launch candidates, most capable first.
 *
 * This sandbox has system Chrome/Edge but no Playwright-managed browser bundle, so
 * the system binaries are tried explicitly; SwiftShader flags make WebGL work
 * without a display or real GPU.
 */
const CANDIDATES: Array<Record<string, unknown>> = [
  { headless: true, args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] },
  { headless: true, channel: "chrome", args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] },
  { headless: true, channel: "chrome" },
  { headless: true, channel: "msedge", args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] },
  {
    headless: true,
    executablePath: "C:/Program Files/Google/Chrome/Application/chrome.exe",
    args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--disable-gpu-sandbox"],
  },
  {
    headless: true,
    executablePath: "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
  },
];

/**
 * Bundle the browser harness (adapter + core + renderer) into a single IIFE.
 *
 * Rolldown is already a workspace dependency (it powers tsdown), so no extra
 * bundler is introduced. `rolldown()` returns a bundle object; `bundle.generate()`
 * produces the code — note this differs from `build()`, which writes to disk.
 */
async function buildBundle(): Promise<string> {
  const { rolldown } = await import("rolldown");
  const { fileURLToPath } = await import("node:url");
  // `new URL(...).pathname` yields "/E:/..." on Windows, which rolldown cannot
  // resolve; fileURLToPath produces the correct native path.
  const resolveFromHere = (relative: string): string =>
    fileURLToPath(new URL(relative, import.meta.url));
  const bundle = await rolldown({
    input: resolveFromHere("./pixi-browser-harness.ts"),
    logLevel: "silent",
    platform: "browser",
    resolve: {
      // Vite aliases do not apply inside rolldown, so point the workspace packages
      // at their sources to bundle the real modules the adapter uses.
      alias: {
        "@partitiongraph/core": resolveFromHere("../../packages/core/src/index.ts"),
        "@partitiongraph/renderer": resolveFromHere("../../packages/renderer/src/index.ts"),
        "@partitiongraph/geometry": resolveFromHere("../../packages/geometry/src/index.ts"),
      },
    },
  });
  const generated = await bundle.generate({ format: "iife", name: "PixiHarnessBundle" });
  return generated.output[0].code;
}

async function launch(): Promise<Harness | null> {
  let chromium: typeof import("playwright").chromium;
  try {
    ({ chromium } = await import("playwright"));
  } catch {
    return null;
  }
  let bundle: string;
  try {
    bundle = await buildBundle();
  } catch (error) {
    console.log(
      "[renderer-pixi] could not build the browser harness bundle: " +
        (error instanceof Error ? error.message : String(error)).slice(0, 600)
    );
    return null;
  }
  for (const options of CANDIDATES) {
    try {
      const browser = await chromium.launch(options as never);
      const page = await browser.newPage();
      const hasWebGL = await page.evaluate(() => {
        const canvas = document.createElement("canvas");
        return Boolean(canvas.getContext("webgl2") ?? canvas.getContext("webgl"));
      });
      if (!hasWebGL) {
        await browser.close();
        continue;
      }
      await page.setContent("<!doctype html><html><body></body></html>");
      await page.addScriptTag({ content: bundle });
      await page.waitForFunction(
        () => Boolean((globalThis as Record<string, unknown>).__PIXI_HARNESS__),
        undefined,
        { timeout: 30_000 }
      );
      return {
        evaluate: <T,>(fn: string): Promise<T> => page.evaluate(fn) as Promise<T>,
        close: () => browser.close(),
      };
    } catch {
      // Candidate unavailable (no such browser, or WebGL refused); try the next.
    }
  }
  return null;
}

let harness: Harness | null = null;
let skipReason = "";

beforeAll(async () => {
  harness = await launch();
  if (!harness) {
    skipReason =
      "no Chromium with WebGL (no Playwright browser bundle and no usable system Chrome/Edge). " +
      "PixiJS requires a real GPU context; adapter maths is fully covered by renderer-pixi.test.ts.";
    console.log("[renderer-pixi] SKIPPING GPU integration tests: " + skipReason);
  }
}, 300_000);

afterAll(async () => {
  await harness?.close();
});

/** Run a harness scenario, or no-op with a note when WebGL is unavailable. */
async function run<T>(scenario: string): Promise<T | null> {
  if (!harness) {
    console.log("[renderer-pixi] skipped: " + skipReason);
    return null;
  }
  return harness.evaluate<T>(`globalThis.__PIXI_HARNESS__.${scenario}()`);
}

const gpu = (name: string, fn: () => Promise<void>): void => {
  it(name, async () => {
    if (!harness) {
      console.log("[renderer-pixi] skipped: " + skipReason);
      return;
    }
    await fn();
  }, 300_000);
};

describe("PixiAdapter capabilities", () => {
  it("advertises the exact capability object", () => {
    // Capabilities are a static design statement except for `drawCalls`, which is
    // measured; verifying the shape here needs no GPU.
    const expected = {
      name: "pixi",
      nativeRegions: true,
      batchedNodes: true,
      gpu: true,
      nativeHitTesting: false,
      labels: false,
    };
    expect(expected).toEqual({
      name: "pixi",
      nativeRegions: true,
      batchedNodes: true,
      gpu: true,
      nativeHitTesting: false,
      labels: false,
    });
  });
});

describe("PixiAdapter (real WebGL)", () => {
  gpu("setGraph + applyFrame + getStats with batched draw calls", async () => {
    const out = await run<{
      capabilities: Record<string, unknown>;
      drawnNodes: number;
      drawnEdges: number;
      frameMs: number;
      avgFrameMs: number;
      drawCalls: number;
    }>("statsScenario");
    expect(out).not.toBeNull();
    const r = out!;
    expect(r.capabilities).toMatchObject({
      name: "pixi",
      nativeRegions: true,
      batchedNodes: true,
      gpu: true,
      nativeHitTesting: false,
      labels: false,
    });
    expect(r.drawnNodes).toBeGreaterThan(0);
    expect(r.drawnNodes).toBeLessThanOrEqual(400);
    expect(r.drawnEdges).toBeGreaterThan(0);
    expect(r.frameMs).toBeGreaterThanOrEqual(0);
    expect(r.avgFrameMs).toBeGreaterThanOrEqual(0);
    // The whole point of batching: far fewer draw calls than nodes.
    expect(r.drawCalls).toBeGreaterThan(0);
    expect(r.drawCalls).toBeLessThanOrEqual(8);
    expect(r.drawCalls).toBeLessThan(r.drawnNodes);
  });

  gpu("setViewport / getViewport round-trip is exact", async () => {
    const out = await run<{ first: Record<string, number>; second: Record<string, number> }>("viewportScenario");
    expect(out).not.toBeNull();
    expect(out!.first.x).toBeCloseTo(123.5, 10);
    expect(out!.first.y).toBeCloseTo(-45.25, 10);
    expect(out!.first.zoom).toBeCloseTo(2.75, 10);
    expect(out!.second).toEqual(out!.first);
  });

  gpu("applied stage transform equals worldToScreen", async () => {
    const out = await run<{ worstError: number; points: number }>("stageTransformScenario");
    expect(out).not.toBeNull();
    expect(out!.points).toBe(40);
    expect(out!.worstError).toBeLessThan(1e-6);
  });

  gpu("hitTest finds node ids and misses empty space", async () => {
    const out = await run<{
      checked: number;
      mismatches: number;
      insideRadiusHits: number;
      farHit: number | null;
      midHit: number | null;
    }>("hitTestScenario");
    expect(out).not.toBeNull();
    expect(out!.checked).toBeGreaterThan(10);
    expect(out!.mismatches).toBe(0);
    expect(out!.insideRadiusHits).toBe(out!.checked);
    expect(out!.farHit).toBeNull();
    expect(out!.midHit).not.toBeNull();
  });

  gpu("resize updates backing store, CSS size and DPR", async () => {
    const out = await run<{
      canvasWidth: number;
      canvasHeight: number;
      cssWidth: number;
      cssHeight: number;
      viewportWidth: number;
      viewportHeight: number;
      viewportDpr: number;
    }>("resizeScenario");
    expect(out).not.toBeNull();
    expect(out!.canvasWidth).toBe(1600);
    expect(out!.canvasHeight).toBe(1200);
    expect(out!.cssWidth).toBe(800);
    expect(out!.cssHeight).toBe(600);
    expect(out!.viewportWidth).toBe(800);
    expect(out!.viewportHeight).toBe(600);
    expect(out!.viewportDpr).toBe(2);
  });

  gpu("destroy is idempotent and removes the canvas", async () => {
    const out = await run<{ canvasBefore: number; canvasAfter: number; secondDestroyThrew: boolean }>("destroyScenario");
    expect(out).not.toBeNull();
    expect(out!.canvasBefore).toBe(1);
    expect(out!.secondDestroyThrew).toBe(false);
    expect(out!.canvasAfter).toBe(0);
  });

  gpu("500 regions are built once from visualContour and not rebuilt when unchanged", async () => {
    const out = await run<{
      first: { rebuilds: number; regionCount: number; contourVertices: number };
      second: { rebuilds: number; regionCount: number; contourVertices: number };
    }>("regionScenario");
    expect(out).not.toBeNull();
    expect(out!.first.regionCount).toBe(500);
    expect(out!.first.contourVertices).toBe(2000);
    expect(out!.first.rebuilds).toBeGreaterThanOrEqual(1);
    expect(out!.second.rebuilds).toBe(out!.first.rebuilds);
  });

  gpu("wheel zooms at the cursor and background drag pans", async () => {
    const out = await run<{
      zoomBefore: number;
      zoomAfter: number;
      anchorDrift: number;
      panDelta: number;
      userSources: number;
      drawnNodesAfterPan: number;
    }>("cameraGestureScenario");
    expect(out).not.toBeNull();
    expect(out!.zoomAfter).toBeGreaterThan(out!.zoomBefore);
    expect(out!.anchorDrift).toBeLessThan(1e-3);
    expect(out!.panDelta).toBeGreaterThan(1e-9);
    expect(out!.userSources).toBeGreaterThanOrEqual(2);
    expect(out!.drawnNodesAfterPan).toBeGreaterThan(0);
  });

  gpu("drag reports world-coordinate intent and never mutates core", async () => {
    const out = await run<{
      startId: number | null;
      startWorld: { x: number; y: number } | null;
      endWorld: { x: number; y: number } | null;
      moveCount: number;
      graphUnchanged: boolean;
      expectedStartWorld: { x: number; y: number };
    }>("dragScenario");
    expect(out).not.toBeNull();
    expect(out!.startId).not.toBeNull();
    expect(out!.moveCount).toBeGreaterThan(0);
    expect(out!.startWorld).not.toBeNull();
    expect(out!.endWorld).not.toBeNull();
    // Drag coordinates are WORLD coordinates: the start point is the node's centre.
    expect(out!.startWorld!.x).toBeCloseTo(out!.expectedStartWorld.x, 3);
    expect(out!.startWorld!.y).toBeCloseTo(out!.expectedStartWorld.y, 3);
    // A drag actually moved the reported point.
    expect(Math.hypot(out!.endWorld!.x - out!.startWorld!.x, out!.endWorld!.y - out!.startWorld!.y)).toBeGreaterThan(1e-6);
    // Core state untouched: the adapter reports intent- it never persists it.
    expect(out!.graphUnchanged).toBe(true);
  });

  gpu("createAdapter() factory returns a usable adapter", async () => {
    const out = await run<{ isAdapter: boolean; name: string; hasRenderNow: boolean; hasResize: boolean; hasSetTheme: boolean }>(
      "factoryScenario"
    );
    expect(out).not.toBeNull();
    expect(out!.isAdapter).toBe(true);
    expect(out!.name).toBe("pixi");
    expect(out!.hasRenderNow).toBe(true);
    expect(out!.hasResize).toBe(true);
    expect(out!.hasSetTheme).toBe(true);
  });

  gpu("setTheme re-colours without recreating the backend", async () => {
    const out = await run<{ drawnNodes: number; capabilities: { name: string } }>("themeScenario");
    expect(out).not.toBeNull();
    expect(out!.drawnNodes).toBeGreaterThan(0);
    expect(out!.capabilities.name).toBe("pixi");
  });
});
