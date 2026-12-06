import { PartitionGraphEngine } from "@partitiongraph/engine";
import { generateDataset, DATASET_SCALES, type DatasetScale } from "@partitiongraph/core";
import { visibleEdges, type RendererAdapter } from "@partitiongraph/renderer";
import { runBenchmark, defaultViewport, type BenchmarkBackend } from "./runner.js";
import type { ScenarioRenderer } from "./scenarios.js";
import { generateReport, toMarkdown, type BenchmarkReport } from "./report.js";
import type { ScenarioResult } from "./metrics.js";

/**
 * Browser benchmark entry point.
 *
 * Exposes a single global, `window.__PARTITIONGRAPH_BENCH__`, that the Playwright
 * driver calls. Running the real adapters in a real browser is the only honest way
 * to measure GPU/Canvas rendering cost; the Node harness measures core cost only.
 *
 * The page must provide real DOM containers, so this module builds them on demand.
 */

export interface BrowserBenchOptions {
  readonly backends: readonly string[];
  readonly scales: readonly DatasetScale[];
  readonly scenarios: readonly string[];
  readonly seeds: readonly number[];
  readonly isolationMode: "strict-envelope" | "strict-geometry";
  readonly minimumSpacing: number;
}

type AdapterFactory = () => RendererAdapter | Promise<RendererAdapter>;

/** `?hide-cross-cluster` runs every scenario with cross-cluster bridges hidden. */
const HIDE_CROSS_CLUSTER =
  typeof location !== "undefined" && new URLSearchParams(location.search).has("hide-cross-cluster");

/** Adapters are loaded lazily so one broken backend cannot break the harness. */
/**
 * Optional backend loaders.
 *
 * Each is a plain dynamic import of a package alias resolved by Vite at runtime.
 * A backend whose package has not been built yet must degrade to "unavailable with
 * a reason" — never break the whole harness, and never be silently dropped from the
 * report.
 */
const loadErrors = new Map<string, string>();

/**
 * Resolve a backend module URL.
 *
 * The harness is served from `dist/`, so bare specifiers inside it are not rewritten
 * by Vite. Each renderer package is therefore also published as a sibling bundle
 * under `/backends/` (see scripts/bench-browser.mjs), and we import that URL.
 */
function backendUrl(name: string): string {
  return `/backends/renderer-${name}.mjs`;
}

async function loadOptional(specifier: string): Promise<{ createAdapter: () => unknown } | null> {
  try {
    const mod = (await import(/* @vite-ignore */ specifier)) as { createAdapter?: () => unknown };
    if (typeof mod.createAdapter !== "function") {
      loadErrors.set(specifier, `module loaded but exports no createAdapter (exports: ${Object.keys(mod).join(", ")})`);
      return null;
    }
    return { createAdapter: mod.createAdapter };
  } catch (err) {
    // Preserve the real reason: a backend that fails to load must be reported with
    // its actual error, never reduced to a generic "unavailable".
    loadErrors.set(specifier, err instanceof Error ? err.message : String(err));
    return null;
  }
}

async function loadAdapterFactory(name: string): Promise<AdapterFactory | null> {
  switch (name) {
    case "sigma":
    case "g6":
    case "pixi":
    case "spiderweb": {
      const mod = await loadOptional(backendUrl(name));
      return mod ? () => mod.createAdapter() as RendererAdapter : null;
    }
    case "mock":
      // The mock backend is created directly in `browserBackend().create` because it
      // needs the live engine instance (it traverses the real frame data). Returning
      // null here routes that call site to the dedicated branch.
      return null;
    default:
      return null;
  }
}

/**
 * Wrap a real RendererAdapter as a ScenarioRenderer, creating its DOM container.
 * The adapter receives exactly the frames the engine produces; it never owns state.
 */
function wrapAdapter(adapter: RendererAdapter, container: HTMLElement, engine: PartitionGraphEngine): ScenarioRenderer {
  return {
    name: adapter.capabilities.name,
    initialize() {
      const t0 = performance.now();
      adapter.setGraph(engine.getSnapshot());
      return performance.now() - t0;
    },
    renderFrame() {
      const t0 = performance.now();
      const vp = engine.viewport;
      adapter.applyFrame({
        frame: engine.frame,
        version: engine.getSnapshot().version,
        nodes: engine.getSnapshot().nodes,
        // `?hide-cross-cluster` benchmarks the presentation switch; it never changes
        // the graph or the engine's layout work.
        edges: visibleEdges(engine.getSnapshot().nodes, engine.getSnapshot().edges, {
          hideCrossClusterEdges: HIDE_CROSS_CLUSTER,
        }),
        clusters: engine.getSnapshot().clusters,
        regions: engine.getRegions(),
        viewport: vp,
        dirty: { nodes: true, edges: true, regions: true, viewport: true, fullRedraw: false },
      });
      adapter.renderNow();
      return performance.now() - t0;
    },
    setViewport(x, y, zoom) {
      const vp = engine.viewport;
      adapter.setViewport({ ...vp, x, y, zoom });
      engine.setViewport({ ...vp, x, y, zoom });
    },
    resize(w, h) {
      adapter.resize(w, h, window.devicePixelRatio || 1);
      engine.setViewport({ ...engine.viewport, width: w, height: h });
    },
    destroy() {
      adapter.destroy();
      container.remove();
    },
  };
}

/** Build a BenchmarkBackend for a real browser adapter. */
function browserBackend(name: string): BenchmarkBackend {
  return {
    name,
    availability() {
      if (name === "pixi" || name === "sigma" || name === "g6") {
        // Canvas/WebGL-capable backends need a real GPU or 2D context; check it up
        // front rather than failing in the middle of a measured run.
        const canvas = document.createElement("canvas");
        const gl = canvas.getContext("webgl2") ?? canvas.getContext("webgl");
        if (!gl) return { available: false, reason: "WebGL unavailable in this browser/environment" };
      }
      if (name === "spiderweb") {
        // spiderweb needs WebGPU OR WebGL2; report which one it will use.
        const gpu = (navigator as unknown as { gpu?: unknown }).gpu;
        if (gpu) return { available: true };
        const canvas = document.createElement("canvas");
        if (!canvas.getContext("webgl2")) {
          return { available: false, reason: "neither WebGPU nor WebGL2 is available" };
        }
      }
      return { available: true };
    },
    async create(engine: PartitionGraphEngine, width: number, height: number) {
      if (name === "mock") {
        const { createMockRenderer } = await import("./mock-renderer.js");
        const container = document.createElement("div");
        container.style.width = `${width}px`;
        container.style.height = `${height}px`;
        container.style.position = "absolute";
        container.style.inset = "0";
        container.style.pointerEvents = "none";
        (document.getElementById("bench-stage") ?? document.body).appendChild(container);
        return createMockRenderer(engine, width, height);
      }
      const factory = await loadAdapterFactory(name);
      if (!factory) {
        const why = loadErrors.get(backendUrl(name)) ?? "no loader registered";
        throw new Error(`backend "${name}" could not load: ${why}`);
      }
      const container = document.createElement("div");
      container.style.position = "absolute";
      container.style.inset = "0";
      container.style.width = `${width}px`;
      container.style.height = `${height}px`;
      const host = document.getElementById("bench-stage") ?? document.body;
      host.appendChild(container);
      const adapter = await factory();
      await adapter.initialize({ container, width, height, dpr: window.devicePixelRatio || 1 });
      adapter.setViewport({ ...defaultViewport(width, height, engine.getSnapshot().bounds), dpr: window.devicePixelRatio || 1 });
      return wrapAdapter(adapter, container, engine);
    },
  };
}

export async function runBrowserBenchmark(options: BrowserBenchOptions): Promise<{
  report: BenchmarkReport;
  markdown: string;
}> {
  const results: ScenarioResult[] = [];
  const failures: Array<{ backend: string; scenario: string; scale: string; error: string }> = [];

  for (const scale of options.scales) {
    const table = DATASET_SCALES[scale];
    const spec = { scale, nodes: table.nodes, edges: table.edges, clusters: table.clusters, seed: options.seeds[0] };
    for (const scenario of options.scenarios) {
      for (const name of options.backends) {
        const backend = browserBackend(name);
        try {
          const out = await runBenchmark(backend, {
            scale,
            seed: options.seeds[0],
            spec,
            scenario: scenario as never,
            isolationMode: options.isolationMode,
            minimumSpacing: options.minimumSpacing,
          });
          if (out.error) {
            failures.push({ backend: name, scenario, scale, error: out.error });
          } else {
            results.push(out.result);
          }
        } catch (err) {
          failures.push({ backend: name, scenario, scale, error: err instanceof Error ? err.message : String(err) });
        }
      }
    }
  }

  const report = generateReport(results, {
    scales: options.scales,
    seeds: options.seeds,
    scenarios: options.scenarios,
    isolationMode: options.isolationMode,
    minimumSpacing: options.minimumSpacing,
  });

  // Failures are part of the record: they are returned alongside the report so the
  // driver can write them out rather than losing them.
  (report as unknown as { failures?: unknown }).failures = failures;
  return { report, markdown: toMarkdown(report) };
}

// Expose to the page/Playwright driver.
declare global {
  interface Window {
    __PARTITIONGRAPH_BENCH__?: {
      run: (options: BrowserBenchOptions) => Promise<{ report: BenchmarkReport; markdown: string }>;
      capabilities: () => Promise<Record<string, { available: boolean; reason?: string }>>;
    };
  }
}

window.__PARTITIONGRAPH_BENCH__ = {
  run: runBrowserBenchmark,
  async capabilities() {
    const out: Record<string, { available: boolean; reason?: string }> = {};
    for (const name of ["sigma", "g6", "pixi", "spiderweb", "mock"]) {
      const avail = browserBackend(name).availability();
      if (avail.available && name !== "mock") {
        // Probe the module so an unbundlable/unbuilt backend is reported here
        // rather than only at run time.
        const factory = await loadAdapterFactory(name);
        if (!factory) {
          out[name] = { available: false, reason: loadErrors.get(backendUrl(name)) ?? "loader missing" };
          continue;
        }
      }
      out[name] = avail;
    }
    return out;
  },
};

/** Ensure the stage element exists before any backend mounts into it. */
if (!document.getElementById("bench-stage")) {
  const stage = document.createElement("div");
  stage.id = "bench-stage";
  stage.style.position = "fixed";
  stage.style.inset = "0";
  stage.style.pointerEvents = "none";
  document.body.appendChild(stage);
}

void generateDataset;
void PartitionGraphEngine;
void DATASET_SCALES;
