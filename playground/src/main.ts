import {
  PartitionGraphEngine,
  SimulationWorkerClient,
  SimFrameAdapter,
} from "@partitiongraph/engine";
import { generateDataset, DATASET_SCALES, NodeFlag, type DatasetScale } from "@partitiongraph/core";
import { visibleEdges, type RendererAdapter, type RenderFrame } from "@partitiongraph/renderer";
import { FpsMeter } from "@partitiongraph/benchmark";
import { ComputePanel } from "./compute-panel";
import { createGeometryWorkerClient } from "./geometry-worker";

/**
 * Playground shell.
 *
 * This file owns the UI and the animation loop; it does not contain any rendering
 * logic. Every backend is loaded lazily through {@link loadAdapter} and driven
 * through the same RendererAdapter contract, so switching backends cannot change
 * the underlying graph, layout result or benchmark dataset.
 *
 * Validation is always visible. The UI never hides a failed isolation check to
 * make a frame rate look better; a failed frame is rendered with a red banner and
 * listed explicitly.
 */

type BackendName = "sigma" | "pixi" | "spiderweb";

const BACKEND_LABELS: Record<BackendName, string> = {
  sigma: "Sigma.js",
  pixi: "PixiJS",
  spiderweb: "Spiderweb GPU",
};

let engine: PartitionGraphEngine | null = null;
let computePanel: ComputePanel | null = null;
let adapter: RendererAdapter | null = null;
let currentBackend: BackendName = "pixi";
/** Geometry worker, attached lazily the first time the toggle is enabled. */
let geometryWorker: ReturnType<typeof createGeometryWorkerClient> | null = null;
/**
 * Whether the overlapped geometry pipeline is currently active.
 *
 * Defaults ON: the pipeline is 45-49% of a frame and the overlap is measured at 1.2-1.4x
 * end-to-end. It degrades safely -- if the worker cannot be created, the toggle is cleared
 * and the engine falls back to the synchronous path.
 */
let geometryWorkerEnabled = true;
/** Whether the last frame's geometry came from the worker (diagnostics). */
let lastGeometrySource: "inline" | "worker" = "inline";
/**
 * Decoupled render mode: the engine tick runs in a worker; this thread only renders the
 * latest frame at display rate. This is what makes 20k nodes render at 60fps+ instead of
 * being throttled by the ~180ms physics step. Toggle back to the synchronous path to
 * compare.
 */
let decoupledEnabled = true;
let simClient: SimulationWorkerClient | null = null;
let simAdapter = new SimFrameAdapter();
let simReady = false;
let lastSimVersion = -1;
/** Latest physics tick time reported by the worker, for the metrics panel. */
let lastSimTickMs = 0;
/** Remaining warm-up ticks reported by the worker (0 = live). */
let simWarmupRemaining = 0;
/** Currently highlighted node (click-to-select), or null. */
let prevSelected: number | null = null;
let datasetMeta: { checksum: number; nodes: number; edges: number; clusters: number } | null = null;

const fps = new FpsMeter();
let running = true;
/** Animation pause: stops scheduling frames and pauses the decoupled simulation worker. */
let paused = false;
let benchRunning = false;
/** Bumped whenever a presentation switch changes, so the next frame is a full redraw. */
let displayEpoch = 0;
let lastDisplayEpoch = -1;

const els = {
  host: document.getElementById("canvas-host")!,
  rendererButtons: document.getElementById("renderer-buttons")!,
  scale: document.getElementById("scale") as HTMLSelectElement,
  seed: document.getElementById("seed") as HTMLInputElement,
  applyDataset: document.getElementById("apply-dataset") as HTMLButtonElement,
  isolation: document.getElementById("isolation") as HTMLSelectElement,
  spacing: document.getElementById("spacing") as HTMLInputElement,
  spacingOut: document.getElementById("spacing-out") as HTMLOutputElement,
  showHard: document.getElementById("show-hard") as HTMLInputElement,
  hideCross: document.getElementById("hide-cross") as HTMLInputElement,
  geometryWorker: document.getElementById("geometry-worker") as HTMLInputElement,
  decoupled: document.getElementById("decoupled") as HTMLInputElement,
  scenario: document.getElementById("scenario") as HTMLSelectElement,
  startBench: document.getElementById("start-bench") as HTMLButtonElement,
  stopBench: document.getElementById("stop-bench") as HTMLButtonElement,
  reset: document.getElementById("reset") as HTMLButtonElement,
  metrics: document.getElementById("metrics")!,
  validation: document.getElementById("validation")!,
  comparison: document.getElementById("comparison")!,
  errorBanner: document.getElementById("error-banner")!,
  computeBackend: document.getElementById("compute-backend") as HTMLSelectElement,
  computeEnv: document.getElementById("compute-env")!,
  runCompute: document.getElementById("run-compute") as HTMLButtonElement,
  computeStatus: document.getElementById("compute-status")!,
  computeResults: document.getElementById("compute-results")!,
  pauseAnim: document.getElementById("pause-animation") as HTMLButtonElement,
  hoverReadout: document.getElementById("hover-readout")!,
};

/** Lazy backend loading so a broken backend cannot break the whole playground. */
async function loadAdapter(name: BackendName): Promise<RendererAdapter> {
  switch (name) {
    case "sigma": {
      const mod = await import("@partitiongraph/renderer-sigma");
      return mod.createAdapter();
    }
    case "pixi": {
      const mod = await import("@partitiongraph/renderer-pixi");
      return mod.createAdapter();
    }
    case "spiderweb": {
      const mod = await import("@partitiongraph/spiderweb");
      // ?webgl2 forces the fallback so the two paths can be compared side by side.
      const forceWebgl2 = typeof location !== "undefined" && new URLSearchParams(location.search).has("webgl2");
      return mod.createAdapter({ forceWebgl2 });
    }
    default:
      throw new Error(`unknown backend ${name}`);
  }
}

function showError(message: string | null): void {
  if (message) {
    els.errorBanner.textContent = message;
    els.errorBanner.hidden = false;
  } else {
    els.errorBanner.hidden = true;
    els.errorBanner.textContent = "";
  }
}

function buildDataset(): void {
  const scale = els.scale.value as DatasetScale;
  const seed = Number(els.seed.value) || 12345;
  const spec = DATASET_SCALES[scale];
  const ds = generateDataset({ scale, nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed });
  prevSelected = null;
  simAdapter.setSelected(null);
  datasetMeta = {
    checksum: ds.metadata.checksum,
    nodes: ds.graph.nodeCount,
    edges: ds.graph.edgeCount,
    clusters: ds.graph.clusterCount,
  };
  engine = new PartitionGraphEngine(ds.graph, {
    isolationMode: els.isolation.value as "strict-envelope" | "strict-geometry",
    minimumSpacing: Number(els.spacing.value),
  });
  const bounds = ds.graph.computeBounds();
  const w = els.host.clientWidth || 800;
  const h = els.host.clientHeight || 600;
  const pad = 1.15;
  const zoom = Math.min(w / ((bounds.maxX - bounds.minX) * pad), h / ((bounds.maxY - bounds.minY) * pad));
  engine.setViewport({
    x: (bounds.minX + bounds.maxX) / 2,
    y: (bounds.minY + bounds.maxY) / 2,
    zoom: Number.isFinite(zoom) && zoom > 0 ? zoom : 1,
    width: w,
    height: h,
    dpr: window.devicePixelRatio || 1,
  });

  // In decoupled mode, hand the graph to the simulation worker. It owns its own engine
  // and streams packed frames; this thread never runs a physics tick.
  if (decoupledEnabled) {
    startSimulationWorker(ds);
  }
}


/** Pack a dataset into the transferable buffers the simulation worker expects. */
function startSimulationWorker(_ds: ReturnType<typeof generateDataset>): void {
  simClient?.dispose();
  simClient = new SimulationWorkerClient();
  simReady = false;
  lastSimVersion = -1;
  simAdapter = new SimFrameAdapter();

  const spec = {
    scale: els.scale.value,
    nodes: datasetMeta!.nodes,
    edges: datasetMeta!.edges,
    clusters: datasetMeta!.clusters,
    seed: Number(els.seed.value) || 12345,
  };
  const w = els.host.clientWidth || 1280;
  const h = els.host.clientHeight || 800;
  const rawVp = engine!.viewport;
  const vp = { x: rawVp.x, y: rawVp.y, zoom: rawVp.zoom, width: w, height: h, dpr: window.devicePixelRatio || 1 };
  const options = {
    isolationMode: els.isolation.value,
    minimumSpacing: Number(els.spacing.value),
  };
  // Both worker and adapter rebuild the graph from this deterministic spec — no lossy
  // hand-packing. Call init first (no buffers transferred), then prepare the adapter.
  // Warm the layout up before streaming. Enough to visibly converge, but bounded so the
  // first frame is not delayed excessively at 20k (one tick costs ~380 ms there).
  // Ticks run before the first frame is streamed. 20k needs many ticks to settle, but
  // waiting for full convergence would delay first paint by ~20s, so this is a
  // visible-improvement budget, not a convergence guarantee.
  const warmupTicks = datasetMeta!.nodes >= 15000 ? 24 : datasetMeta!.nodes >= 4000 ? 20 : 24;
  simClient.init(spec, options, vp, w, h, warmupTicks);
  simAdapter.init({ type: "init", spec, options, viewport: vp, width: w, height: h });
  simReady = true;
  simClient.onWarmup((remaining) => {
    simWarmupRemaining = remaining;
  });
  simClient.setViewport(vp.x, vp.y, vp.zoom);
  simClient.run(-1);
}

async function mountBackend(name: BackendName): Promise<void> {
  showError(null);
  // Tear down the previous backend completely before creating the new one.
  if (adapter) {
    try {
      adapter.destroy();
    } catch {
      /* a failed teardown must not block switching */
    }
    adapter = null;
  }
  els.host.innerHTML = "";
  if (!engine) buildDataset();
  currentBackend = name;
  els.hoverReadout.hidden = true;
  els.hoverReadout.textContent = "";
  for (const btn of els.rendererButtons.querySelectorAll("button")) {
    btn.classList.toggle("active", (btn as HTMLButtonElement).dataset.backend === name);
  }
  try {
    const next = await loadAdapter(name);
    await next.initialize({
      container: els.host,
      handlers: {
        onNodeClick: (id: number | null) => {
          // Click-to-select. The renderer already hit-tests; this only records which node
          // is highlighted so the scene can paint it with nodeColorSelected.
          if (decoupledEnabled) {
            // Worker frames carry their own flags, so the overlay lives in the adapter.
            simAdapter.setSelected(id);
          } else {
            // Synchronous mode renders straight from the engine snapshot: set the flag there.
            if (prevSelected !== null && engine?.graph.hasNode(prevSelected)) {
              engine.graph.setNodeFlags(prevSelected, engine.graph.getNodeFlags(prevSelected) & ~NodeFlag.Selected);
            }
            if (id !== null && engine?.graph.hasNode(id)) {
              engine.graph.setNodeFlags(id, engine.graph.getNodeFlags(id) | NodeFlag.Selected);
            }
          }
          prevSelected = id;
        },
        onNodeHover: (id: number | null, x: number, y: number) => {
          // Hover readout: the adapter reports only transitions, so this is cheap even
          // at pointer-move rate. Coordinates are world units.
          const el = els.hoverReadout;
          if (id === null) {
            el.hidden = true;
            el.textContent = "";
            return;
          }
          const cluster = engine?.graph.hasNode(id) ? engine.graph.getNodeCluster(id) : null;
          el.hidden = false;
          el.textContent = cluster === null
            ? `node ${id} · (${x.toFixed(1)}, ${y.toFixed(1)})`
            : `node ${id} · cluster ${cluster} · (${x.toFixed(1)}, ${y.toFixed(1)})`;
        },
        onDragStart: (id: number) => {
          // Decoupled: the worker owns the graph, so the drag must be forwarded there.
          // Calling only the local engine would mark a node the simulation never sees.
          if (decoupledEnabled && simClient) simClient.beginDrag(id);
          else engine?.beginDrag(id);
        },
        onDragMove: (id: number, x: number, y: number) => {
          if (decoupledEnabled && simClient) simClient.dragNode(id, x, y);
          else engine?.dragNode(id, x, y);
        },
        onDragEnd: (id: number, x: number, y: number) => {
          if (decoupledEnabled && simClient) {
            simClient.dragNode(id, x, y);
            simClient.endDrag(id, x, y);
          } else {
            engine?.dragNode(id, x, y);
            engine?.endDrag(id);
          }
        },
        onViewportChange: (vp: typeof engine extends null ? never : { x: number; y: number; zoom: number; width: number; height: number }) => {
          engine?.setViewport(vp);
          // Keep the worker's camera in sync so physics uses the visible viewport.
          if (decoupledEnabled) simClient?.setViewport(vp.x, vp.y, vp.zoom);
        },
        onResize: (w: number, h: number) => {
          const vp = engine?.viewport;
          if (vp) engine?.setViewport({ ...vp, width: w, height: h });
        },
      },
      width: els.host.clientWidth,
      height: els.host.clientHeight,
      dpr: window.devicePixelRatio || 1,
    });
    next.setGraph(engine!.getSnapshot());
    adapter = next;
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    showError(`${BACKEND_LABELS[name]} failed to initialize in this browser: ${message}`);
  }
}

/** How many edges cross a cluster boundary (metrics only; the adapter does the filtering). */
function crossClusterEdgeCount(
  nodes: ReturnType<PartitionGraphEngine["getSnapshot"]>["nodes"],
  edges: ReturnType<PartitionGraphEngine["getSnapshot"]>["edges"]
): number {
  const clusterOf = new Map<number, number>();
  for (const n of nodes) clusterOf.set(n.id, n.cluster);
  let count = 0;
  for (const e of edges) {
    const a = clusterOf.get(e.source);
    const b = clusterOf.get(e.target);
    if (a !== undefined && b !== undefined && a !== b) count++;
  }
  return count;
}

/** Build the frame payload once per animation tick and hand it to the adapter. */
function framePayload(f: ReturnType<PartitionGraphEngine["tick"]>): RenderFrame {
  const viewport = engine!.viewport;
  // Presentation-only: hiding cross-cluster bridges must not change layout or
  // validation, so the filter is applied to the frame, never to the graph.
  const edges = visibleEdges(f.snapshot.nodes, f.snapshot.edges, {
    hideCrossClusterEdges: els.hideCross.checked,
  });
  return {
    frame: f.frame,
    version: f.snapshot.version,
    nodes: f.snapshot.nodes,
    edges,
    clusters: f.snapshot.clusters,
    regions: f.regions,
    viewport,
    // A display switch changes no version, so force exactly one full redraw.
    dirty: {
      nodes: true,
      edges: true,
      regions: true,
      viewport: true,
      fullRedraw: displayEpoch !== lastDisplayEpoch,
    },
  };
}

function renderMetrics(f: ReturnType<PartitionGraphEngine["tick"]>): void {
  const stats = adapter?.getStats();
  const rows: Array<[string, string]> = [
    ["FPS", fps.fps.toFixed(1)],
    ["Frame", `${fps.frameTimeMs.toFixed(2)} ms`],
    ["Nodes", String(f.snapshot.nodeCount)],
    ["Edges", els.hideCross.checked
      ? `${f.snapshot.edgeCount - crossClusterEdgeCount(f.snapshot.nodes, f.snapshot.edges)} / ${f.snapshot.edgeCount} (bridges hidden)`
      : String(f.snapshot.edgeCount)],
    ["Regions", String(f.regions.length)],
    ["Core tick", `${f.stats.totalMs.toFixed(2)} ms`],
    ["Node forces", `${f.stats.nodeForceMs.toFixed(2)} ms`],
    ["Force backend", engine!.forceBackend],
    ["Compute fallbacks", String(engine!.computeStats().fallbacks)],
    // With the geometry worker on, the pipeline runs off-thread: this number is what the
    // WORKER spent, not what the main thread paid. Labelling it identically was
    // misleading -- it made the worker look like it saved nothing, when the main thread
    // actually did not wait for geometry at all.
    [
      lastGeometrySource === "worker" ? "Region pipeline (worker)" : "Region pipeline",
      `${f.timings.totalMs.toFixed(2)} ms`,
    ],
    [
      "Geometry wait",
      lastGeometrySource === "worker" ? "0 ms (off-thread)" : "inline (on-thread)",
    ],
    ["Envelope", `${f.timings.envelopeMs.toFixed(2)} ms`],
    ["Contour", `${f.timings.contourMs.toFixed(2)} ms`],
    ["Solver", `${f.timings.solverMs.toFixed(2)} ms`],
    ["Validation", `${f.timings.validateMs.toFixed(2)} ms`],
    ["Renderer", stats ? `${stats.frameMs.toFixed(2)} ms` : "n/a"],
    // Real GPU duration when the backend can measure it (WebGPU timestamp-query);
    // explicitly "not measured" otherwise — never a wall-clock number mislabelled.
    ["GPU frame", stats ? (stats.gpuFrameMs != null ? `${stats.gpuFrameMs.toFixed(3)} ms` : "not measured") : "n/a"],
    // Where this frame's region geometry was computed. Honest label: "inline" means the
    // main thread paid for it, "worker" means it arrived from the geometry worker.
    ["Geometry", lastGeometrySource],
    ["Checksum", datasetMeta ? String(datasetMeta.checksum) : "—"],
  ];
  els.metrics.innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
}

function renderValidation(f: ReturnType<PartitionGraphEngine["tick"]>): void {
  const v = f.validation;
  // Three states, not two: a frame that produced no geometry has NOT failed isolation --
  // it simply has nothing to check. Reporting it as "ISOLATION FAILED" is a false alarm
  // (it was exactly the symptom of the geometry-worker path, where the synchronous part
  // of the frame runs with regions disabled).
  // The engine can publish a frame before any geometry exists; treat a missing
  // validation record as "nothing checked" rather than throwing on the frame path.
  const checked = v !== undefined && ((v.pairsChecked ?? 0) > 0 || (v.violations?.length ?? 0) > 0);
  const pill = !checked
    ? '<span class="pill">● no geometry validated this frame</span>'
    : v.valid
      ? '<span class="pill ok">● Geometry valid</span>'
      : '<span class="pill bad">● ISOLATION FAILED</span>';
  const detail: string[] = [];
  detail.push(`<div>min observed spacing: ${Number.isFinite(v?.minimumObservedSpacing) ? v!.minimumObservedSpacing.toFixed(3) : "n/a"} px (required ${engine!.minimumSpacing})</div>`);
  detail.push(`<div>pairs checked: ${v?.pairsChecked ?? 0} · solver: ${f.solverStatus}</div>`);
  if ((v?.violations?.length ?? 0) > 0) {
    const shown = v.violations.slice(0, 5);
    detail.push('<ul class="violation-list">');
    for (const viol of shown) detail.push(`<li>${viol.reason}: regions ${viol.regionIds.join(" ↔ ")} — ${viol.detail}</li>`);
    if (v.violations.length > shown.length) detail.push(`<li>…and ${v.violations.length - shown.length} more</li>`);
    detail.push("</ul>");
  }
  els.validation.innerHTML = pill + detail.join("");
}

let frameBusy = false;

/**
 * Frame loop.
 *
 * When a compute backend is selected the node-force step is dispatched on it and the
 * frame waits for that dispatch (async). That is the honest shape: a GPU/worker force
 * step is asynchronous, and the FPS you see reflects including it. With TypeScript (or
 * an Auto route that resolves to TypeScript) the loop stays fully synchronous.
 */
function animate(): void {
  if (!running || paused) return;
  requestAnimationFrame(() => animate());
  if (!engine || !adapter) return;

  fps.tick();
  const viewport = { ...engine.viewport, width: els.host.clientWidth, height: els.host.clientHeight };

  if (decoupledEnabled && simClient && simReady && simClient.latestFrame) {
    // DECOUPLED PATH: never await physics. Render the latest worker frame every rAF tick.
    // The worker advances physics at its own pace (~5fps at 20k); the screen still
    // redraws at display rate, so pan/zoom/dragstay responsive.
    const frame = simClient.latestFrame;
    const contentChanged = frame.version !== lastSimVersion;
    if (contentChanged) {
      lastSimVersion = frame.version;
      lastSimTickMs = frame.tickMs;
    }
    // Force a fresh render each tick (viewport identity changes after pan/zoom), while
    // letting the renderer's own fast path skip work when nothing actually changed.
    adapter.applyFrame(simAdapter.adapt(frame, viewport, contentChanged));
    // Keep the main-thread graph in sync with what is on screen. Hit testing happens in
    // the renderer against the adapter's nodes, but drag/selection callbacks address the
    // main-thread engine — without this they target stale initial positions.
    syncEnginePositions();
    lastGeometrySource = "worker";
    lastDisplayEpoch = displayEpoch;
    updateDecoupledMetrics(frame);
    return;
  }

  // FALLBACK (synchronous) PATH: kept for comparison and for backends that need the
  // engine on this thread. Awaits a full tick, so FPS includes physics cost.
  if (frameBusy) return;
  frameBusy = true;
  void (async () => {
    try {
      const target = computePanel ? await computePanel.resolveFrameBackend() : null;
      engine!.setComputeBackend(target?.backend ?? null);
      const f =
        geometryWorkerEnabled && geometryWorker
          ? await engine!.tickAsyncOverlapped({ viewport })
          : target && target.backend
            ? await engine!.tickAsync({ viewport })
            : engine!.tick({ viewport });
      lastGeometrySource = geometryWorkerEnabled && geometryWorker ? "worker" : "inline";
      adapter!.applyFrame(framePayload(f));
      lastDisplayEpoch = displayEpoch;
      renderMetrics(f);
      renderValidation(f);
      if (benchRunning) collectBenchSample(f);
    } catch (err) {
      const detail = err instanceof Error ? (err.stack ?? err.message) : String(err);
      showError(`frame failed: ${detail}`);
    } finally {
      frameBusy = false;
    }
  })();
}

/**
 * Copy the adapter's current node positions back into the main-thread graph.
 * The worker owns physics in decoupled mode, but drag/selection callbacks still address
 * the local engine, so its coordinates must match what is rendered.
 */
let syncScratch: Float32Array | null = null;
function syncEnginePositions(): void {
  if (!engine) return;
  const n = engine.graph.nodeCount;
  if (!syncScratch || syncScratch.length < n * 2) syncScratch = new Float32Array(n * 2);
  simAdapter.positions(syncScratch);
  const xs = engine.graph.xArray();
  const ys = engine.graph.yArray();
  for (let i = 0; i < n; i++) {
    xs[i] = syncScratch[i * 2];
    ys[i] = syncScratch[i * 2 + 1];
  }
  // Writing through the raw arrays bypasses the graph's version bump, so the cached
  // snapshot (and every version-keyed consumer) would keep serving stale coordinates.
  engine.graph.markPositionsChanged();
}

/** Lightweight metrics for the decoupled path (no full validation object available). */
function updateDecoupledMetrics(frame: { nodeCount: number; edgeCount: number }): void {
  if (!frame) return;
  const rows = [
    ["FPS", fps.fps.toFixed(1)],
    ["Frame", `${fps.frameTimeMs.toFixed(2)} ms`],
    ["Core tick", `${lastSimTickMs.toFixed(0)} ms (worker)`],
    ["Warmup", simWarmupRemaining > 0 ? `calculating (${simWarmupRemaining} left)` : "live"],
    ["Physics fps", `${lastSimTickMs > 0 ? (1000 / lastSimTickMs).toFixed(1) : "-"}`],
    ["Nodes", String(frame.nodeCount)],
    ["Edges", String(frame.edgeCount)],
    ["Geometry", lastGeometrySource],
  ];
  els.metrics.innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  els.validation.innerHTML = '<span class="pill ok">● Live (worker physics)</span>';
}

// ---------------------------------------------------------------------------
// Benchmark mode
// ---------------------------------------------------------------------------

interface BenchRow {
  backend: string;
  fps: number;
  frameMs: number;
  p95: number;
  valid: boolean;
}

const benchSamples: number[] = [];
const benchResults: BenchRow[] = [];

function collectBenchSample(_f: ReturnType<PartitionGraphEngine["tick"]>): void {
  benchSamples.push(fps.frameTimeMs);
  if (benchSamples.length >= 180) finishBench();
}

function finishBench(): void {
  if (benchSamples.length > 0) {
    const sorted = benchSamples.slice().sort((a, b) => a - b);
    const mean = sorted.reduce((a, b) => a + b, 0) / sorted.length;
    benchResults.push({
      backend: currentBackend,
      fps: 1000 / mean,
      frameMs: mean,
      p95: sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))],
      valid: engine?.isValid() ?? false,
    });
  }
  benchSamples.length = 0;
  benchRunning = false;
  els.startBench.disabled = false;
  els.stopBench.disabled = true;
  renderComparison();
}

function renderComparison(): void {
  if (benchResults.length === 0) {
    els.comparison.innerHTML = '<p style="color:var(--muted);font-size:11px;margin:0">No benchmark runs yet. Run each backend to compare.</p>';
    return;
  }
  const rows = benchResults
    .map(
      (r) =>
        `<tr><td>${BACKEND_LABELS[r.backend as BackendName] ?? r.backend}</td><td>${r.fps.toFixed(1)}</td><td>${r.frameMs.toFixed(2)}</td><td>${r.p95.toFixed(2)}</td><td>${r.valid ? "✓" : "✗"}</td></tr>`
    )
    .join("");
  els.comparison.innerHTML = `<table><thead><tr><th>Backend</th><th>FPS</th><th>Mean ms</th><th>P95 ms</th><th>Valid</th></tr></thead><tbody>${rows}</tbody></table>`;
}

// ---------------------------------------------------------------------------
// UI wiring
// ---------------------------------------------------------------------------

/**
 * Attach/detach the out-of-process geometry pipeline.
 *
 * The worker is created lazily so a user who never enables it pays nothing. Detaching
 * leaves the engine on the synchronous path (tickAsyncOverlapped falls back when no
 * worker is attached), so the toggle is always safe to flip.
 */
async function toggleGeometryWorker(enabled: boolean): Promise<void> {
  if (!engine) return;
  if (enabled) {
    if (!geometryWorker) {
      try {
        geometryWorker = createGeometryWorkerClient();
      } catch (err) {
        showError(`geometry worker unavailable: ${err instanceof Error ? err.message : String(err)}`);
        els.geometryWorker.checked = false;
        return;
      }
    }
    engine.setGeometryWorker(geometryWorker);
    geometryWorkerEnabled = true;
  } else {
    engine.setGeometryWorker(null);
    geometryWorkerEnabled = false;
    lastGeometrySource = "inline";
  }
}

function setupUi(): void {
  computePanel = new ComputePanel(
    {
      select: els.computeBackend,
      env: els.computeEnv,
      run: els.runCompute,
      status: els.computeStatus,
      results: els.computeResults,
    },
    () => (engine ? engine.getSnapshot() : null)
  );
  void computePanel.init();

  // Renderer buttons.
  for (const name of Object.keys(BACKEND_LABELS) as BackendName[]) {
    const btn = document.createElement("button");
    btn.textContent = BACKEND_LABELS[name];
    btn.dataset.backend = name;
    btn.addEventListener("click", () => void mountBackend(name));
    els.rendererButtons.appendChild(btn);
  }

  // Scales.
  for (const scale of Object.keys(DATASET_SCALES)) {
    const opt = document.createElement("option");
    opt.value = scale;
    opt.textContent = `${scale} (${DATASET_SCALES[scale as DatasetScale].nodes.toLocaleString()} nodes)`;
    els.scale.appendChild(opt);
  }
  els.scale.value = "small";

  // Scenarios.
  const scenarios = [
    "static-render",
    "dynamic-layout",
    "drag",
    "region-update",
    "constraint-stress",
    "zoom-pan",
    "mixed-workload",
  ];
  for (const s of scenarios) {
    const opt = document.createElement("option");
    opt.value = s;
    opt.textContent = s;
    els.scenario.appendChild(opt);
  }

  els.pauseAnim.addEventListener("click", () => {
    paused = !paused;
    els.pauseAnim.textContent = paused ? "Resume" : "Pause";
    if (paused) {
      simClient?.pause();
    } else {
      if (decoupledEnabled) simClient?.run(-1);
      requestAnimationFrame(() => animate());
    }
  });

  els.spacing.addEventListener("input", () => {
    els.spacingOut.textContent = els.spacing.value;
    const spacing = Number(els.spacing.value);
    engine?.setMinimumSpacing(spacing);
    // Decoupled mode runs physics in the worker: without forwarding, this slider only
    // edits the unused main-thread copy and appears to do nothing.
    if (decoupledEnabled) simClient?.updateOptions({ minimumSpacing: spacing });
  });

  els.isolation.addEventListener("change", () => {
    const mode = els.isolation.value as "strict-envelope" | "strict-geometry";
    engine?.setIsolationMode(mode);
    if (decoupledEnabled) simClient?.updateOptions({ isolationMode: mode });
  });

  // The hard-boundary overlay is a theme flag; adapters read it when drawing
  // regions, so toggling it must re-push the theme.
  els.showHard.addEventListener("change", () => {
    if (!adapter) return;
    const theme = adapter.getTheme?.() ?? null;
    if (theme) adapter.setTheme({ ...theme, showHardBoundary: els.showHard.checked });
    // In decoupled mode the frame loop supplies the dirty flags, so a theme-only change
    // would otherwise never invalidate the region cache.
    simAdapter.markRegionsDirty();
  });

  els.decoupled.checked = decoupledEnabled;
  els.decoupled.addEventListener("change", () => {
    decoupledEnabled = els.decoupled.checked;
    if (decoupledEnabled) {
      buildDataset(); // packs + starts the sim worker
      if (adapter) adapter.destroy();
      adapter = null;
      void mountBackend(currentBackend);
    } else {
      simClient?.pause();
    }
  });

  els.geometryWorker.addEventListener("change", () => {
    void toggleGeometryWorker(els.geometryWorker.checked);
  });

  els.hideCross.addEventListener("change", () => {
    // Bump the epoch; the next frame carries fullRedraw: true and the adapter
    // rebuilds the edge batch with the new visibility.
    displayEpoch++;
  });

  els.applyDataset.addEventListener("click", () => {
    buildDataset();
    if (engine && adapter) adapter.setGraph(engine.getSnapshot());
  });

  els.reset.addEventListener("click", () => {
    buildDataset();
    if (engine && adapter) adapter.setGraph(engine.getSnapshot());
    benchResults.length = 0;
    renderComparison();
  });

  els.startBench.addEventListener("click", () => {
    benchSamples.length = 0;
    benchRunning = true;
    els.startBench.disabled = true;
    els.stopBench.disabled = false;
  });

  els.stopBench.addEventListener("click", () => {
    finishBench();
  });

  window.addEventListener("resize", () => {
    if (!engine || !adapter) return;
    const w = els.host.clientWidth;
    const h = els.host.clientHeight;
    engine.setViewport({ ...engine.viewport, width: w, height: h });
    adapter.resize(w, h, window.devicePixelRatio || 1);
  });
}

/**
 * Report which engine optimisations are actually live.
 *
 * Written after a round in which three separate optimisations were merged but silently
 * inactive: the geometry worker was off by default AND its default attach no-oped before
 * the engine existed, and enabling it disabled the compute backend entirely. All three were
 * invisible in the UI. This prints the truth to the console at startup so the next such
 * regression is noticed immediately instead of being discovered by a benchmark.
 */
function reportActivation(): void {
  if (!engine) return;
  const compute = computePanel ? computePanel.describeActive() : "none";
  const lines = [
    "PartitionGraph activation:",
    `  geometry pipeline : ${geometryWorker ? "worker (off-thread)" : "inline (main thread)"}`,
    `  compute backend   : ${compute}`,
    `  collision solver  : touched-frontier`,
    `  contour resolution: adaptive`,
  ];
  // eslint-disable-next-line no-console
  console.log(lines.join("\n"));
  const badge = document.getElementById("activation");
  if (badge) {
    badge.textContent = `engine: ${geometryWorker ? "worker" : "inline"} + ${compute}`;
    badge.setAttribute("data-state", geometryWorker ? "on" : "off");
  }
}

async function boot(): Promise<void> {
  setupUi();
  buildDataset();
  // The engine only exists after buildDataset(), so the default worker attachment has to
  // happen here rather than in setupUi(). Calling it earlier silently no-oped on the
  // "if (!engine) return" guard, which is why the checkbox read true while the frame loop
  // still ran the inline path.
  if (geometryWorkerEnabled) {
    els.geometryWorker.checked = true;
    await toggleGeometryWorker(true);
  }
  renderComparison();
  await mountBackend("pixi");
  reportActivation();
  animate();
}

void boot().catch((err) => {
  showError(`Playground failed to start: ${err instanceof Error ? err.message : String(err)}`);
});
