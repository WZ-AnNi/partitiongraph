import {
  DATASET_SCALES,
  generateDataset,
  type DatasetScale,
  type DatasetSpec,
  type GraphSnapshot,
  type Viewport,
} from "@partitiongraph/core";
import { PartitionGraphEngine, SimulationWorkerClient, SimFrameAdapter } from "@partitiongraph/engine";
import {
  DEFAULT_THEME,
  NodeHoverTracker,
  type RenderFrame,
  type RendererAdapter,
  type RendererTheme,
} from "@partitiongraph/renderer";
import { FrameLoop } from "./frame-loop.js";
import type { PartitionGraphApp, PartitionGraphOptions, RendererName } from "./types.js";

/**
 * Load a renderer adapter lazily.
 *
 * The backends are peer dependencies so an application only ships the one it uses; a
 * missing optional backend produces a clear error instead of a bundler failure.
 */
async function loadAdapter(name: RendererName): Promise<RendererAdapter> {
  switch (name) {
    case "spiderweb": {
      const mod = await import("@partitiongraph/spiderweb");
      return mod.createAdapter();
    }
    case "pixi": {
      const mod = await import("@partitiongraph/renderer-pixi");
      return mod.createAdapter();
    }
    case "sigma": {
      const mod = await import("@partitiongraph/renderer-sigma");
      return mod.createAdapter();
    }
    default:
      throw new Error(`Unknown renderer "${String(name)}". Expected spiderweb | pixi | sigma.`);
  }
}

/** Resolve the container element from an element or selector. */
function resolveContainer(container: HTMLElement | string): HTMLElement {
  if (typeof container !== "string") return container;
  const el = document.querySelector(container);
  if (!el) throw new Error(`createPartitionGraph: container "${container}" was not found.`);
  return el as HTMLElement;
}

/** Normalise a scale name or explicit spec into a spec. */
function toSpec(dataset: DatasetScale | DatasetSpec | undefined): DatasetSpec {
  if (dataset === undefined) dataset = "small";
  if (typeof dataset === "string") {
    const preset = DATASET_SCALES[dataset];
    if (!preset) throw new Error(`createPartitionGraph: unknown dataset scale "${dataset}".`);
    return { scale: dataset, ...preset } as DatasetSpec;
  }
  return dataset;
}

/** A viewport that fits a snapshot's bounds into the container. */
function fitViewport(snapshot: GraphSnapshot, width: number, height: number, dpr: number): Viewport {
  const b = snapshot.bounds;
  const w = Math.max(1e-6, b.maxX - b.minX);
  const h = Math.max(1e-6, b.maxY - b.minY);
  const pad = 1.15;
  const zoom = Math.min(width / (w * pad), height / (h * pad));
  return {
    x: (b.minX + b.maxX) / 2,
    y: (b.minY + b.maxY) / 2,
    zoom: Number.isFinite(zoom) && zoom > 0 ? zoom : 1,
    width,
    height,
    dpr,
  };
}

/**
 * Create a running partition graph.
 *
 * ```ts
 * const pg = await createPartitionGraph({
 *   container: "#host",
 *   dataset: "large",
 *   renderer: "spiderweb",
 *   decoupled: true,
 * });
 * ```
 *
 * The returned app owns the engine, the renderer adapter, the optional simulation worker
 * and the frame loop. Nothing else needs wiring.
 */
export async function createPartitionGraph(options: PartitionGraphOptions): Promise<PartitionGraphApp> {
  const container = resolveContainer(options.container);
  const rendererName: RendererName = options.renderer ?? "spiderweb";
  const dpr = options.dpr ?? (typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1);
  const theme: RendererTheme = { ...DEFAULT_THEME, ...(options.theme ?? {}) };

  let dataset = generateDataset(toSpec(options.dataset));
  let engine = new PartitionGraphEngine(dataset.graph, {
    isolationMode: options.isolation ?? "strict-envelope",
    minimumSpacing: options.minimumSpacing ?? 24,
  });

  let width = container.clientWidth || 800;
  let height = container.clientHeight || 600;
  engine.setViewport(fitViewport(engine.getSnapshot(), width, height, dpr));

  let adapter = await loadAdapter(rendererName);

  // --- decoupled simulation state -----------------------------------------
  let simClient: SimulationWorkerClient | null = null;
  let simAdapter = new SimFrameAdapter();
  let lastSimVersion = -1;
  let simReady = false;

  const disposeSim = (): void => {
    simClient?.dispose();
    simClient = null;
    simReady = false;
    lastSimVersion = -1;
  };

  /** Start (or restart) the simulation worker for the current dataset. */
  const startSimulation = (): void => {
    disposeSim();
    if (!options.decoupled) return;
    simClient = new SimulationWorkerClient();
    simAdapter = new SimFrameAdapter();
    const spec = { scale: dataset.metadata.scale, nodes: dataset.graph.nodeCount, edges: dataset.graph.edgeCount, clusters: dataset.graph.clusterCount, seed: dataset.metadata.seed };
    const opts = { isolationMode: options.isolation ?? "strict-envelope", minimumSpacing: options.minimumSpacing ?? 24 };
    const vp = engine.viewport;
    const viewport = { x: vp.x, y: vp.y, zoom: vp.zoom, width, height, dpr };
    // Let the layout settle before the first streamed frame: at large scales a single
    // physics step is expensive, and an unsettled grid looks broken.
    const warmupTicks = dataset.graph.nodeCount >= 15000 ? 24 : dataset.graph.nodeCount >= 4000 ? 20 : 24;
    simClient.init(spec, opts, viewport, width, height, warmupTicks);
    simAdapter.init({ type: "init", spec, options: opts, viewport, width, height });
    simReady = true;
    simClient.run(-1);
  };

  // --- interaction ---------------------------------------------------------
  // Hover transitions are deduplicated by the adapter; keep the latest id for the
  // public `hoveredNode` getter and forward user callbacks.
  let hoveredNode: number | null = null;
  const hover = new NodeHoverTracker((id, x, y) => {
    hoveredNode = id;
    options.onNodeHover?.(id, x, y);
  });

  const handlers = {
    onNodeHover: (id: number | null, x: number, y: number) => hover.update(id, x, y),
    onDragStart: (id: number) => {
      if (options.decoupled && simClient) simClient.beginDrag(id);
      else engine.beginDrag(id);
    },
    onDragMove: (id: number, x: number, y: number) => {
      if (options.decoupled && simClient) simClient.dragNode(id, x, y);
      else engine.dragNode(id, x, y);
    },
    onDragEnd: (id: number, x: number, y: number) => {
      if (options.decoupled && simClient) {
        simClient.dragNode(id, x, y);
        simClient.endDrag(id, x, y);
      } else {
        engine.dragNode(id, x, y);
        engine.endDrag(id);
      }
    },
    onViewportChange: (vp: Viewport) => {
      engine.setViewport(vp);
      if (options.decoupled && simClient) simClient.setViewport(vp.x, vp.y, vp.zoom);
    },
    onResize: (w: number, h: number) => {
      width = w;
      height = h;
      const vp = engine.viewport;
      engine.setViewport({ ...vp, width: w, height: h });
    },
  };

  await adapter.initialize({ container, handlers, theme, width, height, dpr });
  adapter.setGraph(engine.getSnapshot());

  // --- presentation --------------------------------------------------------
  const visibleEdges = (frame: RenderFrame): RenderFrame => {
    if (!options.hideCrossClusterEdges) return frame;
    const byId = new Map<number, number>();
    for (const n of frame.nodes) byId.set(n.id, n.cluster);
    const edges = frame.edges.filter((e) => byId.get(e.source) === byId.get(e.target));
    return { ...frame, edges };
  };

  // --- frame loop ----------------------------------------------------------
  let frameBusy = false;
  let destroyed = false;
  let fps = 0;
  /** Timestamp of the previous frame, for real (wall-clock) FPS. */
  let lastFrameAt = 0;
  let readyFired = false;

  const report = (workMs: number, nodes: number, edges: number, drawCalls: number, version: number): void => {
    const at = performance.now();
    // FPS is the rate frames actually appear, so it must use wall-clock spacing between
    // frames. Using work time would report thousands of FPS in decoupled mode, where the
    // main thread only adapts and uploads a worker frame (~0.2 ms).
    const spacing = lastFrameAt > 0 ? at - lastFrameAt : 16.7;
    lastFrameAt = at;
    const inst = spacing > 0 ? 1000 / spacing : 0;
    fps = fps === 0 ? inst : fps * 0.9 + inst * 0.1;
    options.onFrame?.({ fps, frameMs: workMs, nodes, edges, drawCalls, version });
  };

  const frame = (): void => {
    if (destroyed) return;
    const t0 = performance.now();

    if (options.decoupled && simClient && simReady && simClient.latestFrame) {
      // Render the newest worker frame; never await physics.
      const simFrame = simClient.latestFrame;
      const contentChanged = simFrame.version !== lastSimVersion;
      if (contentChanged) {
        lastSimVersion = simFrame.version;
      }
      const viewport = { ...engine.viewport, width, height };
      adapter.applyFrame(visibleEdges(simAdapter.adapt(simFrame, viewport, contentChanged)));
      report(performance.now() - t0, simFrame.nodeCount, simFrame.edgeCount, adapter.getStats().drawCalls, simFrame.version);
      fireReady();
      return;
    }

    if (frameBusy) return;
    frameBusy = true;
    try {
      const viewport = { ...engine.viewport, width, height };
      const f = engine.tick({ viewport });
      adapter.applyFrame(visibleEdges({
        frame: f.frame,
        version: f.snapshot.version,
        nodes: f.snapshot.nodes,
        edges: f.snapshot.edges,
        clusters: f.snapshot.clusters,
        regions: f.regions,
        viewport,
        dirty: { nodes: true, edges: true, regions: true, viewport: true, fullRedraw: false },
      }));
      report(performance.now() - t0, f.snapshot.nodeCount, f.snapshot.edgeCount, adapter.getStats().drawCalls, f.snapshot.version);
      fireReady();
    } catch (err) {
      options.onError?.(err instanceof Error ? err : new Error(String(err)));
    } finally {
      frameBusy = false;
    }
  };

  const loop = new FrameLoop(
    {
      request: (callback) => requestAnimationFrame(callback),
      cancel: (handle) => cancelAnimationFrame(handle),
    },
    frame
  );
  /** Whether the simulation worker (decoupled mode) has been started at least once. */
  let simStarted = false;

  const fireReady = (): void => {
    if (readyFired) return;
    readyFired = true;
    options.onReady?.(app);
  };

  // --- app object ----------------------------------------------------------
  const app: PartitionGraphApp = {
    get engine() { return engine; },
    get adapter() { return adapter; },
    get dataset() { return dataset; },
    options,

    loadDataset(next) {
      disposeSim();
      dataset = generateDataset(toSpec(next));
      engine = new PartitionGraphEngine(dataset.graph, {
        isolationMode: options.isolation ?? "strict-envelope",
        minimumSpacing: options.minimumSpacing ?? 24,
      });
      engine.setViewport(fitViewport(engine.getSnapshot(), width, height, dpr));
      adapter.setGraph(engine.getSnapshot());
      lastSimVersion = -1;
      startSimulation();
      // Keep the paused state across a dataset swap: startSimulation() resumes
      // the worker unconditionally.
      if (loop.isPaused) simClient?.pause();
    },

    async useRenderer(name) {
      const next = await loadAdapter(name);
      try { adapter.destroy(); } catch { /* teardown must not block switching */ }
      adapter = next;
      await adapter.initialize({ container, handlers, theme, width, height, dpr });
      adapter.setGraph(engine.getSnapshot());
      // The previous adapter's hover state must not survive the switch.
      hover.clear(engine.viewport.x, engine.viewport.y);
    },

    setTheme(patch) {
      Object.assign(theme, patch);
      adapter.setTheme(theme);
    },

    setMinimumSpacing(spacing) {
      engine.setMinimumSpacing(spacing);
      if (options.decoupled && simClient) simClient.updateOptions({ minimumSpacing: spacing });
    },

    resize() {
      width = container.clientWidth || width;
      height = container.clientHeight || height;
      adapter.resize(width, height, dpr);
      const vp = engine.viewport;
      engine.setViewport({ ...vp, width, height });
      if (options.decoupled && simClient) simClient.setViewport(vp.x, vp.y, vp.zoom);
    },

    start() {
      if (destroyed) return;
      if (!simStarted) {
        simStarted = true;
        startSimulation();
      }
      loop.start();
    },

    stop() {
      loop.stop();
    },

    pause() {
      if (!loop.isActive) return;
      loop.pause();
      if (options.decoupled && simClient) simClient.pause();
    },

    resume() {
      if (!loop.isPaused) return;
      loop.resume();
      if (options.decoupled && simClient) simClient.run(-1);
    },

    get paused() {
      return loop.isPaused;
    },

    get running() {
      return loop.isActive;
    },

    get hoveredNode() {
      return hoveredNode;
    },

    renderOnce() {
      const viewport = { ...engine.viewport, width, height };
      const f = engine.tick({ viewport });
      adapter.applyFrame(visibleEdges({
        frame: f.frame, version: f.snapshot.version,
        nodes: f.snapshot.nodes, edges: f.snapshot.edges, clusters: f.snapshot.clusters,
        regions: f.regions, viewport,
        dirty: { nodes: true, edges: true, regions: true, viewport: true, fullRedraw: true },
      }));
    },

    destroy() {
      destroyed = true;
      loop.stop();
      disposeSim();
      try { adapter.destroy(); } catch { /* ignore */ }
    },
  };

  // Kick the loop: the library owns it, the caller never writes rAF.
  app.start();
  return app;
}
