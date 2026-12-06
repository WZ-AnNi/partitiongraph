import { PartitionGraphEngine } from "@partitiongraph/engine";
import { generateDataset, type DatasetSpec } from "@partitiongraph/core";
import {
  buildResult,
  now,
  readEnvironment,
  readMemoryMiB,
  type EnvironmentInfo,
  type FrameSample,
  type ScenarioResult,
} from "./metrics.js";
import {
  DEFAULT_SCENARIO_CONFIG,
  runScenarioStep,
  type ScenarioName,
  type ScenarioRenderer,
} from "./scenarios.js";
import { fittingViewport } from "@partitiongraph/core";

/**
 * Benchmark runner.
 *
 * Responsibilities:
 *  - build ONE dataset per (scale, seed) and reuse it for every backend,
 *  - construct a fresh engine over a CLONE of that dataset for each backend so no
 *    backend inherits another's evolved positions,
 *  - drive the scenario loop with a warmup phase and a measured phase,
 *  - collect samples and hand them to the metrics layer.
 *
 * The runner is backend-agnostic: it receives a `ScenarioRenderer` factory. That
 * is what lets the exact same core workload run behind Sigma, G6 and PixiJS.
 */

export interface RunnerOptions {
  readonly scale: string;
  readonly seed: number;
  readonly spec: DatasetSpec;
  readonly scenario: ScenarioName;
  readonly viewportWidth?: number;
  readonly viewportHeight?: number;
  readonly isolationMode?: "strict-envelope" | "strict-geometry";
  readonly minimumSpacing?: number;
  readonly pipeline?: Record<string, number>;
}

export interface RunOutput {
  readonly result: ScenarioResult;
  /** Real error message when the backend could not run; null on success. */
  readonly error: string | null;
}

/** A backend is a factory that can create a renderer bound to a container. */
export interface BenchmarkBackend {
  readonly name: string;
  /** Create a renderer around the given engine; must not own any graph state. */
  create(engine: PartitionGraphEngine, width: number, height: number): Promise<ScenarioRenderer | null>;
  /** Whether this backend can run in the current environment, with a reason if not. */
  availability(): { available: boolean; reason?: string };
}

/**
 * Determine the camera used by every backend, so the comparison is identical.
 * Derived from the dataset's bounds, not from any renderer.
 */
export function defaultViewport(width: number, height: number, bounds: ReturnType<PartitionGraphEngine["getSnapshot"]>["bounds"]) {
  const fit = fittingViewport(bounds, width, height, 1.15);
  return { x: fit.x, y: fit.y, zoom: fit.zoom, width, height, dpr: 1 };
}

/** Execute one full benchmark run for a backend. */
export async function runBenchmark(backend: BenchmarkBackend, options: RunnerOptions): Promise<RunOutput> {
  const availability = backend.availability();
  if (!availability.available) {
    return {
      result: emptyResult(backend.name, options, availability.reason ?? "backend unavailable"),
      error: availability.reason ?? "backend unavailable",
    };
  }

  const width = options.viewportWidth ?? 1280;
  const height = options.viewportHeight ?? 800;

  // Build the dataset once; the engine always gets freshly generated data with the
  // same seed, guaranteeing byte-identical starting state for every backend.
  const dataset = generateDataset(options.spec);
  const engine = new PartitionGraphEngine(dataset.graph, {
    isolationMode: options.isolationMode ?? "strict-envelope",
    minimumSpacing: options.minimumSpacing ?? 24,
    pipeline: (options.pipeline ?? {}) as never,
  });
  const baseViewport = defaultViewport(width, height, dataset.graph.computeBounds());
  engine.setViewport(baseViewport);

  let renderer: ScenarioRenderer | null = null;
  let initialRenderMs = 0;
  try {
    const t0 = now();
    renderer = await backend.create(engine, width, height);
    if (!renderer) throw new Error("backend returned no renderer");
    initialRenderMs = now() - t0;
  } catch (err) {
    return {
      result: emptyResult(backend.name, options, err instanceof Error ? err.message : String(err)),
      error: err instanceof Error ? err.message : String(err),
    };
  }

  try {
    const cfg = DEFAULT_SCENARIO_CONFIG[options.scenario];
    const dragNodeId = pickDragNode(engine, baseViewport);
    const samples: FrameSample[] = [];
    let interpolationSamples: number[] = [];

    // --- Warmup. ---
    for (let i = 0; i < cfg.warmupFrames; i++) {
      runScenarioStep(options.scenario, {
        frame: i,
        engine,
        renderer,
        baseViewport,
        dragNodeId,
        totalFrames: i,
      });
    }

    // --- Measured phase. ---
    const measureStart = now();
    let frame = 0;
    while (frame < cfg.measuredFrames && now() - measureStart < cfg.maxDurationMs) {
      const tTotal = now();
      const step = runScenarioStep(options.scenario, {
        frame,
        engine,
        renderer,
        baseViewport,
        dragNodeId,
        totalFrames: cfg.warmupFrames + frame,
      });
      const rendererMs = renderer.renderFrame();
      const totalMs = now() - tTotal;

      if (options.scenario === "drag" || options.scenario === "mixed-workload") {
        // Interaction latency: from issuing the engine drag update to the frame
        // being rendered. This is the honest, measurable proxy for responsiveness.
        interpolationSamples.push(totalMs);
      }

      samples.push({
        frame,
        totalMs,
        rendererMs,
        coreMs: step.coreMs,
        regionMs: step.regionMs,
        solverMs: step.solverMs,
        validationMs: step.validationMs,
        valid: step.valid,
      });
      frame++;
    }
    const durationMs = now() - measureStart;

    if (options.scenario === "drag" && renderer.endDrag && engine.graph.hasNode(dragNodeId)) {
      renderer.endDrag(dragNodeId);
      engine.endDrag(dragNodeId);
    }

    const env: EnvironmentInfo = readEnvironment();
    const notes: string[] = [];
    if (samples.length === 0) notes.push("no frames were measured");

    const result = buildResult({
      backend: backend.name,
      scenario: options.scenario,
      scale: options.scale,
      seed: options.seed,
      datasetChecksum: dataset.metadata.checksum,
      nodeCount: dataset.graph.nodeCount,
      edgeCount: dataset.graph.edgeCount,
      clusterCount: dataset.graph.clusterCount,
      initialRenderMs,
      durationMs,
      samples,
      memoryMiB: readMemoryMiB(),
      interactionLatencyMs: interpolationSamples.length
        ? interpolationSamples.reduce((a, b) => a + b, 0) / interpolationSamples.length
        : null,
      environment: env,
      notes,
    });
    return { result, error: null };
  } finally {
    try {
      renderer?.destroy();
    } catch {
      // Destroy failures must not mask the measurement result.
    }
  }
}

/** Pick a node near the middle of the viewport so a drag is visible. */
function pickDragNode(engine: PartitionGraphEngine, vp: { x: number; y: number }): number {
  const g = engine.graph;
  let bestId = g.nodeIdArray()[0] ?? 0;
  let bestD = Infinity;
  for (let i = 0; i < g.nodeCount; i++) {
    const d = Math.hypot(g.xArray()[i] - vp.x, g.yArray()[i] - vp.y);
    if (d < bestD) {
      bestD = d;
      bestId = g.nodeIdArray()[i];
    }
  }
  return bestId;
}

function emptyResult(backend: string, options: RunnerOptions, note: string): ScenarioResult {
  return {
    backend,
    scenario: options.scenario,
    scale: options.scale,
    seed: options.seed,
    datasetChecksum: 0,
    nodeCount: options.spec.nodes,
    edgeCount: options.spec.edges,
    clusterCount: options.spec.clusters,
    initialRenderMs: 0,
    durationMs: 0,
    frames: 0,
    observedFps: 0,
    fpsFromMean: 0,
    frameTime: { count: 0, min: 0, max: 0, mean: 0, p50: 0, p95: 0, p99: 0, stdDev: 0 },
    rendererTime: null,
    coreTime: null,
    regionTime: null,
    solverTime: null,
    validationTime: null,
    memoryMiB: null,
    interactionLatencyMs: null,
    allFramesValid: false,
    invalidFrames: 0,
    environment: readEnvironment(),
    notes: [note],
  };
}
