/**
 * Metric collection with explicit, documented definitions.
 *
 * Every statistic here says exactly what it measures so results are comparable
 * across backends. Nothing is estimated; if a backend cannot report a number the
 * field is `null` and the report says so.
 *
 * ## Definitions
 *
 * - **Frame time**: wall-clock duration of one `tick + render` iteration, measured
 *   with `performance.now()` around the whole iteration.
 * - **FPS**: `1000 / meanFrameTime`. Also reported as the *observed* count
 *   (`frames / measuredSeconds`) which is what a user actually sees. Both are
 *   given because they diverge under jitter.
 * - **P50/P95/P99**: percentiles of the frame-time samples (linear interpolation
 *   between order statistics).
 * - **Renderer cost vs core cost**: the adapter reports its own `frameMs`; core
 *   reports its `tick` timings. End-to-end is the measured iteration. These are
 *   kept separate and never summed into a single "performance" number.
 * - **Memory**: `process.memoryUsage().heapUsed` in Node, or
 *   `performance.memory.usedJSHeapSize` in Chromium. `null` when unavailable.
 */

export interface FrameSample {
  /** Monotonic frame index. */
  readonly frame: number;
  /** Total iteration time in ms. */
  readonly totalMs: number;
  /** Renderer-adapter-internal time in ms (null when not measured). */
  readonly rendererMs: number | null;
  /** Core tick time in ms (null when not measured). */
  readonly coreMs: number | null;
  /** Region pipeline time in ms. */
  readonly regionMs: number | null;
  /** Constraint solver time in ms. */
  readonly solverMs: number | null;
  /** Validation time in ms. */
  readonly validationMs: number | null;
  /** Whether the frame's geometry validated. */
  readonly valid: boolean;
}

export interface MetricSummary {
  readonly count: number;
  readonly min: number;
  readonly max: number;
  readonly mean: number;
  readonly p50: number;
  readonly p95: number;
  readonly p99: number;
  readonly stdDev: number;
}

export interface ScenarioResult {
  readonly backend: string;
  readonly scenario: string;
  readonly scale: string;
  readonly seed: number;
  /** Dataset checksum, proving all backends used identical data. */
  readonly datasetChecksum: number;
  /** Number of nodes/edges/clusters in the run. */
  readonly nodeCount: number;
  readonly edgeCount: number;
  readonly clusterCount: number;
  /** One-time initialization (backend create + full graph upload) in ms. */
  readonly initialRenderMs: number;
  /** Total wall-clock duration of the measured loop in ms. */
  readonly durationMs: number;
  /** Frames measured (excludes warmup). */
  readonly frames: number;
  /** Observed frames per second over the measured window. */
  readonly observedFps: number;
  /** 1000 / mean frame time. */
  readonly fpsFromMean: number;
  readonly frameTime: MetricSummary;
  readonly rendererTime: MetricSummary | null;
  readonly coreTime: MetricSummary | null;
  readonly regionTime: MetricSummary | null;
  readonly solverTime: MetricSummary | null;
  readonly validationTime: MetricSummary | null;
  /** Heap usage in MiB, or null when unmeasurable. */
  readonly memoryMiB: number | null;
  /** Interaction latency (drag response) in ms, or null when not applicable. */
  readonly interactionLatencyMs: number | null;
  /** Whether every measured frame passed validation. */
  readonly allFramesValid: boolean;
  /** Count of frames whose geometry failed validation. */
  readonly invalidFrames: number;
  /** Environment description, so results are reproducible/attributable. */
  readonly environment: EnvironmentInfo;
  /** Honest notes about what could not be measured. */
  readonly notes: readonly string[];
}

export interface EnvironmentInfo {
  readonly runtime: string;
  readonly userAgent: string | null;
  readonly hardwareConcurrency: number | null;
  readonly devicePixelRatio: number | null;
  readonly gpuRenderer: string | null;
  readonly timestamp: string;
}

export function summarize(values: readonly number[]): MetricSummary {
  if (values.length === 0) {
    return { count: 0, min: 0, max: 0, mean: 0, p50: 0, p95: 0, p99: 0, stdDev: 0 };
  }
  const sorted = values.slice().sort((a, b) => a - b);
  const count = sorted.length;
  let sum = 0;
  for (const v of sorted) sum += v;
  const mean = sum / count;
  let variance = 0;
  for (const v of sorted) variance += (v - mean) * (v - mean);
  return {
    count,
    min: sorted[0],
    max: sorted[count - 1],
    mean,
    p50: percentile(sorted, 50),
    p95: percentile(sorted, 95),
    p99: percentile(sorted, 99),
    stdDev: Math.sqrt(variance / count),
  };
}

/** Linear-interpolation percentile over a SORTED array. */
export function percentile(sorted: readonly number[], p: number): number {
  if (sorted.length === 0) return 0;
  if (sorted.length === 1) return sorted[0];
  const rank = (p / 100) * (sorted.length - 1);
  const lo = Math.floor(rank);
  const hi = Math.ceil(rank);
  if (lo === hi) return sorted[lo];
  const t = rank - lo;
  return sorted[lo] * (1 - t) + sorted[hi] * t;
}

/** Build a scenario result from raw samples. */
export function buildResult(params: {
  backend: string;
  scenario: string;
  scale: string;
  seed: number;
  datasetChecksum: number;
  nodeCount: number;
  edgeCount: number;
  clusterCount: number;
  initialRenderMs: number;
  durationMs: number;
  samples: readonly FrameSample[];
  memoryMiB: number | null;
  interactionLatencyMs: number | null;
  environment: EnvironmentInfo;
  notes?: readonly string[];
}): ScenarioResult {
  const samples = params.samples;
  const frames = samples.length;
  const totalTimes = samples.map((s) => s.totalMs);
  const rendererTimes = pick(samples.map((s) => s.rendererMs));
  const coreTimes = pick(samples.map((s) => s.coreMs));
  const regionTimes = pick(samples.map((s) => s.regionMs));
  const solverTimes = pick(samples.map((s) => s.solverMs));
  const validationTimes = pick(samples.map((s) => s.validationMs));
  const frameTime = summarize(totalTimes);
  const observedFps = params.durationMs > 0 ? (frames / params.durationMs) * 1000 : 0;
  const invalidFrames = samples.reduce((acc, s) => acc + (s.valid ? 0 : 1), 0);

  return {
    backend: params.backend,
    scenario: params.scenario,
    scale: params.scale,
    seed: params.seed,
    datasetChecksum: params.datasetChecksum,
    nodeCount: params.nodeCount,
    edgeCount: params.edgeCount,
    clusterCount: params.clusterCount,
    initialRenderMs: params.initialRenderMs,
    durationMs: params.durationMs,
    frames,
    observedFps,
    fpsFromMean: frameTime.mean > 0 ? 1000 / frameTime.mean : 0,
    frameTime,
    rendererTime: rendererTimes ? summarize(rendererTimes) : null,
    coreTime: coreTimes ? summarize(coreTimes) : null,
    regionTime: regionTimes ? summarize(regionTimes) : null,
    solverTime: solverTimes ? summarize(solverTimes) : null,
    validationTime: validationTimes ? summarize(validationTimes) : null,
    memoryMiB: params.memoryMiB,
    interactionLatencyMs: params.interactionLatencyMs,
    allFramesValid: invalidFrames === 0 && frames > 0,
    invalidFrames,
    environment: params.environment,
    notes: params.notes ?? [],
  };
}

function pick(values: readonly (number | null)[]): number[] | null {
  const out: number[] = [];
  for (const v of values) {
    if (v === null) return null;
    out.push(v);
  }
  return out.length > 0 ? out : null;
}

/** Best-effort heap usage, or null when the runtime does not expose it. */
export function readMemoryMiB(): number | null {
  const g = globalThis as unknown as {
    process?: { memoryUsage?: () => { heapUsed: number } };
    performance?: { memory?: { usedJSHeapSize: number } };
  };
  if (g.process?.memoryUsage) {
    try {
      return g.process.memoryUsage().heapUsed / (1024 * 1024);
    } catch {
      return null;
    }
  }
  if (g.performance?.memory) {
    return g.performance.memory.usedJSHeapSize / (1024 * 1024);
  }
  return null;
}

/** Collect environment facts for the report. */
export function readEnvironment(): EnvironmentInfo {
  const g = globalThis as unknown as {
    process?: { version?: string; platform?: string; arch?: string };
    navigator?: { userAgent?: string; hardwareConcurrency?: number };
    devicePixelRatio?: number;
  };
  let runtime = "unknown";
  if (g.process?.version) {
    runtime = `node ${g.process.version} (${g.process.platform}/${g.process.arch})`;
  } else if (g.navigator?.userAgent) {
    runtime = "browser";
  }
  return {
    runtime,
    userAgent: g.navigator?.userAgent ?? null,
    hardwareConcurrency: g.navigator?.hardwareConcurrency ?? null,
    devicePixelRatio: g.devicePixelRatio ?? g.navigator ? (typeof devicePixelRatio !== "undefined" ? devicePixelRatio : null) : null,
    gpuRenderer: null,
    timestamp: new Date().toISOString(),
  };
}

/** High-resolution clock. */
export function now(): number {
  if (typeof performance !== "undefined" && typeof performance.now === "function") return performance.now();
  return Date.now();
}

/** Simple FPS meter for interactive use (playground). */
export class FpsMeter {
  private frames: number[] = [];
  private last = now();
  private windowStart = now();

  tick(): void {
    const t = now();
    const dt = t - this.last;
    this.last = t;
    if (dt > 0) this.frames.push(dt);
    // Keep a 2-second rolling window.
    while (this.windowStart < t - 2000 && this.frames.length > 120) {
      this.frames.shift();
      this.windowStart += 1000 / 60;
    }
  }

  get fps(): number {
    if (this.frames.length === 0) return 0;
    let sum = 0;
    for (const f of this.frames) sum += f;
    return (1000 * this.frames.length) / sum;
  }

  get frameTimeMs(): number {
    if (this.frames.length === 0) return 0;
    let sum = 0;
    for (const f of this.frames) sum += f;
    return sum / this.frames.length;
  }

  reset(): void {
    this.frames.length = 0;
    this.last = now();
    this.windowStart = now();
  }
}
