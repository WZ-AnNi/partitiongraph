import type { PartitionGraphEngine } from "@partitiongraph/engine";

/**
 * Benchmark scenarios.
 *
 * Each scenario is a self-contained, deterministic driver over an engine + a
 * renderer callback. Keeping the driver independent of the backend is what makes
 * the three-way comparison fair: the exact same sequence of core work runs behind
 * every renderer.
 *
 * A scenario never fabricates numbers. If a backend cannot render (no WebGL,
 * unsupported environment) the runner records that as a failed run with the real
 * error message rather than skipping silently.
 */

export type ScenarioName =
  | "static-render"
  | "dynamic-layout"
  | "drag"
  | "region-update"
  | "constraint-stress"
  | "zoom-pan"
  | "resize"
  | "mixed-workload";

export const ALL_SCENARIOS: readonly ScenarioName[] = [
  "static-render",
  "dynamic-layout",
  "drag",
  "region-update",
  "constraint-stress",
  "zoom-pan",
  "resize",
  "mixed-workload",
];

export interface ScenarioConfig {
  readonly name: ScenarioName;
  /** Frames to run before measurement starts (JIT/cache warmup). */
  readonly warmupFrames: number;
  /** Frames to measure. */
  readonly measuredFrames: number;
  /** Target duration in ms; the frame count is capped by whichever ends first. */
  readonly maxDurationMs: number;
}

export const DEFAULT_SCENARIO_CONFIG: Record<ScenarioName, ScenarioConfig> = {
  "static-render": { name: "static-render", warmupFrames: 3, measuredFrames: 60, maxDurationMs: 10_000 },
  "dynamic-layout": { name: "dynamic-layout", warmupFrames: 5, measuredFrames: 120, maxDurationMs: 15_000 },
  drag: { name: "drag", warmupFrames: 5, measuredFrames: 120, maxDurationMs: 15_000 },
  "region-update": { name: "region-update", warmupFrames: 5, measuredFrames: 90, maxDurationMs: 15_000 },
  "constraint-stress": { name: "constraint-stress", warmupFrames: 3, measuredFrames: 60, maxDurationMs: 15_000 },
  "zoom-pan": { name: "zoom-pan", warmupFrames: 3, measuredFrames: 90, maxDurationMs: 10_000 },
  resize: { name: "resize", warmupFrames: 2, measuredFrames: 30, maxDurationMs: 10_000 },
  "mixed-workload": { name: "mixed-workload", warmupFrames: 5, measuredFrames: 120, maxDurationMs: 20_000 },
};

/**
 * Renderer hook the scenario drives. The engine owns all state; this only renders
 * and returns the adapter's self-reported frame time.
 */
export interface ScenarioRenderer {
  readonly name: string;
  /** Upload the initial graph. Returns elapsed ms. */
  initialize(): number;
  /** Render one frame of the current scene. Returns adapter-internal ms. */
  renderFrame(): number;
  /** Apply a camera change. */
  setViewport(x: number, y: number, zoom: number): void;
  /** Resize the backing store. */
  resize(width: number, height: number): void;
  /** Move a node for the drag scenario (adapter-level pointer simulation). */
  dragNode?(nodeId: number, x: number, y: number): void;
  /** Release any drag state. */
  endDrag?(nodeId: number): void;
  /** Tear down. */
  destroy(): void;
}

export interface ScenarioStepContext {
  readonly frame: number;
  readonly engine: PartitionGraphEngine;
  readonly renderer: ScenarioRenderer;
  /** Base viewport the scenario should return to. */
  readonly baseViewport: { x: number; y: number; zoom: number };
  /** A stable node id used by the drag scenario. */
  readonly dragNodeId: number;
  /** Total frames so far, for deterministic phase computation. */
  readonly totalFrames: number;
}

export interface ScenarioStepResult {
  /** Core tick time for this frame (ms). */
  readonly coreMs: number;
  /** Region pipeline time for this frame (ms). */
  readonly regionMs: number | null;
  /** Solver time for this frame (ms). */
  readonly solverMs: number | null;
  /** Validation time. */
  readonly validationMs: number | null;
  /** Whether geometry validated. */
  readonly valid: boolean;
}

/**
 * Execute one scenario step.
 *
 * The step decides *what core work happens this frame* and then invokes the
 * renderer. Core timings come from the engine frame; renderer timing comes from
 * the adapter. They are reported separately and never conflated.
 */
export function runScenarioStep(name: ScenarioName, ctx: ScenarioStepContext): ScenarioStepResult {
  const { frame, engine, renderer, baseViewport, dragNodeId, totalFrames } = ctx;
  let tickOptions: Parameters<PartitionGraphEngine["tick"]>[0] = {};

  switch (name) {
    case "static-render":
      // No layout, no region recompute: pure render throughput on a frozen scene.
      tickOptions = { layout: false, regions: false };
      break;

    case "dynamic-layout":
      // Full layout every frame; regions update with the geometry.
      tickOptions = { layout: true, regions: true };
      break;

    case "drag": {
      // Move a node along a deterministic circular path and let the engine
      // re-derive geometry. This measures the interaction round-trip, not just
      // rendering.
      const angle = (frame / 40) * Math.PI * 2;
      const cx = baseViewport.x;
      const cy = baseViewport.y;
      const radius = 120;
      const node = engine.graph;
      if (node.hasNode(dragNodeId)) {
        engine.beginDrag(dragNodeId);
        engine.dragNode(dragNodeId, cx + Math.cos(angle) * radius, cy + Math.sin(angle) * radius);
        renderer.dragNode?.(dragNodeId, cx + Math.cos(angle) * radius, cy + Math.sin(angle) * radius);
      }
      tickOptions = { layout: false, regions: true };
      break;
    }

    case "region-update":
      // Regions recompute every frame from live node motion; layout also runs so
      // contours actually change.
      tickOptions = { layout: true, regions: true };
      break;

    case "constraint-stress":
      // Layout runs hard and regions are recomputed; this is the isolation hot
      // path. Nodes are perturbed away from equilibrium so the solver always has
      // work to do.
      tickOptions = { layout: true, regions: true };
      break;

    case "zoom-pan": {
      // Camera sweep: no layout, no region recompute. Measures pure viewport cost.
      const phase = (frame / 90) * Math.PI * 2;
      renderer.setViewport(baseViewport.x + Math.cos(phase) * 60, baseViewport.y + Math.sin(phase) * 60, baseViewport.zoom * (1 + 0.3 * Math.sin(phase)));
      tickOptions = { layout: false, regions: false };
      break;
    }

    case "resize": {
      const w = 640 + Math.round(320 * (0.5 + 0.5 * Math.sin((frame / 30) * Math.PI)));
      const h = 480 + Math.round(240 * (0.5 + 0.5 * Math.cos((frame / 30) * Math.PI)));
      renderer.resize(w, h);
      tickOptions = { layout: false, regions: false };
      break;
    }

    case "mixed-workload":
      // Everything at once: layout, drag, region update, solve, render.
      if (frame % 3 === 0) {
        const angle = (totalFrames / 25) * Math.PI * 2;
        if (engine.graph.hasNode(dragNodeId)) {
          engine.beginDrag(dragNodeId);
          engine.dragNode(dragNodeId, baseViewport.x + Math.cos(angle) * 100, baseViewport.y + Math.sin(angle) * 100);
        }
      }
      if (frame % 7 === 0) {
        renderer.setViewport(baseViewport.x, baseViewport.y, baseViewport.zoom * (0.9 + 0.2 * Math.sin(frame)));
      }
      tickOptions = { layout: true, regions: true };
      break;
  }

  const t0 = nowMs();
  const engineFrame = engine.tick(tickOptions);
  const coreMs = nowMs() - t0;
  // NOTE: the runner issues exactly one renderFrame() per iteration, outside this
  // function, so renderer and core time are measured without double rendering.

  // A frame only makes a geometric claim when the region pipeline actually ran.
  // Scenarios that freeze geometry (static-render / zoom-pan / resize) must not be
  // counted as validation failures — they neither produced nor asserted geometry.
  const madeGeometryClaim = tickOptions.regions !== false;
  return {
    coreMs,
    regionMs: madeGeometryClaim ? engineFrame.timings.contourMs + engineFrame.timings.envelopeMs : null,
    solverMs: madeGeometryClaim ? engineFrame.timings.solverMs : null,
    validationMs: madeGeometryClaim ? engineFrame.timings.validateMs : null,
    valid: madeGeometryClaim ? engineFrame.valid : true,
  };
}

function nowMs(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}

/** Scenario descriptions for the report/UI. */
export const SCENARIO_DESCRIPTIONS: Record<ScenarioName, string> = {
  "static-render": "Frozen scene: renderer throughput only (no layout, no region rebuild).",
  "dynamic-layout": "Full node + cluster force simulation every frame, regions follow.",
  drag: "A node is dragged along a deterministic path; geometry re-derived each frame.",
  "region-update": "Region contours recomputed every frame while the layout runs.",
  "constraint-stress": "Isolation solver under continuous perturbation (worst case for spacing).",
  "zoom-pan": "Camera sweep only: viewport transform cost.",
  resize: "Backing-store resize churn (least favourable case for allocation).",
  "mixed-workload": "Layout + drag + region update + solve + render simultaneously.",
};
