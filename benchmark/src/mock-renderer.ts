import type { PartitionGraphEngine } from "@partitiongraph/engine";
import { now } from "./metrics.js";
import type { ScenarioRenderer } from "./scenarios.js";

/**
 * Headless reference renderer for Node runs.
 *
 * This is **not** a rendering backend and is never presented as one. Its purpose
 * is to let the benchmark measure the *core* cost of every scenario (layout,
 * region pipeline, solver, validation) with a known, near-zero renderer overhead,
 * in environments where no GPU backend can run (CI, headless Node).
 *
 * It still performs real work proportional to what a renderer must do:
 *  - traverses every node and every edge (so culling/iteration cost is included),
 *  - walks every region ring (so contour upload cost is included),
 *  - maintains a viewport transform.
 *
 * Results from this backend are labelled `mock` and must never be compared to a
 * real renderer as if it were one; the report marks it explicitly.
 */
export function createMockRenderer(engine: PartitionGraphEngine, width: number, height: number): ScenarioRenderer {
  let viewport = { x: engine.viewport.x, y: engine.viewport.y, zoom: engine.viewport.zoom };
  let w = width;
  let h = height;

  // Deliberately tiny state so the measured cost is the traversal itself.
  let lastNodeCount = 0;
  let lastEdgeCount = 0;
  let lastRegionVertices = 0;
  let drawCalls = 0;

  return {
    name: "mock",
    initialize() {
      const t0 = now();
      const snap = engine.getSnapshot();
      lastNodeCount = snap.nodeCount;
      lastEdgeCount = snap.edgeCount;
      drawCalls = 2;
      return now() - t0;
    },
    renderFrame() {
      const t0 = now();
      const snap = engine.getSnapshot();
      const regions = engine.getRegions();
      // Touch all node positions (as a real renderer would upload them).
      let acc = 0;
      for (const n of snap.nodes) {
        acc += (n.x - viewport.x) * viewport.zoom + w * 0.5;
        acc += (n.y - viewport.y) * viewport.zoom + h * 0.5;
      }
      // Touch all edges.
      for (const e of snap.edges) {
        acc += e.source + e.target;
      }
      // Touch all region vertices.
      let verts = 0;
      for (const r of regions) {
        for (const p of r.hardBoundary) acc += p.x + p.y;
        for (const p of r.visualContour) acc += p.x + p.y;
        verts += r.hardBoundary.length + r.visualContour.length;
      }
      lastNodeCount = snap.nodeCount;
      lastEdgeCount = snap.edgeCount;
      lastRegionVertices = verts;
      // Prevent dead-code elimination while keeping the value out of the result.
      if (acc === Number.MIN_SAFE_INTEGER) console.log(acc);
      return now() - t0;
    },
    setViewport(x: number, y: number, zoom: number) {
      viewport = { x, y, zoom };
    },
    resize(nw: number, nh: number) {
      w = nw;
      h = nh;
    },
    dragNode() {
      // The engine owns drag state; the mock has nothing to mirror.
    },
    endDrag() {
      // Nothing to release.
    },
    destroy() {
      lastNodeCount = 0;
      lastEdgeCount = 0;
      lastRegionValidGuard();
    },
  };

  function lastRegionValidGuard() {
    // Keep the diagnostic counters observable without printing.
    void lastNodeCount;
    void lastEdgeCount;
    void lastRegionVertices;
    void drawCalls;
  }
}

/** Expose the mock as a BenchmarkBackend. */
export function mockBackend() {
  return {
    name: "mock",
    availability() {
      return { available: true };
    },
    async create(engine: PartitionGraphEngine, width: number, height: number) {
      return createMockRenderer(engine, width, height);
    },
  };
}
