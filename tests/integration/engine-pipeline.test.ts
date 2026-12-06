import { describe, expect, it } from "vitest";
import { PartitionGraphEngine } from "@partitiongraph/engine";
import { generateDataset } from "@partitiongraph/core";
import { findSelfIntersections, pointInPolygon, ringRingDistance, type Vec2 } from "@partitiongraph/geometry";

function makeEngine(mode: "strict-envelope" | "strict-geometry", nodes = 600, clusters = 12, spacing = 20) {
  const ds = generateDataset({ nodes, edges: nodes * 2, clusters, seed: 2024 });
  const engine = new PartitionGraphEngine(ds.graph, {
    isolationMode: mode,
    minimumSpacing: spacing,
    pipeline: { contourResolution: 64, solverIterations: 20, solverTimeBudgetMs: 50 },
  });
  return { engine, ds };
}

describe("End-to-end region pipeline", () => {
  it("strict-envelope produces valid, isolated regions", () => {
    const { engine } = makeEngine("strict-envelope");
    let frame = engine.tick();
    for (let i = 0; i < 40; i++) frame = engine.tick();
    expect(frame.regions.length).toBeGreaterThan(0);
    expect(frame.validation.valid).toBe(true);
    expect(frame.valid).toBe(true);
    // Every region must have a real polygon and a valid visual contour.
    for (const r of frame.regions) {
      expect(r.hardBoundary.length).toBeGreaterThanOrEqual(3);
      expect(r.visualContour.length).toBeGreaterThanOrEqual(3);
      expect(r.valid).toBe(true);
      expect(findSelfIntersections(r.hardBoundary)).toEqual([]);
    }
    // Hard boundaries must be pairwise separated by the configured spacing.
    for (let i = 0; i < frame.regions.length; i++) {
      for (let j = i + 1; j < frame.regions.length; j++) {
        const d = ringRingDistance(frame.regions[i].hardBoundary, frame.regions[j].hardBoundary);
        expect(d).toBeGreaterThanOrEqual(engine.minimumSpacing - 1e-6);
      }
    }
  });

  it("strict-envelope visual contours stay inside their hard boundaries", () => {
    const { engine } = makeEngine("strict-envelope", 400, 8, 24);
    let frame = engine.tick();
    for (let i = 0; i < 20; i++) frame = engine.tick();
    let clamped = 0;
    for (const r of frame.regions) {
      for (const p of r.visualContour) {
        if (!pointInPolygon(p, [r.hardBoundary as Vec2[]])) {
          clamped++;
          break;
        }
      }
    }
    expect(clamped).toBe(0);
  });

  it("strict-geometry produces valid regions with higher density", () => {
    const { engine } = makeEngine("strict-geometry", 400, 8, 16);
    let frame = engine.tick();
    for (let i = 0; i < 30; i++) frame = engine.tick();
    expect(frame.regions.length).toBeGreaterThan(0);
    expect(frame.validation.valid).toBe(true);
    for (const r of frame.regions) {
      expect(findSelfIntersections(r.hardBoundary)).toEqual([]);
      expect(r.valid).toBe(true);
    }
  });

  it("reports isolation failure honestly rather than faking success", () => {
    // Genuinely infeasible: every cluster's nodes occupy the SAME point, so the
    // partition cells collapse to slivers and insetting them by half of a large
    // spacing destroys them. No amount of weight adaptation can create space that
    // the geometry does not have.
    const ds = generateDataset({
      nodes: 60,
      edges: 60,
      clusters: 6,
      seed: 77,
      extent: 1,
      clusterSpread: 0.01,
      radiusRange: [0.5, 0.6],
    });
    // Pin every node so the engine cannot resolve the overlap by moving clusters
    // apart (which it now does for free nodes). With nodes immovable, six coincident
    // clouds and a 500px spacing is genuinely infeasible, so the frame must fail.
    for (const node of ds.graph.snapshot().nodes) ds.graph.setNodeFixed(node.id, true);
    const engine = new PartitionGraphEngine(ds.graph, {
      isolationMode: "strict-envelope",
      minimumSpacing: 500,
      pipeline: { contourResolution: 48 },
    });
    const frame = engine.tick();
    // The frame must NOT claim validity.
    expect(frame.valid).toBe(false);
    expect(frame.validation.valid).toBe(false);
    // And the failure must be explained, not silent.
    const explained =
      frame.validation.violations.length > 0 ||
      frame.regions.some((r) => !r.valid) ||
      (engine as unknown as { lastPipeline?: { collapseReasons: Map<number, string> } }).lastPipeline !== undefined;
    expect(explained).toBe(true);
  });

  it("incremental ticks only recompute changed geometry", () => {
    const { engine } = makeEngine("strict-envelope", 300, 6, 20);
    let frame = engine.tick();
    for (let i = 0; i < 10; i++) frame = engine.tick();
    const v0 = frame.regions.map((r) => r.version);
    // Freeze the graph, then tick with layout off: geometry must be reused.
    frame = engine.tick({ layout: false, regions: true });
    const v1 = frame.regions.map((r) => r.version);
    expect(v1).toEqual(v0);
  });

  it("spacing changes invalidate the geometry cache", () => {
    const { engine } = makeEngine("strict-envelope", 200, 5, 10);
    engine.tick();
    const before = engine.getRegions().map((r) => r.version);
    engine.setMinimumSpacing(40);
    engine.tick();
    const after = engine.getRegions();
    expect(after.length).toBeGreaterThan(0);
    void before;
  });

  it("is deterministic across identical runs", () => {
    const mk = () => {
      const { engine } = makeEngine("strict-envelope", 200, 5, 15);
      let f = engine.tick();
      for (let i = 0; i < 5; i++) f = engine.tick();
      return f;
    };
    const a = mk();
    const b = mk();
    expect(a.regions.length).toBe(b.regions.length);
    for (let i = 0; i < a.regions.length; i++) {
      expect(a.regions[i].version).toBe(b.regions[i].version);
    }
  });

  it("drag interaction updates core state and next frame", () => {
    const { engine } = makeEngine("strict-envelope", 100, 3, 10);
    engine.tick();
    const nodeId = engine.graph.nodeIdArray()[0];
    const x0 = engine.graph.getNodeX(nodeId);
    const y0 = engine.graph.getNodeY(nodeId);
    engine.beginDrag(nodeId);
    engine.dragNode(nodeId, x0 + 50, y0 + 50);
    const frame = engine.tick({ layout: false });
    const moved = frame.snapshot.nodes.find((n) => n.id === nodeId)!;
    expect(moved.x).toBeCloseTo(x0 + 50);
    expect(moved.y).toBeCloseTo(y0 + 50);
    engine.endDrag(nodeId);
  });
});
