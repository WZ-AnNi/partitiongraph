import { describe, expect, it } from "vitest";
import { DEFAULT_THEME } from "@partitiongraph/renderer";
import type { EdgeView, NodeView, RegionGeometry, RenderFrame } from "@partitiongraph/renderer";
import { SceneBuilder } from "../../packages/renderer-spiderweb/src/scene.js";

function node(id: number, x: number, y: number, flags = 0): NodeView {
  return { id, x, y, radius: 4, mass: 1, cluster: 0, flags };
}

function squareRegion(regionId: number, version: number, half: number): RegionGeometry {
  const ring = [
    { x: -half, y: -half },
    { x: half, y: -half },
    { x: half, y: half },
    { x: -half, y: half },
  ];
  return {
    regionId,
    hardBoundary: ring,
    visualContour: ring,
    visualClamped: false,
    bounds: { minX: -half, minY: -half, maxX: half, maxY: half },
    area: half * half * 4,
    perimeter: half * 8,
    version,
    valid: true,
    checkedAgainst: [],
  };
}

function frame(nodes: NodeView[], edges: EdgeView[], regions: RegionGeometry[], zoom = 1): RenderFrame {
  return {
    frame: 1,
    version: 1,
    nodes,
    edges,
    clusters: [],
    regions,
    viewport: { x: 0, y: 0, zoom, width: 800, height: 600, dpr: 1 },
    dirty: { nodes: true, edges: true, regions: true, viewport: true, fullRedraw: true },
  };
}

describe("spiderweb scene builder", () => {
  it("packs nodes, edges and region primitives into flat arrays", () => {
    const nodes = [node(0, 0, 0), node(1, 10, 0)];
    const edges: EdgeView[] = [{ id: 0, source: 1, target: 0, weight: 1 }];
    // Large enough on screen that the outline LOD keeps the strokes (this test asserts
    // the packing contract, not the LOD policy).
    const regions = [squareRegion(0, 1, 200)];
    const b = new SceneBuilder();
    const s = b.build(frame(nodes, edges, regions), DEFAULT_THEME, false, 1, 0.75, 0.9);

    expect(s.nodeCount).toBe(2);
    expect(s.nodeXyr[0]).toBe(0);
    expect(s.nodeXyr[3]).toBe(10); // second node x
    expect(s.edgeCount).toBe(1);
    // The edge carries only its endpoint INDICES; positions live in the node array.
    expect(Array.from(s.edgeEnds.slice(0, 2))).toEqual([1, 0]);
    expect(s.edgeTopology).toBe(1);
    // square => 2 triangles => 6 vertices
    expect(s.fillVertexCount).toBe(6);
    expect(s.strokeCount).toBe(4); // 4 outline segments
    expect(s.hardCount).toBe(0); // overlay off
  });

  it("keeps the edge index persistent until the topology changes", () => {
    const b = new SceneBuilder();
    const edges: EdgeView[] = [{ id: 0, source: 0, target: 1, weight: 1 }];
    const a = b.build(frame([node(0, 0, 0), node(1, 10, 0)], edges, []), DEFAULT_THEME, false, 1, 0.75, 0.9);
    const topo = a.edgeTopology;
    // Only node positions moved: same topology, so the index list is not rewritten.
    const moved = b.build(frame([node(0, 5, 5), node(1, 20, 5)], edges, []), DEFAULT_THEME, false, 1, 0.75, 0.9);
    expect(moved.edgeTopology).toBe(topo);
    expect(Array.from(moved.edgeEnds.slice(0, 2))).toEqual([0, 1]);
    // Reversed endpoints are a different topology.
    const reversed = b.build(
      frame([node(0, 5, 5), node(1, 20, 5)], [{ id: 1, source: 1, target: 0, weight: 1 }], []),
      DEFAULT_THEME,
      false,
      1,
      0.75,
      0.9
    );
    expect(reversed.edgeTopology).toBeGreaterThan(topo);
  });

  it("bumps the revision every build (the ADAPTER decides what to upload)", () => {
    const b = new SceneBuilder();
    const a = b.build(frame([node(0, 0, 0)], [], []), DEFAULT_THEME, false, 1, 0.75, 0.9);
    const firstRevision = a.revision;
    const c = b.build(frame([node(0, 0, 0)], [], []), DEFAULT_THEME, false, 1, 0.75, 0.9);
    // The builder cannot know why it was called, so it reports "the arrays were
    // rebuilt". Whether that means a GPU re-upload is the adapter's decision, keyed
    // off the engine's graph version (see applyFrame in index.ts).
    expect(c.revision).toBeGreaterThan(firstRevision);
  });

  it("adds hard-boundary segments only when the overlay is on", () => {
    const b = new SceneBuilder();
    const s = b.build(frame([node(0, 0, 0)], [], [squareRegion(0, 1, 5)]), DEFAULT_THEME, true, 1, 0.75, 0.9);
    expect(s.hardCount).toBe(4);
  });

  it("reuses cached triangulation until a region version changes", () => {
    const b = new SceneBuilder();
    const f1 = frame([], [], [squareRegion(0, 1, 5)]);
    const a = b.build(f1, DEFAULT_THEME, false, 1, 0.75, 0.9);
    const firstVertex = a.fillXy[0];
    // Same version: cached, geometry must not be recomputed from a changed contour.
    const f2 = frame([], [], [squareRegion(0, 1, 5)]);
    const c = b.build(f2, DEFAULT_THEME, false, 1, 0.75, 0.9);
    expect(c.fillXy[0]).toBe(firstVertex);
    // New version with a different size: geometry must change.
    const f3 = frame([], [], [squareRegion(0, 2, 50)]);
    const d = b.build(f3, DEFAULT_THEME, false, 1, 0.75, 0.9);
    expect(d.fillVertexCount).toBeGreaterThan(0);
    expect(d.fillXy[0]).not.toBe(firstVertex);
  });

  it("colours fixed nodes differently from normal ones", () => {
    const b = new SceneBuilder();
    const s = b.build(frame([node(0, 0, 0, 0), node(1, 5, 0, 1)], [], []), DEFAULT_THEME, false, 1, 0.75, 0.9);
    expect(s.nodeColor[0]).not.toBe(s.nodeColor[1]);
  });

  it("scales outline width by zoom", () => {
    const b = new SceneBuilder();
    const zoom = 2;
    // A region large enough on screen that the outline LOD does not skip it.
    const s = b.build(frame([], [], [squareRegion(0, 1, 60)], zoom), DEFAULT_THEME, false, zoom, 0.75, 1);
    // stroke half-width is (1px / zoom) in world units
    expect(s.strokeSeg[4]).toBeCloseTo(0.5, 6);
  });

  it("skips outlines when regions are sub-pixel on screen", () => {
    const b = new SceneBuilder();
    const zoom = 2;
    // 5 world units * zoom 2 = 10 screen px, below the LOD threshold.
    const s = b.build(frame([], [], [squareRegion(0, 1, 5)], zoom), DEFAULT_THEME, false, zoom, 0.75, 1);
    expect(s.strokeCount).toBe(0);
  });
});
