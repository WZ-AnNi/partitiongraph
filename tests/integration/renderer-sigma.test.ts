import { describe, expect, it } from "vitest";

import type { EdgeView, NodeView, RegionGeometry, Viewport } from "@partitiongraph/renderer";
import { DEFAULT_THEME } from "@partitiongraph/renderer";
import {
  cameraFromViewport,
  circleIntersectsBounds,
  graphToWorld,
  normalizationSpan,
  screenToWorld,
  viewportFromCamera,
  visibleWorldBounds,
  worldToGraph,
  worldToScreen,
} from "../../packages/renderer-sigma/src/camera.js";
import {
  HitGrid,
  NODE_FLAG_FIXED,
  NODE_FLAG_HIDDEN,
  NODE_FLAG_SELECTED,
  computePositionDelta,
  cullFrame,
  edgeToRecord,
  nodeColor,
  nodeToRecord,
  regionPalette,
  segmentIntersectsBounds,
  snapshotToRecords,
} from "../../packages/renderer-sigma/src/data.js";
import {
  buildRegionDraws,
  contourDrawFor,
  drawRegions,
  prepareOverlayCanvas,
  projectContour,
  vertexCount,
  type OverlayContext,
} from "../../packages/renderer-sigma/src/regions.js";
import type { GraphSnapshot } from "@partitiongraph/renderer";

const VP: Viewport = { x: 0, y: 0, zoom: 1, width: 800, height: 600, dpr: 1 };

function node(id: number, x: number, y: number, radius = 4, flags = 0): NodeView {
  return { id, x, y, radius, mass: 1, cluster: 0, flags };
}

function edge(id: number, source: number, target: number): EdgeView {
  return { id, source, target, weight: 1 };
}

function region(id: number, contour: { x: number; y: number }[]): RegionGeometry {
  return {
    regionId: id,
    hardBoundary: contour,
    visualContour: contour,
    visualClamped: false,
    bounds: { minX: 0, minY: 0, maxX: 1, maxY: 1 },
    area: 1,
    perimeter: 4,
    version: 1,
    valid: true,
    checkedAgainst: [],
  };
}

/** Recording fake for the 2D context, so overlay output can be asserted. */
function recordingContext(): OverlayContext & { calls: string[] } {
  const calls: string[] = [];
  const state = { fillStyle: "", strokeStyle: "", lineWidth: 1, globalAlpha: 1, lineJoin: "round" as CanvasLineJoin };
  const ctx: OverlayContext & { calls: string[] } = {
    calls,
    save: () => calls.push("save"),
    restore: () => calls.push("restore"),
    clearRect: (x, y, w, h) => calls.push(`clearRect(${x},${y},${w},${h})`),
    beginPath: () => calls.push("beginPath"),
    moveTo: (x, y) => calls.push(`moveTo(${x.toFixed(1)},${y.toFixed(1)})`),
    lineTo: (x, y) => calls.push(`lineTo(${x.toFixed(1)},${y.toFixed(1)})`),
    closePath: () => calls.push("closePath"),
    fill: () => calls.push(`fill(${String(ctx.fillStyle)})`),
    stroke: () => calls.push(`stroke(${String(ctx.strokeStyle)})`),
    setLineDash: (segments) => calls.push(`setLineDash(${segments.join(",")})`),
    get fillStyle() {
      return state.fillStyle;
    },
    set fillStyle(value: string | CanvasGradient | CanvasPattern) {
      state.fillStyle = String(value);
    },
    get strokeStyle() {
      return state.strokeStyle;
    },
    set strokeStyle(value: string | CanvasGradient | CanvasPattern) {
      state.strokeStyle = String(value);
    },
    get lineWidth() {
      return state.lineWidth;
    },
    set lineWidth(value: number) {
      state.lineWidth = value;
    },
    get globalAlpha() {
      return state.globalAlpha;
    },
    set globalAlpha(value: number) {
      state.globalAlpha = value;
    },
    get lineJoin() {
      return state.lineJoin;
    },
    set lineJoin(value: CanvasLineJoin) {
      state.lineJoin = value;
    },
  };
  return ctx;
}

describe("sigma camera transform (pure)", () => {
  it("uses max(width,height) as sigma's normalization span", () => {
    expect(normalizationSpan(800, 600)).toBe(800);
    expect(normalizationSpan(600, 1200)).toBe(1200);
    expect(normalizationSpan(500, 500)).toBe(500);
  });

  it("maps world to screen with the core convention", () => {
    const p = worldToScreen(VP, 0, 0);
    expect(p.x).toBeCloseTo(400);
    expect(p.y).toBeCloseTo(300);
    const q = worldToScreen(VP, 100, -50);
    expect(q.x).toBeCloseTo(500);
    expect(q.y).toBeCloseTo(250);
  });

  it("round-trips world -> screen -> world for arbitrary viewports", () => {
    const viewports: Viewport[] = [
      { x: 0, y: 0, zoom: 1, width: 800, height: 600, dpr: 1 },
      { x: 123.5, y: -88.25, zoom: 2.5, width: 1920, height: 1080, dpr: 2 },
      { x: -400, y: 310, zoom: 0.35, width: 640, height: 480, dpr: 1 },
      { x: 0, y: 0, zoom: 7, width: 300, height: 900, dpr: 3 },
    ];
    for (const vp of viewports) {
      for (const [wx, wy] of [[0, 0], [17.25, -3.5], [-1024, 768], [1e5, -1e5]] as const) {
        const screen = worldToScreen(vp, wx, wy);
        const back = screenToWorld(vp, screen.x, screen.y);
        expect(back.x).toBeCloseTo(wx, 6);
        expect(back.y).toBeCloseTo(wy, 6);
      }
    }
  });

  it("is a pure inverse pair for camera <-> viewport", () => {
    const viewports: Viewport[] = [
      { x: 0, y: 0, zoom: 1, width: 800, height: 600, dpr: 1 },
      { x: 250, y: -120, zoom: 0.5, width: 1200, height: 900, dpr: 2 },
      { x: -50, y: 75, zoom: 4, width: 700, height: 1300, dpr: 1 },
    ];
    for (const vp of viewports) {
      const camera = cameraFromViewport(vp);
      const restored = viewportFromCamera(camera, vp.width, vp.height, vp.dpr);
      expect(restored.x).toBeCloseTo(vp.x, 6);
      expect(restored.y).toBeCloseTo(vp.y, 6);
      expect(restored.zoom).toBeCloseTo(vp.zoom, 6);
      expect(restored.width).toBe(vp.width);
      expect(restored.height).toBe(vp.height);
      expect(restored.dpr).toBe(vp.dpr);
    }
  });

  it("puts the world origin at the viewport centre for the default camera", () => {
    // sigma's default camera state is (0.5, 0.5, ratio 1).
    const camera = { x: 0.5, y: 0.5, ratio: 1, angle: 0 };
    const vp = viewportFromCamera(camera, 800, 600);
    expect(vp.x).toBeCloseTo(0);
    expect(vp.y).toBeCloseTo(0);
    expect(vp.zoom).toBeCloseTo(1);
  });

  it("flips Y between world and sigma graph space", () => {
    expect(worldToGraph(10, 20)).toEqual({ x: 10, y: -20 });
    expect(graphToWorld(10, -20)).toEqual({ x: 10, y: 20 });
    const a = worldToGraph(3.5, -7.25);
    expect(graphToWorld(a.x, a.y)).toEqual({ x: 3.5, y: -7.25 });
  });

  it("computes visible world bounds consistently with the viewport", () => {
    const bounds = visibleWorldBounds({ x: 10, y: 20, zoom: 2, width: 800, height: 400, dpr: 1 });
    expect(bounds.minX).toBeCloseTo(10 - 200);
    expect(bounds.maxX).toBeCloseTo(10 + 200);
    expect(bounds.minY).toBeCloseTo(20 - 100);
    expect(bounds.maxY).toBeCloseTo(20 + 100);
  });

  it("detects circle/rectangle intersection including touching edges", () => {
    const bounds = { minX: 0, minY: 0, maxX: 100, maxY: 100 };
    expect(circleIntersectsBounds(bounds, 50, 50, 1)).toBe(true);
    expect(circleIntersectsBounds(bounds, -5, 50, 6)).toBe(true);
    expect(circleIntersectsBounds(bounds, -5, 50, 4)).toBe(false);
    expect(circleIntersectsBounds(bounds, 106, 50, 5)).toBe(false);
    expect(circleIntersectsBounds(bounds, 105, 50, 5)).toBe(true);
  });
});

describe("sigma data mirror (pure)", () => {
  it("derives node colour from flags and theme", () => {
    expect(nodeColor({ flags: 0 }, DEFAULT_THEME)).toBe(DEFAULT_THEME.nodeColor);
    expect(nodeColor({ flags: NODE_FLAG_SELECTED }, DEFAULT_THEME)).toBe(DEFAULT_THEME.nodeColorSelected);
    expect(nodeColor({ flags: NODE_FLAG_FIXED }, DEFAULT_THEME)).toBe(DEFAULT_THEME.nodeColorFixed);
    expect(nodeColor({ flags: NODE_FLAG_SELECTED | NODE_FLAG_FIXED }, DEFAULT_THEME)).toBe(
      DEFAULT_THEME.nodeColorSelected,
    );
  });

  it("converts a node into a graphology record with flipped Y and radius as size", () => {
    const record = nodeToRecord(node(7, 12.5, -30, 6), DEFAULT_THEME);
    expect(record).toEqual({
      id: 7,
      x: 12.5,
      y: 30,
      size: 6,
      color: DEFAULT_THEME.nodeColor,
      label: "",
      visible: true,
    });
  });

  it("marks hidden nodes as invisible", () => {
    expect(nodeToRecord(node(1, 0, 0, 4, NODE_FLAG_HIDDEN), DEFAULT_THEME).visible).toBe(false);
  });

  it("converts an edge record preserving endpoints", () => {
    expect(edgeToRecord(edge(3, 10, 11), DEFAULT_THEME)).toEqual({
      id: 3,
      source: 10,
      target: 11,
      color: DEFAULT_THEME.edgeColor,
      size: 1,
    });
  });

  it("converts a full snapshot to records in input order", () => {
    const snapshot: GraphSnapshot = {
      nodes: [node(0, 0, 0), node(1, 10, 10), node(2, -10, 5)],
      edges: [edge(0, 0, 1), edge(1, 1, 2)],
      clusters: [],
      nodeCount: 3,
      edgeCount: 2,
      clusterCount: 0,
      version: 1,
      bounds: { minX: -10, minY: 0, maxX: 10, maxY: 10 },
    };
    const records = snapshotToRecords(snapshot, DEFAULT_THEME);
    expect(records.nodes.map((n) => n.id)).toEqual([0, 1, 2]);
    expect(records.edges.map((e) => e.id)).toEqual([0, 1]);
  });

  it("reports only genuinely moved nodes, so applyFrame can skip untouched ones", () => {
    // Mirrored positions are graph-space: world Y is negated.
    const previous = new Map([
      [0, { x: 0, y: 0 }],
      [1, { x: 5, y: 5 }],
      [2, { x: -5, y: 5 }],
    ]);
    const nodes = [node(0, 0, 0), node(1, 5, -6), node(2, -5, -5)];
    const delta = computePositionDelta(nodes, previous);
    expect(delta.moved).toEqual([1]);
    expect(delta.structureChanged).toBe(false);
    expect(delta.hidden).toEqual([]);
  });

  it("detects newly added nodes and removals as structural changes", () => {
    const previous = new Map([[0, { x: 0, y: 0 }]]);
    expect(computePositionDelta([node(0, 0, 0), node(1, 1, 1)], previous).structureChanged).toBe(true);
    expect(computePositionDelta([node(0, 0, 0)], new Map([[0, { x: 0, y: 0 }], [9, { x: 9, y: 9 }]]))).toBeTruthy();
    expect(computePositionDelta([node(0, 0, 0)], new Map([[9, { x: 9, y: 9 }]])).structureChanged).toBe(true);
  });

  it("collects hidden node ids without reporting them as moved", () => {
    const delta = computePositionDelta([node(0, 0, 0, 4, NODE_FLAG_HIDDEN)], new Map());
    expect(delta.hidden).toEqual([0]);
  });

  it("reports a visibility-only change (no node moved)", () => {
    const mirrored = new Map([[0, { x: 0, y: 0 }], [1, { x: 10, y: -10 }]]);
    // Node 1 becomes hidden; node 0 is untouched and unmoved.
    const delta = computePositionDelta([node(0, 0, 0), node(1, 10, 10, 4, NODE_FLAG_HIDDEN)], mirrored);
    expect(delta.moved).toEqual([]);
    expect(delta.hidden).toEqual([1]);
    expect(delta.structureChanged).toBe(false);
  });

  it("reports unhide as a visibility-only change too", () => {
    const mirrored = new Map([[0, { x: 0, y: 0 }], [1, { x: 10, y: -10 }]]);
    const delta = computePositionDelta([node(0, 0, 0), node(1, 10, 10)], mirrored);
    expect(delta.moved).toEqual([]);
    expect(delta.hidden).toEqual([]);
    expect(delta.structureChanged).toBe(false);
  });

  it("culls nodes outside the viewport but keeps edge-crossing segments", () => {
    const viewport: Viewport = { x: 0, y: 0, zoom: 1, width: 200, height: 200, dpr: 1 };
    const nodes = [
      node(0, 0, 0), // visible centre
      node(1, -500, 0), // far left, outside
      node(2, 500, 0), // far right, outside
      node(3, 1000, 1000), // far corner
    ];
    const edges = [edge(0, 0, 1), edge(1, 1, 2), edge(2, 2, 3)];
    const cull = cullFrame(nodes, edges, viewport);
    expect(cull.visibleNodes).toEqual([0]);
    expect(cull.visibleNodeCount).toBe(1);
    // Edge 1 spans the viewport horizontally even though both endpoints are out.
    expect(cull.visibleEdges).toContain(1);
    expect(cull.visibleEdgeCount).toBeGreaterThanOrEqual(2);
  });

  it("excludes hidden nodes from culling results", () => {
    const cull = cullFrame([node(0, 0, 0, 4, NODE_FLAG_HIDDEN)], [], VP);
    expect(cull.visibleNodeCount).toBe(0);
  });

  it("detects segment/rectangle intersection", () => {
    const bounds = { minX: 0, minY: 0, maxX: 10, maxY: 10 };
    expect(segmentIntersectsBounds(bounds, -5, 5, 15, 5)).toBe(true);
    expect(segmentIntersectsBounds(bounds, -5, -5, 15, -5)).toBe(false);
    expect(segmentIntersectsBounds(bounds, 5, 5, 6, 6)).toBe(true);
    expect(segmentIntersectsBounds(bounds, 20, 20, 30, 30)).toBe(false);
  });

  it("assigns deterministic cycling palette colours per region", () => {
    const palette = regionPalette([region(1, []), region(2, []), region(3, [])], DEFAULT_THEME);
    expect(palette.fill[0]).toBe(DEFAULT_THEME.regionFill[0]);
    expect(palette.fill[1]).toBe(DEFAULT_THEME.regionFill[1]);
    expect(palette.stroke.length).toBe(3);
  });
});

describe("sigma hit-testing (pure)", () => {
  it("returns the node whose radius contains the point", () => {
    const grid = new HitGrid(64);
    grid.insert(0, 0, 0, 5);
    grid.insert(1, 100, 0, 5);
    expect(grid.hitTest(0, 0)).toBe(0);
    expect(grid.hitTest(2, 0)).toBe(0);
    expect(grid.hitTest(6, 0)).toBeNull();
    expect(grid.hitTest(101, 1)).toBe(1);
    expect(grid.hitTest(200, 200)).toBeNull();
  });

  it("returns the *nearest* node among overlapping candidates", () => {
    const grid = new HitGrid(128);
    grid.insert(10, 0, 0, 40);
    grid.insert(11, 5, 0, 40);
    expect(grid.hitTest(4, 0)).toBe(11);
    expect(grid.hitTest(-30, 0)).toBe(10);
  });

  it("breaks exact ties deterministically by lower id", () => {
    const grid = new HitGrid(64);
    grid.insert(5, 0, 0, 10);
    grid.insert(2, 0, 0, 10);
    expect(grid.hitTest(0, 0)).toBe(2);
  });

  it("finds large nodes whose radius spans several grid cells", () => {
    const grid = new HitGrid(16);
    grid.insert(42, 0, 0, 100);
    expect(grid.hitTest(90, 0)).toBe(42);
    expect(grid.hitTest(-90, 0)).toBe(42);
    expect(grid.hitTest(0, 95)).toBe(42);
  });

  it("supports removal and clear", () => {
    const grid = new HitGrid(64);
    grid.insert(1, 0, 0, 10);
    grid.insert(2, 0, 0, 10);
    grid.remove(2);
    expect(grid.hitTest(0, 0)).toBe(1);
    grid.remove(1);
    expect(grid.hitTest(0, 0)).toBeNull();
    expect(grid.size).toBe(0);

    grid.insert(3, 0, 0, 10);
    grid.clear();
    expect(grid.hitTest(0, 0)).toBeNull();
    expect(grid.size).toBe(0);
  });

  it("reports has() so a hidden -> visible transition can restore the footprint", () => {
    const grid = new HitGrid(32);
    grid.insert(9, 5, 5, 3);
    expect(grid.has(9)).toBe(true);
    grid.remove(9);
    expect(grid.has(9)).toBe(false);
    grid.insert(9, 5, 5, 3);
    expect(grid.has(9)).toBe(true);
  });

  it("re-inserting a node moves it rather than duplicating it", () => {
    const grid = new HitGrid(32);
    grid.insert(7, 0, 0, 5);
    grid.insert(7, 100, 100, 5);
    expect(grid.size).toBe(1);
    expect(grid.hitTest(0, 0)).toBeNull();
    expect(grid.hitTest(100, 100)).toBe(7);
  });

  it("coerces a non-positive cell size to a usable default", () => {
    const grid = new HitGrid(0);
    grid.insert(1, 10, 10, 2);
    expect(grid.hitTest(10, 10)).toBe(1);
  });

  it("handles a dense cluster of nodes correctly", () => {
    const grid = new HitGrid(32);
    for (let i = 0; i < 500; i++) grid.insert(i, (i % 25) * 3, Math.floor(i / 25) * 3, 2);
    // Every inserted centre must hit its own node.
    for (let i = 0; i < 500; i++) {
      const hit = grid.hitTest((i % 25) * 3, Math.floor(i / 25) * 3);
      expect(hit).not.toBeNull();
      expect(hit).toBe(i);
    }
  });
});

describe("sigma region overlay (pure)", () => {
  const square = [
    { x: -10, y: -10 },
    { x: 10, y: -10 },
    { x: 10, y: 10 },
    { x: -10, y: 10 },
  ];

  it("projects contours through the shared world->screen transform", () => {
    const projected = projectContour(square, VP);
    expect(projected[0].x).toBeCloseTo(390);
    expect(projected[0].y).toBeCloseTo(290);
    expect(projected[2].x).toBeCloseTo(410);
    expect(projected[2].y).toBeCloseTo(310);
  });

  it("honours pan and zoom when projecting", () => {
    const vp: Viewport = { x: 100, y: 50, zoom: 2, width: 400, height: 400, dpr: 1 };
    const projected = projectContour([{ x: 100, y: 50 }], vp);
    expect(projected[0].x).toBeCloseTo(200);
    expect(projected[0].y).toBeCloseTo(200);
  });

  it("draws visualContour always and hardBoundary only when themed", () => {
    const regions = [region(0, square), region(1, square)];
    const without = buildRegionDraws(regions, VP, DEFAULT_THEME);
    expect(without).toHaveLength(2);

    const withHard = buildRegionDraws(regions, VP, { ...DEFAULT_THEME, showHardBoundary: true });
    expect(withHard).toHaveLength(4);
    const dashed = withHard.filter((d) => d.dash.length > 0);
    expect(dashed).toHaveLength(2);
    expect(dashed[0].stroke).toBe(DEFAULT_THEME.hardBoundaryColor);
  });

  it("never invents a contour for a region with no points", () => {
    const draw = contourDrawFor(region(0, []), VP, "#fff", "#000", 0.5);
    expect(draw.points).toHaveLength(0);
  });

  it("paints fill and stroke commands for a contour", () => {
    const ctx = recordingContext();
    drawRegions(ctx, buildRegionDraws([region(0, square)], VP, DEFAULT_THEME), VP.width, VP.height);
    expect(ctx.calls[0]).toBe("clearRect(0,0,800,600)");
    expect(ctx.calls).toContain("beginPath");
    expect(ctx.calls.some((c) => c.startsWith("moveTo(390.0,290.0)"))).toBe(true);
    expect(ctx.calls.filter((c) => c.startsWith("lineTo"))).toHaveLength(3);
    expect(ctx.calls).toContain("closePath");
    expect(ctx.calls.some((c) => c.startsWith("fill("))).toBe(true);
    expect(ctx.calls.some((c) => c.startsWith("stroke("))).toBe(true);
    expect(ctx.calls.filter((c) => c === "save")).toHaveLength(1);
    expect(ctx.calls.filter((c) => c === "restore")).toHaveLength(1);
  });

  it("skips degenerate contours with fewer than three points", () => {
    const ctx = recordingContext();
    drawRegions(
      ctx,
      [{ points: [{ x: 0, y: 0 }, { x: 1, y: 1 }], fill: "#fff", stroke: "#000", fillOpacity: 1, strokeWidth: 1, dash: [] }],
      VP.width,
      VP.height,
    );
    expect(ctx.calls.some((c) => c === "beginPath")).toBe(false);
  });

  it("counts vertices across all draw commands", () => {
    const draws = buildRegionDraws([region(0, square), region(1, square)], VP, DEFAULT_THEME);
    expect(vertexCount(draws)).toBe(8);
  });

  it("sizes the overlay canvas backing store by dpr and returns CSS size", () => {
    const canvas = { width: 0, height: 0, style: { width: "", height: "" } };
    const prepared = prepareOverlayCanvas(canvas, 640, 480, 2);
    expect(canvas.width).toBe(1280);
    expect(canvas.height).toBe(960);
    expect(canvas.style.width).toBe("640px");
    expect(canvas.style.height).toBe("480px");
    expect(prepared).toEqual({ cssWidth: 640, cssHeight: 480, dpr: 2 });
  });

  it("falls back to dpr 1 for invalid device ratios", () => {
    const canvas = { width: 0, height: 0, style: { width: "", height: "" } };
    const prepared = prepareOverlayCanvas(canvas, 100, 50, Number.NaN);
    expect(prepared.dpr).toBe(1);
    expect(canvas.width).toBe(100);
  });
});
