import { describe, expect, it } from "vitest";
import { NodeFlag, type Viewport } from "@partitiongraph/core"
import { worldToScreen, screenToWorld } from "@partitiongraph/core/internal";
import {
  panByScreenDelta,
  safeZoom,
  screenToWorldX,
  screenToWorldY,
  stageTransformFor,
  viewportsEqual,
  worldToScreenX,
  worldToScreenY,
  zoomAtScreenPoint,
} from "../../packages/renderer-pixi/src/camera.js";
import {
  boundsIntersect,
  circleIntersectsBounds,
  cullEdges,
  cullNodes,
  segmentAabbIntersectsBounds,
  visibleWorldBounds,
} from "../../packages/renderer-pixi/src/culling.js";
import { HitGrid } from "../../packages/renderer-pixi/src/hitGrid.js";
import { parseColor, toPixiColor, mix, toUnitAlpha } from "../../packages/renderer-pixi/src/colors.js";
import { GeometryBuilder, NODE_INSTANCE_FLOATS, EDGE_VERTEX_FLOATS } from "../../packages/renderer-pixi/src/geometryData.js";
import { buildDiscFanGeometry, DISC_SEGMENTS } from "../../packages/renderer-pixi/src/nodeShaders.js";
import { DEFAULT_THEME } from "@partitiongraph/renderer";
import type { RegionGeometry } from "@partitiongraph/core";

/**
 * Pure-logic tests for @partitiongraph/renderer-pixi.
 *
 * Everything here runs in plain Node: none of these modules import `pixi.js`.
 * The GPU-bound tests live in `renderer-pixi-gpu.test.ts` and skip when a real
 * WebGL context is unavailable.
 */

const vp = (over: Partial<Viewport> = {}): Viewport => ({
  x: 0,
  y: 0,
  zoom: 1,
  width: 800,
  height: 600,
  dpr: 1,
  ...over,
});

describe("camera: pixel-exact agreement with core worldToScreen", () => {
  const cases: Viewport[] = [
    vp(),
    vp({ x: 120.5, y: -44.25, zoom: 2.5 }),
    vp({ x: -1000, y: 2000, zoom: 0.125 }),
    vp({ x: 0.0001, y: -0.0001, zoom: 37.75, width: 1234, height: 777 }),
  ];

  it("matches worldToScreen for many world points", () => {
    for (const viewport of cases) {
      for (let i = 0; i < 50; i++) {
        const wx = (i - 25) * 37.3 + 0.125;
        const wy = (i - 25) * -19.7 + 0.5;
        const expected = worldToScreen(viewport, wx, wy);
        expect(worldToScreenX(viewport, wx)).toBeCloseTo(expected.x, 10);
        expect(worldToScreenY(viewport, wy)).toBeCloseTo(expected.y, 10);
      }
    }
  });

  it("matches screenToWorld", () => {
    for (const viewport of cases) {
      for (let i = 0; i < 40; i++) {
        const sx = i * 17.25 + 3;
        const sy = i * -9.5 + 11;
        const expected = screenToWorld(viewport, sx, sy);
        expect(screenToWorldX(viewport, sx)).toBeCloseTo(expected.x, 10);
        expect(screenToWorldY(viewport, sy)).toBeCloseTo(expected.y, 10);
      }
    }
  });

  it("round-trips world -> screen -> world", () => {
    const viewport = cases[1];
    for (let i = 0; i < 30; i++) {
      const wx = i * 13.7 - 200;
      const wy = i * -7.3 + 90;
      const sx = worldToScreenX(viewport, wx);
      const sy = worldToScreenY(viewport, wy);
      expect(screenToWorldX(viewport, sx)).toBeCloseTo(wx, 9);
      expect(screenToWorldY(viewport, sy)).toBeCloseTo(wy, 9);
    }
  });

  it("derives a stage transform that reproduces worldToScreen", () => {
    for (const viewport of cases) {
      const t = stageTransformFor(viewport);
      for (let i = 0; i < 25; i++) {
        const wx = i * 91.5 - 500;
        const wy = i * -63.25 + 400;
        // Pixi applies: screen = world * scale + position.
        const screenX = wx * t.scaleX + t.x;
        const screenY = wy * t.scaleY + t.y;
        const expected = worldToScreen(viewport, wx, wy);
        expect(screenX).toBeCloseTo(expected.x, 9);
        expect(screenY).toBeCloseTo(expected.y, 9);
      }
    }
  });

  it("clamps non-positive or non-finite zoom", () => {
    expect(safeZoom(0)).toBe(1);
    expect(safeZoom(-5)).toBe(1);
    expect(safeZoom(Number.NaN)).toBe(1);
    expect(safeZoom(Number.POSITIVE_INFINITY)).toBe(1);
    expect(safeZoom(2.5)).toBe(2.5);
  });
});

describe("camera: zoom at cursor keeps the anchored world point fixed", () => {
  it("holds the anchor for many zooms and anchors", () => {
    let viewport = vp({ x: 33, y: -12, zoom: 1.75 });
    const anchors: Array<[number, number]> = [
      [0, 0],
      [400, 300],
      [799, 599],
      [123, 456],
    ];
    for (const [ax, ay] of anchors) {
      const worldBefore = {
        x: screenToWorldX(viewport, ax),
        y: screenToWorldY(viewport, ay),
      };
      viewport = zoomAtScreenPoint(viewport, ax, ay, viewport.zoom * 1.9, 1e-4, 1e4);
      const worldAfter = {
        x: screenToWorldX(viewport, ax),
        y: screenToWorldY(viewport, ay),
      };
      expect(worldAfter.x).toBeCloseTo(worldBefore.x, 8);
      expect(worldAfter.y).toBeCloseTo(worldBefore.y, 8);
    }
  });

  it("respects zoom clamps", () => {
    const low = zoomAtScreenPoint(vp({ zoom: 1 }), 10, 10, 0.000001, 0.5, 4);
    expect(low.zoom).toBeCloseTo(0.5, 12);
    const high = zoomAtScreenPoint(vp({ zoom: 1 }), 10, 10, 1000, 0.5, 4);
    expect(high.zoom).toBeCloseTo(4, 12);
  });

  it("does not drift over repeated zoom-in/zoom-out cycles", () => {
    const start = vp({ x: 7, y: -3, zoom: 1 });
    let viewport = start;
    for (let i = 0; i < 50; i++) {
      viewport = zoomAtScreenPoint(viewport, 250, 175, viewport.zoom * 1.1, 1e-4, 1e4);
    }
    for (let i = 0; i < 50; i++) {
      viewport = zoomAtScreenPoint(viewport, 250, 175, viewport.zoom / 1.1, 1e-4, 1e4);
    }
    expect(viewport.x).toBeCloseTo(start.x, 6);
    expect(viewport.y).toBeCloseTo(start.y, 6);
    expect(viewport.zoom).toBeCloseTo(start.zoom, 6);
  });
});

describe("camera: pan", () => {
  it("moves the camera opposite to the drag by exactly delta/zoom", () => {
    const viewport = vp({ x: 10, y: 20, zoom: 2 });
    const panned = panByScreenDelta(viewport, 100, -50);
    expect(panned.x).toBeCloseTo(10 - 50, 10);
    expect(panned.y).toBeCloseTo(20 + 25, 10);
  });

  it("keeps the grabbed world point under the cursor", () => {
    const viewport = vp({ x: 5, y: 5, zoom: 3 });
    const grabX = 120;
    const grabY = 340;
    const world = { x: screenToWorldX(viewport, grabX), y: screenToWorldY(viewport, grabY) };
    const panned = panByScreenDelta(viewport, 40, -70);
    expect(screenToWorldX(panned, grabX + 40)).toBeCloseTo(world.x, 9);
    expect(screenToWorldY(panned, grabY - 70)).toBeCloseTo(world.y, 9);
  });

  it("reports viewport equality within tolerance", () => {
    expect(viewportsEqual(vp(), vp())).toBe(true);
    expect(viewportsEqual(vp({ x: 1 }), vp({ x: 1.0000001 }))).toBe(true);
    expect(viewportsEqual(vp({ x: 1 }), vp({ x: 1.01 }))).toBe(false);
    expect(viewportsEqual(vp({ zoom: 1 }), vp({ zoom: 1.5 }))).toBe(false);
  });
});

describe("culling", () => {
  it("computes the visible world rect consistent with viewportWorldBounds", () => {
    const viewport = vp({ x: 10, y: -20, zoom: 2, width: 400, height: 200 });
    const b = visibleWorldBounds(viewport);
    expect(b.minX).toBeCloseTo(10 - 100, 10);
    expect(b.maxX).toBeCloseTo(10 + 100, 10);
    expect(b.minY).toBeCloseTo(-20 - 50, 10);
    expect(b.maxY).toBeCloseTo(-20 + 50, 10);
  });

  it("inflates by a screen-space margin expressed in world units", () => {
    const viewport = vp({ zoom: 4, width: 100, height: 100 });
    const inner = visibleWorldBounds(viewport);
    const outer = visibleWorldBounds(viewport, 8);
    // 8 px at zoom 4 == 2 world units on each side.
    expect(outer.minX).toBeCloseTo(inner.minX - 2, 10);
    expect(outer.maxY).toBeCloseTo(inner.maxY + 2, 10);
  });

  it("includes circles that straddle the boundary", () => {
    const bounds = { minX: 0, minY: 0, maxX: 10, maxY: 10 };
    expect(circleIntersectsBounds(bounds, 10.5, 5, 1)).toBe(true); // overlaps edge
    expect(circleIntersectsBounds(bounds, 12, 5, 1)).toBe(false); // fully outside
    expect(circleIntersectsBounds(bounds, -0.9, 5, 1)).toBe(true);
    expect(circleIntersectsBounds(bounds, 5, 5, 0)).toBe(true);
  });

  it("culls nodes outside the viewport and keeps the rest", () => {
    const n = 6;
    const xs = new Float64Array([0, 10, 100, -100, 5, 1000]);
    const ys = new Float64Array([0, 0, 0, 0, 0, 0]);
    const radii = new Float64Array([1, 1, 1, 1, 1, 1]);
    const out = new Int32Array(n);
    const bounds = { minX: -20, minY: -20, maxX: 20, maxY: 20 };
    const drawn = cullNodes(xs, ys, radii, n, bounds, 0, out);
    // Inside [-20,20]: slot 0 (x=0), slot 1 (x=10), slot 4 (x=5).
    expect(drawn).toBe(3);
    expect(Array.from(out.subarray(0, drawn)).sort((a, b) => a - b)).toEqual([0, 1, 4]);
  });

  it("keeps an edge whose endpoints are culled but whose span crosses the viewport", () => {
    const bounds = { minX: -5, minY: -5, maxX: 5, maxY: 5 };
    expect(segmentAabbIntersectsBounds(bounds, -100, 0, 100, 0)).toBe(true);
    expect(segmentAabbIntersectsBounds(bounds, -100, 50, 100, 60)).toBe(false);
  });

  it("culls edges by endpoint AABB", () => {
    const xs = new Float64Array([-100, 100, 500, 600]);
    const ys = new Float64Array([0, 0, 0, 0]);
    const sources = new Int32Array([0, 2]);
    const targets = new Int32Array([1, 3]);
    const out = new Int32Array(2);
    const drawn = cullEdges(xs, ys, sources, targets, 2, { minX: -5, minY: -5, maxX: 5, maxY: 5 }, out);
    expect(drawn).toBe(1);
    expect(out[0]).toBe(0);
  });

  it("detects AABB intersection", () => {
    const a = { minX: 0, minY: 0, maxX: 10, maxY: 10 };
    expect(boundsIntersect(a, { minX: 10, minY: 10, maxX: 20, maxY: 20 })).toBe(true);
    expect(boundsIntersect(a, { minX: 11, minY: 0, maxX: 20, maxY: 10 })).toBe(false);
  });
});

describe("hit grid", () => {
  const buildGrid = (points: Array<[number, number]>, radii: number[]): { grid: HitGrid; xs: Float64Array; ys: Float64Array; rs: Float64Array } => {
    const xs = new Float64Array(points.map((p) => p[0]));
    const ys = new Float64Array(points.map((p) => p[1]));
    const rs = new Float64Array(radii);
    const grid = new HitGrid();
    grid.rebuild(xs, ys, rs, points.length, 10, 12);
    return { grid, xs, ys, rs };
  };

  it("finds a node under a point inside its radius", () => {
    const { grid, xs, ys, rs } = buildGrid([[0, 0], [100, 100], [50, -50]], [3, 3, 3]);
    expect(grid.hit(xs, ys, rs, 0, 0)).toBe(0);
    expect(grid.hit(xs, ys, rs, 101, 100)).toBe(1);
    expect(grid.hit(xs, ys, rs, 50, -49)).toBe(2);
  });

  it("returns -1 when nothing is hit", () => {
    const { grid, xs, ys, rs } = buildGrid([[0, 0]], [3]);
    expect(grid.hit(xs, ys, rs, 40, 40)).toBe(-1);
    expect(grid.hit(xs, ys, rs, 3.5, 0)).toBe(-1);
  });

  it("finds nodes whose disc overlaps a neighbouring cell (radius > cell size)", () => {
    // Cell size is ~10 world units here while the radius is 40, so the query
    // point sits in a different cell than the node centre. This is the classic
    // spatial-hash bug the query ring exists to prevent.
    const xs = new Float64Array([0]);
    const ys = new Float64Array([0]);
    const rs = new Float64Array([40]);
    const grid = new HitGrid();
    grid.rebuild(xs, ys, rs, 1, 10, 5);
    expect(grid.stats.cellSize).toBeLessThan(40);
    expect(grid.hit(xs, ys, rs, 35, 0)).toBe(0);
    expect(grid.hit(xs, ys, rs, -30, 0)).toBe(0);
    expect(grid.hit(xs, ys, rs, 41, 0)).toBe(-1);
  });

  it("prefers the nearest centre when nodes overlap", () => {
    const { grid, xs, ys, rs } = buildGrid([[0, 0], [4, 0]], [5, 5]);
    expect(grid.hit(xs, ys, rs, 1, 0)).toBe(0);
    expect(grid.hit(xs, ys, rs, 3, 0)).toBe(1);
  });

  it("handles an empty grid", () => {
    const grid = new HitGrid();
    grid.rebuild(new Float64Array(0), new Float64Array(0), new Float64Array(0), 0, 10, 0);
    expect(grid.size).toBe(0);
    expect(grid.hit(new Float64Array(0), new Float64Array(0), new Float64Array(0), 0, 0)).toBe(-1);
  });

  it("handles coincident nodes deterministically", () => {
    const { grid, xs, ys, rs } = buildGrid([[5, 5], [5, 5], [5, 5]], [1, 1, 1]);
    const first = grid.hit(xs, ys, rs, 5, 5);
    for (let i = 0; i < 20; i++) expect(grid.hit(xs, ys, rs, 5, 5)).toBe(first);
    expect(first).toBe(0);
  });

  it("rebuilds correctly after nodes move", () => {
    const xs = new Float64Array([0, 100]);
    const ys = new Float64Array([0, 0]);
    const rs = new Float64Array([2, 2]);
    const grid = new HitGrid();
    grid.rebuild(xs, ys, rs, 2, 10, 5);
    expect(grid.hit(xs, ys, rs, 0, 0)).toBe(0);
    xs[0] = 500;
    grid.rebuild(xs, ys, rs, 2, 10, 5);
    expect(grid.hit(xs, ys, rs, 0, 0)).toBe(-1);
    expect(grid.hit(xs, ys, rs, 500, 0)).toBe(0);
  });

  it("nearest() respects the max distance", () => {
    const { grid, xs, ys } = buildGrid([[0, 0], [30, 0]], [2, 2]);
    expect(grid.nearest(xs, ys, 31, 0, 5)).toBe(1);
    expect(grid.nearest(xs, ys, 15, 0, 5)).toBe(-1);
  });

  it("finds every node in a brute-force cross-check", () => {
    // Deterministic pseudo-random lattice with mixed radii.
    const n = 400;
    const xs = new Float64Array(n);
    const ys = new Float64Array(n);
    const rs = new Float64Array(n);
    let seed = 12345;
    const rand = (): number => {
      seed = (seed * 1103515245 + 12345) & 0x7fffffff;
      return seed / 0x7fffffff;
    };
    for (let i = 0; i < n; i++) {
      xs[i] = (rand() - 0.5) * 900;
      ys[i] = (rand() - 0.5) * 900;
      rs[i] = 2 + rand() * 6;
    }
    const grid = new HitGrid();
    grid.rebuild(xs, ys, rs, n, 14, 20);

    for (let q = 0; q < 300; q++) {
      const qx = (rand() - 0.5) * 1000;
      const qy = (rand() - 0.5) * 1000;
      // Brute force: nearest containing node.
      let best = -1;
      let bestD = Infinity;
      for (let i = 0; i < n; i++) {
        const dx = xs[i] - qx;
        const dy = ys[i] - qy;
        const d = dx * dx + dy * dy;
        if (d <= rs[i] * rs[i] && d < bestD) {
          bestD = d;
          best = i;
        }
      }
      expect(grid.hit(xs, ys, rs, qx, qy)).toBe(best);
    }
  });
});

describe("colors", () => {
  it("parses hex forms", () => {
    expect(parseColor("#ff0000")).toEqual({ r: 255, g: 0, b: 0, a: 255 });
    expect(parseColor("#0f0")).toEqual({ r: 0, g: 255, b: 0, a: 255 });
    expect(parseColor("#11223344")).toEqual({ r: 17, g: 34, b: 51, a: 68 });
    expect(parseColor("#1234")).toEqual({ r: 17, g: 34, b: 51, a: 68 });
  });

  it("parses rgb()/rgba() and percentages", () => {
    expect(parseColor("rgb(10, 20, 30)")).toEqual({ r: 10, g: 20, b: 30, a: 255 });
    expect(parseColor("rgba(10,20,30,0.5)")).toEqual({ r: 10, g: 20, b: 30, a: 128 });
    expect(parseColor("rgb(100%, 0%, 50%)")).toEqual({ r: 255, g: 0, b: 128, a: 255 });
  });

  it("returns transparent for invalid input instead of throwing", () => {
    expect(parseColor("nonsense")).toEqual({ r: 0, g: 0, b: 0, a: 0 });
    expect(parseColor("")).toEqual({ r: 0, g: 0, b: 0, a: 0 });
    expect(parseColor(undefined)).toEqual({ r: 0, g: 0, b: 0, a: 0 });
  });

  it("packs to Pixi ints and normalises alpha", () => {
    expect(toPixiColor(parseColor("#123456"))).toBe(0x123456);
    expect(toUnitAlpha(255)).toBe(1);
    expect(toUnitAlpha(0)).toBe(0);
  });

  it("mixes colours", () => {
    const a = parseColor("#000000");
    const b = parseColor("#ffffff");
    expect(mix(a, b, 0.5)).toEqual({ r: 128, g: 128, b: 128, a: 255 });
    expect(mix(a, b, -1)).toEqual(a);
    expect(mix(a, b, 2)).toEqual(b);
  });

  it("resolves every DEFAULT_THEME colour", () => {
    expect(parseColor(DEFAULT_THEME.background).a).toBe(255);
    expect(parseColor(DEFAULT_THEME.nodeColor).a).toBe(255);
    for (const c of DEFAULT_THEME.regionFill) expect(parseColor(c).a).toBe(255);
    for (const c of DEFAULT_THEME.regionStroke) expect(parseColor(c).a).toBe(255);
  });
});

describe("geometry data building", () => {
  const node = (id: number, x: number, y: number, r = 4, flags = 0) => ({
    id,
    x,
    y,
    radius: r,
    mass: 1,
    cluster: 0,
    flags,
  });

  it("produces one instance per visible node with the documented layout", () => {
    const builder = new GeometryBuilder();
    builder.refreshTheme({
      ...DEFAULT_THEME,
      nodeColor: "#ff0000",
      edgeColor: "#00ff00",
      edgeOpacity: 0.5,
    });
    const nodes = [node(0, 0, 0, 4), node(1, 100, 0, 5), node(2, 10000, 0, 6)];
    builder.ingestNodes(nodes);
    const viewport = vp({ x: 0, y: 0, zoom: 1, width: 200, height: 200 });
    const data = builder.buildNodes(viewport, nodes.length, 0);

    // The far-away node must be culled.
    expect(data.count).toBe(2);
    expect(data.totalNodes).toBe(3);
    expect(data.data.length).toBeGreaterThanOrEqual(2 * NODE_INSTANCE_FLOATS);

    // Instance 0: centre (0,0), radius 4, red.
    expect(data.data[0]).toBe(0);
    expect(data.data[1]).toBe(0);
    expect(data.data[2]).toBe(4);
    expect(data.data[3]).toBeCloseTo(1, 6); // r
    expect(data.data[4]).toBeCloseTo(0, 6); // g
    expect(data.data[5]).toBeCloseTo(0, 6); // b
  });

  it("uses the selected and fixed colours from flags", () => {
    const builder = new GeometryBuilder();
    builder.refreshTheme({
      ...DEFAULT_THEME,
      nodeColor: "#0000ff",
      nodeColorSelected: "#ff0000",
      nodeColorFixed: "#00ff00",
    });
    const nodes = [
      node(0, 0, 0, 4, 0),
      node(1, 10, 0, 4, NodeFlag.Selected),
      node(2, 20, 0, 4, NodeFlag.Fixed),
    ];
    builder.ingestNodes(nodes);
    const data = builder.buildNodes(vp({ width: 400, height: 400 }), 3, 0);
    const colourOf = (i: number): [number, number, number] => [
      data.data[i * NODE_INSTANCE_FLOATS + 3],
      data.data[i * NODE_INSTANCE_FLOATS + 4],
      data.data[i * NODE_INSTANCE_FLOATS + 5],
    ];
    expect(colourOf(0)).toEqual([0, 0, 1]); // blue
    expect(colourOf(1)).toEqual([1, 0, 0]); // selected -> red
    expect(colourOf(2)).toEqual([0, 1, 0]); // fixed -> green
    expect(data.data[NODE_INSTANCE_FLOATS + 6]).toBe(1); // selected flag
    expect(data.data[2 * NODE_INSTANCE_FLOATS + 7]).toBe(1); // fixed flag
  });

  it("builds two coloured vertices per visible edge", () => {
    const builder = new GeometryBuilder();
    builder.refreshTheme({ ...DEFAULT_THEME, edgeColor: "#ff0000", edgeOpacity: 0.5 });
    const nodes = [node(0, 0, 0), node(1, 50, 0)];
    builder.ingestNodes(nodes);
    builder.ingestEdges(
      [{ id: 0, source: 0, target: 1, weight: 1 }],
      new Map([
        [0, 0],
        [1, 1],
      ])
    );
    const data = builder.buildEdges(vp({ width: 200, height: 200 }), 1, 0);
    expect(data.count).toBe(1);
    expect(data.vertexCount).toBe(2);
    expect(data.data[0]).toBe(0); // x0
    expect(data.data[1]).toBe(0); // y0
    expect(data.data[2]).toBeCloseTo(1, 6); // r
    expect(data.data[5]).toBeCloseTo(0.5, 6); // alpha
    expect(data.data[6]).toBe(50); // x1
    expect(data.vertexCount * EDGE_VERTEX_FLOATS).toBeLessThanOrEqual(data.data.length);
  });

  it("reports node movement so the adapter can invalidate the hit grid", () => {
    const builder = new GeometryBuilder();
    const first = builder.ingestNodes([node(0, 0, 0)]);
    expect(first.moved).toBe(true);
    const same = builder.ingestNodes([node(0, 0, 0)]);
    expect(same.moved).toBe(false);
    const moved = builder.ingestNodes([node(0, 1, 0)]);
    expect(moved.moved).toBe(true);
  });

  it("maps slot back to node id", () => {
    const builder = new GeometryBuilder();
    builder.ingestNodes([node(7, 0, 0), node(9, 10, 0)]);
    expect(builder.idAt(0)).toBe(7);
    expect(builder.idAt(1)).toBe(9);
    expect(builder.idAt(-1)).toBe(-1);
    expect(builder.idAt(99)).toBe(-1);
  });

  it("builds region data from visualContour and hardBoundary verbatim", () => {
    const region: RegionGeometry = {
      regionId: 3,
      hardBoundary: [
        { x: 0, y: 0 },
        { x: 10, y: 0 },
        { x: 10, y: 10 },
      ],
      visualContour: [
        { x: 1, y: 1 },
        { x: 2, y: 3 },
        { x: 4, y: 5 },
      ],
      visualClamped: false,
      bounds: { minX: 0, minY: 0, maxX: 10, maxY: 10 },
      area: 50,
      perimeter: 30,
      version: 2,
      valid: true,
      checkedAgainst: [],
    };
    const withHard = GeometryBuilder.buildRegions([region], DEFAULT_THEME, true);
    expect(withHard).toHaveLength(1);
    expect(withHard[0].contour.length).toBe(6);
    // Contour comes from visualContour, not hardBoundary.
    expect(Array.from(withHard[0].contour)).toEqual([1, 1, 2, 3, 4, 5]);
    expect(Array.from(withHard[0].hardBoundary)).toEqual([0, 0, 10, 0, 10, 10]);

    const withoutHard = GeometryBuilder.buildRegions([region], DEFAULT_THEME, false);
    expect(withoutHard[0].hardBoundary.length).toBe(0);
    // Visual contour is still present: hard boundary is optional, the contour is not.
    expect(withoutHard[0].contour.length).toBe(6);
  });

  it("supports 500 regions in one batch", () => {
    const regions: RegionGeometry[] = [];
    for (let i = 0; i < 500; i++) {
      const cx = (i % 25) * 100;
      const cy = Math.floor(i / 25) * 100;
      regions.push({
        regionId: i,
        hardBoundary: [
          { x: cx, y: cy },
          { x: cx + 90, y: cy },
          { x: cx + 90, y: cy + 90 },
          { x: cx, y: cy + 90 },
        ],
        visualContour: [
          { x: cx + 2, y: cy + 2 },
          { x: cx + 88, y: cy + 2 },
          { x: cx + 88, y: cy + 88 },
          { x: cx + 2, y: cy + 88 },
        ],
        visualClamped: false,
        bounds: { minX: cx, minY: cy, maxX: cx + 90, maxY: cy + 90 },
        area: 8100,
        perimeter: 360,
        version: 1,
        valid: true,
        checkedAgainst: [],
      });
    }
    const built = GeometryBuilder.buildRegions(regions, DEFAULT_THEME, true);
    expect(built).toHaveLength(500);
    expect(built[499].regionId).toBe(499);
    for (const r of built) expect(r.contour.length).toBe(8);
  });
});

describe("disc fan geometry", () => {
  it("builds a closed fan with the expected vertex and index counts", () => {
    const disc = buildDiscFanGeometry();
    expect(disc.vertexCount).toBe(DISC_SEGMENTS + 2);
    expect(disc.positions.length).toBe(disc.vertexCount * 2);
    expect(disc.indices.length).toBe(DISC_SEGMENTS * 3);
    // Centre vertex.
    expect(disc.positions[0]).toBe(0);
    expect(disc.positions[1]).toBe(0);
    // Indices never exceed the vertex range.
    for (const idx of disc.indices) expect(idx).toBeLessThan(disc.vertexCount);
  });

  it("places rim vertices on the unit circle and closes the seam", () => {
    const disc = buildDiscFanGeometry();
    for (let i = 0; i < DISC_SEGMENTS; i++) {
      const o = (i + 1) * 2;
      const len = Math.hypot(disc.positions[o], disc.positions[o + 1]);
      // Float32 storage, so compare at float32 precision.
      expect(len).toBeCloseTo(1, 6);
    }
    // The duplicated seam vertex equals the first rim vertex.
    const firstRim = 2;
    const seam = (DISC_SEGMENTS + 1) * 2;
    expect(disc.positions[seam]).toBeCloseTo(disc.positions[firstRim], 12);
    expect(disc.positions[seam + 1]).toBeCloseTo(disc.positions[firstRim + 1], 12);
    expect(Array.from(disc.locals)).toEqual(Array.from(disc.positions));
  });
});
