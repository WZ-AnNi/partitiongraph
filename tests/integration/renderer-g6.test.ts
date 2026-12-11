import { describe, expect, it } from "vitest";
import { NodeFlag, fittingViewport, generateDataset } from "@partitiongraph/core"
import { screenToWorld, viewportWorldBounds, worldToScreen } from "@partitiongraph/core/internal";
import { DEFAULT_THEME } from "@partitiongraph/renderer";
import type { RegionGeometry, Viewport } from "@partitiongraph/renderer";

import {
  MAX_ZOOM,
  MIN_ZOOM,
  cameraFromViewport,
  cameraMatchesViewport,
  centreOfCamera,
  clampZoom,
  fitViewport,
  panDeltaToCentre,
  panViewport,
  screenFromCamera,
  viewportEquals,
  viewportFromCamera,
  worldFromCamera,
  zoomViewportAt,
} from "../../packages/renderer-g6/src/camera";
import {
  EDGE_ID_PREFIX,
  NODE_ID_PREFIX,
  NodeHitGrid,
  NodePositions,
  REGION_ID_PREFIX,
  boundsOfNodes,
  circleIntersectsBounds,
  clusterAnchors,
  cullEdges,
  cullNodes,
  edgeKey,
  isNodeVisible,
  nodeFill,
  nodeKey,
  parseEdgeKey,
  parseNodeKey,
  segmentIntersectsBounds,
  toEdgeData,
  toNodeData,
  visibleWorldBounds,
} from "../../packages/renderer-g6/src/g6-data";
import {
  contourBounds,
  isRenderableRegion,
  polygonPathData,
  regionAnchor,
  regionColors,
  regionFingerprint,
  regionStyle,
  toRegionData,
} from "../../packages/renderer-g6/src/g6-regions";

// ---------------------------------------------------------------------------
// Camera math
// ---------------------------------------------------------------------------

const SIZE = { width: 800, height: 600 };
const VP: Viewport = { x: 137.5, y: -42.25, zoom: 2.5, width: 800, height: 600, dpr: 1 };

describe("camera: pure viewport <-> backend transform", () => {
  it("clamps zoom into the supported range", () => {
    expect(clampZoom(1)).toBe(1);
    expect(clampZoom(0)).toBe(MIN_ZOOM);
    expect(clampZoom(-5)).toBe(MIN_ZOOM);
    expect(clampZoom(1e9)).toBe(MAX_ZOOM);
    expect(clampZoom(Number.NaN)).toBe(MIN_ZOOM);
  });

  it("derives a camera that centres the viewport on the requested world point", () => {
    const camera = cameraFromViewport(VP);
    expect(camera.zoom).toBeCloseTo(VP.zoom, 12);
    const centre = centreOfCamera(camera, SIZE);
    expect(centre.x).toBeCloseTo(VP.x, 10);
    expect(centre.y).toBeCloseTo(VP.y, 10);
  });

  it("round-trips viewport -> camera -> viewport without drift", () => {
    const camera = cameraFromViewport(VP);
    const back = viewportFromCamera(camera, SIZE);
    expect(back.x).toBeCloseTo(VP.x, 10);
    expect(back.y).toBeCloseTo(VP.y, 10);
    expect(back.zoom).toBeCloseTo(VP.zoom, 10);
    expect(back.width).toBe(SIZE.width);
    expect(back.height).toBe(SIZE.height);
  });

  it("matches core's worldToScreen / screenToWorld for the same camera", () => {
    const camera = cameraFromViewport(VP, SIZE);
    for (const [wx, wy] of [
      [0, 0],
      [100, -250],
      [-1234.5, 987.25],
      [VP.x, VP.y],
    ]) {
      const mine = screenFromCamera(camera, wx, wy);
      const theirs = worldToScreen(VP, wx, wy);
      expect(mine.x).toBeCloseTo(theirs.x, 9);
      expect(mine.y).toBeCloseTo(theirs.y, 9);
    }
  });

  it("inverts worldFromCamera against screenFromCamera", () => {
    const camera = cameraFromViewport(VP, SIZE);
    for (const [sx, sy] of [
      [0, 0],
      [400, 300],
      [799, 1],
      [12.5, 580.75],
    ]) {
      const world = worldFromCamera(camera, sx, sy);
      const screen = screenFromCamera(camera, world.x, world.y);
      expect(screen.x).toBeCloseTo(sx, 9);
      expect(screen.y).toBeCloseTo(sy, 9);
      const core = screenToWorld(VP, sx, sy);
      expect(world.x).toBeCloseTo(core.x, 9);
      expect(world.y).toBeCloseTo(core.y, 9);
    }
  });

  it("computes a pan delta that lands exactly on the target centre", () => {
    const camera = cameraFromViewport(VP, SIZE);
    const [dx, dy] = panDeltaToCentre(camera, SIZE, -900, 400);
    // Applying the pan moves the drawn world by (dx, dy) screen px, i.e. the
    // centre world point moves by -(dx, dy) / zoom.
    const centre = centreOfCamera(camera, SIZE);
    const movedX = centre.x - dx / camera.zoom;
    const movedY = centre.y - dy / camera.zoom;
    expect(movedX).toBeCloseTo(-900, 9);
    expect(movedY).toBeCloseTo(400, 9);
  });

  it("reports whether a camera already matches a viewport", () => {
    const camera = cameraFromViewport(VP, SIZE);
    expect(cameraMatchesViewport(camera, SIZE, VP)).toBe(true);
    expect(cameraMatchesViewport(camera, SIZE, { ...VP, x: VP.x + 5 })).toBe(false);
    expect(cameraMatchesViewport(camera, SIZE, { ...VP, zoom: VP.zoom * 2 })).toBe(false);
  });

  it("zooms around a screen point without moving the world under it", () => {
    const zoomed = zoomViewportAt(VP, 1.75, 200, 500);
    const before = screenToWorld(VP, 200, 500);
    const after = screenToWorld(zoomed, 200, 500);
    expect(after.x).toBeCloseTo(before.x, 6);
    expect(after.y).toBeCloseTo(before.y, 6);
    expect(zoomed.zoom).toBeCloseTo(VP.zoom * 1.75, 12);
  });

  it("pans in the opposite direction to the drag", () => {
    const panned = panViewport(VP, 50, -25);
    expect(panned.x).toBeCloseTo(VP.x - 50 / VP.zoom, 12);
    expect(panned.y).toBeCloseTo(VP.y + 25 / VP.zoom, 12);
  });

  it("fits bounds the same way core's fittingViewport does", () => {
    const bounds = { minX: -500, minY: -300, maxX: 500, maxY: 300 };
    const mine = fitViewport(bounds, 800, 600);
    const theirs = fittingViewport(bounds, 800, 600);
    expect(mine.x).toBeCloseTo(theirs.x, 12);
    expect(mine.y).toBeCloseTo(theirs.y, 12);
    expect(mine.zoom).toBeCloseTo(theirs.zoom, 12);
  });

  it("only reports equal viewports as equal", () => {
    expect(viewportEquals(VP, { ...VP })).toBe(true);
    expect(viewportEquals(VP, { ...VP, width: 801 })).toBe(false);
    expect(viewportEquals(VP, { ...VP, zoom: VP.zoom + 1 })).toBe(false);
  });
});

// ---------------------------------------------------------------------------
// Data conversion
// ---------------------------------------------------------------------------

function makeRegion(id: number, version = 1): RegionGeometry {
  const contour = [
    { x: 0, y: 0 },
    { x: 100, y: 0 },
    { x: 100, y: 80 },
    { x: 0, y: 80 },
  ];
  const hard = [
    { x: 2, y: 2 },
    { x: 98, y: 2 },
    { x: 98, y: 78 },
    { x: 2, y: 78 },
  ];
  return {
    regionId: id,
    hardBoundary: hard,
    visualContour: contour,
    visualClamped: false,
    bounds: { minX: 0, minY: 0, maxX: 100, maxY: 80 },
    area: 8000,
    perimeter: 360,
    version,
    valid: true,
    checkedAgainst: [],
  };
}

describe("data: ids and conversion", () => {
  const dataset = generateDataset({ nodes: 120, edges: 300, clusters: 6, seed: 7 });
  const snapshot = dataset.graph.snapshot();

  it("uses namespaced ids that round-trip", () => {
    expect(nodeKey(7)).toBe("n7");
    expect(edgeKey(12)).toBe("e12");
    expect(parseNodeKey(nodeKey(7))).toBe(7);
    expect(parseEdgeKey(edgeKey(12))).toBe(12);
    expect(parseNodeKey("e3")).toBeNull();
    expect(parseEdgeKey("n3")).toBeNull();
    expect(parseNodeKey("")).toBeNull();
    expect(parseNodeKey("nfoo")).toBeNull();
    expect(NODE_ID_PREFIX).toBe("n");
    expect(EDGE_ID_PREFIX).toBe("e");
    expect(REGION_ID_PREFIX).toBe("r");
  });

  it("converts every node of a real dataset", () => {
    const data = toNodeData(snapshot, DEFAULT_THEME);
    expect(data).toHaveLength(snapshot.nodes.length);
    for (let i = 0; i < data.length; i++) {
      expect(data[i].id).toBe(nodeKey(snapshot.nodes[i].id));
      expect(Number.isFinite(data[i].style.x)).toBe(true);
      expect(Number.isFinite(data[i].style.y)).toBe(true);
      expect(data[i].style.r).toBe(snapshot.nodes[i].radius);
    }
  });

  it("converts every edge with node-namespaced endpoints", () => {
    const data = toEdgeData(snapshot, DEFAULT_THEME);
    expect(data).toHaveLength(snapshot.edges.length);
    const nodeIds = new Set(snapshot.nodes.map((n) => nodeKey(n.id)));
    for (const edge of data) {
      expect(nodeIds.has(edge.source)).toBe(true);
      expect(nodeIds.has(edge.target)).toBe(true);
      expect(edge.style.opacity).toBe(DEFAULT_THEME.edgeOpacity);
    }
  });

  it("honours selected and fixed flags in node colours", () => {
    const node = snapshot.nodes[0];
    const selected = { ...node, flags: NodeFlag.Selected };
    const fixed = { ...node, flags: NodeFlag.Fixed };
    expect(nodeFill(selected, DEFAULT_THEME)).toBe(DEFAULT_THEME.nodeColorSelected);
    expect(nodeFill(fixed, DEFAULT_THEME)).toBe(DEFAULT_THEME.nodeColorFixed);
    expect(nodeFill(node, DEFAULT_THEME)).toBe(
      (node.flags & NodeFlag.Fixed) !== 0 ? DEFAULT_THEME.nodeColorFixed : DEFAULT_THEME.nodeColor,
    );
  });

  it("treats hidden nodes as invisible", () => {
    expect(isNodeVisible({ ...snapshot.nodes[0], flags: 0 })).toBe(true);
    expect(isNodeVisible({ ...snapshot.nodes[0], flags: NodeFlag.Hidden })).toBe(false);
  });

  it("exposes cluster anchors from the snapshot", () => {
    const anchors = clusterAnchors(snapshot.clusters);
    expect(anchors).toHaveLength(snapshot.clusters.length);
    for (let i = 0; i < anchors.length; i++) {
      expect(anchors[i].id).toBe(snapshot.clusters[i].id);
      expect(anchors[i].label).toBe(snapshot.clusters[i].label);
      expect(anchors[i].x).toBeCloseTo(snapshot.clusters[i].centroidX, 10);
    }
  });

  it("computes bounds that contain every node circle", () => {
    const bounds = boundsOfNodes(snapshot.nodes);
    for (const node of snapshot.nodes) {
      expect(node.x - node.radius).toBeGreaterThanOrEqual(bounds.minX - 1e-9);
      expect(node.x + node.radius).toBeLessThanOrEqual(bounds.maxX + 1e-9);
      expect(node.y - node.radius).toBeGreaterThanOrEqual(bounds.minY - 1e-9);
      expect(node.y + node.radius).toBeLessThanOrEqual(bounds.maxY + 1e-9);
    }
  });
});

// ---------------------------------------------------------------------------
// Culling
// ---------------------------------------------------------------------------

describe("data: culling", () => {
  it("keeps a circle that overlaps the visible bounds and drops the rest", () => {
    const bounds = { minX: 0, minY: 0, maxX: 10, maxY: 10 };
    expect(circleIntersectsBounds(5, 5, 1, bounds)).toBe(true);
    expect(circleIntersectsBounds(-0.5, 5, 1, bounds)).toBe(true);
    expect(circleIntersectsBounds(-2, 5, 1, bounds)).toBe(false);
    expect(circleIntersectsBounds(100, 100, 1, bounds)).toBe(false);
  });

  it("clip-tests segments against bounds", () => {
    const bounds = { minX: 0, minY: 0, maxX: 100, maxY: 100 };
    expect(segmentIntersectsBounds(-50, 50, 150, 50, bounds)).toBe(true);
    expect(segmentIntersectsBounds(10, 10, 20, 20, bounds)).toBe(true);
    expect(segmentIntersectsBounds(-50, -50, -10, -10, bounds)).toBe(false);
    expect(segmentIntersectsBounds(200, -50, 200, 50, bounds)).toBe(false);
    // Diagonal that misses the box entirely.
    expect(segmentIntersectsBounds(-10, 110, 110, 110, bounds)).toBe(false);
  });

  it("culls a real dataset consistently with the brute-force test", () => {
    const dataset = generateDataset({ nodes: 400, edges: 600, clusters: 8, seed: 11 });
    const snapshot = dataset.graph.snapshot();
    const viewport: Viewport = { ...fittingViewport(snapshot.bounds, 900, 700), width: 900, height: 700, dpr: 1 };
    const bounds = visibleWorldBounds(viewport);
    const coreBounds = viewportWorldBounds(viewport);
    expect(bounds.minX).toBeCloseTo(coreBounds.minX, 9);
    expect(bounds.maxY).toBeCloseTo(coreBounds.maxY, 9);

    const { indices, count } = cullNodes(snapshot.nodes, bounds);
    const brute: number[] = [];
    for (let i = 0; i < snapshot.nodes.length; i++) {
      const n = snapshot.nodes[i];
      const cx = Math.min(bounds.maxX, Math.max(bounds.minX, n.x));
      const cy = Math.min(bounds.maxY, Math.max(bounds.minY, n.y));
      if ((n.x - cx) ** 2 + (n.y - cy) ** 2 <= n.radius ** 2) brute.push(i);
    }
    const got = Array.from(indices.subarray(0, count));
    expect(got).toEqual(brute);
    // Fitting viewport must show a healthy share of the graph.
    expect(count).toBeGreaterThan(50);
  });

  it("culls edges only when both ends are outside on the same side", () => {
    const dataset = generateDataset({ nodes: 100, edges: 200, clusters: 4, seed: 3 });
    const snapshot = dataset.graph.snapshot();
    const positions = new NodePositions();
    positions.build(snapshot.nodes);
    const bounds = { minX: -1e9, minY: -1e9, maxX: 1e9, maxY: 1e9 };
    const all = cullEdges(snapshot.edges, positions, bounds);
    expect(all.count).toBe(snapshot.edges.length);

    const tiny = { minX: 0, minY: 0, maxX: 0, maxY: 0 };
    const none = cullEdges(snapshot.edges, positions, tiny);
    expect(none.count).toBe(0);
  });
});

// ---------------------------------------------------------------------------
// Positions + hit testing
// ---------------------------------------------------------------------------

describe("data: NodePositions and hit testing", () => {
  it("tracks moves and only reports changed nodes", () => {
    const dataset = generateDataset({ nodes: 50, edges: 40, clusters: 3, seed: 21 });
    const snapshot = dataset.graph.snapshot();
    const positions = new NodePositions();
    positions.build(snapshot.nodes);
    expect(positions.size).toBe(50);
    expect(positions.indexOf(snapshot.nodes[0].id)).toBe(0);
    expect(positions.indexOf(999999)).toBe(-1);

    const moved: string[] = [];
    const none = positions.update(snapshot.nodes, moved);
    expect(none).toBe(0);
    expect(moved).toHaveLength(0);

    const shifted = snapshot.nodes.map((n, i) =>
      i === 3 ? { ...n, x: n.x + 10, y: n.y - 5 } : n,
    );
    const count = positions.update(shifted, moved);
    expect(count).toBe(1);
    expect(moved).toEqual([nodeKey(snapshot.nodes[3].id)]);
    expect(positions.xOf(snapshot.nodes[3].id)).toBeCloseTo(snapshot.nodes[3].x + 10, 10);
    expect(positions.yOf(snapshot.nodes[3].id)).toBeCloseTo(snapshot.nodes[3].y - 5, 10);
  });

  it("appends nodes that appear after the initial build", () => {
    const dataset = generateDataset({ nodes: 10, edges: 0, clusters: 1, seed: 5 });
    const snapshot = dataset.graph.snapshot();
    const positions = new NodePositions();
    positions.build(snapshot.nodes.slice(0, 5));
    const moved: string[] = [];
    positions.update(snapshot.nodes, moved);
    expect(positions.size).toBe(10);
    expect(positions.indexOf(snapshot.nodes[9].id)).toBe(9);
    expect(moved).toHaveLength(0);
  });

  it("hits the node under the point and misses empty space", () => {
    const dataset = generateDataset({ nodes: 200, edges: 0, clusters: 4, seed: 31 });
    const snapshot = dataset.graph.snapshot();
    const positions = new NodePositions();
    positions.build(snapshot.nodes);
    const grid = new NodeHitGrid();
    grid.build(positions);
    expect(grid.isBuilt).toBe(true);

    for (const node of snapshot.nodes) {
      expect(grid.hitTest(node.x, node.y)).toBe(node.id);
    }
    // Far outside the graph must miss.
    const bounds = boundsOfNodes(snapshot.nodes);
    const outsideX = bounds.maxX + 10_000;
    expect(grid.hitTest(outsideX, bounds.maxY + 10_000)).toBeNull();
  });

  it("agrees with a brute-force scan on random query points", () => {
    const dataset = generateDataset({ nodes: 300, edges: 0, clusters: 5, seed: 99 });
    const snapshot = dataset.graph.snapshot();
    const positions = new NodePositions();
    positions.build(snapshot.nodes);
    const grid = new NodeHitGrid();
    grid.build(positions);

    const bounds = boundsOfNodes(snapshot.nodes);
    let seed = 12345;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 0x100000000;
    };
    for (let q = 0; q < 400; q++) {
      const x = bounds.minX + rand() * (bounds.maxX - bounds.minX);
      const y = bounds.minY + rand() * (bounds.maxY - bounds.minY);
      // Brute force: closest containing circle, ties broken by later slot.
      let best: number | null = null;
      let bestDistance = Infinity;
      for (const node of snapshot.nodes) {
        const d = (x - node.x) ** 2 + (y - node.y) ** 2;
        if (d <= node.radius ** 2 && d <= bestDistance) {
          bestDistance = d;
          best = node.id;
        }
      }
      expect(grid.hitTest(x, y)).toBe(best);
    }
  });

  it("returns null before the index is built", () => {
    const grid = new NodeHitGrid();
    expect(grid.hitTest(0, 0)).toBeNull();
    grid.clear();
    expect(grid.isBuilt).toBe(false);
  });
});

// ---------------------------------------------------------------------------
// Regions
// ---------------------------------------------------------------------------

describe("regions: contour to path data", () => {
  it("anchors at the centroid of the contour", () => {
    const anchor = regionAnchor([
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 10 },
      { x: 0, y: 10 },
    ]);
    expect(anchor.x).toBeCloseTo(5, 12);
    expect(anchor.y).toBeCloseTo(5, 12);
    expect(regionAnchor([])).toEqual({ x: 0, y: 0 });
  });

  it("emits a closed path relative to the anchor", () => {
    const contour = [
      { x: 10, y: 20 },
      { x: 30, y: 20 },
      { x: 30, y: 40 },
      { x: 10, y: 40 },
    ];
    const anchor = regionAnchor(contour);
    const d = polygonPathData(contour, anchor.x, anchor.y);
    expect(d.startsWith("M ")).toBe(true);
    expect(d.endsWith("Z")).toBe(true);
    expect(d).toContain("M -10 -10");
    expect(d).toContain("L 10 10");
  });

  it("rejects degenerate polygons and non-finite points", () => {
    expect(polygonPathData([{ x: 0, y: 0 }, { x: 1, y: 1 }], 0, 0)).toBe("");
    expect(
      polygonPathData([{ x: 0, y: 0 }, { x: Number.NaN, y: 1 }, { x: 2, y: 2 }], 0, 0),
    ).toBe("");
  });

  it("drops duplicate consecutive points instead of emitting zero-length segments", () => {
    const contour = [
      { x: 0, y: 0 },
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 10 },
    ];
    const d = polygonPathData(contour, 0, 0);
    expect((d.match(/L /g) ?? []).length).toBe(2);
  });

  it("builds separate visual and hard-boundary paths", () => {
    const region = makeRegion(3);
    const withHard = regionStyle(region, 0, DEFAULT_THEME, true);
    const withoutHard = regionStyle(region, 0, DEFAULT_THEME, false);
    expect(withHard.d).not.toBe("");
    expect(withHard.hardD).not.toBe("");
    expect(withoutHard.hardD).toBe("");
    expect(withHard.hardStroke).toBe(DEFAULT_THEME.hardBoundaryColor);
    expect(withHard.fill).toBe(DEFAULT_THEME.regionFill[0]);
    expect(withHard.stroke).toBe(DEFAULT_THEME.regionStroke[0]);
    expect(withHard.fillOpacity).toBe(DEFAULT_THEME.regionFillOpacity);
  });

  it("cycles palettes by region index", () => {
    const a = regionColors(1, 0, DEFAULT_THEME);
    const b = regionColors(2, 1, DEFAULT_THEME);
    expect(a.fill).toBe(DEFAULT_THEME.regionFill[0]);
    expect(b.fill).toBe(DEFAULT_THEME.regionFill[1]);
    const wrapped = regionColors(3, DEFAULT_THEME.regionFill.length, DEFAULT_THEME);
    expect(wrapped.fill).toBe(DEFAULT_THEME.regionFill[0]);
  });

  it("skips regions whose contour cannot be filled", () => {
    const good = makeRegion(1);
    const degenerate: RegionGeometry = {
      ...makeRegion(2),
      visualContour: [],
      hardBoundary: [{ x: 0, y: 0 }],
    };
    expect(isRenderableRegion(good)).toBe(true);
    expect(isRenderableRegion(degenerate)).toBe(false);
    const data = toRegionData([good, degenerate], DEFAULT_THEME, false);
    expect(data).toHaveLength(1);
    expect(data[0].id).toBe("r1");
    expect(data[0].type).toBe("pg-region");
  });

  it("fingerprints geometry so unchanged regions skip re-upload", () => {
    const region = makeRegion(9, 4);
    expect(regionFingerprint(region)).toBe("9:4:0");
    expect(regionFingerprint({ ...region, version: 5 })).not.toBe(regionFingerprint(region));
    expect(regionFingerprint({ ...region, visualClamped: true })).toBe("9:4:1");
  });

  it("computes contour bounds", () => {
    const bounds = contourBounds([
      { x: -5, y: 3 },
      { x: 100, y: -20 },
    ]);
    expect(bounds).toEqual({ minX: -5, minY: -20, maxX: 100, maxY: 3 });
    expect(contourBounds([])).toEqual({ minX: 0, minY: 0, maxX: 0, maxY: 0 });
  });

  it("produces paths for every region of a synthetic frame", () => {
    const regions = [makeRegion(1), makeRegion(2), makeRegion(3)];
    const data = toRegionData(regions, DEFAULT_THEME, true);
    expect(data).toHaveLength(3);
    for (const region of data) {
      expect(region.style.d).toContain("Z");
      expect(region.style.x).toBeCloseTo(50, 10);
      expect(region.style.y).toBeCloseTo(40, 10);
    }
  });
});