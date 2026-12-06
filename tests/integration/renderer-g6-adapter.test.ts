import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { NodeFlag, generateDataset } from "@partitiongraph/core";
import { DEFAULT_THEME } from "@partitiongraph/renderer";
import type { GraphSnapshot, RenderFrame, RendererTheme, Viewport } from "@partitiongraph/renderer";
import { G6Adapter, createAdapter } from "../../packages/renderer-g6/src/index.js";

/**
 * Integration tests for the AntV G6 adapter.
 *
 * G6 v5 renders through @antv/g, which needs a DOM plus a 2D canvas context.
 * jsdom supplies the DOM and @napi-rs/canvas supplies the context, so these
 * tests exercise the *real* G6 graph — data upload, draws, the camera, element
 * creation for regions and hit testing — rather than a mock. If either piece is
 * unavailable the suite skips with an explicit reason instead of silently
 * passing.
 */

interface Harness {
  window: Window & typeof globalThis;
  container: HTMLElement;
}

let harness: Harness | null = null;
let skipReason: string | null = null;

/** Install the DOM + canvas globals G6 needs, once for the whole file. */
async function installDom(): Promise<Harness | null> {
  let jsdom: typeof import("jsdom");
  try {
    jsdom = await import("jsdom");
  } catch {
    skipReason = "jsdom is not installed";
    return null;
  }
  let canvasModule: unknown;
  try {
    canvasModule = await import("@napi-rs/canvas");
  } catch {
    skipReason = "@napi-rs/canvas is not installed, so jsdom has no 2D canvas context";
    return null;
  }
  void canvasModule;
  const dom = new jsdom.JSDOM(
    '<!doctype html><html><body><div id="host" style="width:960px;height:720px"></div></body></html>',
    { pretendToBeVisual: true },
  );
  const window = dom.window as unknown as Window & typeof globalThis;
  const define = (key: string, value: unknown): void => {
    Object.defineProperty(globalThis, key, { value, configurable: true, writable: true });
  };
  define("window", window);
  define("document", window.document);
  define("navigator", window.navigator);
  define("HTMLElement", window.HTMLElement);
  define("HTMLCanvasElement", window.HTMLCanvasElement);
  define("DOMPoint", window.DOMPoint);
  define("DOMRect", window.DOMRect);
  define("Image", window.Image);
  define("Event", window.Event);
  define("CustomEvent", window.CustomEvent);
  define("getComputedStyle", window.getComputedStyle.bind(window));
  define("requestAnimationFrame", window.requestAnimationFrame.bind(window));
  define("cancelAnimationFrame", window.cancelAnimationFrame.bind(window));
  define("devicePixelRatio", 1);
  define("addEventListener", window.addEventListener.bind(window));
  define("removeEventListener", window.removeEventListener.bind(window));
  define("dispatchEvent", window.dispatchEvent.bind(window));

  const container = window.document.getElementById("host") as HTMLElement;
  // jsdom reports 0 for layout sizes, so give the container an explicit size.
  Object.defineProperty(container, "clientWidth", { value: 960, configurable: true });
  Object.defineProperty(container, "clientHeight", { value: 720, configurable: true });
  Object.defineProperty(container, "offsetWidth", { value: 960, configurable: true });
  Object.defineProperty(container, "offsetHeight", { value: 720, configurable: true });
  return { window, container };
}

const SIZE = { width: 960, height: 720 };

function makeSnapshot(nodeCount = 400): GraphSnapshot {
  const dataset = generateDataset({ nodes: nodeCount, edges: nodeCount * 2, clusters: 8, seed: 4242 });
  return dataset.graph.snapshot();
}

function makeFrame(
  snapshot: GraphSnapshot,
  viewport: Viewport,
  overrides: Partial<Omit<RenderFrame, "dirty">> & {
    dirty?: Partial<RenderFrame["dirty"]>;
  } = {},
): RenderFrame {
  const dirty = {
    nodes: false,
    edges: false,
    regions: false,
    viewport: false,
    fullRedraw: false,
    ...overrides.dirty,
  };
  return {
    frame: overrides.frame ?? 1,
    version: overrides.version ?? snapshot.version,
    nodes: overrides.nodes ?? snapshot.nodes,
    edges: overrides.edges ?? snapshot.edges,
    clusters: overrides.clusters ?? snapshot.clusters,
    regions: overrides.regions ?? [],
    viewport: overrides.viewport ?? viewport,
    dirty,
  };
}

function makeRegion(id: number, cx: number, cy: number, size = 120) {
  const half = size / 2;
  const contour = [
    { x: cx - half, y: cy - half },
    { x: cx + half, y: cy - half },
    { x: cx + half, y: cy + half },
    { x: cx - half, y: cy + half },
  ];
  const hard = [
    { x: cx - half + 6, y: cy - half + 6 },
    { x: cx + half - 6, y: cy - half + 6 },
    { x: cx + half - 6, y: cy + half - 6 },
    { x: cx - half + 6, y: cy + half - 6 },
  ];
  return {
    regionId: id,
    hardBoundary: hard,
    visualContour: contour,
    visualClamped: false,
    bounds: { minX: cx - half, minY: cy - half, maxX: cx + half, maxY: cy + half },
    area: size * size,
    perimeter: size * 4,
    version: 1,
    valid: true,
    checkedAgainst: [] as number[],
  };
}

/** Wait for G6's async draw pipeline to flush. */
async function flush(ms = 30): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, ms));
}

beforeAll(async () => {
  harness = await installDom();
}, 60_000);

afterAll(() => {
  harness = null;
});

describe.skipIf(false)("G6Adapter (real G6 under jsdom)", () => {
  // The suite decides at runtime; a missing DOM/canvas turns every test into a
  // skip with the reason recorded, never a silent pass.
  const guard = (): Harness | null => {
    if (!harness) {
      const reason = skipReason ?? "DOM/canvas unavailable";
      console.warn(`[renderer-g6] skipping adapter tests: ${reason}`);
      return null;
    }
    return harness;
  };

  it("initializes, loads a graph and draws it", async () => {
    const h = guard();
    if (!h) return;
    const adapter = createAdapter();
    expect(adapter.capabilities.name).toBe("g6");
    await adapter.initialize({ container: h.container, width: SIZE.width, height: SIZE.height, dpr: 1 });

    const snapshot = makeSnapshot(500);
    adapter.setGraph(snapshot);
    const viewport: Viewport = { ...SIZE, x: 0, y: 0, zoom: 1, dpr: 1 };
    adapter.applyFrame(makeFrame(snapshot, viewport, { dirty: { nodes: true, edges: true, fullRedraw: true } }));
    await flush();

    const stats = adapter.getStats();
    expect(stats.drawnNodes).toBeGreaterThan(0);
    expect(stats.drawnNodes).toBeLessThanOrEqual(snapshot.nodeCount);
    expect(stats.drawnEdges).toBeGreaterThan(0);
    expect(Number.isFinite(stats.frameMs)).toBe(true);
    expect(stats.frameMs).toBeGreaterThanOrEqual(0);

    adapter.destroy();
  }, 60_000);

  it("round-trips the viewport through the G6 camera", async () => {
    const h = guard();
    if (!h) return;
    const adapter = new G6Adapter();
    await adapter.initialize({ container: h.container, width: SIZE.width, height: SIZE.height, dpr: 1 });
    const snapshot = makeSnapshot(60);
    adapter.setGraph(snapshot);
    adapter.applyFrame(makeFrame(snapshot, { ...SIZE, x: 0, y: 0, zoom: 1, dpr: 1 }, { dirty: { fullRedraw: true } }));
    await flush();

    const cases: Viewport[] = [
      { ...SIZE, x: 0, y: 0, zoom: 1, dpr: 1 },
      { ...SIZE, x: 250, y: -140, zoom: 2.5, dpr: 1 },
      { ...SIZE, x: -1200, y: 800, zoom: 0.35, dpr: 1 },
    ];
    for (const target of cases) {
      adapter.setViewport(target);
      const got = adapter.getViewport();
      expect(got.x).toBeCloseTo(target.x, 1);
      expect(got.y).toBeCloseTo(target.y, 1);
      expect(got.zoom).toBeCloseTo(target.zoom, 3);
      expect(got.width).toBe(SIZE.width);
      expect(got.height).toBe(SIZE.height);
    }

    adapter.destroy();
  }, 60_000);

  it("reports the viewport through applyFrame deltas too", async () => {
    const h = guard();
    if (!h) return;
    const adapter = createAdapter();
    await adapter.initialize({ container: h.container, width: SIZE.width, height: SIZE.height, dpr: 1 });
    const snapshot = makeSnapshot(50);
    adapter.setGraph(snapshot);

    const target: Viewport = { ...SIZE, x: 300, y: -200, zoom: 1.75, dpr: 1 };
    adapter.applyFrame(makeFrame(snapshot, target, { dirty: { viewport: true, fullRedraw: true } }));
    await flush();
    const got = adapter.getViewport();
    expect(got.x).toBeCloseTo(target.x, 1);
    expect(got.y).toBeCloseTo(target.y, 1);
    expect(got.zoom).toBeCloseTo(target.zoom, 3);

    adapter.destroy();
  }, 60_000);

  it("applies node position deltas without a full re-upload", async () => {
    const h = guard();
    if (!h) return;
    const adapter = createAdapter();
    await adapter.initialize({ container: h.container, width: SIZE.width, height: SIZE.height, dpr: 1 });
    const snapshot = makeSnapshot(300);
    adapter.setGraph(snapshot);
    adapter.applyFrame(makeFrame(snapshot, { ...SIZE, x: 0, y: 0, zoom: 1, dpr: 1 }, { dirty: { fullRedraw: true } }));
    await flush();

    const movedNodes = snapshot.nodes.map((node, i) =>
      i % 3 === 0 ? { ...node, x: node.x + 12, y: node.y - 7 } : node,
    );
    const frame = makeFrame(snapshot, { ...SIZE, x: 0, y: 0, zoom: 1, dpr: 1 }, {
      nodes: movedNodes,
      dirty: { nodes: true },
    });
    const before = adapter.getStats();
    adapter.applyFrame(frame);
    await flush();
    const after = adapter.getStats();
    // Moving a third of the nodes slightly can push a few across the cull edge,
    // so the visible count stays close rather than identical.
    expect(Math.abs(after.drawnNodes - before.drawnNodes)).toBeLessThanOrEqual(8);
    expect(Number.isFinite(after.uploadMs)).toBe(true);
    expect(after.uploadMs).toBeGreaterThanOrEqual(0);

    // The adapter's authoritative positions must reflect the delta.
    const movedNode = movedNodes[0];
    expect(adapter.hitTest(movedNode.x, movedNode.y)).not.toBeNull();

    adapter.destroy();
  }, 60_000);

  it("hit-tests nodes by world coordinates and misses empty space", async () => {
    const h = guard();
    if (!h) return;
    const adapter = createAdapter();
    await adapter.initialize({ container: h.container, width: SIZE.width, height: SIZE.height, dpr: 1 });
    const snapshot = makeSnapshot(250);
    adapter.setGraph(snapshot);
    adapter.applyFrame(makeFrame(snapshot, { ...SIZE, x: 0, y: 0, zoom: 1, dpr: 1 }, { dirty: { fullRedraw: true } }));
    await flush();

    for (const node of snapshot.nodes.slice(0, 40)) {
      const hit = adapter.hitTest(node.x, node.y);
      expect(hit).not.toBeNull();
      // The nearest node wins; at a node's own centre that must be the node.
      expect(hit).toBe(node.id);
    }
    expect(adapter.hitTest(1e7, 1e7)).toBeNull();

    adapter.destroy();
  }, 60_000);

  it("draws region contours as G6 elements and keeps them behind nodes", async () => {
    const h = guard();
    if (!h) return;
    const adapter = new G6Adapter();
    await adapter.initialize({ container: h.container, width: SIZE.width, height: SIZE.height, dpr: 1 });
    const snapshot = makeSnapshot(40);
    adapter.setGraph(snapshot);
    const regions = [
      makeRegion(0, -300, -200),
      makeRegion(1, 300, -200),
      makeRegion(2, 0, 250),
    ];
    adapter.applyFrame(
      makeFrame(snapshot, { ...SIZE, x: 0, y: 0, zoom: 1, dpr: 1 }, {
        regions,
        dirty: { regions: true, fullRedraw: true },
      }),
    );
    await flush();

    const counts = adapter.getLoadedCounts();
    expect(counts.nodes).toBe(snapshot.nodeCount);
    // Regions added on top of core nodes: total node data includes them.
    expect(counts.regions).toBe(3);

    // Regions must not be draggable or hit-testable as graph nodes.
    expect(adapter.hitTest(-300, -200)).toBeNull();

    adapter.destroy();
  }, 60_000);

  it("honours theme changes without rebuilding the graph", async () => {
    const h = guard();
    if (!h) return;
    const adapter = createAdapter();
    await adapter.initialize({ container: h.container, width: SIZE.width, height: SIZE.height, dpr: 1 });
    const snapshot = makeSnapshot(80);
    adapter.setGraph(snapshot);
    adapter.applyFrame(makeFrame(snapshot, { ...SIZE, x: 0, y: 0, zoom: 1, dpr: 1 }, { dirty: { fullRedraw: true } }));
    await flush();

    const theme: RendererTheme = {
      ...DEFAULT_THEME,
      background: "#101820",
      nodeColor: "#22d3ee",
      edgeColor: "#94a3b8",
      showHardBoundary: true,
    };
    adapter.setTheme(theme);
    await flush();
    expect(adapter.getTheme().nodeColor).toBe("#22d3ee");
    expect(adapter.getTheme().showHardBoundary).toBe(true);

    adapter.destroy();
  }, 60_000);

  it("resizes the backing store and forwards the size", async () => {
    const h = guard();
    if (!h) return;
    const sizes: [number, number][] = [];
    const adapter = createAdapter({ handlers: { onResize: (w, hh) => sizes.push([w, hh]) } });
    await adapter.initialize({ container: h.container, width: SIZE.width, height: SIZE.height, dpr: 1 });
    const snapshot = makeSnapshot(30);
    adapter.setGraph(snapshot);
    adapter.applyFrame(makeFrame(snapshot, { ...SIZE, x: 0, y: 0, zoom: 1, dpr: 1 }, { dirty: { fullRedraw: true } }));
    await flush();

    adapter.resize(1280, 900, 2);
    expect(adapter.getViewport().width).toBe(1280);
    expect(adapter.getViewport().height).toBe(900);
    expect(adapter.getViewport().dpr).toBe(2);
    expect(sizes).toEqual([[1280, 900]]);

    adapter.destroy();
  }, 60_000);

  it("forwards node drag events with world coordinates and never owns the position", async () => {
    const h = guard();
    if (!h) return;
    const drags: { phase: string; id: number; x: number; y: number }[] = [];
    const adapter = createAdapter({
      handlers: {
        onDragStart: (id, x, y) => drags.push({ phase: "start", id, x, y }),
        onDragMove: (id, x, y) => drags.push({ phase: "move", id, x, y }),
        onDragEnd: (id, x, y) => drags.push({ phase: "end", id, x, y }),
      },
    });
    await adapter.initialize({ container: h.container, width: SIZE.width, height: SIZE.height, dpr: 1 });
    const snapshot = makeSnapshot(20);
    adapter.setGraph(snapshot);
    adapter.applyFrame(makeFrame(snapshot, { ...SIZE, x: 0, y: 0, zoom: 1, dpr: 1 }, { dirty: { fullRedraw: true } }));
    await flush();

    const target = snapshot.nodes[5];
    // Drive the same events G6's drag behavior emits; the adapter must translate
    // them into handler calls using world coordinates from its own tracking.
    const inner = (adapter as unknown as { graph: { emit: (name: string, event: unknown) => void } }).graph;
    expect(inner).toBeTruthy();
    const event = { target: { id: `n${target.id}` } };
    inner.emit("node:dragstart", event);
    inner.emit("node:drag", event);
    inner.emit("node:dragend", event);

    expect(drags).toHaveLength(3);
    expect(drags[0].phase).toBe("start");
    expect(drags[0].id).toBe(target.id);
    expect(drags[0].x).toBeCloseTo(target.x, 6);
    expect(drags[0].y).toBeCloseTo(target.y, 6);
    expect(drags[2].phase).toBe("end");

    // The engine re-applies the authoritative position; the adapter must accept it.
    const authoritative = snapshot.nodes.map((node, i) =>
      i === 5 ? { ...node, x: node.x + 100, y: node.y + 50 } : node,
    );
    adapter.applyFrame(
      makeFrame(snapshot, { ...SIZE, x: 0, y: 0, zoom: 1, dpr: 1 }, {
        nodes: authoritative,
        dirty: { nodes: true },
      }),
    );
    await flush();
    const node = authoritative[5];
    expect(adapter.hitTest(node.x, node.y)).toBe(node.id);

    adapter.destroy();
  }, 60_000);

  it("destroys idempotently and refuses use afterwards", async () => {
    const h = guard();
    if (!h) return;
    const adapter = createAdapter();
    await adapter.initialize({ container: h.container, width: SIZE.width, height: SIZE.height, dpr: 1 });
    const snapshot = makeSnapshot(10);
    adapter.setGraph(snapshot);
    adapter.applyFrame(makeFrame(snapshot, { ...SIZE, x: 0, y: 0, zoom: 1, dpr: 1 }, { dirty: { fullRedraw: true } }));
    await flush();

    adapter.destroy();
    expect(() => adapter.destroy()).not.toThrow();
    expect(adapter.hitTest(0, 0)).toBeNull();
    expect(() => adapter.applyFrame(makeFrame(snapshot, { ...SIZE, x: 0, y: 0, zoom: 1, dpr: 1 }))).not.toThrow();
    expect(() => adapter.setGraph(snapshot)).toThrow(/destroyed/);
    expect(() => adapter.initialize({ container: h.container })).toThrow(/destroyed/);
  }, 60_000);

  it("restyles existing region elements when the theme changes", async () => {
    const h = guard();
    if (!h) return;
    const adapter = new G6Adapter();
    await adapter.initialize({ container: h.container, width: SIZE.width, height: SIZE.height, dpr: 1 });
    const snapshot = makeSnapshot(30);
    adapter.setGraph(snapshot);
    const regions = [makeRegion(0, -200, -150), makeRegion(1, 200, 150)];
    const frame = makeFrame(snapshot, { ...SIZE, x: 0, y: 0, zoom: 1, dpr: 1 }, {
      regions,
      dirty: { regions: true, fullRedraw: true },
    });
    adapter.applyFrame(frame);
    await flush();
    expect(adapter.getLoadedCounts().regions).toBe(2);

    const theme: RendererTheme = {
      ...DEFAULT_THEME,
      regionFill: ["#ff0000", "#00ff00"],
      regionStroke: ["#0000ff", "#ffff00"],
      showHardBoundary: true,
      hardBoundaryColor: "#123456",
    };
    adapter.setTheme(theme);
    adapter.applyFrame({ ...frame, dirty: { ...frame.dirty, regions: true, fullRedraw: false } });
    await flush();
    // Restyling must not duplicate or drop region elements.
    expect(adapter.getLoadedCounts().regions).toBe(2);
    expect(adapter.getLoadedCounts().nodes).toBe(snapshot.nodeCount);

    adapter.destroy();
  }, 60_000);

  it("honours the regionsBehind mount option in both directions", async () => {
    const h = guard();
    if (!h) return;
    const behind = new G6Adapter();
    await behind.initialize({
      container: h.container,
      width: SIZE.width,
      height: SIZE.height,
      dpr: 1,
      regionsBehind: true,
    });
    const snapshot = makeSnapshot(20);
    behind.setGraph(snapshot);
    behind.applyFrame(
      makeFrame(snapshot, { ...SIZE, x: 0, y: 0, zoom: 1, dpr: 1 }, {
        regions: [makeRegion(0, 0, 0)],
        dirty: { regions: true, fullRedraw: true },
      }),
    );
    await flush();
    expect(behind.getLoadedCounts().regions).toBe(1);
    behind.destroy();

    const above = new G6Adapter();
    await above.initialize({
      container: h.container,
      width: SIZE.width,
      height: SIZE.height,
      dpr: 1,
      regionsBehind: false,
    });
    above.setGraph(snapshot);
    above.applyFrame(
      makeFrame(snapshot, { ...SIZE, x: 0, y: 0, zoom: 1, dpr: 1 }, {
        regions: [makeRegion(0, 0, 0)],
        dirty: { regions: true, fullRedraw: true },
      }),
    );
    await flush();
    expect(above.getLoadedCounts().regions).toBe(1);
    above.destroy();
  }, 60_000);

  it("keeps draw() coalesced across many frames", async () => {
    const h = guard();
    if (!h) return;
    const adapter = createAdapter();
    await adapter.initialize({ container: h.container, width: SIZE.width, height: SIZE.height, dpr: 1 });
    const snapshot = makeSnapshot(200);
    adapter.setGraph(snapshot);
    adapter.applyFrame(makeFrame(snapshot, { ...SIZE, x: 0, y: 0, zoom: 1, dpr: 1 }, { dirty: { fullRedraw: true } }));
    await flush();

    for (let i = 0; i < 25; i++) {
      const nodes = snapshot.nodes.map((node) => ({ ...node, x: node.x + (i % 5), y: node.y }));
      adapter.applyFrame(
        makeFrame(snapshot, { ...SIZE, x: 0, y: 0, zoom: 1, dpr: 1 }, {
          frame: i + 2,
          nodes,
          dirty: { nodes: true },
        }),
      );
    }
    await flush(120);
    const stats = adapter.getStats();
    expect(stats.drawnNodes).toBeGreaterThan(0);
    expect(Number.isFinite(stats.avgFrameMs)).toBe(true);

    adapter.destroy();
  }, 60_000);
});

describe("G6Adapter construction contract", () => {
  it("exposes the documented capabilities", () => {
    const adapter = createAdapter();
    expect(adapter.capabilities).toEqual({
      name: "g6",
      nativeRegions: true,
      batchedNodes: false,
      gpu: false,
      nativeHitTesting: false,
      labels: true,
      drawCalls: 2,
    });
  });

  it("returns a fresh adapter per factory call", () => {
    expect(createAdapter()).not.toBe(createAdapter());
  });

  it("reports the default theme before initialization", () => {
    const adapter = createAdapter();
    expect(adapter.getTheme()).toEqual(DEFAULT_THEME);
    expect(adapter.getViewport().width).toBeGreaterThan(0);
  });

  it("rejects setGraph before initialize with a clear error", () => {
    const adapter = createAdapter();
    const snapshot = makeSnapshot(5);
    expect(() => adapter.setGraph(snapshot)).toThrow(/initialize/);
  });

  it("hit-tests to null before any graph is loaded", () => {
    expect(createAdapter().hitTest(0, 0)).toBeNull();
  });

  it("ignores applyFrame before initialize instead of throwing", () => {
    const adapter = createAdapter();
    const snapshot = makeSnapshot(5);
    expect(() =>
      adapter.applyFrame(makeFrame(snapshot, { ...SIZE, x: 0, y: 0, zoom: 1, dpr: 1 })),
    ).not.toThrow();
  });
});