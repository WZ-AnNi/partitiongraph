/**
 * Browser-side harness for the Pixi adapter integration tests.
 *
 * This module is **bundled and executed inside headless Chrome**; it is never
 * imported by Node. It imports the real adapter plus core/renderer and exposes a
 * small flat API on \`globalThis.__PIXI_HARNESS__\`.
 *
 * ## Division of labour
 *
 * Scenario *execution* lives here (it needs the DOM and a GPU); all *assertions*
 * live in \`renderer-pixi-gpu.test.ts\`. Each scenario returns plain JSON so the test
 * can assert on it without any bundler-specific plumbing, and the browser-side
 * surface stays explicit and readable.
 */
import {
  DEFAULT_THEME,
  type FrameDirtyFlags,
  type RenderFrame,
  type RendererTheme,
} from "@partitiongraph/renderer";
import { generateDataset, fittingViewport, type GraphSnapshot, type RegionGeometry, type Viewport } from "@partitiongraph/core"
import { screenToWorld, worldToScreen } from "@partitiongraph/core/internal";
import { PixiAdapter, createAdapter } from "../../packages/renderer-pixi/src/index.js";

const dataset = generateDataset({ nodes: 400, edges: 900, clusters: 8, seed: 42 });
const graph: GraphSnapshot = dataset.graph.snapshot();
const fit = fittingViewport(dataset.graph.computeBounds(), 640, 480);
const baseViewport: Viewport = { ...fit, width: 640, height: 480, dpr: 1 };

/** Build a complete, full-redraw frame for a snapshot. */
function makeFrame(
  snapshot: GraphSnapshot,
  viewport: Viewport,
  dirty: Partial<FrameDirtyFlags> = {}
): RenderFrame {
  return {
    frame: 1,
    version: snapshot.version,
    nodes: snapshot.nodes,
    edges: snapshot.edges,
    clusters: snapshot.clusters,
    regions: [],
    viewport,
    dirty: {
      nodes: true,
      edges: true,
      regions: true,
      viewport: true,
      fullRedraw: true,
      ...dirty,
    },
  };
}

/** Deterministic square regions on a grid, as a 500-region dataset would look. */
function makeRegions(count: number): RegionGeometry[] {
  const out: RegionGeometry[] = [];
  const cols = Math.ceil(Math.sqrt(count));
  const step = 120;
  for (let i = 0; i < count; i++) {
    const cx = (i % cols) * step;
    const cy = Math.floor(i / cols) * step;
    out.push({
      regionId: i,
      hardBoundary: [
        { x: cx, y: cy },
        { x: cx + step - 10, y: cy },
        { x: cx + step - 10, y: cy + step - 10 },
        { x: cx, y: cy + step - 10 },
      ],
      visualContour: [
        { x: cx + 4, y: cy + 4 },
        { x: cx + step - 14, y: cy + 4 },
        { x: cx + step - 14, y: cy + step - 14 },
        { x: cx + 4, y: cy + step - 14 },
      ],
      visualClamped: false,
      bounds: { minX: cx, minY: cy, maxX: cx + step, maxY: cy + step },
      area: (step - 10) * (step - 10),
      perimeter: 4 * (step - 10),
      version: 1,
      valid: true,
      checkedAgainst: [],
    });
  }
  return out;
}

/** Mount an adapter on a fresh host element. */
async function mount(
  width: number,
  height: number,
  dpr: number,
  theme?: RendererTheme,
  handlers?: Record<string, (...args: never[]) => void>
): Promise<{ adapter: PixiAdapter; host: HTMLDivElement }> {
  const adapter = new PixiAdapter();
  const host = document.createElement("div");
  host.style.width = width + "px";
  host.style.height = height + "px";
  document.body.appendChild(host);
  await adapter.initialize({ container: host, width, height, dpr, theme, handlers });
  return { adapter, host };
}

/** Dispatch a wheel event at a canvas-relative point. */
function wheel(canvas: HTMLCanvasElement, x: number, y: number, deltaY: number): void {
  const rect = canvas.getBoundingClientRect();
  canvas.dispatchEvent(
    new WheelEvent("wheel", {
      deltaY,
      clientX: rect.left + x,
      clientY: rect.top + y,
      bubbles: true,
      cancelable: true,
    })
  );
}

/** Dispatch a pointer gesture (down/move/up) in canvas-relative CSS pixels. */
function drag(
  canvas: HTMLCanvasElement,
  points: Array<[number, number]>,
  pointerId: number
): void {
  const rect = canvas.getBoundingClientRect();
  const first = points[0];
  canvas.dispatchEvent(
    new PointerEvent("pointerdown", {
      clientX: rect.left + first[0],
      clientY: rect.top + first[1],
      pointerId,
      bubbles: true,
    })
  );
  for (let i = 1; i < points.length; i++) {
    canvas.dispatchEvent(
      new PointerEvent("pointermove", {
        clientX: rect.left + points[i][0],
        clientY: rect.top + points[i][1],
        pointerId,
        bubbles: true,
      })
    );
  }
  const last = points[points.length - 1];
  canvas.dispatchEvent(
    new PointerEvent("pointerup", {
      clientX: rect.left + last[0],
      clientY: rect.top + last[1],
      pointerId,
      bubbles: true,
    })
  );
}

export const harness = {
  graph,
  baseViewport,
  makeFrame,
  makeRegions,

  /** Stats + capabilities after one full frame. */
  async statsScenario() {
    const { adapter, host } = await mount(640, 480, 1);
    adapter.setGraph(graph);
    adapter.applyFrame(makeFrame(graph, baseViewport));
    adapter.renderNow();
    const stats = adapter.getStats();
    const caps = adapter.capabilities;
    host.remove();
    adapter.destroy();
    return {
      capabilities: { ...caps },
      drawnNodes: stats.drawnNodes,
      drawnEdges: stats.drawnEdges,
      frameMs: stats.frameMs,
      avgFrameMs: stats.avgFrameMs,
      uploadMs: stats.uploadMs,
      drawCalls: stats.drawCalls,
    };
  },

  /** Viewport round-trip. */
  async viewportScenario() {
    const { adapter, host } = await mount(500, 400, 1);
    const target: Viewport = { x: 123.5, y: -45.25, zoom: 2.75, width: 500, height: 400, dpr: 1 };
    adapter.setViewport(target);
    const first = { ...adapter.getViewport() };
    adapter.setViewport(target);
    const second = { ...adapter.getViewport() };
    host.remove();
    adapter.destroy();
    return { first, second };
  },

  /** Compare the applied stage transform against worldToScreen. */
  async stageTransformScenario() {
    const { adapter, host } = await mount(640, 480, 2);
    const vp: Viewport = { x: -37.5, y: 82.25, zoom: 1.75, width: 640, height: 480, dpr: 2 };
    adapter.setViewport(vp);
    const t = adapter.stageTransform();
    let worstError = 0;
    let points = 0;
    if (t) {
      for (let i = 0; i < 40; i++) {
        const wx = i * 31.25 - 500;
        const wy = i * -17.5 + 250;
        const expected = worldToScreen(vp, wx, wy);
        worstError = Math.max(
          worstError,
          Math.abs(wx * t.scaleX + t.x - expected.x),
          Math.abs(wy * t.scaleY + t.y - expected.y)
        );
        points++;
      }
    }
    host.remove();
    adapter.destroy();
    return { worstError, points, transform: t };
  },

  /** Hit-test every sampled node centre plus empty space. */
  async hitTestScenario() {
    const { adapter, host } = await mount(640, 480, 1);
    adapter.setGraph(graph);
    adapter.applyFrame(makeFrame(graph, baseViewport));
    let checked = 0;
    let mismatches = 0;
    let insideRadiusHits = 0;
    for (let i = 0; i < graph.nodes.length; i += 29) {
      const node = graph.nodes[i];
      const hit = adapter.hitTest(node.x, node.y);
      checked++;
      if (hit !== node.id) mismatches++;
      if (hit !== null) insideRadiusHits++;
    }
    const farHit = adapter.hitTest(1e7, -1e7);
    const midHit = adapter.hitTest(graph.nodes[10].x, graph.nodes[10].y);
    host.remove();
    adapter.destroy();
    return { checked, mismatches, insideRadiusHits, farHit, midHit };
  },

  /** Resize the backing store and report the resulting sizes. */
  async resizeScenario() {
    const { adapter, host } = await mount(640, 480, 1);
    adapter.resize(800, 600, 2);
    const canvas = adapter.canvasElement();
    const vp = adapter.getViewport();
    const out = {
      canvasWidth: canvas ? canvas.width : -1,
      canvasHeight: canvas ? canvas.height : -1,
      cssWidth: canvas ? parseInt(canvas.style.width, 10) : -1,
      cssHeight: canvas ? parseInt(canvas.style.height, 10) : -1,
      viewportWidth: vp.width,
      viewportHeight: vp.height,
      viewportDpr: vp.dpr ?? 1,
    };
    host.remove();
    adapter.destroy();
    return out;
  },

  /** Destroy twice and observe the DOM. */
  async destroyScenario() {
    const { adapter, host } = await mount(320, 240, 1);
    const canvasBefore = host.querySelectorAll("canvas").length;
    adapter.destroy();
    let secondDestroyThrew = false;
    try {
      adapter.destroy();
    } catch {
      secondDestroyThrew = true;
    }
    const canvasAfter = host.querySelectorAll("canvas").length;
    host.remove();
    return { canvasBefore, canvasAfter, secondDestroyThrew };
  },

  /** Build 500 regions, then re-apply an unchanged payload. */
  async regionScenario() {
    const { adapter, host } = await mount(640, 480, 1);
    adapter.setGraph(graph);
    const regions = makeRegions(500);
    const frame = makeFrame(graph, baseViewport);
    adapter.applyFrame({ ...frame, regions });
    adapter.renderNow();
    const first = adapter.regionStats();
    adapter.applyFrame({
      ...frame,
      frame: 2,
      regions,
      dirty: { nodes: false, edges: false, regions: false, viewport: false, fullRedraw: false },
    });
    const second = adapter.regionStats();
    host.remove();
    adapter.destroy();
    return { first, second };
  },

  /** Wheel zoom at the cursor, then a background drag to pan. */
  async cameraGestureScenario() {
    let userSources = 0;
    const handlers = {
      onViewportChange: (_viewport: Viewport, source: string) => {
        if (source === "user") userSources++;
      },
    };
    const { adapter, host } = await mount(640, 480, 1, DEFAULT_THEME, handlers);
    adapter.setGraph(graph);
    adapter.applyFrame(makeFrame(graph, baseViewport));
    const canvas = adapter.canvasElement();
    if (!canvas) throw new Error("no canvas");
    const before = { ...adapter.getViewport() };
    const anchorX = 200;
    const anchorY = 150;
    const worldBefore = screenToWorld(before, anchorX, anchorY);
    wheel(canvas, anchorX, anchorY, -240);
    const after = { ...adapter.getViewport() };
    const worldAfter = screenToWorld(after, anchorX, anchorY);

    drag(canvas, [[20, 400], [90, 400]], 3);
    const panned = { ...adapter.getViewport() };
    const statsBefore = adapter.getStats();
    adapter.applyFrame(makeFrame(graph, panned, { nodes: true, edges: true }));
    const statsAfter = adapter.getStats();
    host.remove();
    adapter.destroy();
    return {
      zoomBefore: before.zoom,
      zoomAfter: after.zoom,
      anchorDrift: Math.hypot(worldAfter.x - worldBefore.x, worldAfter.y - worldBefore.y),
      panDelta: Math.abs(panned.x - after.x),
      userSources,
      drawnNodesAfterPan: statsAfter.drawnNodes,
      drawnNodesBeforePan: statsBefore.drawnNodes,
    };
  },

  /** Drag a node: assert world-coordinate intent and that core is untouched. */
  async dragScenario() {
    const calls = {
      start: null as null | { id: number; x: number; y: number },
      moves: 0,
      end: null as null | { id: number; x: number; y: number },
      click: null as null | number,
    };
    const handlers = {
      onDragStart: (id: number, x: number, y: number) => {
        calls.start = { id, x, y };
      },
      onDragMove: () => {
        calls.moves++;
      },
      onDragEnd: (id: number, x: number, y: number) => {
        calls.end = { id, x, y };
      },
      onNodeClick: (id: number | null) => {
        calls.click = id;
      },
    };
    const { adapter, host } = await mount(640, 480, 1, DEFAULT_THEME, handlers);
    adapter.setGraph(graph);
    adapter.applyFrame(makeFrame(graph, baseViewport));
    const canvas = adapter.canvasElement();
    if (!canvas) throw new Error("no canvas");
    const target = graph.nodes[25];
    const beforeX = target.x;
    const beforeY = target.y;
    const screen = worldToScreen(baseViewport, target.x, target.y);

    drag(canvas, [[screen.x, screen.y], [screen.x + 40, screen.y + 25]], 7);

    // A click on empty space, to confirm click reporting is separate from dragging.
    drag(canvas, [[2, 470]], 9);

    const node = graph.nodes[25];
    const out = {
      startId: calls.start ? calls.start.id : null,
      startWorld: calls.start ? { x: calls.start.x, y: calls.start.y } : null,
      endWorld: calls.end ? { x: calls.end.x, y: calls.end.y } : null,
      moveCount: calls.moves,
      clickId: calls.click,
      graphUnchanged: node.x === beforeX && node.y === beforeY,
      expectedStartWorld: { x: target.x, y: target.y },
    };
    host.remove();
    adapter.destroy();
    return out;
  },

  /** The sync factory used by benchmark/playground. */
  async factoryScenario() {
    const adapter = await createAdapter();
    const result = {
      isAdapter: typeof adapter.applyFrame === "function" && typeof adapter.hitTest === "function",
      name: adapter.capabilities.name,
      hasRenderNow: typeof adapter.renderNow === "function",
      hasResize: typeof adapter.resize === "function",
      hasSetTheme: typeof adapter.setTheme === "function",
    };
    adapter.destroy();
    return result;
  },

  /** setTheme without recreating the backend. */
  async themeScenario() {
    const { adapter, host } = await mount(640, 480, 1);
    adapter.setGraph(graph);
    adapter.applyFrame(makeFrame(graph, baseViewport));
    const themed: RendererTheme = {
      ...DEFAULT_THEME,
      background: "#101010",
      nodeColor: "#ff0000",
      showHardBoundary: true,
    };
    adapter.setTheme(themed);
    adapter.applyFrame(makeFrame(graph, baseViewport, { nodes: true, edges: true, regions: true }));
    const stats = adapter.getStats();
    host.remove();
    adapter.destroy();
    return {
      drawnNodes: stats.drawnNodes,
      capabilities: { ...adapter.capabilities },
    };
  },
};

export type PixiHarness = typeof harness;

(globalThis as unknown as { __PIXI_HARNESS__: PixiHarness }).__PIXI_HARNESS__ = harness;
export default harness;
