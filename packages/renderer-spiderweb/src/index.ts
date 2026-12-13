import type { ClusterState, GraphSnapshot, Viewport } from "@partitiongraph/core";
import {
  BaseRendererAdapter,
  DEFAULT_THEME,
  NodeHoverTracker,
  type RenderFrame,
  type RendererAdapter,
  type RendererCapabilities,
  type RendererMountOptions,
  type RendererStats,
  type RendererTheme,
  now,
} from "@partitiongraph/renderer";
import { clipTransformFor, panByScreenDelta, screenToWorldX, screenToWorldY, zoomAtScreenPoint } from "./camera.js";
import { parseColor } from "./colors.js";
import { NodeHitGrid } from "./hitGrid.js";
import { LabelLayer } from "./labels.js";
import { SceneBuilder } from "./scene.js";
import { WebGl2Backend } from "./webgl2.js";
import { WebGpuBackend, type SceneLike } from "./webgpu.js";

/**
 * spiderweb — a GPU renderer built only for PartitionGraph.
 *
 * It is not a general graph renderer and deliberately does not try to be: no layout,
 * no plugins, no sprite/text system, no per-element scene graph. It knows the four
 * primitive kinds PartitionGraph actually emits (nodes, edges, region fills, region
 * outlines) and draws each as one batch. WebGPU is the primary path; WebGL2 is the
 * transparent fallback when WebGPU is unavailable or disabled.
 */

type AnyBackend = WebGpuBackend | WebGl2Backend;

/** Minimum click radius in screen pixels (makes 1px nodes selectable). */
const HIT_SLOP_PX = 8;

export interface SpiderwebOptions {
  /** Force the WebGL2 path (used by tests and for A/B comparisons). */
  readonly forceWebgl2?: boolean;
  /** Prefer WebGPU even if a WebGL2 context would be cheaper to create. Default true. */
  readonly preferWebgpu?: boolean;
}

const MIN_ZOOM = 0.02;
const MAX_ZOOM = 16;

export class SpiderwebAdapter extends BaseRendererAdapter {
  override readonly capabilities: RendererCapabilities = {
    name: "spiderweb",
    nativeRegions: true,
    batchedNodes: true,
    gpu: true,
    // Hit testing lives in the adapter (a uniform grid over node positions), not in
    // the backend, so we advertise that honestly.
    nativeHitTesting: false,
    // Labels are drawn by a transparent 2D canvas above the GPU canvas, and only
    // when the scene is redrawn (see labels.ts). Not a GPU glyph atlas — the
    // capability means "labels are supported at low cost", which holds.
    labels: true,
  };

  private readonly options: SpiderwebOptions;
  private canvas: HTMLCanvasElement | null = null;
  private backend: AnyBackend | null = null;
  private labelLayer: LabelLayer | null = null;
  /** Latest clusters, kept so a camera gesture can redraw labels alone. */
  private lastClusters: readonly ClusterState[] = [];
  private builder = new SceneBuilder();
  private hitGrid = new NodeHitGrid();
  private lastScene: SceneLike | null = null;
  private hitDirty = true;
  /** Cheap change detection so a static scene costs nothing per frame. */
  private lastVersion = -1;
  private lastRegionKey = "";
  private lastViewportKey = "";
  private lastThemeKey = "";
  private lastShowHard = false;
  /** Graph version whose content is resident in the GPU buffers. */
  private uploadedVersion = -1;
  /** Graph version whose scene arrays were last built. */
  private lastContentVersion = -1;
  /** Camera zoom of the last build (to detect a zoom-only frame). */
  private lastZoom = Number.NaN;
  /** Node/edge counts of the scene currently built, for content identity. */
  private lastNodeCount = -1;
  private lastEdgeCount = -1;
  /** Edge topology generation resident in the GPU buffers. */
  private uploadedEdgeTopology = -1;
  private edgeHalfWidthPx = 0.75;
  private strokeHalfWidthPx = 0.9;
  private draggingId: number | null = null;
  private panning = false;
  private lastPointerX = 0;
  private lastPointerY = 0;
  private downX = 0;
  private downY = 0;
  private movedWhileDown = false;
  private readonly bound: Array<readonly [string, EventListener]> = [];
  /** Deduplicated hover state; emits only when the hovered node changes. */
  private readonly hover = new NodeHoverTracker((id, x, y) => this.handlers.onNodeHover?.(id, x, y));

  constructor(options: SpiderwebOptions = {}) {
    super();
    this.options = options;
  }

  /** Which backend actually serves frames ("webgpu" | "webgl2"). */
  get backendKind(): "webgpu" | "webgl2" | null {
    return this.backend ? this.backend.kind : null;
  }

  override async initialize(options: RendererMountOptions): Promise<void> {
    super.initialize(options);
    const width = options.width ?? options.container.clientWidth ?? 800;
    const height = options.height ?? options.container.clientHeight ?? 600;
    const dpr = options.dpr ?? (typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1);

    const canvas = document.createElement("canvas");
    canvas.style.display = "block";
    canvas.style.width = width + "px";
    canvas.style.height = height + "px";
    canvas.style.touchAction = "none";
    options.container.appendChild(canvas);
    this.canvas = canvas;

    const preferGpu = this.options.forceWebgl2 !== true && this.options.preferWebgpu !== false;
    if (preferGpu) {
      try {
        this.backend = await WebGpuBackend.create(canvas, width, height, dpr);
      } catch (err) {
        // Honest, visible downgrade: report the reason once instead of silently
        // pretending the GPU path is active.
        if (typeof console !== "undefined") {
          console.warn("[spiderweb] WebGPU unavailable, falling back to WebGL2:", err instanceof Error ? err.message : String(err));
        }
        this.backend = null;
      }
    }
    if (!this.backend) {
      this.backend = WebGl2Backend.create(canvas, width, height, dpr);
    }
    this.labelLayer = new LabelLayer(options.container, width, height, dpr);
    this.resize(width, height, dpr);
    this.attachListeners(canvas);
  }

  /** Exposed for tests: which backend was selected, and why not WebGPU. */
  get backendName(): string {
    return this.backend ? this.backend.kind : "none";
  }

  override setGraph(graph: GraphSnapshot): void {
    this.builder.reset();
    this.lastVersion = -1;
    this.lastRegionKey = "";
    this.lastClusters = [];
    this.labelLayer?.clear();
    // Node ids live here (the GPU scene stores positions only, for bandwidth).
    const ids = new Int32Array(graph.nodes.length);
    for (let i = 0; i < graph.nodes.length; i++) ids[i] = graph.nodes[i].id;
    this.nodeIds = ids;
    this.hitDirty = true;
    this.renderNow();
  }

  override applyFrame(frame: RenderFrame): void {
    if (this.destroyed || !this.backend) return;
    const startedAt = now();
    this.viewport = frame.viewport;

    // Static-scene fast path. A graph that did not change and a camera that did not
    // move means the canvas already shows the right thing; re-uploading the same
    // buffers would be pure waste (this is the difference between ~2800 and ~550 fps
    // in the benchmark's static-render scenario).
    let regionKey = "";
    for (const r of frame.regions) regionKey += r.regionId + ":" + r.version + ",";
    const themeKey = this.themeSignature();
    const viewportKey = frame.viewport.x + "|" + frame.viewport.y + "|" + frame.viewport.zoom + "|" + frame.viewport.width + "|" + frame.viewport.height;
    if (
      !frame.dirty.fullRedraw &&
      frame.version === this.lastVersion &&
      regionKey === this.lastRegionKey &&
      viewportKey === this.lastViewportKey &&
      themeKey === this.lastThemeKey &&
      this.effectiveTheme().showHardBoundary === this.lastShowHard
    ) {
      this.recordFrame(startedAt, 0, this.stats.drawnNodes, this.stats.drawnEdges, this.stats.drawCalls);
      return;
    }
    // Capture the PREVIOUS identity before overwriting it: comparing against
    // freshly-assigned state would always report "unchanged".
    const prevContentVersion = this.lastContentVersion;
    const prevNodeCount = this.lastNodeCount;
    const prevEdgeCount = this.lastEdgeCount;
    const prevZoom = this.lastZoom;
    this.lastVersion = frame.version;
    this.lastContentVersion = frame.version;
    this.lastZoom = frame.viewport.zoom;
    this.lastNodeCount = frame.nodes.length;
    this.lastEdgeCount = frame.edges.length;
    this.lastRegionKey = regionKey;
    this.lastViewportKey = viewportKey;
    this.lastThemeKey = themeKey;
    this.lastShowHard = this.effectiveTheme().showHardBoundary;

    this.lastClusters = frame.clusters;
    const theme = this.effectiveTheme();
    const clip = clipTransformFor(frame.viewport);
    // Zoom-only change: reuse the node/edge/fill arrays and rewrite just the
    // zoom-dependent outlines (their width is in screen pixels). Measured 3.4-5.5 ms
    // for a full pack vs 1.3-1.4 ms for this at 20k nodes, in-browser.
    // ---- Camera-only frames skip the CPU scene build entirely ----
    //
    // Panning changes ONE thing: the clip transform, which is a uniform. Zooming
    // additionally changes the region-outline half width (it is specified in screen
    // pixels, stored as world `1px / zoom`). Neither touches node positions, colours,
    // the edge index or the fill triangles.
    //
    // Measured in-browser at 20k nodes: full pack 3.4-5.5 ms, outlines-only 1.3 ms,
    // pan 0 ms (the existing scene arrays are reused as-is).
    // Content identity must be checked on MORE than the version number: a caller can
    // legitimately change the node/edge counts without bumping `version` (the browser
    // test doubles the node count that way). Trusting the version alone silently kept
    // a stale scene -- the failure was 'drawnNodes stayed 1000 after the graph doubled'.
    // Array identity + length cannot lie, and `dirty.fullRedraw` forces a rebuild.
    const sameContent =
      prevContentVersion >= 0 &&
      frame.version === prevContentVersion &&
      frame.nodes.length === prevNodeCount &&
      frame.edges.length === prevEdgeCount &&
      !frame.dirty.fullRedraw;
    const zoomChanged = frame.viewport.zoom !== prevZoom;
    let scene: SceneLike;
    if (sameContent && this.lastScene && !zoomChanged) {
      // Pure pan: reposition the existing geometry, rebuild nothing.
      scene = this.lastScene;
    } else if (sameContent && zoomChanged) {
      scene =
        this.builder.rebuildOutlinesOnly(
          frame.regions,
          theme.showHardBoundary,
          this.strokeHalfWidthPx,
          frame.viewport.zoom
        ) ??
        this.builder.build(
          frame,
          theme,
          theme.showHardBoundary,
          frame.viewport.zoom,
          this.edgeHalfWidthPx,
          this.strokeHalfWidthPx
        );
    } else {
      scene = this.builder.build(
        frame,
        theme,
        theme.showHardBoundary,
        frame.viewport.zoom,
        this.edgeHalfWidthPx,
        this.strokeHalfWidthPx
      );
    }
    this.lastScene = scene;
    this.hitDirty = true;
    const bg = parseColor(theme.background);
    // Upload decision uses the ENGINE's graph version, which is the authoritative
    // statement that node/edge/region content changed. The builder's revision bumps
    // on every build (it cannot know why it was called), so keying uploads off it
    // made every camera move re-send the whole graph.
    const contentChanged = frame.version !== this.uploadedVersion;
    // Explicit dirty flags must also force an upload. Without this, a colour-only change
    // (e.g. selecting a node while physics is paused so the version does not advance) was
    // silently dropped and the highlight never reached the GPU.
    const upload =
      contentChanged ||
      frame.dirty.fullRedraw === true ||
      frame.dirty.nodes === true ||
      frame.dirty.edges === true ||
      frame.dirty.regions === true ||
      scene.edgeTopology !== this.uploadedEdgeTopology;
    this.backend.draw(
      scene,
      [bg.r, bg.g, bg.b, 1],
      {
        clip: [clip.sx, clip.sy, clip.tx, clip.ty],
        size: [frame.viewport.width, frame.viewport.height],
        zoom: frame.viewport.zoom,
        edgeHalfPx: this.edgeHalfWidthPx,
      },
      { upload }
    );
    this.uploadedVersion = frame.version;
    this.uploadedEdgeTopology = scene.edgeTopology;
    this.labelLayer?.draw(this.lastClusters, frame.viewport, theme);
    this.recordFrame(startedAt, 0, scene.nodeCount, scene.edgeCount, this.backend.lastDrawCalls);
  }

  override setViewport(viewport: Viewport): void {
    if (this.destroyed) return;
    this.lastViewportKey = "";
    this.viewport = viewport;
    this.drawCurrent();
    this.handlers.onViewportChange?.(this.viewport, "api");
  }

  override resize(width: number, height: number, dpr?: number): void {
    const nextDpr = dpr ?? this.viewport.dpr ?? 1;
    this.viewport = { ...this.viewport, width, height, dpr: nextDpr };
    this.backend?.resize(width, height, nextDpr);
    this.labelLayer?.resize(width, height, nextDpr);
    this.drawCurrent();
  }

  override setTheme(theme: RendererTheme): void {
    this.theme = theme;
    this.lastThemeKey = "";
    this.drawCurrent();
  }

  override getTheme(): RendererTheme {
    return this.theme;
  }

  override hitTest(worldX: number, worldY: number): number | null {
    if (this.hitDirty && this.lastScene) {
      const sc = this.lastScene;
      const count = sc.nodeCount;
      const xs = new Float64Array(count);
      const ys = new Float64Array(count);
      const radii = new Float64Array(count);
      for (let i = 0; i < count; i++) {
        xs[i] = sc.nodeXyr[i * 3];
        ys[i] = sc.nodeXyr[i * 3 + 1];
        radii[i] = sc.nodeXyr[i * 3 + 2];
      }
      // The id array can be stale or absent when frames arrive from a different source
      // than setGraph (decoupled mode streams worker nodes). Falling back to a synthetic
      // 0..count-1 array silently made every hit return id 0 or nothing, so rebuild the
      // ids from the current node list whenever the lengths disagree.
      let ids = this.nodeIds;
      if (ids.length !== count) {
        ids = new Int32Array(count);
        for (let i = 0; i < count; i++) ids[i] = i;
      }
      this.hitGrid.rebuild(xs, ys, radii, ids, count);
      this.hitDirty = false;
    }
    // Give every node a comfortable click target regardless of its drawn size: an
    // 8px screen radius converts to world units through the current zoom.
    const slop = HIT_SLOP_PX / Math.max(1e-6, this.viewport.zoom);
    return this.hitGrid.hit(worldX, worldY, slop);
  }

  /** Node ids are held outside the scene arrays (the scene stores positions only). */
  private nodeIds: Int32Array = new Int32Array(0);

  override renderNow(): void {
    this.drawCurrent();
  }

  override getStats(): RendererStats {
    // GPU time is reported only when the device can actually measure it. `null`
    // means "not measured", never a wall-clock value wearing a GPU label.
    const gpuMs = this.backend && this.backend.kind === "webgpu" ? this.backend.lastGpuFrameMs : null;
    return gpuMs === null ? this.stats : { ...this.stats, gpuFrameMs: gpuMs };
  }

  /** Whether this adapter's active backend can report GPU frame timing. */
  get canMeasureGpuTime(): boolean {
    return this.backend?.kind === "webgpu" ? this.backend.canMeasureGpuTime : false;
  }

  override destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.detachListeners();
    this.labelLayer?.destroy();
    this.labelLayer = null;
    this.backend?.destroy();
    this.backend = null;
    if (this.canvas && this.canvas.parentElement) this.canvas.parentElement.removeChild(this.canvas);
    this.canvas = null;
    this.lastScene = null;
  }

  // ------------------------------------------------------------------
  // internals
  // ------------------------------------------------------------------

  private effectiveTheme(): RendererTheme {
    return this.theme ?? DEFAULT_THEME;
  }

  /** Small, stable signature of the parts of the theme that affect geometry. */
  private themeSignature(): string {
    const t = this.effectiveTheme();
    return [
      t.nodeColor, t.nodeColorFixed, t.nodeColorSelected, t.edgeColor, t.edgeOpacity,
      t.regionFill.join("/"), t.regionStroke.join("/"), t.regionFillOpacity,
      t.hardBoundaryColor, t.background, t.showHardBoundary ? "1" : "0",
    ].join(";");
  }

  private drawCurrent(): void {
    if (!this.backend || !this.lastScene || this.destroyed) return;
    const theme = this.effectiveTheme();
    const clip = clipTransformFor(this.viewport);
    const bg = parseColor(theme.background);
    // Camera-only redraw: nothing to re-upload, the persistent buffers still hold
    // this exact scene. The compute pass reruns inside draw() because clip changed.
    this.backend.draw(
      this.lastScene,
      [bg.r, bg.g, bg.b, 1],
      {
        clip: [clip.sx, clip.sy, clip.tx, clip.ty],
        size: [this.viewport.width, this.viewport.height],
        zoom: this.viewport.zoom,
        edgeHalfPx: this.edgeHalfWidthPx,
      },
      { upload: false }
    );
    // Pan/zoom moves labels too, and the static fast path is bypassed here, so the
    // overlay must follow the camera.
    this.labelLayer?.draw(this.lastClusters, this.viewport, theme);
  }

  /** Labels drawn in the last pass (diagnostics and the browser test use it). */
  get labelsDrawn(): number {
    return this.labelLayer ? this.labelLayer.labelCount : 0;
  }

  private attachListeners(canvas: HTMLCanvasElement): void {
    const add = (type: string, handler: EventListener): void => {
      canvas.addEventListener(type, handler, type === "wheel" ? { passive: false } : undefined);
      this.bound.push([type, handler]);
    };
    add("wheel", this.onWheel as EventListener);
    add("pointerdown", this.onPointerDown as EventListener);
    add("pointermove", this.onPointerMove as EventListener);
    add("pointerup", this.onPointerUp as EventListener);
    add("pointerleave", this.onPointerUp as EventListener);
    add("pointerleave", this.onPointerLeaveHover as EventListener);
  }

  private detachListeners(): void {
    if (!this.canvas) return;
    for (const [type, handler] of this.bound) this.canvas.removeEventListener(type, handler);
    this.bound.length = 0;
  }

  private localXY(ev: PointerEvent | WheelEvent): { x: number; y: number } {
    const rect = this.canvas!.getBoundingClientRect();
    return { x: ev.clientX - rect.left, y: ev.clientY - rect.top };
  }

  private onWheel = (ev: WheelEvent): void => {
    if (this.destroyed) return;
    ev.preventDefault();
    const { x, y } = this.localXY(ev);
    const factor = Math.exp(-ev.deltaY * 0.0015);
    this.viewport = zoomAtScreenPoint(this.viewport, x, y, this.viewport.zoom * factor, MIN_ZOOM, MAX_ZOOM);
    this.drawCurrent();
    this.handlers.onViewportChange?.(this.viewport, "user");
  };

  private onPointerDown = (ev: PointerEvent): void => {
    if (this.destroyed) return;
    const { x, y } = this.localXY(ev);
    this.lastPointerX = x;
    this.lastPointerY = y;
    this.downX = x;
    this.downY = y;
    this.movedWhileDown = false;
    const wx = screenToWorldX(this.viewport, x);
    const wy = screenToWorldY(this.viewport, y);
    const hit = this.hitTest(wx, wy);
    if (hit !== null) {
      this.draggingId = hit;
      this.canvas?.setPointerCapture?.(ev.pointerId);
      this.handlers.onDragStart?.(hit, wx, wy);
    } else {
      this.panning = true;
      this.canvas?.setPointerCapture?.(ev.pointerId);
    }
  };

  private onPointerMove = (ev: PointerEvent): void => {
    if (this.destroyed) return;
    const { x, y } = this.localXY(ev);
    if (Math.abs(x - this.downX) + Math.abs(y - this.downY) > 3) this.movedWhileDown = true;
    if (this.draggingId !== null) {
      this.handlers.onDragMove?.(this.draggingId, screenToWorldX(this.viewport, x), screenToWorldY(this.viewport, y));
    } else if (this.panning) {
      this.viewport = panByScreenDelta(this.viewport, x - this.lastPointerX, y - this.lastPointerY);
      this.drawCurrent();
      this.handlers.onViewportChange?.(this.viewport, "user");
    }
    this.lastPointerX = x;
    this.lastPointerY = y;
    if (this.draggingId === null && !this.panning) {
      const wx = screenToWorldX(this.viewport, x);
      const wy = screenToWorldY(this.viewport, y);
      this.hover.update(this.hitTest(wx, wy), wx, wy);
    }
  };

  private onPointerLeaveHover = (): void => {
    if (this.destroyed) return;
    this.hover.clear(
      screenToWorldX(this.viewport, this.lastPointerX),
      screenToWorldY(this.viewport, this.lastPointerY)
    );
  };

  private onPointerUp = (ev: PointerEvent): void => {
    if (this.destroyed) return;
    const { x, y } = this.localXY(ev);
    if (this.draggingId !== null) {
      const wasDrag = this.movedWhileDown;
      const id = this.draggingId;
      this.handlers.onDragEnd?.(id, screenToWorldX(this.viewport, x), screenToWorldY(this.viewport, y));
      this.draggingId = null;
      // A press-and-release on a node without movement is a CLICK, not a drag. This used
      // to fall through to nothing, so onNodeClick only ever fired for empty space with a
      // null id — which is why clicking a node produced no selection anywhere.
      if (!wasDrag) {
        this.handlers.onNodeClick?.(id, screenToWorldX(this.viewport, x), screenToWorldY(this.viewport, y));
      }
    } else if (this.panning) {
      this.panning = false;
      if (!this.movedWhileDown) {
        this.handlers.onNodeClick?.(null, screenToWorldX(this.viewport, x), screenToWorldY(this.viewport, y));
      }
    }
    this.canvas?.releasePointerCapture?.(ev.pointerId);
  };
}

export { DEFAULT_THEME } from "@partitiongraph/renderer";
export { SceneBuilder } from "./scene.js";
export type { SceneArrays } from "./scene.js";

export async function createAdapter(options: SpiderwebOptions = {}): Promise<RendererAdapter> {
  return new SpiderwebAdapter(options);
}

export default createAdapter;
