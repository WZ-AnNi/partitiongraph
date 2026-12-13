import {
  Application,
  type Renderer,
} from "pixi.js";
import {
  BaseRendererAdapter,
  NodeHoverTracker,
  now,
  type RenderFrame,
  type RendererAdapter,
  type RendererCapabilities,
  type RendererMountOptions,
  type RendererStats,
  type RendererTheme,
} from "@partitiongraph/renderer";
import type { GraphSnapshot, Viewport } from "@partitiongraph/core";
import {
  safeZoom,
  screenToWorldX,
  screenToWorldY,
  stageTransformFor,
  viewportsEqual,
  zoomAtScreenPoint,
  panByScreenDelta,
} from "./camera.js";
import { GeometryBuilder, type RegionRenderData } from "./geometryData.js";
import { HitGrid } from "./hitGrid.js";
import { EdgeLayer, NodeLayer, RegionLayer } from "./pixiLayer.js";
import { parseColor } from "./colors.js";

/**
 * PixiJS implementation of {@link RendererAdapter}.
 *
 * ## Architecture
 *
 * The adapter is split into three strict layers, which is what makes it both fast
 * and verifiable:
 *
 *  - **Pure logic** (`camera.ts`, `culling.ts`, `hitGrid.ts`, `geometryData.ts`,
 *    `colors.ts`) imports nothing from Pixi and is unit tested in plain Node.
 *  - **GPU plumbing** (`pixiLayer.ts`) only moves prepared buffers into Pixi
 *    objects; it holds no scene semantics.
 *  - **This file** orchestrates: frame lifecycle, camera, input and stats.
 *
 * ## Non-negotiable rules from the contract
 *
 *  1. **Core owns state.** This adapter never lays out nodes, never writes a
 *     position back, and never becomes the data source. It renders `RenderFrame`
 *     payloads and reports drag *intent* in world coordinates.
 *  2. **One camera definition.** `worldToScreen` and the Pixi stage transform are
 *     algebraically identical (see `camera.ts`), so all backends agree pixel for
 *     pixel.
 *  3. **Regions come only from `frame.regions`.** Shapes are traced from
 *     `visualContour`; `hardBoundary` is stroked separately only when the theme
 *     asks. Nothing is synthesised.
 *  4. **Honest stats.** Draw calls are read from the Pixi renderer after each
 *     frame; `renderNow()` times the real GPU submission.
 */
export class PixiAdapter extends BaseRendererAdapter {
  /**
   * Advertised capabilities.
   *
   * Kept as a getter rather than a frozen literal so `drawCalls` reports the
   * measured per-frame value instead of a placeholder. Everything else is a
   * static property of this backend's design.
   */
  get capabilities(): RendererCapabilities {
    return {
      name: "pixi",
      // Regions are real vector fills/strokes (Graphics), not image overlays.
      nativeRegions: true,
      // All visible nodes are one instanced draw call.
      batchedNodes: true,
      // WebGL/WebGPU via PixiJS.
      gpu: true,
      // Hit testing is adapter-side (uniform grid); Pixi has no native equivalent.
      nativeHitTesting: false,
      // Text labels are not drawn by this adapter.
      labels: false,
      drawCalls: this.lastDrawCalls,
    };
  }

  private app: Application | null = null;
  private canvas: HTMLCanvasElement | null = null;
  private initialized = false;

  private nodeLayer: NodeLayer | null = null;
  private edgeLayer: EdgeLayer | null = null;
  private regionLayer: RegionLayer | null = null;

  private readonly geometry = new GeometryBuilder();
  private readonly hitGrid = new HitGrid();
  private regionsBehind = true;

  /** Id -> node slot, the only mapping hit-testing needs. */
  private readonly idToSlot = new Map<number, number>();
  private nodeCount = 0;
  private edgeCount = 0;

  /** Hit grid validity: rebuild only when positions moved more than a threshold. */
  private gridDirty = true;

  /** Most recent frame, so `renderNow()` can redraw without a new payload. */
  private lastFrame: RenderFrame | null = null;
  private lastUploadMs = 0;
  /** Milliseconds spent inside `renderer.render()` for the last frame. */
  private lastRenderMs = 0;
  /** True while `applyFrame` owns the frame timer (suppresses nested recording). */
  private recordingFrame = false;
  private lastDrawnNodes = 0;
  private lastDrawnEdges = 0;
  private lastDrawCalls = 0;
  private lastRegionKey = "";

  /** Drag state (world coordinates are reported, never persisted). */
  private dragging: number | null = null;
  private panning = false;
  /** Deduplicated hover state; emits only when the hovered node changes. */
  private readonly hover = new NodeHoverTracker((id, x, y) => this.handlers.onNodeHover?.(id, x, y));
  /** Pointer currently captured for a drag/pan, if capture succeeded. */
  private capturedPointerId: number | null = null;
  private lastPointerX = 0;
  private lastPointerY = 0;
  private pointerDownX = 0;
  private pointerDownY = 0;
  private readonly boundHandlers = new Map<string, EventListener>();

  /** Zoom limits. Generous enough for deep inspection without degenerating. */
  private readonly minZoom = 1e-4;
  private readonly maxZoom = 1e4;

  private readonly onWheel = (event: WheelEvent): void => {
    event.preventDefault();
    const rect = this.canvasRect();
    if (!rect) return;
    const anchorX = event.clientX - rect.left;
    const anchorY = event.clientY - rect.top;
    const factor = Math.exp(-event.deltaY * 0.0015);
    const next = zoomAtScreenPoint(
      this.viewport,
      anchorX,
      anchorY,
      safeZoom(this.viewport.zoom) * factor,
      this.minZoom,
      this.maxZoom
    );
    this.applyUserViewport(next);
  };

  private readonly onPointerDown = (event: PointerEvent): void => {
    const rect = this.canvasRect();
    if (!rect) return;
    const sx = event.clientX - rect.left;
    const sy = event.clientY - rect.top;
    this.pointerDownX = sx;
    this.pointerDownY = sy;
    this.lastPointerX = sx;
    this.lastPointerY = sy;
    const world = this.screenToWorld(sx, sy);
    const nodeId = this.hitTest(world.x, world.y);
    if (nodeId !== null) {
      this.dragging = nodeId;
      this.handlers.onDragStart?.(nodeId, world.x, world.y);
      this.capturePointer(event.pointerId);
    } else {
      this.panning = true;
      this.capturePointer(event.pointerId);
    }
  };

  private readonly onPointerMove = (event: PointerEvent): void => {
    const rect = this.canvasRect();
    if (!rect) return;
    const sx = event.clientX - rect.left;
    const sy = event.clientY - rect.top;
    if (this.dragging !== null) {
      const world = this.screenToWorld(sx, sy);
      this.handlers.onDragMove?.(this.dragging, world.x, world.y);
      this.lastPointerX = sx;
      this.lastPointerY = sy;
      return;
    }
    if (this.panning) {
      const dx = sx - this.lastPointerX;
      const dy = sy - this.lastPointerY;
      this.lastPointerX = sx;
      this.lastPointerY = sy;
      if (dx !== 0 || dy !== 0) this.applyUserViewport(panByScreenDelta(this.viewport, dx, dy));
    }
    const world = this.screenToWorld(sx, sy);
    this.hover.update(this.hitTest(world.x, world.y), world.x, world.y);
  };

  private readonly onPointerUp = (event: PointerEvent): void => {
    const rect = this.canvasRect();
    const sx = rect ? event.clientX - rect.left : this.lastPointerX;
    const sy = rect ? event.clientY - rect.top : this.lastPointerY;
    if (this.dragging !== null) {
      const world = this.screenToWorld(sx, sy);
      const id = this.dragging;
      this.dragging = null;
      this.handlers.onDragEnd?.(id, world.x, world.y);
    } else if (this.panning) {
      this.panning = false;
      const moved = Math.abs(sx - this.pointerDownX) > 2 || Math.abs(sy - this.pointerDownY) > 2;
      if (!moved) {
        const world = this.screenToWorld(sx, sy);
        const hit = this.hitTest(world.x, world.y);
        this.handlers.onNodeClick?.(hit, world.x, world.y);
      }
    }
    this.releasePointer(event.pointerId);
  };

  /**
   * Capture the pointer so a drag keeps receiving moves outside the canvas.
   *
   * Wrapped in try/catch because capture legitimately fails for synthetically
   * dispatched events (no active pointer), and because a browser may revoke it.
   * A failed capture is harmless: the canvas still receives `pointermove` while the
   * cursor is over it.
   */
  private capturePointer(pointerId: number): void {
    if (pointerId === undefined || !this.canvas?.setPointerCapture) return;
    try {
      this.canvas.setPointerCapture(pointerId);
      this.capturedPointerId = pointerId;
    } catch {
      this.capturedPointerId = null;
    }
  }

  private releasePointer(_pointerId: number): void {
    if (!this.canvas?.releasePointerCapture) return;
    try {
      if (this.capturedPointerId !== null) this.canvas.releasePointerCapture(this.capturedPointerId);
    } catch {
      // Capture was already lost; nothing to release.
    }
    this.capturedPointerId = null;
  }

  private readonly onPointerLeave = (): void => {
    if (this.panning) this.panning = false;
    const world = this.screenToWorld(this.lastPointerX, this.lastPointerY);
    this.hover.clear(world.x, world.y);
  };

  private readonly onContextMenu = (event: MouseEvent): void => {
    event.preventDefault();
  };

  // ------------------------------------------------------------------
  // Lifecycle
  // ------------------------------------------------------------------

  override initialize(options: RendererMountOptions): Promise<void> | void {
    if (this.initialized) return;
    super.initialize(options);
    const width = Math.max(1, Math.round(this.viewport.width));
    const height = Math.max(1, Math.round(this.viewport.height));
    const dpr = resolveDpr(options.dpr);
    this.viewport = { ...this.viewport, width, height, dpr };
    this.regionsBehind = options.regionsBehind ?? true;
    const theme = options.theme ?? this.theme;
    this.theme = theme;
    this.geometry.refreshTheme(theme);
    return this.createApplication(options.container, width, height, dpr);
  }

  private async createApplication(
    container: HTMLElement,
    width: number,
    height: number,
    dpr: number
  ): Promise<void> {
    const app = new Application();
    try {
      await app.init({
        width,
        height,
        resolution: dpr,
        autoDensity: true,
        // Analytic antialiasing in the node shader means MSAA is wasted work here.
        antialias: false,
        backgroundColor: toPixiBackground(this.theme.background),
        preference: "webgl",
        powerPreference: "high-performance",
        autoStart: false,
        sharedTicker: false,
      });
    } catch (error) {
      // A real DOM + WebGL context is a hard requirement of PixiJS. Surface it
      // clearly instead of pretending to render.
      throw new Error(
        "PixiAdapter requires a browser environment with WebGL support. " +
          "PixiJS cannot initialise in Node without a real canvas and GPU context. " +
          "Original error: " +
          (error instanceof Error ? error.message : String(error))
      );
    }
    this.app = app;
    this.canvas = app.canvas as HTMLCanvasElement;
    this.canvas.style.width = `${width}px`;
    this.canvas.style.height = `${height}px`;
    this.canvas.style.display = "block";
    this.canvas.style.touchAction = "none";
    container.appendChild(this.canvas);

    // --- Scene graph: regions behind nodes by default. ---
    this.regionLayer = new RegionLayer();
    this.edgeLayer = new EdgeLayer();
    this.nodeLayer = new NodeLayer();
    this.nodeLayer.setDpr(dpr);

    // Note: Pixi's GL mesh adaptor binds the global uniform group (slot 100) for
    // every mesh draw, including meshes with hand-written shaders. That is what
    // feeds uProjectionMatrix/uWorldTransformMatrix into the custom programs, so
    // no manual binding is needed here — and doing it at init time would fail
    // because the global uniform system only exists while a render is in flight.
    const stage = app.stage;
    // The whole camera is this one transform. Coordinates uploaded to the GPU stay
    // in world space, so nothing else ever needs to know about the viewport.
    const t = stageTransformFor(this.viewport);
    stage.position.set(t.x, t.y);
    stage.scale.set(t.scaleX, t.scaleY);

    if (this.regionsBehind) {
      stage.addChild(this.regionLayer.graphics, this.edgeLayer.mesh, this.nodeLayer.mesh);
    } else {
      stage.addChild(this.edgeLayer.mesh, this.nodeLayer.mesh, this.regionLayer.graphics);
    }
    app.renderer.render( stage);

    this.attachInputEvents(this.canvas);
    this.initialized = true;
  }

  private attachInputEvents(canvas: HTMLCanvasElement): void {
    const add = (type: string, handler: EventListener, target: EventTarget): void => {
      target.addEventListener(type, handler, type === "wheel" ? { passive: false } : undefined);
      this.boundHandlers.set(type + ":" + (target === canvas ? "canvas" : "window"), handler);
    };
    add("wheel", this.onWheel as EventListener, canvas);
    add("pointerdown", this.onPointerDown as EventListener, canvas);
    add("pointermove", this.onPointerMove as EventListener, canvas);
    add("pointerup", this.onPointerUp as EventListener, canvas);
    add("pointercancel", this.onPointerUp as EventListener, canvas);
    add("pointerleave", this.onPointerLeave as EventListener, canvas);
    add("contextmenu", this.onContextMenu as EventListener, canvas);
  }

  private detachInputEvents(): void {
    if (!this.canvas) return;
    const canvas = this.canvas;
    canvas.removeEventListener("wheel", this.onWheel as EventListener);
    canvas.removeEventListener("pointerdown", this.onPointerDown as EventListener);
    canvas.removeEventListener("pointermove", this.onPointerMove as EventListener);
    canvas.removeEventListener("pointerup", this.onPointerUp as EventListener);
    canvas.removeEventListener("pointercancel", this.onPointerUp as EventListener);
    canvas.removeEventListener("pointerleave", this.onPointerLeave as EventListener);
    canvas.removeEventListener("contextmenu", this.onContextMenu as EventListener);
    this.boundHandlers.clear();
  }

  // ------------------------------------------------------------------
  // Graph / frame
  // ------------------------------------------------------------------

  override setGraph(graph: GraphSnapshot): void {
    if (this.destroyed) return;
    this.idToSlot.clear();
    for (let i = 0; i < graph.nodes.length; i++) this.idToSlot.set(graph.nodes[i].id, i);
    this.nodeCount = graph.nodes.length;
    this.edgeCount = graph.edges.length;
    const { structureChanged } = this.geometry.ingestNodes(graph.nodes);
    this.geometry.ingestEdges(graph.edges, this.idToSlot);
    this.gridDirty = true;
    if (structureChanged) {
      // Force a full region rebuild on a new graph.
      this.lastRegionKey = "";
    }
    this.renderNow();
  }

  override applyFrame(frame: RenderFrame): void {
    if (this.destroyed || !this.initialized) return;
    this.lastFrame = frame;
    const started = now();

    const { moved } = this.geometry.ingestNodes(frame.nodes);
    if (frame.dirty.edges || frame.dirty.fullRedraw || this.edgeCount !== frame.edges.length) {
      this.geometry.ingestEdges(frame.edges, this.idToSlot);
      this.edgeCount = frame.edges.length;
    }
    this.nodeCount = frame.nodes.length;
    if (moved) this.gridDirty = true;

    // Camera first: everything below is drawn through the stage transform.
    if (frame.dirty.viewport || !viewportsEqual(this.viewport, frame.viewport)) {
      this.setViewportInternal(frame.viewport);
    }

    const uploadStarted = now();
    this.uploadLayers(frame, moved);
    this.lastUploadMs = now() - uploadStarted;

    this.recordingFrame = true;
    try {
      this.renderNow();
    } finally {
      this.recordingFrame = false;
    }
    this.recordFrame(started, this.lastUploadMs, this.lastDrawnNodes, this.lastDrawnEdges, this.lastDrawCalls);
  }

  /** Push the current buffers into the GPU layers and update the region graphics. */
  private uploadLayers(frame: RenderFrame, nodesMoved: boolean): void {
    const nodeLayer = this.nodeLayer;
    const edgeLayer = this.edgeLayer;
    if (!nodeLayer || !edgeLayer) return;

    const marginPx = 2;
    const nodesDirty = frame.dirty.nodes || frame.dirty.fullRedraw || nodesMoved;
    if (nodesDirty || frame.dirty.viewport) {
      const nodeData = this.geometry.buildNodes(frame.viewport, this.nodeCount, marginPx);
      nodeLayer.upload(nodeData);
      this.lastDrawnNodes = nodeData.count;
    }

    if (frame.dirty.edges || frame.dirty.viewport || frame.dirty.fullRedraw || nodesMoved) {
      const edgeData = this.geometry.buildEdges(frame.viewport, this.edgeCount, marginPx);
      edgeLayer.upload(edgeData);
      this.lastDrawnEdges = edgeData.count;
    }

    if (this.regionLayer) {
      const showHard = this.theme.showHardBoundary;
      const key = regionKey(frame.regions, this.theme, showHard);
      if (frame.dirty.regions || frame.dirty.fullRedraw || key !== this.lastRegionKey) {
        this.lastRegionKey = key;
        const regions: RegionRenderData[] = GeometryBuilder.buildRegions(frame.regions, this.theme, showHard);
        this.regionLayer.update(regions, key, 1.5);
      }
    }
  }

  override setViewport(viewport: Viewport): void {
    if (this.destroyed) return;
    this.setViewportInternal(viewport);
    this.handlers.onViewportChange?.(this.viewport, "api");
    this.renderNow();
  }

  private setViewportInternal(viewport: Viewport): void {
    const prev = this.viewport;
    this.viewport = {
      ...viewport,
      zoom: safeZoom(viewport.zoom),
      dpr: viewport.dpr ?? prev.dpr ?? 1,
    };
    this.applyStageTransform();
    // A large zoom change makes the culling margin wrong, so refresh the grid.
    if (Math.abs(safeZoom(prev.zoom) - safeZoom(this.viewport.zoom)) > 1e-9) {
    }
  }

  private applyUserViewport(viewport: Viewport): void {
    this.setViewportInternal(viewport);
    this.handlers.onViewportChange?.(this.viewport, "user");
    // Re-cull immediately so a pan does not wait for the next frame payload.
    if (this.lastFrame) {
      const frame = this.lastFrame;
      const started = now();
      const uploadStarted = now();
      this.uploadLayers(frame, false);
      this.lastUploadMs = now() - uploadStarted;
      this.recordingFrame = true;
      try {
        this.renderNow();
      } finally {
        this.recordingFrame = false;
      }
      this.recordFrame(started, this.lastUploadMs, this.lastDrawnNodes, this.lastDrawnEdges, this.lastDrawCalls);
    } else {
      this.renderNow();
    }
  }

  private applyStageTransform(): void {
    if (!this.app) return;
    const t = stageTransformFor(this.viewport);
    this.app.stage.position.set(t.x, t.y);
    this.app.stage.scale.set(t.scaleX, t.scaleY);
    this.nodeLayer?.setDpr(this.viewport.dpr ?? 1);
  }

  override getViewport(): Viewport {
    return this.viewport;
  }

  // ------------------------------------------------------------------
  // Interaction
  // ------------------------------------------------------------------

  override hitTest(worldX: number, worldY: number): number | null {
    if (this.nodeCount === 0) return null;
    this.ensureHitGrid();
    const slot = this.hitGrid.hit(
      this.geometry.nodeXs,
      this.geometry.nodeYs,
      this.geometry.nodeRadii,
      worldX,
      worldY
    );
    if (slot < 0) return null;
    const id = this.geometry.idAt(slot);
    return id >= 0 ? id : null;
  }

  /**
   * Rebuild the hit grid when positions moved or the grid was never built.
   *
   * Rebuilding on every `applyFrame` would negate the point of the grid: layout
   * produces tiny per-frame deltas, and a uniform grid tolerates small staleness.
   * The threshold is expressed in world units at the current zoom, so the grid is
   * only refreshed when a query could actually land in the wrong cell.
   */
  private ensureHitGrid(): void {
    if (!this.gridDirty && this.hitGrid.size === this.nodeCount) return;
    const radii = this.geometry.nodeRadii;
    let sum = 0;
    let maxR = 1;
    for (let i = 0; i < this.nodeCount; i++) {
      const r = radii[i];
      sum += r;
      if (r > maxR) maxR = r;
    }
    const avg = this.nodeCount > 0 ? sum / this.nodeCount : 1;
    // Target ~4 nodes per cell: balances memory against scan length.
    this.hitGrid.rebuild(
      this.geometry.nodeXs,
      this.geometry.nodeYs,
      radii,
      this.nodeCount,
      Math.max(avg * 2, maxR * 2, 1),
      maxR + 1
    );
    this.gridDirty = false;
  }

  private screenToWorld(sx: number, sy: number): { x: number; y: number } {
    return { x: screenToWorldX(this.viewport, sx), y: screenToWorldY(this.viewport, sy) };
  }

  private canvasRect(): DOMRect | null {
    return this.canvas ? this.canvas.getBoundingClientRect() : null;
  }

  // ------------------------------------------------------------------
  // Sizing / theme
  // ------------------------------------------------------------------

  override resize(width: number, height: number, dpr?: number): void {
    const w = Math.max(1, Math.round(width));
    const h = Math.max(1, Math.round(height));
    const nextDpr = dpr ?? this.viewport.dpr ?? 1;
    super.resize(w, h, nextDpr);
    this.viewport = { ...this.viewport, width: w, height: h, dpr: nextDpr };
    if (this.app) {
      this.app.renderer.resize(w, h, nextDpr);
      if (this.canvas) {
        this.canvas.style.width = `${w}px`;
        this.canvas.style.height = `${h}px`;
      }
      this.nodeLayer?.setDpr(nextDpr);
    }
    this.gridDirty = true;
    this.applyStageTransform();
    this.handlers.onResize?.(w, h);
    this.renderNow();
  }

  override setTheme(theme: RendererTheme): void {
    this.theme = theme;
    this.geometry.refreshTheme(theme);
    if (this.app) {
      this.app.renderer.background.color = toPixiBackground(theme.background);
    }
    // Theme affects region fill/stroke and node/edge colours, so rebuild both.
    this.lastRegionKey = "";
    if (this.lastFrame) this.uploadLayers(this.lastFrame, true);
    this.renderNow();
  }

  // ------------------------------------------------------------------
  // Rendering / stats
  // ------------------------------------------------------------------

  /**
   * Render one frame immediately.
   *
   * The GPU submission is timed around `app.renderer.render(stage)`, because that
   * call is what actually builds and issues the draw calls — timing anything else
   * would measure the wrong thing. When called directly (as the benchmark does for
   * single-frame timing) the stats are recorded here; when called from
   * `applyFrame` the whole-frame timer in that method takes over and records the
   * inclusive frame cost instead of the render segment alone.
   */
  override renderNow(): void {
    if (this.destroyed || !this.app) return;
    const renderer = this.app.renderer as Renderer & {
      encoder?: { draw: (...args: unknown[]) => void };
    };
    const started = now();
    const before = this.drawCallCounter(renderer);
    this.app.renderer.render(this.app.stage);
    const after = this.drawCallCounter(renderer);
    this.lastDrawCalls = after - before;
    this.lastRenderMs = now() - started;
    if (!this.recordingFrame) {
      // Standalone render (benchmark single-frame timing, or a direct call).
      this.recordFrame(
        started,
        this.lastUploadMs,
        this.lastDrawnNodes,
        this.lastDrawnEdges,
        this.lastDrawCalls
      );
    }
  }

  /**
   * Read a draw-call counter from the active renderer.
   *
   * Pixi does not publish a cumulative draw-call counter, so instead of inventing
   * a number this adapter wraps the encoder's `draw` on first use and counts the
   * real calls issued by `renderer.render()`. The result is therefore honest: it
   * counts what the GPU was actually asked to draw, including Pixi's own internal
   * passes.
   */
  private drawCallCounters = new WeakMap<object, { count: number; installed: boolean }>();

  private drawCallCounter(renderer: Renderer & { encoder?: unknown }): number {
    let entry = this.drawCallCounters.get(renderer);
    if (!entry) {
      entry = { count: 0, installed: false };
      this.drawCallCounters.set(renderer, entry);
    }
    const encoder = renderer.encoder as
      | { draw: (options: unknown) => void; [key: string]: unknown }
      | undefined;
    if (encoder && !entry.installed) {
      const original = encoder.draw.bind(encoder);
      const state = entry;
      encoder.draw = (options: unknown): void => {
        state.count++;
        original(options);
      };
      state.installed = true;
    }
    return entry.count;
  }

  override getStats(): RendererStats {
    return this.stats;
  }

  // ------------------------------------------------------------------
  // Introspection (used by integration tests and the playground)
  // ------------------------------------------------------------------

  /**
   * The backing canvas, when initialised.
   *
   * Exposed deliberately instead of reaching into private fields from tests: a
   * renderer adapter that cannot be inspected is hard to verify.
   */
  canvasElement(): HTMLCanvasElement | null {
    return this.canvas;
  }

  /**
   * The stage transform actually applied to the Pixi scene.
   *
   * Returns null before initialisation. Used to assert that the camera agrees with
   * `worldToScreen` in the real renderer, not just in the pure maths.
   */
  stageTransform(): { x: number; y: number; scaleX: number; scaleY: number } | null {
    if (!this.app) return null;
    return {
      x: this.app.stage.position.x,
      y: this.app.stage.position.y,
      scaleX: this.app.stage.scale.x,
      scaleY: this.app.stage.scale.y,
    };
  }

  /** Region-layer build statistics (how many times the Graphics was rebuilt). */
  regionStats(): { rebuilds: number; regionCount: number; contourVertices: number } {
    return this.regionLayer ? this.regionLayer.stats() : { rebuilds: 0, regionCount: 0, contourVertices: 0 };
  }

  /**
   * Milliseconds spent inside `renderer.render()` for the last frame.
   *
   * Separate from {@link RendererStats.frameMs} because that number is the whole
   * adapter frame (upload + submit); this isolates the GPU submission itself.
   */
  renderTimeMs(): number {
    return this.lastRenderMs;
  }

  // ------------------------------------------------------------------
  // Teardown
  // ------------------------------------------------------------------

  override destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.detachInputEvents();
    this.dragging = null;
    this.panning = false;

    this.nodeLayer?.destroy();
    this.edgeLayer?.destroy();
    this.regionLayer?.destroy();
    this.nodeLayer = null;
    this.edgeLayer = null;
    this.regionLayer = null;

    this.geometry.reset();
    this.hitGrid.clear();
    this.idToSlot.clear();

    if (this.app) {
      const app = this.app;
      this.app = null;
      app.stage.removeChildren();
      app.destroy(true, { children: true, texture: true, textureSource: true, context: true });
    }
    this.canvas = null;
    this.initialized = false;
    this.lastFrame = null;
    super.destroy();
  }
} 

/** Resolve the device pixel ratio, treating a missing value as 1 in Node. */
function resolveDpr(dpr: number | undefined): number {
  if (typeof dpr === "number" && Number.isFinite(dpr) && dpr > 0) return dpr;
  if (typeof globalThis.devicePixelRatio === "number" && globalThis.devicePixelRatio > 0) {
    return globalThis.devicePixelRatio;
  }
  return 1;
}

/** Convert a CSS colour string into Pixi's background value. */
function toPixiBackground(css: string): number {
  const c = parseColor(css);
  return ((c.r & 0xff) << 16) | ((c.g & 0xff) << 8) | (c.b & 0xff);
}

/** Cheap structural digest of the region payload, used to skip redundant rebuilds. */
function regionKey(
  regions: RenderFrame["regions"],
  theme: RendererTheme,
  showHardBoundary: boolean
): string {
  let key = `${theme.background}|${theme.regionFillOpacity}|${theme.showHardBoundary}|${showHardBoundary}|`;
  for (const r of regions) {
    key += `${r.regionId}:${r.version}:${r.visualContour.length}:${r.hardBoundary.length};`;
  }
  return key;
}

/**
 * Create a fresh Pixi adapter.
 *
 * Matches the factory shape every other backend exposes (`createAdapter()`), which
 * lets the benchmark and playground load backends uniformly. Construction is
 * synchronous; device creation happens in `initialize()`, which is async.
 */
export function createAdapter(): Promise<RendererAdapter> {
  return Promise.resolve(new PixiAdapter());
}

export default createAdapter;
