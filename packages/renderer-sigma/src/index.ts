import type Graph from "graphology";
import type Sigma from "sigma";

import {
  BaseRendererAdapter,
  NodeHoverTracker,
  now,
  type EdgeView,
  type GraphSnapshot,
  type NodeView,
  type RegionGeometry,
  type RenderFrame,
  type RendererAdapter,
  type RendererCapabilities,
  type RendererEventHandlers,
  type RendererMountOptions,
  type RendererTheme,
  type RendererStats,
  type Viewport,
} from "@partitiongraph/renderer";

import {
  cameraFromViewport,
  screenToWorld,
  viewportFromCamera,
  type SigmaCameraState,
} from "./camera.js";
import {
  HitGrid,
  NODE_FLAG_HIDDEN,
  computePositionDelta,
  cullFrame,
  nodeColor,
  type GraphPosition,
} from "./data.js";
import {
  buildRegionDraws,
  drawRegions,
  prepareOverlayCanvas,
  type ContourDraw,
} from "./regions.js";

/**
 * Sigma.js + Graphology adapter.
 *
 * ## Role of Graphology
 *
 * Sigma renders a Graphology graph. That graph is a **mirror** of the last core
 * snapshot — never a source of truth. `setGraph` builds the mirror once;
 * `applyFrame` writes only the attributes that actually changed. Nothing here
 * computes layout, and no position read back from Sigma is ever treated as
 * authoritative: drags are reported through {@link RendererEventHandlers} and the
 * engine answers with a new frame that overwrites the mirror.
 *
 * ## Camera
 *
 * Sigma is constructed with `autoRescale: false` and `stagePadding: 0`, which
 * makes its graph space equal world space scaled by the camera ratio, with Y
 * pointing **up**. Because of that:
 *
 *  - one graph unit is one CSS pixel at `zoom === 1`;
 *  - node Y is negated when mirrored (`worldToGraph` / `graphToWorld`);
 *  - the camera is fully described by `cameraFromViewport` /
 *    `viewportFromCamera` (see camera.ts), so the region overlay, hit testing and
 *    `getViewport` agree with Sigma to the pixel.
 *
 * ## Regions
 *
 * Sigma has no region primitive. Regions are painted on a dedicated 2D canvas
 * layered into the container with the same viewport transform and
 * device-pixel-ratio scaling. The overlay has `pointer-events: none`, so Sigma
 * keeps receiving every gesture.
 *
 * ## Requirements
 *
 * Sigma needs a real DOM plus WebGL 2. `initialize` throws a clear error when
 * either is missing; all pure decisions (transform, culling, hit testing,
 * overlay drawing) live in the sibling modules and are tested headlessly.
 */

/** Sigma's camera state is also what `getCamera().getState()` returns. */
type SigmaInstance = Sigma;

/** Convert a node id to the string key Graphology/Sigma require. */
function key(id: number): string {
  return String(id);
}

/** Parse a node key back to its numeric id (ids are dense ints from core). */
function idOf(nodeKey: string): number | null {
  const value = Number(nodeKey);
  return Number.isFinite(value) ? value : null;
}

export class SigmaAdapter extends BaseRendererAdapter {
  readonly capabilities: RendererCapabilities = {
    name: "sigma",
    // Regions are a 2D-canvas overlay, not Sigma primitives.
    nativeRegions: false,
    // Sigma issues one instanced draw call for all nodes of a program.
    batchedNodes: true,
    gpu: true,
    // Hit testing is the adapter's spatial grid, not Sigma's picking buffer.
    nativeHitTesting: false,
    labels: true,
  };

  private container: HTMLElement | null = null;
  private sigma: SigmaInstance | null = null;
  private graph: Graph | null = null;

  private overlay: HTMLCanvasElement | null = null;
  private overlayCtx: CanvasRenderingContext2D | null = null;

  private readonly hitGrid = new HitGrid(64);
  /** Deduplicated hover state; emits only when the hovered node changes. */
  private readonly hover = new NodeHoverTracker((id, x, y) => this.handlers.onNodeHover?.(id, x, y));
  /** Graph-space positions last mirrored into Graphology, keyed by node id. */
  private readonly mirrored = new Map<number, GraphPosition>();
  /** Latest core world positions, for hit testing and drag reporting. */
  private readonly worldPositions = new Map<number, { x: number; y: number; r: number }>();
  /** Node flags by id, so a theme swap can recolour without a new snapshot. */
  private readonly flagsById = new Map<number, number>();
  /** Nodes currently hidden from sigma, so visibility changes apply incrementally. */
  private readonly hiddenIds = new Set<number>();

  private regionsBehind = true;
  private lastRegions: readonly RegionGeometry[] = [];
  private lastDrawnNodes = 0;
  private lastDrawnEdges = 0;
  private lastVersion = -1;
  private suspendViewportEvents = false;

  /**
   * Create the sigma renderer.
   *
   * `sigma` and `graphology` are imported lazily so this module stays importable
   * in Node (sigma's bundle evaluates WebGL globals at load time). In a browser
   * the dynamic import resolves from the module graph cache with no extra cost.
   */
  override async initialize(options: RendererMountOptions): Promise<void> {
    super.initialize(options);
    if (this.destroyed) throw new Error("SigmaAdapter: initialize() called after destroy()");
    if (this.sigma) return;

    const container = options.container;
    if (!container) throw new Error("SigmaAdapter: a container element is required");

    if (typeof window === "undefined" || typeof document === "undefined") {
      throw new Error(
        "SigmaAdapter requires a browser environment: sigma renders with WebGL 2 and needs a real DOM. " +
          "Use the pure modules (camera.ts / data.ts / regions.ts) for headless use.",
      );
    }

    const dpr = options.dpr ?? (typeof window.devicePixelRatio === "number" ? window.devicePixelRatio : 1);
    const width = options.width ?? container.clientWidth ?? 800;
    const height = options.height ?? container.clientHeight ?? 600;
    this.viewport = { ...this.viewport, width, height, dpr };
    this.regionsBehind = options.regionsBehind !== false;
    this.container = container;

    // Sigma sizes its canvas from the container's measured box. When the caller
    // gives an explicit size, mirror it onto the container so sigma's own
    // measurement cannot disagree with the viewport the engine renders against.
    if (options.width !== undefined) container.style.width = width + "px";
    if (options.height !== undefined) container.style.height = height + "px";

    // The overlay is absolutely positioned, so the container must be a
    // positioning context. Only touch it when it is not already one.
    if (typeof getComputedStyle === "function") {
      const position = getComputedStyle(container).position;
      if (position === "static" || position === "") container.style.position = "relative";
    }

    const [{ default: GraphCtor }, { default: SigmaCtor }] = await Promise.all([
      import("graphology"),
      import("sigma"),
    ]);
    // Core datasets routinely contain parallel edges and self-loops (the
    // generator samples endpoints independently), so the mirror must be a
    // multi-graph; a simple graph would reject the second edge for a pair.
    const graph: Graph = new GraphCtor({ multi: true, type: "directed", allowSelfLoops: true });
    this.graph = graph;

    // Region overlay canvas. Created before sigma so "behind" can be honoured by
    // insertion order; sigma appends its own stage/mouse layers afterwards.
    const overlay = document.createElement("canvas");
    overlay.style.position = "absolute";
    overlay.style.left = "0";
    overlay.style.top = "0";
    overlay.style.pointerEvents = "none";
    prepareOverlayCanvas(overlay, width, height, dpr);
    if (this.regionsBehind) container.appendChild(overlay);
    else container.appendChild(overlay);
    this.overlay = overlay;
    const ctx = overlay.getContext("2d");
    if (!ctx) {
      overlay.remove();
      this.overlay = null;
      this.graph = null;
      throw new Error("SigmaAdapter: could not acquire a 2D context for the region overlay canvas");
    }
    this.overlayCtx = ctx;

    try {
      this.sigma = new SigmaCtor(graph, container, {
        settings: {
          // Disable sigma's normalization so graph space == world space.
          autoRescale: false,
          stagePadding: 0,
          allowInvalidContainer: true,
          enableNodeDrag: true,
          enableCameraRotation: false,
          minCameraRatio: 1e-4,
          maxCameraRatio: 1e4,
        },
        styles: { stage: { background: this.theme.background } },
      });
    } catch (error) {
      overlay.remove();
      this.overlay = null;
      this.overlayCtx = null;
      this.graph = null;
      const detail = error instanceof Error ? error.message : String(error);
      throw new Error("SigmaAdapter: failed to create the sigma renderer. " + detail);
    }

    // Put the overlay beneath sigma's layers when regions should sit behind.
    if (this.regionsBehind) container.insertBefore(overlay, container.firstChild);

    this.applyCamera(cameraFromViewport(this.viewport));
    this.bindEvents();
  }

  // -------------------------------------------------------------------------
  // Graph mirror
  // -------------------------------------------------------------------------

  setGraph(graph: GraphSnapshot): void {
    const target = this.graph;
    if (!target) return;

    this.mirrored.clear();
    this.worldPositions.clear();
    this.hitGrid.clear();
    this.flagsById.clear();
    this.hiddenIds.clear();

    target.clear();
    // One structural build; applyFrame only patches attributes afterwards.
    for (const node of graph.nodes) {
      target.addNode(key(node.id), this.nodeAttributes(node));
      this.rememberNode(node);
    }
    for (const edge of graph.edges) this.addEdge(target, edge);

    this.lastVersion = graph.version;
    this.sigma?.refresh();
    this.drawOverlay(this.viewport);
  }

  /**
   * Node attributes for Graphology; Y is negated to match sigma's up axis.
   *
   * Visibility is deliberately *not* an attribute: sigma's default styles read
   * `isHidden` from its item-state manager, so hidden nodes are toggled through
   * `setNodesState`, not through graph attributes.
   */
  private nodeAttributes(node: NodeView): {
    x: number;
    y: number;
    size: number;
    color: string;
    label: string;
  } {
    return { x: node.x, y: -node.y, size: node.radius, color: this.colorFor(node.id), label: "" };
  }

  private addEdge(target: Graph, edge: EdgeView): void {
    if (!target.hasNode(key(edge.source)) || !target.hasNode(key(edge.target))) return;
    target.addEdgeWithKey(key(edge.id), key(edge.source), key(edge.target), {
      color: this.theme.edgeColor,
      size: 1,
    });
  }

  /** Resolve a node's colour from its flags via the shared pure helper. */
  private colorFor(id: number): string {
    return nodeColor({ flags: this.flagsById.get(id) ?? 0 }, this.theme);
  }

  /** Record a node's world position and hit footprint. */
  private rememberNode(node: NodeView): void {
    this.worldPositions.set(node.id, { x: node.x, y: node.y, r: node.radius });
    this.mirrored.set(node.id, { x: node.x, y: -node.y });
    this.flagsById.set(node.id, node.flags);
    if ((node.flags & NODE_FLAG_HIDDEN) === 0) this.hitGrid.insert(node.id, node.x, node.y, node.radius);
    else {
      this.hitGrid.remove(node.id);
      this.hiddenIds.add(node.id);
    }
  }

  // -------------------------------------------------------------------------
  // Frame path
  // -------------------------------------------------------------------------

  applyFrame(frame: RenderFrame): void {
    if (this.destroyed) return;
    const startedAt = now();
    const uploadStart = now();

    // Adopt the frame's camera first: the overlay and hit tests use it.
    const viewport = this.adoptViewport(frame.viewport);
    if (frame.dirty.viewport || frame.dirty.fullRedraw) this.syncCamera(viewport);

    const graph = this.graph;
    if (graph) {
      if (frame.dirty.fullRedraw || frame.version !== this.lastVersion) {
        this.syncNodes(graph, frame.nodes);
        this.syncEdges(graph, frame.edges);
        this.lastVersion = frame.version;
      } else if (frame.dirty.nodes) {
        this.syncNodes(graph, frame.nodes);
      } else if (frame.dirty.edges) {
        this.syncEdges(graph, frame.edges);
      }
    }
    const uploadMs = now() - uploadStart;

    if (frame.dirty.regions || frame.dirty.fullRedraw) this.lastRegions = frame.regions;
    this.drawOverlay(viewport);

    const cull = cullFrame(frame.nodes, frame.edges, viewport);
    this.lastDrawnNodes = cull.visibleNodeCount;
    this.lastDrawnEdges = cull.visibleEdgeCount;

    // Sigma schedules its render on the next animation frame.
    this.sigma?.refresh({ schedule: true });
    this.recordFrame(startedAt, uploadMs, this.lastDrawnNodes, this.lastDrawnEdges, this.approximateDrawCalls());
  }

  /** Adopt a frame viewport, keeping our dpr when the frame omits it. */
  private adoptViewport(viewport: Viewport): Viewport {
    const next: Viewport = { ...viewport, dpr: viewport.dpr ?? this.viewport.dpr ?? 1 };
    this.viewport = next;
    return next;
  }

  /**
   * Patch only the nodes whose mirrored coordinates changed.
   *
   * Graphology has no batch "add many" in 0.26, so structural changes rebuild the
   * node set; the steady-state (moved nodes only) stays a per-attribute update
   * with zero edge churn.
   */
  private syncNodes(graph: Graph, nodes: readonly NodeView[]): void {
    const delta = computePositionDelta(nodes, this.mirrored);
    if (delta.structureChanged) {
      this.rebuildNodes(graph, nodes);
      return;
    }
    // Visibility is diffed explicitly: a frame can change only visibility, in
    // which case no node moves and the delta above is empty.
    const frameHidden = new Set(delta.hidden);
    const toHide: number[] = [];
    const toShow: number[] = [];
    for (const id of frameHidden) if (!this.hiddenIds.has(id)) toHide.push(id);
    for (const id of this.hiddenIds) if (!frameHidden.has(id)) toShow.push(id);

    if (delta.moved.length === 0 && toHide.length === 0 && toShow.length === 0) return;

    // Only touched nodes are visited: no per-frame allocation across the graph.
    const moved = new Set(delta.moved);
    const touched = new Set<number>([...delta.moved, ...toHide, ...toShow]);
    for (const node of nodes) {
      if (!touched.has(node.id)) continue;
      this.flagsById.set(node.id, node.flags);
      const isHidden = (node.flags & NODE_FLAG_HIDDEN) !== 0;
      if (moved.has(node.id)) this.writeNode(graph, node);
      if (isHidden) {
        this.hitGrid.remove(node.id);
        this.hiddenIds.add(node.id);
      } else {
        this.writeHitFootprint(node);
        this.hiddenIds.delete(node.id);
      }
    }
    this.applyVisibility(graph, nodes, [...toHide, ...toShow]);
  }

  /**
   * Push visibility changes into sigma's item state.
   *
   * Sigma's default styles render `isHidden` items as hidden, so a hidden node
   * must be excluded from drawing by state rather than by removing it from the
   * graph (core still owns it, and edges reference it).
   */
  private applyVisibility(graph: Graph, nodes: readonly NodeView[], changed: readonly number[]): void {
    const instance = this.sigma;
    const hiddenNow: string[] = [];
    const visibleNow: string[] = [];
    const candidates = changed.length > 0 ? changed : nodes.map((node) => node.id);
    for (const id of candidates) {
      const nodeKey = key(id);
      if (!graph.hasNode(nodeKey)) continue;
      const flags = this.flagsById.get(id) ?? 0;
      if ((flags & NODE_FLAG_HIDDEN) !== 0) hiddenNow.push(nodeKey);
      else visibleNow.push(nodeKey);
    }
    for (const id of hiddenNow) this.hiddenIds.add(Number(id));
    for (const id of visibleNow) this.hiddenIds.delete(Number(id));
    if (!instance) return;
    if (hiddenNow.length > 0) instance.setNodesState(hiddenNow, { isHidden: true });
    if (visibleNow.length > 0) instance.setNodesState(visibleNow, { isHidden: false });
  }

  /** Mirror one node's mutable attributes into Graphology and local indexes. */
  private writeNode(graph: Graph, node: NodeView): void {
    const nodeKey = key(node.id);
    if (!graph.hasNode(nodeKey)) return;
    graph.setNodeAttribute(nodeKey, "x", node.x);
    graph.setNodeAttribute(nodeKey, "y", -node.y);
    graph.setNodeAttribute(nodeKey, "size", node.radius);
    this.mirrored.set(node.id, { x: node.x, y: -node.y });
    this.worldPositions.set(node.id, { x: node.x, y: node.y, r: node.radius });
    if ((node.flags & NODE_FLAG_HIDDEN) === 0) this.hitGrid.insert(node.id, node.x, node.y, node.radius);
    else this.hitGrid.remove(node.id);
  }

  private writeHitFootprint(node: NodeView): void {
    this.worldPositions.set(node.id, { x: node.x, y: node.y, r: node.radius });
    this.hitGrid.insert(node.id, node.x, node.y, node.radius);
  }

  private rebuildNodes(graph: Graph, nodes: readonly NodeView[]): void {
    graph.clear();
    this.mirrored.clear();
    this.worldPositions.clear();
    this.hitGrid.clear();
    this.flagsById.clear();
    this.hiddenIds.clear();
    for (const node of nodes) {
      graph.addNode(key(node.id), this.nodeAttributes(node));
      this.rememberNode(node);
    }
  }

  /** Rebuild edges only when the edge set actually changed (never per frame). */
  private syncEdges(graph: Graph, edges: readonly EdgeView[]): void {
    const existing = graph.size;
    if (existing === edges.length) {
      let same = true;
      for (const edge of edges) {
        if (!graph.hasEdge(key(edge.id))) {
          same = false;
          break;
        }
      }
      if (same) return;
    }
    for (const edge of edges) {
      const edgeKey = key(edge.id);
      if (graph.hasEdge(edgeKey)) graph.dropEdge(edgeKey);
    }
    for (const edge of edges) this.addEdge(graph, edge);
  }

  // -------------------------------------------------------------------------
  // Camera
  // -------------------------------------------------------------------------

  private applyCamera(camera: SigmaCameraState): void {
    const instance = this.sigma;
    if (!instance) return;
    instance.getCamera().setState({ x: camera.x, y: camera.y, ratio: camera.ratio, angle: camera.angle });
  }

  private syncCamera(viewport: Viewport): void {
    this.suspendViewportEvents = true;
    try {
      this.applyCamera(cameraFromViewport(viewport));
    } finally {
      this.suspendViewportEvents = false;
    }
  }

  override setViewport(viewport: Viewport): void {
    const next = this.adoptViewport(viewport);
    this.syncCamera(next);
    this.drawOverlay(next);
    this.handlers.onViewportChange?.(next, "api");
  }

  // -------------------------------------------------------------------------
  // Region overlay
  // -------------------------------------------------------------------------

  private drawOverlay(viewport: Viewport): void {
    const canvas = this.overlay;
    const ctx = this.overlayCtx;
    if (!canvas || !ctx) return;
    const dpr = viewport.dpr ?? 1;
    prepareOverlayCanvas(canvas, viewport.width, viewport.height, dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const draws: ContourDraw[] = buildRegionDraws(this.lastRegions, viewport, this.theme);
    drawRegions(ctx, draws, viewport.width, viewport.height);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
  }

  // -------------------------------------------------------------------------
  // Events
  // -------------------------------------------------------------------------

  private bindEvents(): void {
    const instance = this.sigma;
    if (!instance) return;

    instance.getCamera().on("updated", () => {
      if (this.suspendViewportEvents || this.destroyed) return;
      const next = viewportFromCamera(
        instance.getCamera().getState(),
        this.viewport.width,
        this.viewport.height,
        this.viewport.dpr ?? 1,
      );
      this.viewport = next;
      this.drawOverlay(next);
      this.handlers.onViewportChange?.(next, "user");
    });

    instance.on("nodeDragStart", ({ node }) => {
      const id = idOf(node);
      if (id === null) return;
      const world = this.worldPositions.get(id);
      if (world) this.handlers.onDragStart?.(id, world.x, world.y);
    });

    instance.on("nodeDrag", ({ node, event }) => {
      const id = idOf(node);
      if (id === null) return;
      const point = this.viewportEventToWorld(event);
      const world = this.worldPositions.get(id);
      if (world) {
        // A local preview only: the authoritative position arrives via applyFrame.
        world.x = point.x;
        world.y = point.y;
        this.hitGrid.insert(id, point.x, point.y, world.r);
      }
      this.handlers.onDragMove?.(id, point.x, point.y);
    });

    instance.on("nodeDragEnd", ({ node }) => {
      const id = idOf(node);
      if (id === null) return;
      const world = this.worldPositions.get(id);
      // Sigma moved the node's attributes during the drag preview. Forget the
      // mirrored position so the next frame re-writes it from core.
      this.mirrored.delete(id);
      this.handlers.onDragEnd?.(id, world?.x ?? 0, world?.y ?? 0);
    });

    instance.on("clickNode", ({ node, event }) => {
      const id = idOf(node);
      const point = this.viewportEventToWorld(event);
      this.handlers.onNodeClick?.(id, point.x, point.y);
    });

    instance.on("clickStage", ({ event }) => {
      const point = this.viewportEventToWorld(event);
      this.handlers.onNodeClick?.(null, point.x, point.y);
    });

    instance.on("enterNode", ({ node, event }) => {
      const id = idOf(node);
      if (id === null) return;
      const point = this.viewportEventToWorld(event);
      this.hover.update(id, point.x, point.y);
    });

    instance.on("leaveNode", ({ event }) => {
      const point = this.viewportEventToWorld(event);
      this.hover.clear(point.x, point.y);
    });
  }

  /** Convert a sigma mouse event (container-relative CSS px) into world space. */
  private viewportEventToWorld(event: { x: number; y: number }): { x: number; y: number } {
    return screenToWorld(this.viewport, event.x, event.y);
  }

  // -------------------------------------------------------------------------
  // Resize / theme / hit test / stats / teardown
  // -------------------------------------------------------------------------

  override resize(width: number, height: number, dpr?: number): void {
    const nextDpr = dpr ?? this.viewport.dpr ?? 1;
    this.viewport = { ...this.viewport, width, height, dpr: nextDpr };
    // Sigma measures the container, so the requested size must reach the DOM or
    // its canvas would keep the old dimensions while the viewport changed.
    const container = this.container;
    if (container) {
      container.style.width = width + "px";
      container.style.height = height + "px";
    }
    if (this.overlay) prepareOverlayCanvas(this.overlay, width, height, nextDpr);
    this.sigma?.resize(true);
    this.drawOverlay(this.viewport);
    this.handlers.onResize?.(width, height);
  }

  override setTheme(theme: RendererTheme): void {
    super.setTheme(theme);
    const graph = this.graph;
    if (graph) {
      graph.updateEachNodeAttributes(
        (nodeKey: string, attributes: Record<string, unknown>) => {
          const id = idOf(nodeKey);
          if (id === null) return attributes;
          return { ...attributes, color: this.colorFor(id) };
        },
        { attributes: ["color"] },
      );
      graph.updateEachEdgeAttributes(
        (_edgeKey: string, attributes: Record<string, unknown>) => ({ ...attributes, color: theme.edgeColor }),
        { attributes: ["color"] },
      );
    }
    if (this.container) this.container.style.backgroundColor = theme.background;
    this.drawOverlay(this.viewport);
    this.sigma?.refresh({ schedule: true });
  }

  hitTest(worldX: number, worldY: number): number | null {
    return this.hitGrid.hitTest(worldX, worldY);
  }

  renderNow(): void {
    if (this.destroyed) return;
    const startedAt = now();
    this.sigma?.refresh();
    this.drawOverlay(this.viewport);
    this.recordFrame(startedAt, 0, this.lastDrawnNodes, this.lastDrawnEdges, this.approximateDrawCalls());
  }

  /**
   * Sigma does not expose a draw-call counter (it renders instanced programs on
   * the GPU), so this is a **documented approximation**: one node program plus one
   * edge program per frame. It is reported so benchmarks compare shape, never as a
   * hardware counter.
   */
  private approximateDrawCalls(): number {
    const graph = this.graph;
    if (!graph) return 0;
    return graph.order > 0 ? 2 : 0;
  }

  override getStats(): RendererStats {
    return this.stats;
  }

  override destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    try {
      this.sigma?.kill();
    } catch {
      // Sigma may already be detached; destroy() must stay idempotent.
    }
    this.sigma = null;
    this.overlay?.remove();
    this.overlay = null;
    this.overlayCtx = null;
    this.graph = null;
    this.mirrored.clear();
    this.worldPositions.clear();
    this.hitGrid.clear();
    this.flagsById.clear();
    this.hiddenIds.clear();
    super.destroy();
  }
}

/** Factory used by the engine, benchmark and playground to build a fresh adapter. */
export function createAdapter(): RendererAdapter {
  return new SigmaAdapter();
}

export type { RendererEventHandlers };
