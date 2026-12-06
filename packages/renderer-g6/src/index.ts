import { BaseNode, Graph, register } from "@antv/g6";
import type { BaseNodeStyleProps, EdgeData, IElementDragEvent, IEvent, NodeData } from "@antv/g6";
import type { Group } from "@antv/g";
import type { DisplayObject } from "@antv/g";
import {
  BaseRendererAdapter,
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
  type RendererStats,
  type RendererTheme,
  type Viewport,
} from "@partitiongraph/renderer";

import {
  cameraFromViewport,
  cameraMatchesViewport,
  clampZoom,
  panDeltaToCentre,
  viewportFromCamera,
  viewportEquals,
  type BackendCamera,
} from "./camera.js";
import {
  EDGE_TYPE,
  NODE_TYPE,
  NodeHitGrid,
  NodePositions,
  REGION_TYPE,
  cullEdges,
  cullNodes,
  nodeFill,
  toEdgeData,
  toEdgeDatum,
  toNodeData,
  toNodeDatum,
  visibleWorldBounds,
} from "./g6-data.js";
import { regionFingerprint, regionZIndex, toRegionDatum } from "./g6-regions.js";

/**
 * AntV G6 v5 adapter.
 *
 * Architectural contract (see `@partitiongraph/renderer`):
 *
 *  - **Core owns the truth.** The adapter never runs a layout (`layout: undefined`)
 *    and never treats a G6 element position as authoritative. `setGraph` converts
 *    the snapshot to G6 data once; `applyFrame` pushes only the positions that
 *    changed and calls `graph.draw()`. G6's built-in drag writes are discarded
 *    the moment the engine re-applies the authoritative frame.
 *  - **The camera is a mapping, not a state owner.** `setViewport` drives G6's
 *    camera and `getViewport` reads it back, so user gestures are reported upward
 *    via `onViewportChange` instead of being kept locally.
 *  - **Regions are real G6 elements** drawn from `visualContour` — never invented —
 *    with `hardBoundary` as a separate stroke when the theme asks for it. Because
 *    they are ordinary G6 nodes they follow the camera exactly, with no overlay
 *    bookkeeping and no second source of truth for the transform.
 */

/** Capabilities advertised by the G6 backend. */
export const G6_CAPABILITIES: RendererCapabilities = {
  name: "g6",
  nativeRegions: true,
  batchedNodes: false,
  gpu: false,
  nativeHitTesting: false,
  labels: true,
  drawCalls: 2,
};

/** Extra style props the region element reads on top of the node base style. */
interface RegionStyleProps extends BaseNodeStyleProps {
  /** SVG path data for the visual contour, in region-local coordinates. */
  d?: string;
  /** SVG path data for the hard boundary, or empty when it must not be drawn. */
  hardD?: string;
  /** Stroke colour for the hard boundary. */
  hardStroke?: string;
  /** Stroke width for the hard boundary. */
  hardLineWidth?: number;
  /** Dash length for the hard boundary. */
  hardLineDash?: number;
}

/**
 * G6 node type that draws a region.
 *
 * The key shape is a `Path` in region-local coordinates so G6's camera places and
 * scales it exactly like any other element; the hard boundary is a second path in
 * the same group, keeping the isolation proof visible next to the visual contour.
 */
class RegionNode extends BaseNode<RegionStyleProps> {
  protected override drawKeyShape(
    attributes: Required<RegionStyleProps>,
    container: Group,
  ): DisplayObject | undefined {
    const dash = attributes.hardLineDash ?? 4;
    const key = this.upsert(
      "key",
      "path",
      {
        d: attributes.d ?? "",
        fill: attributes.fill ?? "transparent",
        fillOpacity: attributes.fillOpacity ?? 0.35,
        stroke: attributes.stroke ?? "transparent",
        lineWidth: attributes.lineWidth ?? 1.5,
        lineJoin: "round",
        pointerEvents: "none",
        zIndex: attributes.zIndex ?? 0,
      },
      container,
    );
    this.upsert(
      "hard",
      "path",
      attributes.hardD
        ? {
            d: attributes.hardD,
            fill: "transparent",
            stroke: attributes.hardStroke ?? "#ef4444",
            lineWidth: attributes.hardLineWidth ?? 1,
            lineDash: [dash, dash],
            pointerEvents: "none",
            zIndex: (attributes.zIndex ?? 0) + 1,
          }
        : false,
      container,
    );
    return key;
  }
}

/** Extra style props the core node element reads. */
interface CoreNodeStyleProps extends BaseNodeStyleProps {
  /** Circle radius in world units (core's `NodeView.radius`). */
  r?: number;
}

/** G6 node type for core graph nodes: a circle sized from the core radius. */
class CoreNode extends BaseNode<CoreNodeStyleProps> {
  protected override drawKeyShape(
    attributes: Required<CoreNodeStyleProps>,
    container: Group,
  ): DisplayObject | undefined {
    return this.upsert(
      "key",
      "circle",
      {
        r: Math.max(0.01, attributes.r ?? 4),
        fill: attributes.fill ?? "#7dd3fc",
        fillOpacity: attributes.fillOpacity ?? 1,
        stroke: attributes.stroke ?? "transparent",
        lineWidth: attributes.lineWidth ?? 0,
        pointerEvents: "auto",
        zIndex: attributes.zIndex ?? 0,
      },
      container,
    );
  }

  /**
   * Where an edge attached to this node should start/end.
   *
   * The base implementation runs a rectangle/polygon intersection against the key
   * shape's bounds, which degenerates for a circle whose bounds are square only up
   * to rounding. Solving the circle intersection directly is exact, cheap and
   * cannot throw, which matters because G6 calls this for every incident edge on
   * every draw.
   */
  public override getIntersectPoint(point: [number, number, number]): [number, number, number] {
    const centre = this.getCenter();
    const cx = centre[0];
    const cy = centre[1];
    const px = point[0];
    const py = point[1];
    const dx = px - cx;
    const dy = py - cy;
    const distance = Math.hypot(dx, dy);
    const radius = Math.max(0.01, (this.attributes as CoreNodeStyleProps).r ?? 4);
    if (distance < 1e-9) return [cx + radius, cy, 0];
    const scale = radius / distance;
    return [cx + dx * scale, cy + dy * scale, 0];
  }
}

let typesRegistered = false;

/** Register the adapter's custom G6 element types exactly once per realm. */
function ensureTypesRegistered(): void {
  if (typesRegistered) return;
  register("node", REGION_TYPE, RegionNode);
  register("node", NODE_TYPE, CoreNode);
  typesRegistered = true;
}

/** A G6 camera with the setters the adapter needs. */
interface WritableCamera {
  getZoom(): number;
  getPosition(): [number, number, number];
  getFocalPoint(): [number, number, number];
  setZoom(zoom: number): unknown;
  setPosition(position: [number, number, number]): unknown;
  setFocalPoint(position: [number, number, number]): unknown;
}

/** Access G6's camera as a writable object. */
function writableCamera(graph: Graph): WritableCamera {
  return graph.getCanvas().getCamera() as unknown as WritableCamera;
}

/** Read the current camera from G6. */
function readCamera(graph: Graph): BackendCamera {
  const camera = graph.getCanvas().getCamera();
  const position = camera.getPosition();
  const focal = camera.getFocalPoint();
  return {
    zoom: camera.getZoom(),
    position: [position[0], position[1], position[2]],
    focal: [focal[0], focal[1], focal[2]],
  };
}

/** Construction options for {@link G6Adapter}. */
export interface G6AdapterOptions {
  /** Theme applied before the first frame. */
  readonly theme?: RendererTheme;
  /** Interaction handlers. */
  readonly handlers?: RendererEventHandlers;
  /** Draw regions above nodes instead of below them (default: below). */
  readonly regionsAbove?: boolean;
}

/**
 * Adapter for AntV G6 v5.
 *
 * One G6 `Graph` per adapter instance; G6 renders into a container the caller
 * owns, and `destroy()` releases it.
 */
export class G6Adapter extends BaseRendererAdapter {
  public readonly capabilities: RendererCapabilities = G6_CAPABILITIES;

  private graph: Graph | null = null;
  private container: HTMLElement | null = null;
  private readonly positions = new NodePositions();
  private readonly hitGrid = new NodeHitGrid();
  private regionsAbove: boolean;
  private drawnNodes = 0;
  private drawnEdges = 0;
  private drawCalls = 0;
  private readonly regionFingerprints = new Map<number, string>();
  private readonly regionIds = new Set<number>();
  private lastRegions: readonly RegionGeometry[] = [];
  private regionStylesDirty = false;
  private regionsNeedResync = false;
  private structureDirty = true;
  private ready = false;
  private preparePromise: Promise<void> | null = null;
  private pendingViewport: Viewport | null = null;
  private framePending = false;
  private drawInFlight: Promise<void> | null = null;
  private suppressViewportCallback = false;
  private readonly unsubscribers: (() => void)[] = [];

  constructor(options: G6AdapterOptions = {}) {
    super();
    this.regionsAbove = options.regionsAbove === true;
    if (options.theme) this.theme = options.theme;
    if (options.handlers) this.handlers = options.handlers;
  }

  // ------------------------------------------------------------------
  // Lifecycle
  // ------------------------------------------------------------------

  public override initialize(options: RendererMountOptions): Promise<void> | void {
    if (this.destroyed) throw new Error("G6Adapter: cannot initialize a destroyed adapter");
    if (this.graph) return this.preparePromise ?? undefined;
    this.applyMountOptions(options);
    ensureTypesRegistered();

    // The mount option is the documented switch; the constructor option is a
    // static default that an explicit mount option overrides.
    if (options.regionsBehind !== undefined) this.regionsAbove = options.regionsBehind === false;
    const container = options.container;
    this.container = container;
    if (container.style) {
      if (!container.style.position) container.style.position = "relative";
      if (!container.style.overflow) container.style.overflow = "hidden";
      container.style.background = this.theme.background;
    }

    const graph = new Graph({
      container,
      width: this.viewport.width,
      height: this.viewport.height,
      // Core owns every coordinate: G6 must never run a layout.
      layout: undefined,
      animation: false,
      background: "transparent",
      devicePixelRatio: this.viewport.dpr ?? 1,
      autoResize: false,
      behaviors: [
        { type: "drag-canvas", key: "pg-drag-canvas" },
        { type: "zoom-canvas", key: "pg-zoom-canvas" },
        {
          type: "drag-element",
          key: "pg-drag-element",
          // Only core nodes are draggable: a region must never move on its own.
          enable: (event: IElementDragEvent) => nodeIdFromEvent(event) !== null,
        },
      ],
      node: {
        style: (datum: NodeData) => ({ ...(datum.style ?? {}) }),
      },
      edge: {
        style: (datum: EdgeData) => ({ lineWidth: 1, ...(datum.style ?? {}) }),
        // Draw edges centre-to-centre. G6's default endpoint resolution calls
        // `node.getIntersectPoint()`, which throws ("Vectors could not operate due to
        // different dimensions") when the node geometry is a custom shape without a
        // concrete polygon. We control the visual, so disabling the connection-point
        // lookup is both correct and faster.
        // `type: "line"` with explicit endpoints bypasses G6's connection-point solver.
        type: "line",
      },
    });
    this.graph = graph;

    this.bindEvents(graph);
    // G6 builds its runtime (and therefore its viewport controller) during the
    // first render; camera operations before that would hit an uninitialized
    // context, so every public entry point waits on this promise.
    this.preparePromise = this.prepareBackend(graph);
    return this.preparePromise;
  }

  /** Render once so G6's runtime exists, then apply anything queued meanwhile. */
  private async prepareBackend(graph: Graph): Promise<void> {
    try {
      await graph.render();
    } catch {
      // A failed first render still leaves the canvas usable for later draws.
      try {
        await graph.draw();
      } catch {
        // Nothing further can be done; the adapter keeps reporting its own state.
      }
    }
    if (this.destroyed) return;
    this.ready = true;
    const pending = this.pendingViewport;
    this.pendingViewport = null;
    if (pending) this.applyViewportToBackend(pending);
  }

  private applyMountOptions(options: RendererMountOptions): void {
    this.theme = options.theme ?? this.theme;
    if (options.handlers) this.handlers = options.handlers;
    const container = options.container;
    const width = options.width ?? container.clientWidth ?? this.viewport.width;
    const height = options.height ?? container.clientHeight ?? this.viewport.height;
    this.viewport = {
      ...this.viewport,
      width: width > 0 ? width : this.viewport.width,
      height: height > 0 ? height : this.viewport.height,
      dpr: options.dpr ?? this.viewport.dpr ?? 1,
    };
  }

  private bindEvents(graph: Graph): void {
    const onNodeClick = (event: IEvent): void => {
      const handler = this.handlers.onNodeClick;
      if (!handler) return;
      const id = nodeIdFromEvent(event);
      if (id === null) {
        handler(null, this.viewport.x, this.viewport.y);
        return;
      }
      handler(id, this.positions.xOf(id), this.positions.yOf(id));
    };
    graph.on("node:click", onNodeClick);
    this.unsubscribers.push(() => graph.off("node:click", onNodeClick));

    const onDragStart = (event: IEvent): void => this.handleDrag("start", event);
    const onDrag = (event: IEvent): void => this.handleDrag("move", event);
    const onDragEnd = (event: IEvent): void => this.handleDrag("end", event);
    graph.on("node:dragstart", onDragStart);
    graph.on("node:drag", onDrag);
    graph.on("node:dragend", onDragEnd);
    this.unsubscribers.push(() => {
      graph.off("node:dragstart", onDragStart);
      graph.off("node:drag", onDrag);
      graph.off("node:dragend", onDragEnd);
    });

    const onAfterTransform = (): void => this.reportViewportChange("user");
    graph.on("aftertransform", onAfterTransform);
    this.unsubscribers.push(() => graph.off("aftertransform", onAfterTransform));
  }

  // ------------------------------------------------------------------
  // Data
  // ------------------------------------------------------------------

  public setGraph(graph: GraphSnapshot): void {
    this.ensureLive();
    this.positions.build(graph.nodes);
    this.hitGrid.build(this.positions);
    this.structureDirty = true;
    this.regionFingerprints.clear();
    this.regionIds.clear();
    this.regionsNeedResync = true;
    this.uploadFullData(graph);
  }

  /** Convert a snapshot to G6 data and load it in one call. */
  private uploadFullData(graph: GraphSnapshot): void {
    const g6 = this.graph;
    if (!g6) return;
    const started = now();
    g6.setData({
      nodes: toNodeData(graph, this.theme) as unknown as NodeData[],
      edges: toEdgeData(graph, this.theme) as unknown as EdgeData[],
    });
    const uploadMs = now() - started;
    this.recordFrame(started, uploadMs, this.drawnNodes, this.drawnEdges, this.drawCalls);
  }

  public applyFrame(frame: RenderFrame): void {
    if (this.destroyed) return;
    const g6 = this.graph;
    if (!g6) return;
    const started = now();
    let uploadMs = 0;

    // --- camera ---------------------------------------------------------
    this.viewport = { ...this.viewport, width: frame.viewport.width, height: frame.viewport.height };
    if (frame.dirty.viewport || frame.dirty.fullRedraw) this.applyViewportToBackend(frame.viewport);

    // --- nodes / edges --------------------------------------------------
    if (frame.dirty.fullRedraw || this.structureDirty) {
      this.structureDirty = false;
      const uploadStarted = now();
      this.positions.build(frame.nodes);
      this.hitGrid.build(this.positions);
      const snapshot: GraphSnapshot = {
        nodes: frame.nodes,
        edges: frame.edges,
        clusters: frame.clusters,
        nodeCount: frame.nodes.length,
        edgeCount: frame.edges.length,
        clusterCount: frame.clusters.length,
        version: frame.version,
        bounds: { minX: 0, minY: 0, maxX: 0, maxY: 0 },
      };
      g6.setData({
        nodes: toNodeData(snapshot, this.theme) as unknown as NodeData[],
        edges: toEdgeData(snapshot, this.theme) as unknown as EdgeData[],
      });
      // setData replaces the whole data set, so every region element is gone
      // with it. Drop the bookkeeping and force the region pass below to
      // re-create all of them.
      this.regionFingerprints.clear();
      this.regionIds.clear();
      this.regionsNeedResync = true;
      uploadMs += now() - uploadStarted;
    } else if (frame.dirty.nodes || frame.dirty.edges) {
      // Hot path: upload only the nodes whose position or radius changed.
      const uploadStarted = now();
      const moved: string[] = [];
      this.positions.update(frame.nodes, moved);
      if (moved.length > 0) {
        const updates: { id: string; style: { x: number; y: number } }[] = new Array(moved.length);
        for (let i = 0; i < moved.length; i++) {
          const key = moved[i];
          const id = Number(key.slice(1));
          const slot = this.positions.indexOf(id);
          updates[i] = { id: key, style: { x: this.positions.xs[slot], y: this.positions.ys[slot] } };
        }
        g6.updateNodeData(updates satisfies { id: string; style: { x: number; y: number } }[]);
        this.hitGrid.build(this.positions);
      }
      uploadMs += now() - uploadStarted;
    }

    // --- regions --------------------------------------------------------
    if (
      frame.dirty.regions ||
      frame.dirty.fullRedraw ||
      this.regionStylesDirty ||
      this.regionsNeedResync ||
      this.regionIds.size !== frame.regions.length
    ) {
      const uploadStarted = now();
      const force = this.regionStylesDirty;
      this.regionStylesDirty = false;
      this.regionsNeedResync = false;
      this.syncRegions(frame.regions, force);
      uploadMs += now() - uploadStarted;
    }

    // --- draw -----------------------------------------------------------
    this.drawnNodes = cullNodes(frame.nodes, visibleWorldBounds(frame.viewport)).count;
    this.drawnEdges = cullEdges(frame.edges, this.positions, visibleWorldBounds(frame.viewport)).count;
    this.draw();
    this.recordFrame(started, uploadMs, this.drawnNodes, this.drawnEdges, this.drawCalls);
  }

  /** Upload only the regions whose geometry changed, and drop regions that left. */
  private syncRegions(regions: readonly RegionGeometry[], force = false): void {
    const g6 = this.graph;
    if (!g6) return;
    this.lastRegions = regions;
    const seen = new Set<number>();
    const add: NodeData[] = [];
    const update: { id: string; style: Record<string, unknown> }[] = [];
    const remove: string[] = [];
    const zIndex = this.regionsAbove ? 1_000_000 : regionZIndex(regions.length);
    for (let i = 0; i < regions.length; i++) {
      const region = regions[i];
      seen.add(region.regionId);
      const fingerprint = regionFingerprint(region);
      const datum = toRegionDatum(region, i, this.theme, this.theme.showHardBoundary);
      const style = { ...datum.style, zIndex };
      const previous = this.regionsNeedResync ? undefined : this.regionFingerprints.get(region.regionId);
      if (previous === undefined) {
        add.push({ id: datum.id, type: datum.type, style });
      } else if (previous !== fingerprint || force) {
        // A forced update carries the whole style (theme change); a geometry
        // update only needs the paths and anchor.
        update.push({
          id: datum.id,
          style: force
            ? ({ ...style } as Record<string, unknown>)
            : { x: style.x, y: style.y, d: style.d, hardD: style.hardD },
        });
      }
      this.regionFingerprints.set(region.regionId, fingerprint);
    }
    for (const id of this.regionIds) {
      if (!seen.has(id)) remove.push("r" + id);
    }
    if (update.length > 0) g6.updateNodeData(update);
    if (add.length > 0) g6.addNodeData(add);
    if (remove.length > 0) g6.removeNodeData(remove);
    this.regionIds.clear();
    for (const id of seen) this.regionIds.add(id);
  }

  // ------------------------------------------------------------------
  // Camera
  // ------------------------------------------------------------------

  public override setViewport(viewport: Viewport): void {
    this.viewport = { ...viewport, width: this.viewport.width, height: this.viewport.height };
    if (this.graph) this.applyViewportToBackend(this.viewport);
  }

  /**
   * Push a viewport into G6's camera.
   *
   * G6's camera is `(zoom, position, focalPoint)`; a {@link Viewport} means "the
   * world point at the centre is (x, y)". The adapter zooms to the requested
   * factor, pans by the residual screen delta, then verifies the result — so the
   * camera ends up exactly on the requested viewport and never drifts.
   */
  private applyViewportToBackend(target: Viewport): void {
    const g6 = this.graph;
    if (!g6) return;
    if (!this.ready) {
      // Queue until G6's runtime exists; the last requested camera wins.
      this.pendingViewport = target;
      return;
    }
    const size = { width: this.viewport.width, height: this.viewport.height };
    const clamped: Viewport = {
      ...target,
      zoom: clampZoom(target.zoom),
      width: size.width,
      height: size.height,
    };
    this.suppressViewportCallback = true;
    try {
      const desired = cameraFromViewport(clamped, size);
      const camera = writableCamera(g6);
      // G6's camera is written directly: `zoomTo`/`translateBy` are async and
      // leave float residue, which would make getViewport racy and imprecise.
      camera.setFocalPoint([desired.focal[0], desired.focal[1], desired.focal[2]]);
      camera.setPosition([desired.position[0], desired.position[1], desired.position[2]]);
      camera.setZoom(desired.zoom);
      // Verify; the only way this fails is a G6 camera change, and a single pan
      // correction then lands it exactly.
      const actual = readCamera(g6);
      if (!cameraMatchesViewport(actual, size, clamped, 1e-3)) {
        const [dx, dy] = panDeltaToCentre(actual, size, clamped.x, clamped.y);
        if (Math.abs(dx) > 1e-9 || Math.abs(dy) > 1e-9) {
          const position = actual.position;
          camera.setPosition([position[0] + dx, position[1] + dy, position[2]]);
        }
      }
    } finally {
      this.suppressViewportCallback = false;
    }
    this.viewport = clamped;
  }

  public override getViewport(): Viewport {
    const g6 = this.graph;
    if (!g6 || this.destroyed) return this.viewport;
    const size = { width: this.viewport.width, height: this.viewport.height };
    const derived = viewportFromCamera(readCamera(g6), size, this.viewport.dpr ?? 1);
    // Prefer the requested viewport while the backend agrees with it; report the
    // backend value once a user gesture has moved the camera away.
    return viewportEquals(derived, this.viewport, 1e-2) ? this.viewport : derived;
  }

  private reportViewportChange(source: "user" | "api"): void {
    if (this.suppressViewportCallback || !this.graph) return;
    const size = { width: this.viewport.width, height: this.viewport.height };
    const derived = viewportFromCamera(readCamera(this.graph), size, this.viewport.dpr ?? 1);
    this.viewport = derived;
    this.handlers.onViewportChange?.(derived, source);
  }

  // ------------------------------------------------------------------
  // Interaction forwarding
  // ------------------------------------------------------------------

  private handleDrag(phase: "start" | "move" | "end", event: IEvent): void {
    const id = nodeIdFromEvent(event);
    if (id === null) return;
    const slot = this.positions.indexOf(id);
    if (slot < 0) return;
    const x = this.positions.xs[slot];
    const y = this.positions.ys[slot];
    if (phase === "start") {
      this.handlers.onDragStart?.(id, x, y);
    } else if (phase === "move") {
      this.handlers.onDragMove?.(id, x, y);
    } else {
      this.handlers.onDragEnd?.(id, x, y);
      // G6 moved the element during the gesture; core is the only owner of
      // position, so the drawn position is snapped back to the authoritative
      // value. The engine's next frame may legitimately move it again.
      this.restoreAuthoritativePositions([id]);
    }
  }

  /**
   * Snap G6's element positions back to the adapter's tracked (core-provided)
   * positions. Called after a drag so G6 can never become the state owner.
   */
  private restoreAuthoritativePositions(ids: readonly number[]): void {
    const g6 = this.graph;
    if (!g6) return;
    const updates: { id: string; style: { x: number; y: number } }[] = [];
    for (const id of ids) {
      const slot = this.positions.indexOf(id);
      if (slot < 0) continue;
      updates.push({
        id: "n" + id,
        style: { x: this.positions.xs[slot], y: this.positions.ys[slot] },
      });
    }
    if (updates.length === 0) return;
    g6.updateNodeData(updates);
    this.draw();
  }

  // ------------------------------------------------------------------
  // Rendering
  // ------------------------------------------------------------------

  public renderNow(): void {
    this.draw();
  }

  /** Schedule a G6 draw, coalescing requests made while one is already in flight. */
  private draw(): void {
    const g6 = this.graph;
    if (!g6 || this.destroyed) return;
    this.drawCalls++;
    if (this.drawInFlight) {
      this.framePending = true;
      return;
    }
    this.drawInFlight = g6.draw().catch(() => undefined);
    void this.drawInFlight.then(() => {
      this.drawInFlight = null;
      if (this.framePending && !this.destroyed) {
        this.framePending = false;
        this.draw();
      }
    });
  }

  // ------------------------------------------------------------------
  // Sizing / theme
  // ------------------------------------------------------------------

  public override resize(width: number, height: number, dpr?: number): void {
    const safeWidth = Math.max(1, Math.round(width));
    const safeHeight = Math.max(1, Math.round(height));
    this.viewport = {
      ...this.viewport,
      width: safeWidth,
      height: safeHeight,
      dpr: dpr ?? this.viewport.dpr ?? 1,
    };
    const g6 = this.graph;
    if (!g6) return;
    this.suppressViewportCallback = true;
    try {
      g6.setSize(safeWidth, safeHeight);
      if (!this.ready) return;
      this.applyViewportToBackend(this.viewport);
    } finally {
      this.suppressViewportCallback = false;
    }
    this.handlers.onResize?.(safeWidth, safeHeight);
  }

  public override setTheme(theme: RendererTheme): void {
    this.theme = theme;
    if (this.container?.style) this.container.style.background = theme.background;
    const g6 = this.graph;
    if (!g6) return;
    // Colours live in element style, so a theme change re-uploads every style.
    // Region bookkeeping is kept intact and the existing elements are restyled,
    // which avoids re-adding ids G6 already holds.
    this.structureDirty = true;
    if (this.lastRegions.length > 0) {
      this.syncRegions(this.lastRegions, true);
      this.regionStylesDirty = false;
    } else {
      this.regionStylesDirty = true;
    }
    g6.updateNodeData(
      g6.getNodeData().map((datum) => {
        const id = parseNodeId(datum.id);
        // Region data must keep its type; its colours are restyled separately.
        if (id === null) return { id: datum.id, type: datum.type };
        const slot = this.positions.indexOf(id);
        if (slot < 0) return { id: datum.id };
        return { id: datum.id, style: { fill: nodeFill(this.nodeView(id, slot), theme) } };
      }),
    );
    g6.updateEdgeData(
      g6.getEdgeData().map((datum) => ({
        id: datum.id,
        style: { stroke: theme.edgeColor, opacity: theme.edgeOpacity },
      })),
    );
    this.draw();
  }

  /** Node view reconstructed from the tracked positions, for style decisions. */
  private nodeView(id: number, slot: number): NodeView {
    return {
      id,
      x: this.positions.xs[slot],
      y: this.positions.ys[slot],
      radius: this.positions.rs[slot],
      mass: 1,
      cluster: -1,
      flags: 0,
    };
  }

  // ------------------------------------------------------------------
  // Hit testing / stats
  // ------------------------------------------------------------------

  public hitTest(worldX: number, worldY: number): number | null {
    if (this.destroyed) return null;
    return this.hitGrid.hitTest(worldX, worldY);
  }

  public override getStats(): RendererStats {
    return this.stats;
  }

  /** Counts of the data currently loaded, for diagnostics and tests. */
  public getLoadedCounts(): { nodes: number; edges: number; regions: number } {
    return {
      nodes: this.graph ? this.graph.getNodeData().length - this.regionIds.size : 0,
      edges: this.graph ? this.graph.getEdgeData().length : 0,
      regions: this.regionIds.size,
    };
  }

  // ------------------------------------------------------------------
  // Teardown
  // ------------------------------------------------------------------

  public override destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    for (const unsubscribe of this.unsubscribers) {
      try {
        unsubscribe();
      } catch {
        // A listener whose graph is already torn down fails harmlessly.
      }
    }
    this.unsubscribers.length = 0;
    const g6 = this.graph;
    this.graph = null;
    if (g6) {
      try {
        g6.destroy();
      } catch {
        // A partially initialized graph can throw on destroy; state is discarded.
      }
    }
    this.container = null;
    this.positions.build([]);
    this.hitGrid.clear();
    this.regionFingerprints.clear();
    this.regionIds.clear();
    this.lastRegions = [];
    this.regionStylesDirty = false;
    this.regionsNeedResync = false;
    this.drawInFlight = null;
    this.framePending = false;
    this.ready = false;
    this.preparePromise = null;
    this.pendingViewport = null;
  }

  private ensureLive(): void {
    if (this.destroyed) throw new Error("G6Adapter: adapter already destroyed");
    if (!this.graph) throw new Error("G6Adapter: call initialize() before setGraph()");
  }
}

/** Read `target.id` off a G6 event without assuming the event carries one. */
function eventTargetId(event: IEvent): string | null {
  const candidate = event as unknown as { target?: { id?: unknown } | null };
  const id = candidate.target?.id;
  if (id === undefined || id === null) return null;
  return String(id);
}

/** Node id carried by a G6 event, or null when the target is not a core node. */
function nodeIdFromEvent(event: IEvent): number | null {
  const id = eventTargetId(event);
  return id === null ? null : parseNodeId(id);
}

/** Parse a G6 element id into a core node id (regions and edges yield null). */
function parseNodeId(id: string | number): number | null {
  const key = String(id);
  if (key.length < 2 || key.charCodeAt(0) !== "n".charCodeAt(0)) return null;
  const value = Number(key.slice(1));
  return Number.isInteger(value) ? value : null;
}

/**
 * Create a G6 adapter.
 *
 * This is the factory the benchmark harness and the playground load lazily; it
 * returns a fresh, uninitialized adapter per call.
 */
export function createAdapter(options: G6AdapterOptions = {}): RendererAdapter {
  return new G6Adapter(options);
}

export type { RendererAdapter, RendererTheme, Viewport };