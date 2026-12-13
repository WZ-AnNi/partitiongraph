import type {
  ClusterState,
  EdgeView,
  GraphSnapshot,
  NodeView,
  RegionGeometry,
  Viewport,
} from "@partitiongraph/core";

/**
 * The single contract every rendering backend implements.
 *
 * Architectural rules this interface encodes:
 *
 *  1. **Core is the only source of truth.** An adapter never computes layout, never
 *     moves nodes on its own, and never becomes the graph store. It renders what
 *     it is given.
 *  2. **Same data, any backend.** {@link RenderFrame} is produced once by the engine
 *     and handed to whichever adapter is active; swapping backends must not change
 *     a single coordinate.
 *  3. **Interaction flows back to core.** Drag / zoom / pan are *reported* through
 *     {@link RendererEventHandlers}; the adapter does not persist the result. The
 *     engine applies it to the graph and the next frame reflects it.
 *  4. **Batched, versioned updates.** {@link RendererAdapter.setGraph} is for the
 *     initial load; {@link RendererAdapter.applyFrame} is the per-frame delta path
 *     used by the benchmark.
 */

/** Immutable per-frame payload. Identical object graph for every backend. */
export interface RenderFrame {
  /** Monotonic frame sequence number, assigned by the engine. */
  readonly frame: number;
  /** Graph version this frame was built from. */
  readonly version: number;
  readonly nodes: readonly NodeView[];
  readonly edges: readonly EdgeView[];
  readonly clusters: readonly ClusterState[];
  readonly regions: readonly RegionGeometry[];
  readonly viewport: Viewport;
  /**
   * Whole-graph dirty flags. When a flag is false the adapter may skip that pass
   * entirely. `fullRedraw` forces a complete re-upload (initial load, resize).
   */
  readonly dirty: FrameDirtyFlags;
}

export interface FrameDirtyFlags {
  readonly nodes: boolean;
  readonly edges: boolean;
  readonly regions: boolean;
  readonly viewport: boolean;
  readonly fullRedraw: boolean;
}

/** Visual theme. Kept flat and serialisable so it can be diffed cheaply. */
export interface RendererTheme {
  readonly background: string;
  readonly nodeColor: string;
  readonly nodeColorSelected: string;
  readonly nodeColorFixed: string;
  readonly edgeColor: string;
  readonly edgeOpacity: number;
  readonly regionFill: readonly string[];
  readonly regionStroke: readonly string[];
  readonly regionFillOpacity: number;
  readonly hardBoundaryColor: string;
  readonly showHardBoundary: boolean;
  readonly labelColor: string;
  readonly fontFamily: string;
}

export const DEFAULT_THEME: RendererTheme = {
  background: "#0f1117",
  nodeColor: "#7dd3fc",
  nodeColorSelected: "#fbbf24",
  nodeColorFixed: "#f472b6",
  edgeColor: "#475569",
  edgeOpacity: 0.45,
  regionFill: ["#1e3a5f", "#1d3b34", "#3a2438", "#2b2f45", "#3d3524", "#22384a"],
  regionStroke: ["#3b82f6", "#10b981", "#a855f7", "#6366f1", "#f59e0b", "#06b6d4"],
  regionFillOpacity: 0.35,
  hardBoundaryColor: "#ef4444",
  showHardBoundary: false,
  labelColor: "#cbd5e1",
  fontFamily: "Inter, system-ui, sans-serif",
};

/** Capabilities an adapter advertises so benchmarks can compare like with like. */
export interface RendererCapabilities {
  readonly name: RendererBackendName;
  /** Whether region boundaries are drawn as real GPU/vector primitives. */
  readonly nativeRegions: boolean;
  /** Whether the backend batches node drawing into a single draw call. */
  readonly batchedNodes: boolean;
  /** Whether the backend renders on the GPU. */
  readonly gpu: boolean;
  /** Whether hit-testing is provided by the backend (vs the adapter). */
  readonly nativeHitTesting: boolean;
  /** Whether the backend can render text labels efficiently. */
  readonly labels: boolean;
  /** Approximate draw calls per frame for the current graph, when known. */
  readonly drawCalls?: number;
}

export type RendererBackendName = "sigma" | "pixi" | "spiderweb" | "mock";

/**
 * Deduplicating hover state shared by every adapter.
 *
 * Pointer moves arrive at display rate; a hover consumer must only hear about
 * transitions. `update` ignores repeats for the same node and emits `null` exactly
 * once when the pointer leaves. Keeping this here means all backends have identical
 * hover semantics, including the "no node" sentinel.
 */
export class NodeHoverTracker {
  private current: number | null = null;

  constructor(private readonly emit?: (nodeId: number | null, x: number, y: number) => void) {}

  /** Node id currently hovered, or null. */
  get hovered(): number | null {
    return this.current;
  }

  /** Report a hit test result. Returns true when the hovered node changed. */
  update(nodeId: number | null, x: number, y: number): boolean {
    if (nodeId === this.current) return false;
    this.current = nodeId;
    this.emit?.(nodeId, x, y);
    return true;
  }

  /** Clear the hover state (pointer left the surface) at the given world position. */
  clear(x: number, y: number): boolean {
    return this.update(null, x, y);
  }
}

/** Interaction callbacks. The adapter reports intent; the engine owns state. */
export interface RendererEventHandlers {
  /** User started dragging `nodeId` at world position (x, y). */
  readonly onDragStart?: (nodeId: number, x: number, y: number) => void;
  /** Drag moved to world position (x, y). */
  readonly onDragMove?: (nodeId: number, x: number, y: number) => void;
  /** Drag released at world position (x, y). */
  readonly onDragEnd?: (nodeId: number, x: number, y: number) => void;
  /** Camera changed. `source` distinguishes user gesture from programmatic fit. */
  readonly onViewportChange?: (viewport: Viewport, source: "user" | "api") => void;
  /** Hit test result on click. */
  readonly onNodeClick?: (nodeId: number | null, x: number, y: number) => void;
  /**
   * Pointer hover changed: a node was entered (`nodeId`) or every node was left
   * (`null`), at world position (x, y). Adapters fire this only on change, so a
   * handler can be used directly for tooltips or highlight state.
   */
  readonly onNodeHover?: (nodeId: number | null, x: number, y: number) => void;
  /** Container resized. */
  readonly onResize?: (width: number, height: number) => void;
}

export interface RendererMountOptions {
  readonly container: HTMLElement;
  readonly theme?: RendererTheme | undefined;
  readonly handlers?: RendererEventHandlers | undefined;
  /** Required for adapters that need an explicit size; otherwise measured. */
  readonly width?: number;
  readonly height?: number;
  /** Device pixel ratio override (defaults to window.devicePixelRatio). */
  readonly dpr?: number;
  /** Render regions below nodes (default) or above them. */
  readonly regionsBehind?: boolean;
}

/**
 * Presentation-only switches a host may apply before handing a frame to an adapter.
 *
 * These never change layout, collision, isolation or validation — they only decide
 * what is drawn. Keeping them out of the engine is deliberate: the graph is the
 * source of truth, and hiding an edge from the screen must not hide it from physics.
 */
export interface RendererDisplayOptions {
  /** Draw only edges whose endpoints sit in the same cluster (bridges are hidden). */
  readonly hideCrossClusterEdges?: boolean;
}

/**
 * Apply {@link RendererDisplayOptions} to a frame's edge list.
 *
 * Returns the input array unchanged when the option is off (no allocation on the
 * common path). An edge with an unknown endpoint is kept: dropping geometry because
 * a lookup failed would silently falsify the picture.
 */
export function visibleEdges(
  nodes: readonly NodeView[],
  edges: readonly EdgeView[],
  options: RendererDisplayOptions = {}
): readonly EdgeView[] {
  if (!options.hideCrossClusterEdges || edges.length === 0) return edges;
  const clusterOf = new Map<number, number>();
  for (const n of nodes) clusterOf.set(n.id, n.cluster);
  const out: EdgeView[] = [];
  for (const e of edges) {
    const a = clusterOf.get(e.source);
    const b = clusterOf.get(e.target);
    if (a === undefined || b === undefined || a === b) out.push(e);
  }
  return out;
}

/** Per-adapter timing counters, used to separate renderer cost from core cost. */
export interface RendererStats {
  /** Milliseconds spent inside this adapter's last frame. */
  readonly frameMs: number;
  /** Rolling average of frameMs over the last N frames. */
  readonly avgFrameMs: number;
  /** Milliseconds spent uploading/syncing node data in the last frame. */
  readonly uploadMs: number;
  /** Draw calls issued in the last frame (0 when the backend does not report). */
  readonly drawCalls: number;
  /** Number of nodes actually drawn after culling. */
  readonly drawnNodes: number;
  /** Number of edges actually drawn after culling. */
  readonly drawnEdges: number;
  /**
   * GPU-side duration of the last fully-measured frame, in ms, when the backend can
   * measure it (WebGPU `timestamp-query`). `null`/`undefined` means "not measured"
   * — never a wall-clock number disguised as a GPU number.
   *
   * The value lags by one or two frames because reading a GPU timestamp requires an
   * asynchronous `mapAsync`; it is reported asynchronously for that reason.
   */
  readonly gpuFrameMs?: number | null;
}

/**
 * The adapter contract.
 *
 * Lifecycle: `initialize` -> `setGraph` (once) -> `applyFrame` (per frame) ->
 * `resize` / `setViewport` as needed -> `destroy`.
 */
export interface RendererAdapter {
  readonly capabilities: RendererCapabilities;

  /** Create the backend renderer inside `container`. Idempotent per instance. */
  initialize(options: RendererMountOptions): Promise<void> | void;

  /** Full graph load. Called once per dataset, and again when the graph is replaced. */
  setGraph(graph: GraphSnapshot): void;

  /** Per-frame delta or full frame. This is the hot path. */
  applyFrame(frame: RenderFrame): void;

  /** Programmatic camera change (e.g. "fit to view"). */
  setViewport(viewport: Viewport): void;

  /** Current camera. Must reflect user gestures once they settle. */
  getViewport(): Viewport;

  /** Resize the backing store and viewport. */
  resize(width: number, height: number, dpr?: number): void;

  /** Change theme without recreating the backend. */
  setTheme(theme: RendererTheme): void;

  /** Current theme, so callers can toggle a single flag without rebuilding it. */
  getTheme(): RendererTheme;

  /** Hit test in world coordinates; returns the node id or null. */
  hitTest(worldX: number, worldY: number): number | null;

  /** Adapter-local timings for the last frame. */
  getStats(): RendererStats;

  /** Draw one frame immediately (used by benchmarks to time a single frame). */
  renderNow(): void;

  /** Tear down every backend resource. Safe to call twice. */
  destroy(): void;
}

/**
 * Re-export the graph view types adapters consume.
 *
 * Adapters depend on the contract package, not on core directly, so the contract
 * must surface the types it references in its own signatures.
 */
export type {
  AABB,
  ClusterState,
  EdgeView,
  GraphSnapshot,
  NodeView,
  RegionGeometry,
  Vec2,
  Viewport,
} from "@partitiongraph/core";

/** Convenience base class implementing bookkeeping shared by all adapters. */
export abstract class BaseRendererAdapter implements RendererAdapter {
  abstract readonly capabilities: RendererCapabilities;
  protected theme: RendererTheme = DEFAULT_THEME;
  protected viewport: Viewport = { x: 0, y: 0, zoom: 1, width: 800, height: 600, dpr: 1 };
  protected handlers: RendererEventHandlers = {};
  protected stats: RendererStats = {
    frameMs: 0,
    avgFrameMs: 0,
    uploadMs: 0,
    drawCalls: 0,
    drawnNodes: 0,
    drawnEdges: 0,
  };
  private frameTimes: number[] = [];
  protected destroyed = false;

  initialize(options: RendererMountOptions): Promise<void> | void {
    if (options.theme) this.theme = options.theme;
    if (options.handlers) this.handlers = options.handlers;
    this.viewport = {
      ...this.viewport,
      width: options.width ?? options.container.clientWidth ?? 800,
      height: options.height ?? options.container.clientHeight ?? 600,
      dpr: options.dpr ?? 1,
    };
  }

  abstract setGraph(graph: GraphSnapshot): void;
  abstract applyFrame(frame: RenderFrame): void;
  abstract hitTest(worldX: number, worldY: number): number | null;
  abstract renderNow(): void;

  setViewport(viewport: Viewport): void {
    this.viewport = viewport;
  }

  getViewport(): Viewport {
    return this.viewport;
  }

  resize(width: number, height: number, dpr?: number): void {
    this.viewport = { ...this.viewport, width, height, dpr: dpr ?? this.viewport.dpr ?? 1 };
  }

  setTheme(theme: RendererTheme): void {
    this.theme = theme;
  }

  getTheme(): RendererTheme {
    return this.theme;
  }

  getStats(): RendererStats {
    return this.stats;
  }

  destroy(): void {
    this.destroyed = true;
  }

  protected recordFrame(startedAt: number, uploadMs: number, drawnNodes: number, drawnEdges: number, drawCalls: number): void {
    const frameMs = now() - startedAt;
    this.frameTimes.push(frameMs);
    if (this.frameTimes.length > 120) this.frameTimes.shift();
    let sum = 0;
    for (const t of this.frameTimes) sum += t;
    this.stats = {
      frameMs,
      avgFrameMs: sum / this.frameTimes.length,
      uploadMs,
      drawCalls,
      drawnNodes,
      drawnEdges,
    };
  }
}

/** High-resolution clock that works in Node and browsers. */
export function now(): number {
  if (typeof performance !== "undefined" && typeof performance.now === "function") return performance.now();
  return Date.now();
}
