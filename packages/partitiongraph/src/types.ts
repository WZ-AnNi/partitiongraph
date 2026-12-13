/**
 * Declarative entry point types.
 *
 * The whole point of `createPartitionGraph` is that an application describes WHAT it
 * wants (container, dataset, renderer) and the library assembles the engine, adapter,
 * workers and frame loop. No manual wiring, no hand-written rAF loop.
 */

import type {
  Dataset,
  DatasetScale,
  DatasetSpec,
  IsolationMode,
} from "@partitiongraph/core";
import type { PartitionGraphEngine } from "@partitiongraph/engine";
import type { RendererAdapter, RendererTheme } from "@partitiongraph/renderer";

/** Supported renderer backends. */
export type RendererName = "spiderweb" | "pixi" | "sigma";

/** Per-frame statistics handed to {@link PartitionGraphOptions.onFrame}. */
export interface FrameStats {
  /** Frames per second, smoothed. */
  readonly fps: number;
  /** Last frame duration in milliseconds. */
  readonly frameMs: number;
  readonly nodes: number;
  readonly edges: number;
  readonly drawCalls: number;
  /** Graph version the frame was built from. */
  readonly version: number;
}

/** Options for {@link createPartitionGraph}. */
export interface PartitionGraphOptions {
  /** Element or CSS selector that hosts the canvas. */
  readonly container: HTMLElement | string;

  /** A preset scale name, or an explicit dataset spec. Default: `"small"`. */
  readonly dataset?: DatasetScale | DatasetSpec;

  /** Renderer backend. Default: `"spiderweb"`. */
  readonly renderer?: RendererName;

  /** Theme overrides merged onto the default theme. */
  readonly theme?: Partial<RendererTheme>;

  /** Region isolation mode. Default: `"strict-envelope"`. */
  readonly isolation?: IsolationMode;

  /** Minimum region separation in world units. Default: 24. */
  readonly minimumSpacing?: number;

  /**
   * Decouple simulation from rendering: physics runs in a worker while the main thread
   * renders at display rate. Strongly recommended for large graphs, where a synchronous
   * physics step would cap FPS at a few frames per second.
   */
  readonly decoupled?: boolean;

  /** Device pixel ratio override. Default: `window.devicePixelRatio`. */
  readonly dpr?: number;

  /** Hide edges whose endpoints live in different clusters. */
  readonly hideCrossClusterEdges?: boolean;

  /** Called once, after the first frame has been rendered. */
  readonly onReady?: (app: PartitionGraphApp) => void;

  /** Called after every rendered frame. */
  readonly onFrame?: (stats: FrameStats) => void;

  /**
   * Pointer hover changed: a node was entered (`nodeId`) or every node was left
   * (`null`), at world position (x, y). Fires only on transitions.
   */
  readonly onNodeHover?: (nodeId: number | null, x: number, y: number) => void;

  /** Called for frame or adapter failures instead of throwing into the rAF loop. */
  readonly onError?: (error: Error) => void;
}

/**
 * A running graph. Everything is already wired: call {@link PartitionGraphApp.start}
 * once (or let `createPartitionGraph` do it) and the loop runs.
 */
export interface PartitionGraphApp {
  readonly engine: PartitionGraphEngine;
  readonly adapter: RendererAdapter;
  readonly dataset: Dataset;
  readonly options: Readonly<PartitionGraphOptions>;

  /** Replace the dataset in place, keeping renderer and options. */
  loadDataset(dataset: DatasetScale | DatasetSpec): void;

  /** Switch the renderer backend. */
  useRenderer(name: RendererName): Promise<void>;

  /** Merge theme overrides. */
  setTheme(patch: Partial<RendererTheme>): void;

  /** Change the minimum region separation. */
  setMinimumSpacing(spacing: number): void;

  /** Re-measure the container and resize the canvas. */
  resize(): void;

  /** Start the frame loop (idempotent). */
  start(): void;

  /** Stop the frame loop. The simulation worker is left running. */
  stop(): void;

  /**
   * Pause animation: stop the frame loop AND pause the simulation worker, keeping
   * the current graph and rendering state. Use {@link resume} to continue. Idempotent.
   */
  pause(): void;

  /** Resume after {@link pause}; no-op unless paused. */
  resume(): void;

  /** True while the frame loop is paused. */
  readonly paused: boolean;

  /** True while frames are being scheduled (false when paused or stopped). */
  readonly running: boolean;

  /** Node id currently under the pointer, or null. Updated by adapter hover events. */
  readonly hoveredNode: number | null;

  /** Render exactly one frame synchronously. */
  renderOnce(): void;

  /** Tear down the adapter, workers and listeners. */
  destroy(): void;
}
