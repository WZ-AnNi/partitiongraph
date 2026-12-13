/**
 * Simulation-worker protocol: render/simulation decoupling.
 *
 * A worker owns the engine and ticks it as fast as it can. The main thread renders the
 * LATEST available snapshot at display refresh rate, never waiting for simulation.
 * This gives a stable 60fps render loop even when a physics step takes hundreds of ms.
 *
 * All bulk data is packed into typed arrays and TRANSFERRED (zero-copy clone). The full
 * object graph would cost ~165 ms to structured-clone at 20k nodes; packed arrays cost
 * ~2 ms.
 */

export interface SimFrame {
  readonly version: number;
  readonly tickMs: number;
  readonly nodeCount: number;
  readonly edgeCount: number;
  /** x, y, radius, mass, cluster, flags per node: 6 floats each. */
  readonly nodeData: Float32Array;
  /** Flattened region contours: [regionId, count, x0,y0, x1,y1, ...] per region. */
  readonly contours: Float32Array;
  readonly regionCount: number;
  /** Flattened region hard boundaries, same layout as contours. */
  readonly hardBoundaries: Float32Array;
  /** Cluster centroids, x/y per cluster. */
  readonly centroids: Float32Array;
}

export interface SimInit {
  readonly type: "init";
  /**
   * Deterministic dataset spec. The worker calls generateDataset(spec) itself, so the
   * graph (nodes, edges, cluster members, target positions, physics params) is EXACTLY
   * the same as the main thread's — no lossy hand-packing of individual fields.
   */
  readonly spec: Record<string, unknown>;
  /** Engine options the worker must mirror (isolation mode, spacing, etc.). */
  readonly options: Record<string, unknown>;
  /** True initial viewport from the dataset bounds. */
  readonly viewport: { x: number; y: number; zoom: number; width: number; height: number; dpr: number };
  readonly width: number;
  readonly height: number;
  /** Physics-only ticks to run before the first frame is streamed. */
  readonly warmupTicks?: number | undefined;
}

export type SimCommand =
  | SimInit
  | { readonly type: "viewport"; readonly x: number; readonly y: number; readonly zoom: number }
  | { readonly type: "run"; readonly ticks: number }
  | { readonly type: "pause" }
  /**
   * Drag forwarding. In decoupled mode the worker owns physics, so pointer-driven drags
   * must reach the worker's graph or the node never moves on screen.
   */
  | { readonly type: "drag"; readonly phase: "begin" | "move" | "end"; readonly nodeId: number; readonly x?: number; readonly y?: number }
  /**
   * Live layout-settings update. The UI sliders (minimum spacing, isolation mode) must
   * reach the worker, otherwise they only affect the unused main-thread engine copy.
   */
  | { readonly type: "options"; readonly minimumSpacing?: number; readonly isolationMode?: string };

export type SimMessage =
  | { readonly type: "frame"; readonly frame: SimFrame }
  | { readonly type: "ready" }
  | { readonly type: "warmup"; readonly remaining: number }
  | { readonly type: "error"; readonly message: string };