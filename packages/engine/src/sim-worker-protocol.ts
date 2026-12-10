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
  readonly nodeData: Float32Array; // x,y,radius,mass,cluster,flags per node
  readonly edgeEnds: Int32Array;   // source slot, target slot per edge
  readonly edgeWeights: Float32Array;
  /** Static cluster metadata: [id, targetX, targetY, padding, sigmaScale] per cluster. */
  readonly clusters: Float32Array;
  readonly width: number;
  readonly height: number;
}

export type SimCommand =
  | SimInit
  | { readonly type: "viewport"; readonly x: number; readonly y: number; readonly zoom: number }
  | { readonly type: "run"; readonly ticks: number }
  | { readonly type: "pause" };

export type SimMessage =
  | { readonly type: "frame"; readonly frame: SimFrame }
  | { readonly type: "ready"; readonly edgeEnds: Int32Array }
  | { readonly type: "error"; readonly message: string };