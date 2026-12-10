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
  /** x, y, radius, cluster (as int in float), flags per node: 5 floats each. */
  readonly nodeData: Float32Array;
  /** packed colour per node (theme colours applied main-thread via cluster id). */
  readonly nodeCount: number;
  /** source slot, target slot per edge: 2 ints each. Static topology sent on `ready`. */
  readonly edgeEnds?: Int32Array;
  readonly edgeCount: number;
  /** Flattened region contours: [regionId, count, x0,y0, x1,y1, ...] per region. */
  readonly contours: Float32Array;
  readonly regionCount: number;
}

export interface SimInit {
  readonly type: "init";
  readonly nodeData: Float32Array; // x,y,radius,mass,cluster,flags per node
  readonly edgeEnds: Int32Array;   // source slot, target slot per edge
  readonly edgeWeights: Float32Array;
  readonly clusterCentres: Float32Array; // x,y,radius,memberCount per cluster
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