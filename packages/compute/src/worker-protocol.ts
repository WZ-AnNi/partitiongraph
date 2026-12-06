import type { KernelName } from "./types.js";

/**
 * Worker protocol.
 *
 * Messages carry typed arrays, which are *transferred* (zero-copy ownership move)
 * rather than cloned. The protocol is frozen here so the main thread and the worker
 * cannot drift apart.
 *
 * Ownership rule: a transferred buffer's ownership moves to the worker. The main
 * thread must not read it afterwards. Results are transferred back the same way.
 */

export type WorkerRequest =
  | {
      readonly type: "init";
      readonly id: number;
    }
  | {
      readonly type: "dispatch";
      readonly id: number;
      readonly kernel: KernelName;
      readonly payload: WorkerKernelPayload;
    }
  | {
      readonly type: "dispose";
      readonly id: number;
    };

export type WorkerKernelPayload =
  | { readonly kernel: "force-simulation"; readonly input: TransferableForceInput }
  | { readonly kernel: "collision-candidates"; readonly input: TransferableCollisionInput }
  | { readonly kernel: "polygon-distance-batch"; readonly input: TransferableDistanceInput }
  | { readonly kernel: "bubble-field"; readonly input: TransferableBubbleInput }
  | { readonly kernel: "marching-squares"; readonly input: TransferableMarchingInput }
  | { readonly kernel: "constraint-projection"; readonly input: TransferableProjectionInput };

export interface TransferableForceInput {
  readonly count: number;
  readonly x: Float32Array;
  readonly y: Float32Array;
  readonly vx: Float32Array;
  readonly vy: Float32Array;
  readonly radius: Float32Array;
  readonly mass: Float32Array;
  readonly fixed: Uint8Array;
  readonly cluster: Int32Array;
  readonly edgeEndpoints: Int32Array;
  readonly edgeWeight: Float32Array;
  readonly params: import("./types.js").ForceParams;
}

export interface TransferableCollisionInput {
  readonly count: number;
  readonly x: Float32Array;
  readonly y: Float32Array;
  readonly radius: Float32Array;
  readonly cellSize: number;
  readonly padding: number;
}

export interface TransferableDistanceInput {
  readonly vertices: Float32Array;
  readonly ringSizes: Int32Array;
  readonly pairs: Int32Array;
}

export interface TransferableBubbleInput {
  readonly nodeCount: number;
  readonly nodeX: Float32Array;
  readonly nodeY: Float32Array;
  readonly nodeWeight: Float32Array;
  readonly cols: number;
  readonly rows: number;
  readonly originX: number;
  readonly originY: number;
  readonly stepX: number;
  readonly stepY: number;
  readonly sigma: number;
  readonly cutoff: number;
}

export interface TransferableMarchingInput {
  readonly cols: number;
  readonly rows: number;
  readonly values: Float32Array;
  readonly isoLevel: number;
  readonly insideAbove: boolean;
  readonly originX: number;
  readonly originY: number;
  readonly stepX: number;
  readonly stepY: number;
}

export interface TransferableProjectionInput {
  readonly regionCount: number;
  readonly centreX: Float32Array;
  readonly centreY: Float32Array;
  readonly radius: Float32Array;
  readonly minimumSpacing: number;
  readonly iterations: number;
  readonly relaxation: number;
}

export type WorkerResponse =
  | { readonly type: "ready"; readonly id: number }
  | { readonly type: "error"; readonly id: number; readonly message: string; readonly code: string }
  | { readonly type: "result"; readonly id: number; readonly kernel: KernelName; readonly result: WorkerResult };

export type WorkerResult =
  | { readonly kernel: "force-simulation"; readonly x: Float32Array; readonly y: Float32Array; readonly vx: Float32Array; readonly vy: Float32Array }
  | { readonly kernel: "collision-candidates"; readonly pairs: Int32Array; readonly pairCount: number }
  | { readonly kernel: "polygon-distance-batch"; readonly distances: Float32Array }
  | { readonly kernel: "bubble-field"; readonly values: Float32Array; readonly peak: number }
  | { readonly kernel: "marching-squares"; readonly segments: Float32Array; readonly segmentCount: number; readonly ambiguousCells: number }
  | { readonly kernel: "constraint-projection"; readonly centreX: Float32Array; readonly centreY: Float32Array; readonly corrections: number };

/** Collect the transferable backing buffers of a request (for postMessage transfer). */
export function collectTransferables(request: WorkerRequest): Transferable[] {
  if (request.type !== "dispatch") return [];
  const out: Transferable[] = [];
  const push = (v: unknown) => {
    if (ArrayBuffer.isView(v)) out.push((v as ArrayBufferView).buffer as ArrayBuffer);
  };
  const p = request.payload.input as unknown as Record<string, unknown>;
  for (const key of Object.keys(p)) push(p[key]);
  return out;
}

/** Collect the transferable backing buffers of a result. */
export function collectResultTransferables(result: WorkerResult): Transferable[] {
  const out: Transferable[] = [];
  const p = result as unknown as Record<string, unknown>;
  for (const key of Object.keys(p)) {
    if (ArrayBuffer.isView(p[key])) out.push((p[key] as ArrayBufferView).buffer as ArrayBuffer);
  }
  return out;
}
