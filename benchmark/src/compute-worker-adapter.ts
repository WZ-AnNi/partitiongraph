import { parentPort } from "node:worker_threads";
import { TypeScriptBackend } from "@partitiongraph/compute";
import type { WorkerRequest, WorkerResult } from "@partitiongraph/compute/internal";
import { collectResultTransferables } from "@partitiongraph/compute/internal";

/**
 * Node bridge for the compute worker.
 *
 * The compute worker entry is written against the browser Worker message protocol
 * (`onmessage` / `postMessage`). Node's `worker_threads` exposes `parentPort`
 * instead. Rather than fork the kernel code, this adapter translates between the
 * two: identical kernels, identical results, two host APIs.
 */

const backend = new TypeScriptBackend();
let ready = false;

async function handle(request: WorkerRequest): Promise<Record<string, unknown>> {
  const { id } = request;
  if (request.type === "init") {
    await backend.init();
    ready = true;
    return { type: "ready", id };
  }
  if (request.type === "dispose") {
    await backend.dispose();
    ready = false;
    return { type: "ready", id };
  }
  if (!ready) return { type: "error", id, message: "worker not initialised", code: "unavailable" };

  const payload = request.payload;
  let result: WorkerResult;
  switch (payload.kernel) {
    case "force-simulation": {
      const r = await backend.forceSimulation(payload.input);
      if (!r.ok) return { type: "error", id, message: r.error.message, code: r.error.code };
      result = { kernel: "force-simulation", x: r.value.x, y: r.value.y, vx: r.value.vx, vy: r.value.vy };
      break;
    }
    case "collision-candidates": {
      const r = await backend.collisionCandidates(payload.input);
      if (!r.ok) return { type: "error", id, message: r.error.message, code: r.error.code };
      result = { kernel: "collision-candidates", pairs: r.value.pairs, pairCount: r.value.pairCount };
      break;
    }
    case "polygon-distance-batch": {
      const r = await backend.polygonDistanceBatch(payload.input);
      if (!r.ok) return { type: "error", id, message: r.error.message, code: r.error.code };
      result = { kernel: "polygon-distance-batch", distances: r.value.distances };
      break;
    }
    case "bubble-field": {
      const r = await backend.bubbleField(payload.input);
      if (!r.ok) return { type: "error", id, message: r.error.message, code: r.error.code };
      result = { kernel: "bubble-field", values: r.value.values, peak: r.value.peak };
      break;
    }
    case "marching-squares": {
      const r = await backend.marchingSquares(payload.input);
      if (!r.ok) return { type: "error", id, message: r.error.message, code: r.error.code };
      result = {
        kernel: "marching-squares",
        segments: r.value.segments,
        segmentCount: r.value.segmentCount,
        ambiguousCells: r.value.ambiguousCells,
      };
      break;
    }
    case "constraint-projection": {
      const r = await backend.constraintProjection(payload.input);
      if (!r.ok) return { type: "error", id, message: r.error.message, code: r.error.code };
      result = {
        kernel: "constraint-projection",
        centreX: r.value.centreX,
        centreY: r.value.centreY,
        corrections: r.value.corrections,
      };
      break;
    }
  }
  return { type: "result", id, kernel: payload.kernel, result };
}

parentPort?.on("message", (request: WorkerRequest) => {
  void handle(request).then((response) => {
    const transferable = response.type === "result" ? collectResultTransferables((response as { result: WorkerResult }).result) : [];
    // Node's Transferable type is narrower than the DOM one; values here are always
    // ArrayBuffers, which both accept.
    parentPort?.postMessage(response, transferable as unknown as readonly import("node:worker_threads").Transferable[]);
  });
});
