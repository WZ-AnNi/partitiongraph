import { TypeScriptBackend } from "./typescript-backend.js";
import type { WorkerRequest, WorkerResponse, WorkerResult } from "./worker-protocol.js";
import { collectResultTransferables } from "./worker-protocol.js";

/**
 * Worker-side compute loop.
 *
 * Runs the TypeScript reference kernels off the main thread. This does not make any
 * single kernel faster — it moves the *blocking* off the UI thread, which is the
 * actual problem at 5k+ nodes. Measured honestly in the benchmark as such.
 */

const backend = new TypeScriptBackend();
let ready = false;

async function handle(request: WorkerRequest): Promise<WorkerResponse> {
  switch (request.type) {
    case "init": {
      const res = await backend.init();
      void res;
      ready = true;
      return { type: "ready", id: request.id };
    }
    case "dispose": {
      await backend.dispose();
      ready = false;
      return { type: "ready", id: request.id };
    }
    case "dispatch": {
      if (!ready) return { type: "error", id: request.id, message: "worker not initialised", code: "unavailable" };
      const payload = request.payload;
      let result: WorkerResult;
      switch (payload.kernel) {
        case "force-simulation": {
          const r = await backend.forceSimulation(payload.input);
          if (!r.ok) return { type: "error", id: request.id, message: r.error.message, code: r.error.code };
          result = { kernel: "force-simulation", x: r.value.x, y: r.value.y, vx: r.value.vx, vy: r.value.vy };
          break;
        }
        case "collision-candidates": {
          const r = await backend.collisionCandidates(payload.input);
          if (!r.ok) return { type: "error", id: request.id, message: r.error.message, code: r.error.code };
          result = { kernel: "collision-candidates", pairs: r.value.pairs, pairCount: r.value.pairCount };
          break;
        }
        case "polygon-distance-batch": {
          const r = await backend.polygonDistanceBatch(payload.input);
          if (!r.ok) return { type: "error", id: request.id, message: r.error.message, code: r.error.code };
          result = { kernel: "polygon-distance-batch", distances: r.value.distances };
          break;
        }
        case "bubble-field": {
          const r = await backend.bubbleField(payload.input);
          if (!r.ok) return { type: "error", id: request.id, message: r.error.message, code: r.error.code };
          result = { kernel: "bubble-field", values: r.value.values, peak: r.value.peak };
          break;
        }
        case "marching-squares": {
          const r = await backend.marchingSquares(payload.input);
          if (!r.ok) return { type: "error", id: request.id, message: r.error.message, code: r.error.code };
          result = { kernel: "marching-squares", segments: r.value.segments, segmentCount: r.value.segmentCount, ambiguousCells: r.value.ambiguousCells };
          break;
        }
        case "constraint-projection": {
          const r = await backend.constraintProjection(payload.input);
          if (!r.ok) return { type: "error", id: request.id, message: r.error.message, code: r.error.code };
          result = { kernel: "constraint-projection", centreX: r.value.centreX, centreY: r.value.centreY, corrections: r.value.corrections };
          break;
        }
      }
      return { type: "result", id: request.id, kernel: payload.kernel, result };
    }
  }
}

const scope = globalThis as unknown as {
  onmessage: ((ev: MessageEvent<WorkerRequest>) => void) | null;
  postMessage: (message: WorkerResponse, transfer?: Transferable[]) => void;
};

scope.onmessage = (ev: MessageEvent<WorkerRequest>) => {
  void handle(ev.data).then((response) => {
    if (response.type === "result") {
      scope.postMessage(response, collectResultTransferables(response.result));
    } else {
      scope.postMessage(response);
    }
  });
};
