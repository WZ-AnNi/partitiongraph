import {
  PipelineWorkerClient,
  type PipelineResponse,
  type WorkerTransport,
} from "@partitiongraph/engine";

/**
 * Browser transport for the region-pipeline worker.
 *
 * The worker is created from `@partitiongraph/engine/worker-entry` source, which Vite
 * bundles into a self-contained worker chunk. A pre-built worker cannot be used here:
 * it would `import "@partitiongraph/engine"`, which does not resolve in a browser.
 *
 * `new Worker(new URL(...), { type: "module" })` is written literally so Vite can detect
 * and bundle it.
 */
export function createGeometryWorkerClient(): PipelineWorkerClient {
  const worker = new Worker(new URL("../../packages/engine/src/worker-entry.ts", import.meta.url), {
    type: "module",
  });

  const transport: WorkerTransport = {
    postMessage: (message) => worker.postMessage(message),
    onMessage: (handler) => {
      worker.onmessage = (event: MessageEvent<PipelineResponse | { id: number; error: string }>) => {
        const data = event.data;
        if (data && "error" in data) {
          // A worker-side failure must not leave the client waiting forever.
          console.error("[geometry worker]", data.error);
          handler({ id: data.id } as PipelineResponse);
          return;
        }
        handler(data as PipelineResponse);
      };
    },
    terminate: () => worker.terminate(),
  };
  return new PipelineWorkerClient(transport);
}
