/**
 * Browser entry point for the region-pipeline worker.
 *
 * Bundled by Vite as a separate worker chunk. It imports the engine's pipeline through
 * the published package entry so the worker and the main thread run the SAME code --
 * geometry from the worker must be identical to geometry computed inline.
 *
 * Protocol (see pipeline-worker-protocol.ts):
 *   main -> worker : { id, input: PackedPipelineInput, options }
 *   worker -> main : { id, regions, valid, timings, solverStatus, validRegionCount }
 */

import { runRegionPipeline, unpackPipelineInput } from "@partitiongraph/engine/internal";
import type { PipelineOptions } from "@partitiongraph/engine/internal";
import type { PipelineResponse } from "@partitiongraph/engine"
import type { PackedPipelineInput } from "@partitiongraph/engine/internal";

interface Request {
  readonly id: number;
  readonly input: PackedPipelineInput;
  readonly options: PipelineOptions;
}

self.onmessage = (event: MessageEvent<Request>) => {
  const request = event.data;
  try {
    const snapshot = unpackPipelineInput(request.input);
    const result = runRegionPipeline(snapshot as never, request.options, null);
    const response: PipelineResponse = {
      id: request.id,
      result,
      regions: result.regions,
      valid: result.valid,
      validation: result.validation,
      timings: result.timings,
      solverStatus: result.solverStatus,
      validRegionCount: result.validRegionCount,
    };
    self.postMessage(response);
  } catch (err) {
    // Report the failure with the request id so the client can drop it instead of
    // hanging forever on an unanswered request.
    self.postMessage({
      id: request.id,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
