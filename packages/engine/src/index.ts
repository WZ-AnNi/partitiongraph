/**
 * Public API of @partitiongraph/engine.
 *
 * The engine, its worker clients and the frame adapter — the pieces an application
 * composes. Pipeline internals, compute integration and wire protocols live on
 * `./internal`.
 */

export { PartitionGraphEngine } from "./engine.js";
export type { EngineFrame, EngineOptions, EngineStats, TickOptions } from "./engine.js";

export { PipelineWorkerClient } from "./pipeline-worker-client.js";
export type { PipelineWorkerClientOptions, WorkerTransport } from "./pipeline-worker-client.js";

export { SimulationWorkerClient } from "./sim-worker-client.js";
export { SimFrameAdapter } from "./sim-frame-adapter.js";

export type { PipelineRequest, PipelineResponse } from "./pipeline-worker-protocol.js";
export type { SimCommand, SimFrame, SimMessage } from "./sim-worker-protocol.js";
