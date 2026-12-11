/**
 * Internal surface of @partitiongraph/compute.
 *
 * Scheduler policy, worker wire protocol and the batch kernel helpers. Consumed by the
 * scheduler's own tests and the engine; not part of the supported API.
 */

export * from "./worker-protocol.js";
export * from "./extra-kernels.js";
export type { BackendProbe } from "./interface.js";
export { fail } from "./typescript-backend.js";
export { detectWasmSimd, detectWasmThreads, unavailable } from "./capabilities.js";
export type { BackendCandidate, KernelRequest, PolicyRule, RoutingDecision } from "./scheduler.js";
export { DEFAULT_POLICY } from "./scheduler.js";
