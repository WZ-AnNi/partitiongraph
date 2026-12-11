/**
 * Public API of @partitiongraph/constraint.
 *
 * Exactly the contract the region pipeline consumes: build envelopes, solve separation
 * and validate the result. Solver internals live on `./internal`.
 */

export { buildEnvelopes } from "./envelope.js";
export type { EnvelopeResult, EnvelopeSite } from "./envelope.js";
export { solveSeparation } from "./solver.js";
export type { SeparationSolveResult, SeparationSolverOptions } from "./solver.js";
export { validateRegions } from "./validator.js";
