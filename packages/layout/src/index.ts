/**
 * Public API of @partitiongraph/layout.
 *
 * Applications tune the simulation through force parameters; the solver internals
 * (step functions, cluster layout) live on `./internal`.
 */

export { DEFAULT_FORCE_PARAMS } from "./forces.js";
export type { ForceParams } from "./forces.js";
