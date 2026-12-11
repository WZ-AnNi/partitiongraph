/**
 * Public API of @partitiongraph/spatial.
 *
 * The spatial hash is the one structure other packages contract on. Broad-phase and
 * quadtree live on `./internal`.
 */

export { SpatialHash, ScratchSet } from "./spatial-hash.js";
export type { SpatialHashOptions } from "./spatial-hash.js";
