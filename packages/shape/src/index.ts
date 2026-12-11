/**
 * Public API of @partitiongraph/shape.
 *
 * The only shape entry other packages consume is contour construction; the rest of the
 * package is Field/Marching-Squares machinery available via `./internal`.
 */

export { buildContour } from "./contour.js";
export type { ContourRequest, ContourPipelineResult } from "./contour.js";
