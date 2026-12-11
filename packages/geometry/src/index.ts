/**
 * Public API of @partitiongraph/geometry.
 *
 * A deliberately small surface: the primitives other packages and applications actually
 * consume. The full helper set lives on `@partitiongraph/geometry/internal` for in-repo
 * use and is not part of the supported API.
 */

export type { AABB } from "./aabb.js";
export type { Ring } from "./polygon.js";
export type { Vec2 } from "./vector.js";
export type { PowerCell, PowerSite } from "./power-diagram.js";

export { add, closestPointOnSegment, cross, cross3, distance, dot, normalize, perp, vec } from "./vector.js";
export {
  area,
  boundsOfRing,
  centroid,
  convexHull,
  dedupeRing,
  findSelfIntersections,
  isConvex,
  isSimpleRing,
  perimeter,
  pointInPolygon,
  pointInRing,
  pointOnRingBoundary,
  rectangle,
  regularPolygon,
  removeCollinearVertices,
  resampleRing,
  segmentIntersection,
  segmentsIntersect,
  signedArea,
} from "./polygon.js";
export {
  polygonsOverlap,
  ringBoundariesCross,
  ringRingClosestPair,
  ringRingDistance,
  segmentSegmentDistance,
} from "./distance.js";
export { offsetRingVerified } from "./offset.js";
export { computePowerDiagram, insetPowerCell } from "./power-diagram.js";
