# Geometry Algorithms

This document specifies every geometric primitive the engine relies on, the
tolerance policy, and the tests that pin the behaviour.

## Tolerance policy

```ts
EPS       = 1e-12   // division guards
TOL       = 1e-9    // semantic comparisons (world units)
MERGE_TOL = 1e-7    // vertex merging
relativeEps(scale)  // max(TOL, |scale| * 1e-12)
```

Rule: **acceptance comparisons are conservative.** If a spacing check measures
`spacing − 1e-9`, it fails. We never round in the permissive direction.

## Vector2 (`vector.ts`)

Operations: add, sub, scale, mulAdd, dot, cross, cross3, length(Sq), distance(Sq),
normalize, perp, lerp, rotate, polar, closest point on line/segment.

`cross3(a,b,c)` returns twice the signed area of triangle (a,b,c); its sign is the
orientation predicate used everywhere.

## Ring and polygon (`polygon.ts`)

**Representation contract**

- A ring is an *open* vertex list: the closing edge is implicit.
- Consecutive duplicates are merged on construction.
- Orientation is not assumed on input; `signedArea` returns positive for CCW.
- `Polygon = Ring[]` with `rings[0]` the outer boundary and the rest holes.

**Predicates**

- `signedArea` / `area` / `perimeter` / `centroid` / `boundsOfRing`
- `isConvex` — sign consistency of consecutive cross products.
- `pointInRing` — winding number, boundary counts as inside.
- `pointInPolygon` — honours holes; strictly-inside a hole means outside.
- `pointOnRingBoundary` — segment-distance within tolerance.
- `isSimpleRing` — no self-intersections and non-zero area.

**Self-intersection detection** uses uniform-grid bucketing so cost is
near-linear, reports the offending segment pair and point, and correctly ignores
adjacent-segment shared endpoints while flagging pinches.

**Construction helpers**: `convexHull` (monotone chain), `regularPolygon`,
`rectangle`, `resampleRing` (arc-length), `dedupeRing`,
`removeCollinearVertices`.

## Distance (`distance.ts`)

- `pointSegmentDistance(Sq)`, `pointRingDistance`, `pointPolygonDistance`
- `segmentSegmentDistance(Sq)` — handles crossing, parallel, and degenerate cases.
- `ringRingDistance(a, b, maxDistance?)` — O(n·m) with best-so-far pruning and an
  AABB lower bound. The `maxDistance` early-out is only taken when a **finite**
  threshold was supplied (comparing against `Infinity` would return the first
  pair's distance — this was a real bug caught by `tests/constraint`).
- `ringRingClosestPair` — returns witness points on each ring.
- `polygonPolygonDistance` — classifies overlap / touching / contained / disjoint.
- `polygonsOverlap`, `polygonsTouch`

**Classification order matters** and is documented in code: proper edge crossing
first (cheapest and most severe), then *strict* containment (every vertex inside
and none on the boundary), then boundary distance. Testing a single vertex for
containment would misreport touching as nesting because boundary points count as
inside for point-in-polygon.

## Segment intersection (`vector.ts` / `polygon.ts`)

`segmentIntersection(a,b,c,d)` returns `{u, v, point, proper, collinear}` or
`null`. Collinear overlaps report the overlap midpoint with `collinear: true`.
`segmentsIntersect` is the fast inclusive boolean.

## Clipping (`clipping.ts`)

- `clipRingByConvex` — Sutherland-Hodgman, exact for convex clip regions, O(n·m),
  allocation-light. Used by the envelope path.
- `clipPolygonByConvex`, `clipPolygonByRect`.
- `weilerAthertonClip` — concave∩concave intersection via intersection-list
  traversal. Used for hull extension and diagnostics where SH cannot apply.

## Offsetting (`offset.ts`)

`offsetRing(ring, delta)` uses miter joins with a miter limit, falling back to
bevel on sharp turns. Positive delta is always outward (orientation-normalised
internally).

`offsetRingVerified(ring, delta)` is the **only** offset function the isolation
path may call: it verifies every original vertex is inside the offset ring and
grows the delta (bounded, 5 attempts) until that holds, with a radial-expansion
last resort.

## Power diagram (`power-diagram.ts`)

A cell of site `i` is `{ p : |p−s_i|² − w_i ≤ |p−s_j|² − w_j ∀ j }`.

- `bisectorPlane(i, j)` — normalised half-plane `a·x + b·y ≤ c`.
- `clipRingByPlane` — one half-plane clip.
- `computePowerCell(site, allSites, options)` — incremental clipping from a seed
  box, candidates ordered by distance, early exit when the bisector cannot cut the
  cell.
- `computePowerDiagram(sites, options)`.
- `insetPowerCell(cell, delta)` — **exact** inset by shifting every plane
  constant; returns `[]` when the cell collapses.
- `updatePowerCells(previous, sites, moved, options)` — incremental recompute.

Why it matters: cells are interior-disjoint and convex by construction, which is
the entire basis of the isolation proof.

## Tests

`tests/geometry/` (vector, polygon) and `tests/constraint/isolation.test.ts`
cover, at minimum:

- two rectangles intersecting / touching / separated by exactly the spacing /
  separated by slightly less,
- two concave polygons overlapping and interlocking cleanly,
- self-intersecting (bow-tie) rings,
- degenerate (zero-area) rings,
- nested polygons reported as overlap,
- a 8×8 dense grid of regions all separated by exactly 2 units,
- offset verification on a concave ring,
- degenerate point segments and collinear overlaps.
