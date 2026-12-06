# API Reference

## @partitiongraph/core

### `Graph`

Structure-of-arrays graph store with versioned dirty tracking.

```ts
const graph = new Graph(initialCapacity?);
graph.addNode({ x, y, radius?, mass?, cluster?, flags?, data? }): NodeId
graph.addEdge({ source, target, weight?, kind?, data? }): EdgeId
graph.addCluster({ label?, targetX?, targetY?, padding? }): ClusterId
graph.removeNode(id) / removeEdge(id) / removeCluster(id)
graph.assignNodeToCluster(nodeId, clusterId)
graph.mergeClusters(into, from)
graph.splitCluster(source, members, init?): ClusterId
graph.refreshClusterGeometry(only?)
graph.snapshot(): GraphSnapshot
graph.getDirtyNodes() / getMovedNodes() / getDirtyClusters() / clearDirty()
graph.xArray() / yArray() / radiusArray() / clusterArray()   // read-only views
```

### Domain types

`NodeId`, `EdgeId`, `ClusterId`, `RegionId` are dense integers.
`Viewport` = `{ x, y, zoom, width, height, dpr? }`.
`worldToScreen(vp, x, y)` / `screenToWorld(vp, x, y)` / `viewportWorldBounds(vp)`.

`RegionGeometry` carries BOTH boundaries:

```ts
interface RegionGeometry {
  regionId: RegionId;
  hardBoundary: readonly Vec2[];    // what the validator proves things about
  visualContour: readonly Vec2[];   // what the user sees
  visualClamped: boolean;
  bounds, area, perimeter;
  version: number;
  valid: boolean;
  checkedAgainst: readonly RegionId[];
}
```

### Dataset generator

```ts
generateDataset(spec): Dataset
generateScale(scale, seed): Dataset
DATASET_SCALES: { small, medium, large, xlarge, stress }
```

Deterministic: same spec ⇒ identical checksum. `DatasetMetadata` records seed,
counts, generator parameters and checksum.

## @partitiongraph/geometry

See `docs/geometry.md` for the full algorithm list. Entry points:
`Vector2` helpers, `Ring`/`Polygon`, `signedArea`, `pointInPolygon`,
`findSelfIntersections`, `ringRingDistance`, `polygonPolygonDistance`,
`clipRingByConvex`, `offsetRingVerified`, `computePowerDiagram`,
`insetPowerCell`.

## @partitiongraph/spatial

```ts
new SpatialHash({ cellSize, maxCells? })
  insert(id, box) / update(id, box) / remove(id) / getBox(id)
  reindex()                      // call once per frame after mutations
  query(box, out?) / queryCircle(cx, cy, r, out?)
  stats(): { count, cols, rows, cells, occupancy }

new Quadtree({ bounds, maxItems?, maxDepth? })
  insert / update / remove / query / queryNeighbours / depthOfTree

new BroadPhase(cellSize)
  insert / update / remove / reindex / collectPairs(padding, out?)
```

## @partitiongraph/shape

```ts
new ScalarField(cols, rows, originX, originY, stepX, stepY)
  sample(x, y) / get(i,j) / set(i,j,v) / bounds()

buildBubbleField(nodes, cluster, options?): BubbleFieldResult
marchingSquares(field, { isoLevel, insideAbove?, snapTolerance? }): ContourResult
smoothCatmullRom(ring, options?) / smoothBSpline(ring, options?)
adaptiveResample(ring, maxSegmentLength, maxTurnRadians?)
clampContourToBoundary(contour, boundary): { contour, clampedCount }
buildContour({ nodes, cluster, hardBoundary, style? }): ContourPipelineResult
```

## @partitiongraph/constraint

```ts
buildEnvelopes({ mode, minimumSpacing, sites, bounds }): EnvelopeResult
updateEnvelopes(previous, request, previousSites, moveThreshold?): {...}
solveSeparation(regions, minimumSpacing, options?): SeparationSolveResult
validateRegions(regions, options): ValidationResult
validateRings([{ id, ring }], minimumSpacing, options?): ValidationResult
```

`ValidationResult` contains `valid`, `violations`,
`minimumObservedSpacing`, `selfIntersections`, `overlappingPairs`,
`touchingPairs`, `computationTime`, `pairsChecked`.

## @partitiongraph/layout

```ts
DEFAULT_FORCE_PARAMS / DEFAULT_CLUSTER_PARAMS
stepNodeForces(graph, neighbourIndex, params): StepStats
applyCollisionsSpatial(graph, padding, maxPasses?)   // production path
applyCollisionsBruteForce(graph, padding, maxPasses?) // reference cross-check
stepClusterLayout(clusters, nodes, previous, params): ClusterStepResult
clusterRadius(cluster, nodes): number
```

## @partitiongraph/engine

```ts
new PartitionGraphEngine(graph, {
  isolationMode?, minimumSpacing?, forceParams?, clusterParams?,
  pipeline?, indexRebuildInterval?
})

engine.tick({ layout?, regions?, viewport?, activeClusters? }): EngineFrame
engine.setIsolationMode(mode) / setMinimumSpacing(px)
engine.setForceParams(p) / setClusterParams(p) / setPipelineOptions(p)
engine.dragNode(id, x, y) / beginDrag(id) / endDrag(id)
engine.getSnapshot() / getRegions() / getValidation() / isValid()
engine.setViewport(vp) / get viewport
engine.rebuildRegions(activeClusters?)
engine.invalidate()
```

`EngineFrame` carries `snapshot`, `regions`, `validation`, `valid`,
`timings` (`readMs`, `envelopeMs`, `contourMs`, `solverMs`, `validateMs`,
`totalMs`), `solverStatus` and `stats`.

## @partitiongraph/renderer

```ts
interface RendererAdapter { /* see docs/architecture.md §8 */ }
interface RenderFrame {
  frame; version; nodes; edges; clusters; regions; viewport;
  dirty: { nodes, edges, regions, viewport, fullRedraw };
}
interface RendererEventHandlers {
  onDragStart?; onDragMove?; onDragEnd?;
  onViewportChange?; onNodeClick?; onResize?;
}
abstract class BaseRendererAdapter implements RendererAdapter
DEFAULT_THEME
```

## @partitiongraph/benchmark

```ts
ALL_SCENARIOS / DEFAULT_SCENARIO_CONFIG / SCENARIO_DESCRIPTIONS
runBenchmark(backend, options): Promise<{ result, error }>
generateReport(results, config): BenchmarkReport
toMarkdown(report): string
summarize(values) / percentile(sorted, p) / FpsMeter
nodeBackends() / mockBackend()
```

## Renderer adapters

```ts
import { createAdapter } from "@partitiongraph/renderer-sigma";
import { createAdapter } from "@partitiongraph/renderer-g6";
import { createAdapter } from "@partitiongraph/renderer-pixi";
```

Each returns a `RendererAdapter`; mount with `initialize({ container, width,
height, dpr, theme?, handlers? })`.
