# PartitionGraph Engine — Architecture

## 1. Goals and non-goals

**Goals**

- Manage large graphs (up to 100k nodes / 500k edges) with dynamic layout.
- Maintain several irregular closed regions that follow their nodes.
- Guarantee **strict geometric isolation** between regions with a configurable
  minimum spacing, verified by an independent validator.
- Decouple the core entirely from rendering, so one engine state drives Sigma.js,
  G6 and PixiJS identically.
- Zero runtime dependencies in the core.

**Non-goals**

- Being a general-purpose graph database. The engine owns *layout and geometry*.
- Replacing a renderer's interaction model. Renderers report gestures; the engine
  owns state.

## 2. Module dependency graph

```text
                         ┌─────────────┐
                         │    core     │  graph, dataset, PRNG, types
                         └──────┬──────┘
                ┌───────────────┼────────────────┐
                │               │                │
         ┌──────▼─────┐  ┌──────▼──────┐  ┌──────▼──────┐
         │  geometry  │  │   spatial   │  │  (renderer) │ vehicle interface
         └──────┬─────┘  └──────┬──────┘  └─────────────┘
                │               │
         ┌──────▼─────┐         │
         │    shape   │         │
         └──────┬─────┘         │
                │               │
         ┌──────▼───────────────▼─────┐
         │        constraint          │  envelopes, solver, validator
         └──────────────┬─────────────┘
                        │
                 ┌──────▼──────┐
                 │   layout    │  node forces, cluster layout
                 └──────┬──────┘
                        │
                 ┌──────▼──────┐
                 │   engine    │  pipeline orchestration, published state
                 └──────┬──────┘
        ┌───────────────┼───────────────┐
        │               │               │
 ┌──────▼──────┐ ┌──────▼──────┐ ┌──────▼──────┐
 │renderer-sigma│ │ renderer-g6 │ │renderer-pixi│
 └─────────────┘ └─────────────┘ └─────────────┘
```

**Dependency rule:** no arrow ever points from core/geometry/shape/constraint/
layout into a renderer package. This is what makes the "same core, three backends"
claim structural rather than aspirational, and it is enforced by the package
dependency declarations plus a test that greps core sources for renderer imports.

## 3. The pipeline

Every frame executes the same ordered pipeline. The order is load-bearing and is
asserted by tests:

```text
  graph state
      │
      ▼
  node force simulation          (layout/forces.ts)
      │  candidate positions
      ▼
  cluster force simulation       (layout/cluster-layout.ts)
      │  desired cluster centres
      ▼
  cluster -> power diagram       (constraint/envelope.ts)
      │  convex, interior-disjoint cells
      ▼
  hard boundary                  strict-envelope: inset cell
      │                          strict-geometry: contour ∩ inset cell
      ▼
  bubble field -> marching squares -> spline     (shape/)
      │  organic visual contour (clamped inside hard boundary)
      ▼
  separation solver              (constraint/solver.ts)  [strict-geometry only]
      │  translated regions
      ▼
  independent validator          (constraint/validator.ts)
      │  authoritative verdict
      ▼
  published state  ──────────────►  renderer adapters
```

Key property: **the validator runs after everything else and its verdict is the
only one that counts.** A solver that believes it converged cannot publish a
region the validator rejects.

## 4. Why the power diagram

The isolation guarantee is mathematical, not iterative:

- A power-diagram cell is the intersection of half-planes, so it is convex.
- Two cells are interior-disjoint **by definition** (a point belongs to the cell
  whose power distance is smallest).
- Insetting a convex half-plane intersection by `d` is exact: shift every defining
  plane's constant by `d`. The result is still convex and still exactly `d` away
  from its former neighbour.

Therefore `strict-envelope` regions are `minimumSpacing` apart with no numeric
search at all. What remains is (a) choosing weights so cells are large enough, and
(b) reporting collapse honestly.

### Area-prescribed weights

Raw weights (`radius²`) starve small clusters. The engine solves for weights such
that each cell's *area* matches its cluster's target area, using the standard
fixed-point iteration:

```text
w_i ← w_i + α · (targetArea_i − actualArea_i) / max(1, √targetArea_i)
```

This is what turns "12 clusters → 2 collapsed regions" into "12 valid regions".

## 5. Two isolation modes

| | `strict-envelope` | `strict-geometry` |
|---|---|---|
| Hard boundary | inset power cell (convex) | organic contour clipped to the inset cell |
| Separation proof | exact, by construction | exact, by construction + independent polygon validation |
| Shape | convex | concave, node-hugging |
| Cost | low | higher (contour + clip + validation) |
| Packing density | lower | higher |

Both modes are validated by the same independent validator, and both report
failure explicitly.

## 6. Versioning and incrementality

- `Graph` maintains `version`, a dirty node set, a moved node set, dirty edge and
  cluster sets, plus a `structureDirty` flag.
- Each `ClusterState` has its own `version`, bumped whenever membership or
  centroid changes.
- The pipeline records `clusterVersions`; a cluster whose version is unchanged
  reuses its previous `RegionGeometry` (including its `version`), so renderers can
  skip re-uploading contours.
- The neighbour index rebuild is separated from mutation: insertion/update are
  O(1), and `reindex()` runs once per frame where a query will happen.

## 7. Numeric policy

All geometric predicates route through `packages/geometry/src/tolerance.ts`:

- `EPS = 1e-12` guards divisions.
- `TOL = 1e-9` is the semantic comparison epsilon in world units.
- `MERGE_TOL = 1e-7` merges coincident vertices.
- Scale-relative comparisons use `relativeEps(scale)` so large coordinates do not
  confuse winding.

Validation uses a **conservative** acceptance rule: a distance of
`spacing − 1e-9` fails. Acceptance is never optimistic.

## 8. Rendering contract

`packages/renderer/src/index.ts` defines `RendererAdapter`:

```ts
initialize(options): Promise<void> | void
setGraph(graph: GraphSnapshot): void
applyFrame(frame: RenderFrame): void      // hot path
setViewport(viewport): void
getViewport(): Viewport
resize(width, height, dpr?): void
setTheme(theme): void
getTheme(): RendererTheme
hitTest(worldX, worldY): number | null
getStats(): RendererStats                 // adapter-internal timings
renderNow(): void
destroy(): void
```

Rules:

1. Core is the only source of truth. Adapters never run layout.
2. Gestures (drag/zoom/pan) are reported through `RendererEventHandlers`; the
   engine applies them and the next `applyFrame` reflects the result.
3. `getStats()` reports adapter-internal time, kept separate from core time, so
   the benchmark can attribute cost honestly.

## 9. Performance strategy

1. **SoA typed arrays** for node state (positions, velocities, radii, masses,
   cluster ids, flags).
2. **Dense id→slot arrays** in hot loops instead of `Map` lookups.
3. **Symmetric pair evaluation** for repulsion (Newton's third law): each
   unordered pair is evaluated once.
4. **Spatial hash** with cell size tied to the query radius; `reindex` amortised
   once per frame.
5. **Single grid per collision call**, reused across projection passes.
6. **Version-gated region recompute.**
7. **No allocation in the hot path** where avoidable (scratch sets, reused
   buffers).

Measured effect (5k nodes / 15k edges / 30 clusters, Node 24, headless mock
renderer): dynamic-layout frame time fell from **90.8 ms → 48.0 ms** after the
dense-lookup + symmetric-pair + collision-grid changes (see
`bench-results/`).

## 10. Extension points

- **New renderer:** implement `RendererAdapter`; register it in the benchmark's
  backend registry and the playground's lazy loader.
- **New isolation strategy:** implement a function
  `(clusters, nodes, spacing) → hard boundaries` and feed it to the existing
  pipeline; the validator is strategy-agnostic.
- **WebGPU:** `RendererCapabilities.gpu` and `RendererAdapter` already admit a
  WebGPU implementation; nothing in core assumes 2D canvas.
- **Worker offload:** `runRegionPipeline` and `stepNodeForces` are pure functions
  of their inputs plus the graph, so they can move to a worker behind a
  transferable message boundary without touching core semantics.


## Region encloses its nodes (invariant)

A region that does not physically contain its own cluster's nodes is a defect, not a
cosmetic nicety. Three mechanisms enforce it:

1. **Containment pull (both isolation modes).** Every frame, any member node that falls
   outside its region's *hard boundary polygon* is moved a solid fraction of the way
   toward that polygon's centroid. (This used to run only for `strict-geometry`, which
   let `strict-envelope` publish regions with up to ~40% of nodes outside.)
2. **Envelope sized for the inradius, not the area.** A power cell whose area equals
   the node disc (π r²) has inradius ≈ 0.89 r and is then inset by half the spacing, so
   it cannot contain the disc. The envelope target area is now ~1.25 (r + spacing)²·π,
   which gives an inradius that covers the disc plus the inset.
3. **Bounded cluster separation on node positions.** The cluster layout used to move a
   *desired centre* that nodes never followed, so clouds overlapped into one blob. A
   direct positional projection now pushes whole clouds apart until their robust (90th
   percentile) radii are `minimumSpacing` apart. It is a projection, not a force, so it
   converges instead of drifting.

Supporting change: **inter-cluster ("bridge") edges do not drive the layout** — they are
drawn connections, and letting them pull would drag separate clusters together and
stretch bridge endpoints into long spikes. Intra-cluster springs still shape each cloud.

Measured with the invariant on (strict-envelope, spacing 24).

**Inside the hard boundary** (what the validator checks):
**small 100.0% · medium 100.0% · large 99.8%**, with every region valid.

**Inside the drawn contour** (what a user sees) was **the real defect**: 88.5% /
86.5% / 86.1%. The hard boundary never was the problem — the *visual* contour was,
because the bubble-field iso level was a fixed fraction (0.32) of the field peak.
A node on the rim of a sparse cluster sits at 15-25% of the peak, so it fell outside
its own silhouette even though it was well inside its region. The contour now derives
its iso level from the cluster's own node values (`adaptiveIso` in
`packages/shape/src/contour.ts`, enabled by the pipeline):

| scale | visual before | visual after | hard | valid |
|---|---|---:|---:|---|
| small | 88.5% | **99.8%** | 100.0% | yes |
| medium | 86.5% | **99.6%** | 100.0% | yes |
| large | 86.1% | **99.6%** | 99.8% | yes |

Isolation is unaffected: minimum distance between *drawn* polygons is **24.006 px**
(required 24) with zero touching pairs, and the validator still reports
`minimumObservedSpacing = 24.000`.

Pinned by `tests/regression/region-containment.test.ts`: it measures containment of
the drawn contour (not the hard boundary), so a regression to a fixed iso level fails
even though geometry would still validate.
