# PartitionGraph API and usage guide

PartitionGraph lays out a clustered graph, partitions the plane into isolated organic
regions, and renders the result at interactive speed. The library is deterministic:
the same seed, options and input always produce the same positions, regions and
verdicts, and region separation is either proved by construction or verified by an
independent validator after every frame.

This is the single API document. It covers the declarative entry point, the low-level
engine, every renderer adapter, compute backends, workers, the geometry primitives, the
benchmark harness, and the performance knobs.

## Contents

1. [Packages and installation](#1-packages-and-installation)
2. [Quick start](#2-quick-start)
3. [Declarative API](#3-declarative-api-partitiongraphpartitiongraph)
4. [Datasets](#4-datasets)
5. [Engine (low level)](#5-engine-low-level)
6. [Isolation and validation](#6-isolation-and-validation)
7. [Renderers](#7-renderers)
8. [Interaction recipes](#8-interaction-recipes)
9. [Compute backends](#9-compute-backends)
10. [Workers and async](#10-workers-and-async)
11. [Geometry, spatial, shape, constraint, layout](#11-geometry-spatial-shape-constraint-layout)
12. [Benchmarking](#12-benchmarking)
13. [Errors, determinism, performance](#13-errors-determinism-performance)
14. [Internal entry points and stability](#14-internal-entry-points-and-stability)

---

## 1. Packages and installation

The repository is an npm-workspaces monorepo. Packages are ESM and are published from
their package roots; development can resolve them from source through the workspace
aliases used by the playground and the tests.

The WASM backend is split along its language boundary: the Rust crate (Cargo.toml and
every `.rs` kernel) lives in `crate/compute-wasm`, while its TypeScript package (loader,
backend class, build orchestration) lives in `packages/compute-wasm`. The build script in
the package runs cargo in the crate and copies the resulting `.wasm` into the package, so
the published package carries its runtime artifact.

| package | what it is | public entry |
|---|---|---|
| `@partitiongraph/partitiongraph` | declarative facade: engine + renderer + loop | `createPartitionGraph` |
| `@partitiongraph/engine` | tick loop, async ticks, worker clients | `PartitionGraphEngine` |
| `@partitiongraph/core` | graph store, datasets, domain types | `Graph`, `generateDataset` |
| `@partitiongraph/constraint` | envelopes, separation solver, validator | `buildEnvelopes`, `solveSeparation`, `validateRegions` |
| `@partitiongraph/shape` | bubble field and contour construction | `buildContour` |
| `@partitiongraph/layout` | force/cluster parameters | `DEFAULT_FORCE_PARAMS` |
| `@partitiongraph/spatial` | spatial hash | `SpatialHash` |
| `@partitiongraph/geometry` | vector/polygon/power-diagram primitives | functions + `Ring`/`Vec2` types |
| `@partitiongraph/renderer` | adapter contract, theme, frame types | `BaseRendererAdapter`, `DEFAULT_THEME`, `NodeHoverTracker` |
| `@partitiongraph/spiderweb` | WebGPU/WebGL2 renderer | `createAdapter` |
| `@partitiongraph/renderer-pixi` | PixiJS renderer | `createAdapter` |
| `@partitiongraph/renderer-sigma` | Sigma.js renderer | `createAdapter` |
| `@partitiongraph/compute` | backend contract + scheduler + reference backend | `ComputeScheduler` |
| `@partitiongraph/compute-wasm` | Rust/WASM SIMD kernels | `createWasmSimdBackend`, `WasmBackend` |
| `@partitiongraph/compute-webgpu` | WebGPU kernels | `WebGpuBackend` |
| `@partitiongraph/benchmark` | scenario runner and reports | `runBenchmark`, `nodeBackends` |

Build from a checkout:

```bash
npm install
npm run build          # all packages, in dependency order
npm test               # vitest
npm run typecheck      # strict TypeScript, all tracked sources
npm run build -w @partitiongraph/compute-wasm   # cargo build + copy .wasm into the package
```

Runtime requirements: a modern Node (for engine-only use) or a browser with WebGL2
(Spiderweb), WebGPU (optional), Canvas2D (Pixi), or SVG/canvas (Sigma). Region
isolation and all layout math run on the CPU in-process.

---

## 2. Quick start

The declarative facade owns the engine, the renderer adapter, the optional physics
worker and the requestAnimationFrame loop:

```ts
import { createPartitionGraph } from "@partitiongraph/partitiongraph";

const app = await createPartitionGraph({
  container: "#graph",
  dataset: "medium",
  renderer: "spiderweb",
  decoupled: true,
  isolation: "strict-envelope",
  minimumSpacing: 24,
  theme: { background: "#0b0d12", regionFillOpacity: 0.3 },
  onReady: (app) => console.log("first frame", app.dataset.metadata.nodeCount),
  onFrame: ({ fps, frameMs }) => {
    hud.textContent = fps.toFixed(0) + " fps / " + frameMs.toFixed(1) + " ms";
  },
  onNodeHover: (id, x, y) => {
    tooltip.hidden = id === null;
    if (id !== null) {
      tooltip.textContent = "node " + id + " @ " + x.toFixed(1) + ", " + y.toFixed(1);
      tooltip.style.transform = "translate(" + x + "px," + y + "px)";
    }
  },
  onError: (error) => console.error("partition graph failed", error),
});

app.pause();          // stop frames + pause the physics worker
app.resume();         // continue from the same state
app.loadDataset("large");
await app.useRenderer("pixi");
app.destroy();
```

`createPartitionGraph` returns a `Promise` because adapter modules are loaded lazily.
The returned app starts its loop immediately; call `start()` only after an explicit
`stop()` (or `pause()`).

---

## 3. Declarative API (`partitiongraph/partitiongraph`)

### 3.1 `createPartitionGraph(options)`

| option | type | default | meaning |
|---|---|---|---|
| `container` | `HTMLElement \| string` | required | Host element or CSS selector. |
| `dataset` | `DatasetScale \| DatasetSpec` | `"small"` | Preset scale or a full spec (see [Datasets](#4-datasets)). |
| `renderer` | `"spiderweb" \| "pixi" \| "sigma"` | `"spiderweb"` | Adapter to load. |
| `theme` | `Partial<RendererTheme>` | `DEFAULT_THEME` | Merged onto the default theme. |
| `isolation` | `"strict-envelope" \| "strict-geometry"` | `strict-envelope` | Separation strategy (see [Isolation](#6-isolation-and-validation)). |
| `minimumSpacing` | `number` | `24` | Required boundary separation in world units. |
| `decoupled` | `boolean` | `false` | Run physics in a worker; render at display rate. |
| `dpr` | `number` | `window.devicePixelRatio` | Backing-store ratio. |
| `hideCrossClusterEdges` | `boolean` | `false` | Hide edges whose endpoints are in different clusters. |
| `onReady` | `(app) => void` | — | Called once, after the first frame. |
| `onFrame` | `(stats: FrameStats) => void` | — | Called after every rendered frame. |
| `onNodeHover` | `(id: number \| null, x, y) => void` | — | Pointer entered/left a node (world coordinates). Fires on transitions only. |
| `onError` | `(error: Error) => void` | — | Receives frame/adapter errors instead of throwing into rAF. |

`FrameStats` fields: `fps` (smoothed wall-clock rate), `frameMs` (work time),
`nodes`, `edges`, `drawCalls`, `version` (graph version rendered).

### 3.2 `PartitionGraphApp`

| member | type | meaning |
|---|---|---|
| `engine` | `PartitionGraphEngine` | Low-level engine, available for advanced use. |
| `adapter` | `RendererAdapter` | Current renderer adapter. |
| `dataset` | `Dataset` | Current graph + metadata. |
| `options` | `Readonly<PartitionGraphOptions>` | Options the app was created with. |
| `loadDataset(dataset)` | `void` | Regenerate the graph in place, keeping renderer/options. |
| `useRenderer(name)` | `Promise<void>` | Load and switch adapter; old adapter is destroyed. |
| `setTheme(patch)` | `void` | Merge theme overrides and repaint. |
| `setMinimumSpacing(px)` | `void` | Change separation; forwarded to the worker in decoupled mode. |
| `resize()` | `void` | Re-measure the container and resize the backing store. |
| `start()` | `void` | Start scheduling frames (idempotent). |
| `stop()` | `void` | Stop the frame loop; the physics worker keeps running. |
| `pause()` | `void` | Stop frames **and** pause the physics worker; state is kept. |
| `resume()` | `void` | Continue after `pause()`; no-op otherwise. |
| `paused` | `boolean` | True while paused. |
| `running` | `boolean` | True while frames are scheduled. |
| `hoveredNode` | `number \| null` | Last hovered node reported by the adapter. |
| `renderOnce()` | `void` | Render exactly one frame synchronously (works while paused). |
| `destroy()` | `void` | Stop, dispose workers, destroy the adapter. |

### 3.3 Hover and tooltips

Hover is delivered by all four adapters through the same shared transition tracker
(`NodeHoverTracker`): a handler receives the node id when the pointer enters a node
and `null` exactly once when it leaves. Moving inside the same node emits nothing, so
the callback is cheap enough for pointer-move frequency.

```ts
const app = await createPartitionGraph({
  container: "#graph",
  onNodeHover: (id, x, y) => {
    if (id === null) {
      tooltip.hidden = true;
      return;
    }
    const cluster = app.engine.graph.getNodeCluster(id);
    tooltip.hidden = false;
    tooltip.textContent = "node " + id + " · cluster " + cluster;
    tooltip.style.left = x + "px";
    tooltip.style.top = y + "px";
  },
});
```

For a custom renderer, either pass an `onNodeHover` handler at
`adapter.initialize({ handlers })` (see [Renderers](#7-renderers)) or wrap your own
handler in `NodeHoverTracker`:

```ts
import { NodeHoverTracker } from "@partitiongraph/renderer";

const hover = new NodeHoverTracker((id, x, y) => {
  /* called only when id changes */
});
adapter.initialize({
  container,
  handlers: { onNodeHover: (id, x, y) => hover.update(id, x, y) },
});
```

### 3.4 Pause, resume, stop

| call | frame loop | physics worker | renderer state | typical use |
|---|---|---|---|---|
| `pause()` | stopped | paused | kept | inspect a frozen frame, background tab |
| `resume()` | restarted | resumed | kept | continue after inspection |
| `stop()` | stopped | left running | kept | hand the loop to your own scheduler |
| `start()` | restarted | only started once | kept | reattach after `stop()` |
| `destroy()` | stopped | terminated | released | teardown |

`pause()` is the API to use for "pause animation": it does not throw away the
simulation, camera or selection. While paused, `renderOnce()` still draws a frame and
`hoveredNode` keeps updating (hover comes from the adapter, not from simulation).

### 3.5 Switching renderers and datasets

```ts
await app.useRenderer("sigma");    // destroys the previous adapter
app.loadDataset({ nodes: 2000, edges: 6000, clusters: 12, seed: 7 });
app.setMinimumSpacing(40);
app.setTheme({ showHardBoundary: true });
```

`loadDataset` accepts a scale name or a `DatasetSpec`. Hover state is cleared when
the renderer changes so a stale tooltip cannot survive the swap.

### 3.6 Lifecycle and errors

`createPartitionGraph` rejects if the container is missing, the adapter cannot start,
or the initial frame throws. After construction, frame errors go to `onError`; the loop
keeps running. Always call `destroy()` when the host component unmounts — it terminates
the worker and removes the canvas.

The facade requires a DOM. In SSR, import only for type positions or construct it in an
effect that runs in the browser.

---

## 4. Datasets

Every dataset is generated deterministically from a seed. `generateDataset` returns
the graph plus metadata (counts, generator parameters and a structural checksum):

```ts
import {
  DATASET_SCALES,
  generateDataset,
  generateScale,
  verifyDataset,
} from "@partitiongraph/core";

const preset = { ...DATASET_SCALES.medium, seed: 42 };
const ds = generateDataset(preset);

// Convenience wrapper for a named scale:
const same = generateScale("medium", 42);
ds.metadata.checksum === same.metadata.checksum; // true

verifyDataset(ds); // { ok: true, problems: [] }
```

Preset scales:

| scale | nodes | edges | clusters |
|---|---:|---:|---:|
| `small` | 1,000 | 2,000 | 10 |
| `medium` | 5,000 | 15,000 | 30 |
| `large` | 20,000 | 80,000 | 100 |
| `xlarge` | 50,000 | 200,000 | 200 |
| `stress` | 100,000 | 500,000 | 500 |

`DatasetSpec` fields:

| field | default | meaning |
|---|---|---|
| `scale` | `custom` | Recorded scale label (also selects the preset in the facade). |
| `nodes`, `edges`, `clusters` | — | Required counts. |
| `seed` | — | Required PRNG seed. |
| `extent` | `max(1200, sqrt(nodes) * 44)` | World-space extent. |
| `clusterSpread` | extent-derived | Std. deviation of nodes around their cluster centre. |
| `crossClusterEdgeRatio` | `0.12` | Fraction of edges crossing clusters. |
| `radiusRange` | `[2.5, 5.5]` | Node radius range. |
| `fixedRatio` | `0.01` | Fraction of nodes pinned fixed. |

Determinism is a contract: the same spec produces the same checksum and the same
starting positions on every platform, and the engine never consults wall-clock time.
`fittingViewport(bounds, width, height, padding?)` computes `{ x, y, zoom }` for a
"fit to window" camera.

---

## 5. Engine (low level)

Use the engine directly when you need your own loop, custom rendering, or access to
regions/validation without the facade.

```ts
import { fittingViewport } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";

const ds = generateScale("medium", 1);
const engine = new PartitionGraphEngine(ds.graph, {
  isolationMode: "strict-envelope",
  minimumSpacing: 24,
  pipeline: { contourResolution: 96 },
  indexRebuildInterval: 1,
});

const fit = fittingViewport(ds.graph.snapshot().bounds, width, height);
engine.setViewport({ ...fit, width, height, dpr: window.devicePixelRatio });

let frame = engine.tick({ layout: true, regions: true });
frame.valid;                 // validator verdict for this frame
frame.validation.violations; // empty when valid
frame.solverStatus;          // "converged" | "iteration-limit" | "infeasible"
```

### 5.1 Constructor options (`EngineOptions`)

| option | default | meaning |
|---|---|---|
| `isolationMode` | `strict-envelope` | Separation strategy. |
| `minimumSpacing` | `24` | Required boundary separation. |
| `forceParams` | `DEFAULT_FORCE_PARAMS` | Partial override of node-force parameters. |
| `clusterParams` | defaults | Partial override of cluster-layout parameters. |
| `pipeline` | defaults | Partial `PipelineOptions` (contour resolution, solver iterations, …). |
| `indexRebuildInterval` | `1` | Frames between spatial-index rebuilds. |

### 5.2 `tick(options?)` → `EngineFrame`

| `TickOptions` field | default | meaning |
|---|---|---|
| `layout` | `true` | Run node + cluster forces. |
| `regions` | `true` | Recompute region geometry and validation. |
| `viewport` | — | Advance the camera this frame. |
| `activeClusters` | all | Only recompute these clusters' regions. |
| `skipNodeForces` | `false` | Internal (used by `tickAsync`): forces already applied. |
| `forceMsOverride` | — | Internal: report externally measured force time. |

`EngineFrame` contains `frame` (sequence), `snapshot` (`GraphSnapshot`),
`regions` (`RegionGeometry[]`), `viewport`, `validation`, `valid`,
`timings` (`readMs`, `envelopeMs`, `contourMs`, `solverMs`, `validateMs`,
`totalMs`), `solverStatus` and `stats` (`nodeForceMs`, `clusterLayoutMs`,
`pipelineMs`, `totalMs`, counters).

### 5.3 Mutation and camera

```ts
engine.setIsolationMode("strict-geometry");
engine.setMinimumSpacing(32);
engine.setForceParams({ repulsion: 8000 });
engine.setClusterFollow(true);
engine.setPipelineOptions({ contourResolution: 128 });
engine.setViewport({ x: 0, y: 0, zoom: 1, width, height, dpr: 1 });
engine.invalidate();            // force a full rebuild on the next tick
engine.rebuildRegions([2, 3]);  // recompute only these clusters
```

### 5.4 Dragging

```ts
engine.beginDrag(nodeId);
engine.dragNode(nodeId, worldX, worldY);   // called on pointermove
engine.endDrag(nodeId);                    // release: pinning ends
```

### 5.5 Async and overlapped ticks

`engine.tickAsync(options)` routes node forces through the attached compute backend
(WASM/WebGPU/worker) and then runs the rest of the pipeline; it falls back to the inline
path when no backend is attached or the backend rejects the call.
`engine.tickAsyncOverlapped(options)` also overlaps geometry with the previous frame's
worker result when a `PipelineWorkerClient` is attached
(`engine.setGeometryWorker(client)`). Both return a normal `EngineFrame`.

```ts
engine.setComputeBackend(createWasmSimdBackend());
const frame = await engine.tickAsync();
```

The engine exposes its backend state through `engine.forceBackend` and
`engine.computeStats()` (`@{ forceBackend, fallbacks }`).

---

## 6. Isolation and validation

Two modes, with different guarantees:

| mode | hard boundary | separation guarantee | cost |
|---|---|---|---|
| `strict-envelope` | inset convex power-diagram cell | **theorem**: convex cells are interior-disjoint and insetting a convex half-plane intersection is exact | low, lower packing density |
| `strict-geometry` | the actual (possibly concave) contour | **measured and verified**: iterative projection, then exact polygon–polygon distance on every pair | higher, denser packing |

Both modes publish `RegionGeometry` with `hardBoundary` (what is proved) and
`visualContour` (what is drawn), plus `valid` and `checkedAgainst`. The validator
runs every frame; a frame can be rendered while `valid === false`, but the failure is
explicit rather than hidden.

```ts
const validation = engine.getValidation();
if (!validation.valid) {
  for (const v of validation.violations) {
    console.warn(v.reason, v.regionA, v.regionB, v.measured);
  }
}
```

`ValidationResult` fields: `valid`, `violations`, `minimumObservedSpacing`,
`selfIntersections`, `overlappingPairs`, `touchingPairs`, `computationTime`,
`pairsChecked`. `SolverStatus` is `converged`, `iteration-limit` or
`infeasible`; an infeasible separation is reported, never silently accepted.

Standalone use:

```ts
import { buildEnvelopes, solveSeparation, validateRegions } from "@partitiongraph/constraint";

const envelopes = buildEnvelopes({ mode: "strict-envelope", minimumSpacing, sites, bounds });
const result = solveSeparation(regions, minimumSpacing, { maxIterations: 64 });
const report = validateRegions(result.regions, { minimumSpacing });
```

---

## 7. Renderers

All adapters implement the same contract, so switching backends never changes camera,
interaction or region semantics.

```ts
interface RendererAdapter {
  capabilities: RendererCapabilities;
  initialize(options: RendererMountOptions): Promise<void> | void;
  setGraph(graph: GraphSnapshot): void;
  applyFrame(frame: RenderFrame): void;
  setViewport(viewport: Viewport): void;
  getViewport(): Viewport;
  resize(width: number, height: number, dpr?: number): void;
  setTheme(theme: RendererTheme): void;
  getTheme(): RendererTheme;
  hitTest(worldX: number, worldY: number): number | null;
  renderNow(): void;                 // synchronous single frame
  getStats(): RendererStats;
  destroy(): void;
}
```

### 7.1 Mount options

| field | meaning |
|---|---|
| `container` | DOM element that receives the canvas. |
| `theme` | Full theme (defaults to `DEFAULT_THEME`). |
| `handlers` | Interaction callbacks (below). |
| `width`, `height` | Explicit size; otherwise measured from the container. |
| `dpr` | Backing-store ratio. |
| `regionsBehind` | Draw regions below nodes (default) or above them. |

### 7.2 Events

```ts
interface RendererEventHandlers {
  onDragStart?(nodeId: number, x: number, y: number): void;
  onDragMove?(nodeId: number, x: number, y: number): void;
  onDragEnd?(nodeId: number, x: number, y: number): void;
  onViewportChange?(viewport: Viewport, source: "user" | "api"): void;
  onNodeClick?(nodeId: number | null, x: number, y: number): void;
  onNodeHover?(nodeId: number | null, x: number, y: number): void;
  onResize?(width: number, height: number): void;
}
```

Coordinates are **world** coordinates. `onNodeHover` fires only when the hovered node
changes (shared `NodeHoverTracker` semantics); `onViewportChange` tells user gestures
from programmatic fits.

### 7.3 Frame hand-off

```ts
const f = engine.tick();
adapter.applyFrame({
  frame: f.frame,
  version: f.snapshot.version,
  nodes: f.snapshot.nodes,
  edges: f.snapshot.edges,
  clusters: f.snapshot.clusters,
  regions: f.regions,
  viewport: f.viewport,
  dirty: { nodes: true, edges: true, regions: true, viewport: true, fullRedraw: false },
});
```

`dirty` flags let an adapter skip entire passes; `fullRedraw` forces a complete
re-upload (initial load, resize).

### 7.4 Theme

`DEFAULT_THEME` fields: `background`, `nodeColor`, `nodeColorSelected`,
`nodeColorFixed`, `edgeColor`, `edgeOpacity`, `regionFill` (palette),
`regionStroke` (palette), `regionFillOpacity`, `hardBoundaryColor`,
`showHardBoundary`, `labelColor`, `fontFamily`. Pass a partial patch to
`setTheme`; it is merged, not replaced.

### 7.5 Adapters

| package | renderer | notes |
|---|---|---|
| `@partitiongraph/spiderweb` | custom WebGPU/WebGL2 | fastest for large graphs; `createAdapter({ preferWebgpu?: boolean })`; labels on a 2D overlay. |
| `@partitiongraph/renderer-pixi` | PixiJS | WebGL2; hit grid. |
| `@partitiongraph/renderer-sigma` | Sigma.js | WebGL2; native node events. |

```ts
import { createAdapter } from "@partitiongraph/spiderweb";

const adapter = await createAdapter({ preferWebgpu: true });
await adapter.initialize({ container, width, height, dpr, theme, handlers });
adapter.setGraph(engine.getSnapshot());
```

`capabilities` advertises `name`, `nativeRegions`, `batchedNodes`, `gpu`,
`nativeHitTesting`, `labels` and `drawCalls` so benchmarks compare like with like.

---

## 8. Interaction recipes

**Click-to-select.** `onNodeClick` reports a node id or `null`; set `NodeFlag.Selected`
on the graph (synchronous mode) or call `simAdapter.setSelected(id)` (decoupled mode),
then render one frame.

```ts
engine.graph.setNodeFlags(id, engine.graph.getNodeFlags(id) | NodeFlag.Selected);
```

**Tooltip.** Use `onNodeHover` as in §3.3. For a custom adapter, forward the handler
through `NodeHoverTracker` so repeats are suppressed.

**Pause while inspecting.** `app.pause()` freezes frames and the physics worker;
`app.renderOnce()` can still redraw after a selection change; `app.resume()`
continues.

**Resize.** Call `adapter.resize(w, h, dpr)` (or `app.resize()`) from a
`ResizeObserver`; camera coordinates are preserved, backing-store size changes.

**Camera sync.** Forward `onViewportChange` to `engine.setViewport(vp)` and, in
decoupled mode, to `simClient.setViewport(vp.x, vp.y, vp.zoom)`.

**Drag.** Forward `onDragStart/Move/End` to `engine.beginDrag/dragNode/endDrag`; in
decoupled mode use the same calls on `SimulationWorkerClient`.

---

## 9. Compute backends

A backend implements the `ComputeBackend` contract (capabilities, `init`, and typed
kernel methods). The scheduler routes each kernel by size, availability and measured
crossover, and always keeps the TypeScript reference as the final fallback.

```ts
import { ComputeScheduler, TypeScriptBackend, WorkerBackend } from "@partitiongraph/compute";
import { createWasmSimdBackend } from "@partitiongraph/compute-wasm";
import { WebGpuBackend } from "@partitiongraph/compute-webgpu";

const scheduler = new ComputeScheduler();
scheduler.registerAll([
  new TypeScriptBackend(),
  new WorkerBackend({ poolSize: 4 }),
  createWasmSimdBackend(),
  new WebGpuBackend(),
]);

const init = await scheduler.initAll();     // Map<BackendKind, { ok, reason? }>
const decision = scheduler.route({ kernel: "force-simulation", size: ds.graph.nodeCount });

const result = await scheduler.dispatch(
  { kernel: "force-simulation", size: ds.graph.nodeCount },
  (backend) => backend.forceSimulation(input),
  (backend) => backend.forceSimulation(input),
  { signal, timeBudgetMs: 16 }
);
```

`dispatch` returns the ordinary `DispatchResult<T>` plus the routing `decision`.
`DispatchResult` is a discriminated union: `{ ok: true, value, elapsedMs, backend }`
or `{ ok: false, error, elapsedMs, backend }` with error codes `unavailable`,
`unsupported-kernel`, `timeout`, `aborted`, `device-lost` and others. A recoverable
failure falls back to the TypeScript backend and records why.

Attach one backend to the engine to speed up node forces:

```ts
import { createWasmSimdBackend } from "@partitiongraph/compute-wasm";
engine.setComputeBackend(createWasmSimdBackend());
await engine.tickAsync();
```

| backend | kernels | notes |
|---|---|---|
| `TypeScriptBackend` | all | reference implementation, always available. |
| `WorkerBackend` | CPU kernels | worker pool; `poolSize` defaults to `hardwareConcurrency - 1` clamped to `[1, 8]`. |
| `WasmBackend` / `createWasmSimdBackend` | 11 CPU kernels | Rust/WASM **SIMD only** (all but `quadtree-build`); the scalar artifact was removed; `init()` reports why it is unavailable. |
| `WebGpuBackend` | GPU kernels | async device init; `maxPooledBytes` caps retained buffers; reports availability honestly. |

`detectEnvironment()` probes WebGPU, SharedArrayBuffer, workers, WASM SIMD/threads and
returns an `EnvironmentInfo` with reasons. `checkAgainstReference`, `compareFloats`,
`makeFixtures` and `formatReports` validate a backend against the reference.

---

## 10. Workers and async

**Engine ticks.** `tickAsync` (compute backend) and `tickAsyncOverlapped` (geometry
worker + compute backend) are the asynchronous entry points. Both return the same
`EngineFrame` shape as `tick`.

**Pipeline worker.** `PipelineWorkerClient` accepts a worker-like transport:

```ts
interface WorkerTransport {
  postMessage(message: unknown): void;
  onMessage(handler: (message: PipelineResponse) => void): void;
  terminate(): void | Promise<void>;
}

const client = new PipelineWorkerClient(transport);
engine.setGeometryWorker(client);
const frame = await engine.tickAsyncOverlapped();
await client.close();
```

**Simulation worker (decoupled mode).** `SimulationWorkerClient` runs the engine in a
worker and keeps the latest frame; `SimFrameAdapter` turns worker frames into
`RenderFrame`s for any adapter:

```ts
import { SimulationWorkerClient, SimFrameAdapter } from "@partitiongraph/engine";

const sim = new SimulationWorkerClient();
const simAdapter = new SimFrameAdapter();

sim.init(spec, options, viewport, width, height, warmupTicks);
sim.run(-1);                       // -1 = continuous
sim.onFrame((frame) => {
  /* latest frame is also available as sim.latestFrame */
});

const renderFrame = simAdapter.adapt(sim.latestFrame!, viewport, true);
adapter.applyFrame(renderFrame);
```

`SimulationWorkerClient` methods: `init`, `run(ticks)`, `pause()`, `setViewport`,
`updateOptions`, `beginDrag`, `dragNode`, `endDrag`, `onFrame`, `onWarmup`,
`dispose`. `SimFrameAdapter` methods: `init`, `adapt`, `setSelected`,
`markRegionsDirty`, `positions`.

---

## 11. Geometry, spatial, shape, constraint, layout

These packages are the computational core. The public entry points are small; heavier
helpers live behind `/internal` (see §14).

### `partitiongraph/geometry`

Types: `Vec2`, `Ring`, `AABB`, `PowerCell`, `PowerSite`.

```ts
// vectors
add(a, b); sub(a, b); dot(a, b); cross(a, b); cross3(a, b, p);
normalize(a); perp(a); distance(a, b); closestPointOnSegment(p, a, b); vec(x, y);

// rings and polygons
signedArea(ring); area(polygon?); centroid(ring); perimeter(ring);
rectangle(x, y, w, h); regularPolygon(cx, cy, r, sides);
pointInPolygon(p, ring); pointInRing(p, ring); pointOnRingBoundary(p, ring);
findSelfIntersections(ring); isSimpleRing(ring); isConvex(ring);
dedupeRing(ring); removeCollinearVertices(ring); resampleRing(ring, spacing);
convexHull(points); boundsOfRing(ring);
segmentIntersection(a, b, c, d); segmentsIntersect(a, b, c, d);

// distance and overlap
polygonsOverlap(a, b); ringBoundariesCross(a, b); ringRingClosestPair(a, b);
ringRingDistance(a, b); segmentSegmentDistance(a, b, c, d);

// power diagram and offsetting
computePowerDiagram(sites, bounds, options?); insetPowerCell(cell, delta);
offsetRingVerified(ring, delta, options?);
```

Angle and orientation conventions: CCW is positive area; `PointInPolygon` uses the
winding rule; boundaries count as inside unless a predicate says otherwise.

### `partitiongraph/spatial`

```ts
const hash = new SpatialHash({ cellSize: 32, maxCells: 1_000_000 });
hash.insert(id, box);            // AABB
hash.update(id, box);
hash.remove(id);
hash.reindex();                  // once per frame after bulk mutations
const set = hash.query(box);     // ScratchSet of ids
const circle = hash.queryCircle(cx, cy, r);
hash.stats();                    // { count, cols, rows, cells, occupancy }
```

`ScratchSet` is a reusable id set; pass it as the final argument to avoid allocation.

### `partitiongraph/shape`

```ts
const result = buildContour({
  nodes,             // NodeView[]
  cluster,           // ClusterState
  hardBoundary,      // Vec2[] the contour must stay inside
  style: {
    resolution: 96,          // grid target on the longer axis
    isoFraction: 0.32,       // peak fraction (adaptiveIso lowers it if needed)
    adaptiveIso: true,       // guarantee every member node lies inside
    subdivisions: 3,
    maxSegmentLength: 14,
    spline: "auto",          // "catmull-rom" | "bspline" | "auto"
  },
});
result.contour;        // smoothed, closed, CCW
result.insideBoundary; // true when clamping succeeded fully
```

`ContourPipelineResult` also carries `clampedCount`, `splineUsed`, `rawRings`,
`fieldBounds` and `isoLevel`. The bubble field, marching squares and resampling
helpers are on `/internal`.

### `partitiongraph/constraint`

```ts
buildEnvelopes({ mode, minimumSpacing, sites, bounds });
// -> { envelopes, collapsed, collapseReasons }

solveSeparation(regions, minimumSpacing, { maxIterations: 64 });
// -> { moves, validation, status, iterations, valid, ...SolverResult }

validateRegions(regions, {
  minimumSpacing,
  spacingTolerance: 1e-6,
  forbidTouching: true,
  checkSelfIntersection: true,
  activeRegionIds: [2, 3],
});
```

`EnvelopeSite` is `{ clusterId, x, y, weight }` where `weight` is typically the
squared cluster radius.

### `partitiongraph/layout`

Only the force parameter descriptor is public:

```ts
import { DEFAULT_FORCE_PARAMS } from "@partitiongraph/layout";
```

The step functions (`stepNodeForces`, `applyCollisionsSpatial`,
`applyCollisionsBruteForce`, `stepClusterLayout`, `clusterRadius`) are on
`/internal` because their contracts are tied to the engine's scratch buffers.

---

## 12. Benchmarking

```ts
import { ALL_SCENARIOS, nodeBackends, runBenchmark, generateReport, toMarkdown } from "@partitiongraph/benchmark";

const backend = nodeBackends()[0];
const { result, error } = await runBenchmark(backend, {
  scale: "medium",
  seed: 42,
  spec: { nodes: 5_000, edges: 15_000, clusters: 30, seed: 42 },
  scenario: "mixed-workload",
  isolationMode: "strict-envelope",
  minimumSpacing: 24,
});

const report = generateReport([result], {
  scales: ["medium"],
  seeds: [42],
  scenarios: ["mixed-workload"],
  isolationMode: "strict-envelope",
  minimumSpacing: 24,
});
console.log(toMarkdown(report));
```

Scenarios: `static-render`, `dynamic-layout`, `drag`, `region-update`,
`constraint-stress`, `zoom-pan`, `resize`, `mixed-workload`. `summarize` and
`percentile` compute medians/spread; `FpsMeter` is a frame-rate meter. `mockBackend()`
and `createMockRenderer()` provide a renderer-free baseline.

---

## 13. Errors, determinism, performance

### Errors

- `createPartitionGraph` rejects on construction failures (missing container, adapter
  load failure, first-frame throw).
- Runtime frame errors are delivered to `onError` and never thrown into rAF.
- Compute dispatches return `DispatchResult`; check `ok` before reading `value`.
- The engine never marks an unverified frame valid: `frame.valid` and
  `frame.validation` are the authoritative verdict for that frame.

### Determinism

No `Math.random`, no wall-clock decisions in layout/solver/validation; seeds flow from
`DatasetSpec.seed`. The solver is bounded by iterations, not time, and reports
`iteration-limit` or `infeasible` explicitly. Renderer output can differ per backend,
but geometry and validation do not.

### Performance

| lever | effect |
|---|---|
| `decoupled: true` | physics in a worker; the main thread only adapts/uploads. Biggest win above ~5k nodes. |
| `isolation: "strict-envelope"` | cheap, theorem-backed; default. Use `strict-geometry` only when packing density matters. |
| `activeClusters` (tick) | recompute only the clusters that changed. |
| `layout: false` / `regions: false` | skip whole stages for static or zoom-only frames. |
| `pipeline.contourResolution` | lower = cheaper contours, coarser regions. |
| `hideCrossClusterEdges` | fewer edge instances in the render pass. |
| `engine.setComputeBackend` + `tickAsync` | move node forces to WASM/WebGPU/workers. |
| `indexRebuildInterval` | rebuild the spatial index less often for slow-moving layouts. |

For reference, `tests/bench/core-stages.test.ts` exercises 5,000 nodes / 30 clusters and
prints per-stage timings plus a validity assertion. On the development machine used for
this repository it reported roughly 29–32 ms per frame (force ~13–15 ms, contour
~9–11 ms) with all stages enabled; numbers vary with hardware and load.

---

## 14. Internal entry points and stability

Every package exposes two entry points:

- `@partitiongraph/<pkg>` — the supported API documented here.
- `@partitiongraph/<pkg>/internal` — in-repo implementation surface used by other
  packages, tests and benchmarks. **Not** part of the supported API and may change
  without notice.

The rule: `index.ts` answers "what does an application author need?". Symbols that only
other packages or tests consume belong on `/internal`. Public types are stable within a
major version; the declarative facade (`createPartitionGraph`) is the recommended
integration point, and the per-package APIs are the lower-level escape hatch.
