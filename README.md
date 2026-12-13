# PartitionGraph Engine

A high-performance, zero-runtime-dependency, TypeScript-native **dynamic graph
partitioning engine**. It manages large graphs with live force layout, derives
several irregular closed regions that follow their nodes, and guarantees **strict
geometric isolation** between those regions — verified by an independent
validator, not by eye.

The engine is fully decoupled from rendering: one engine state drives **Sigma.js**,
**PixiJS** and the **Spiderweb** WebGPU renderer through a single `RendererAdapter`
contract.

```text
   graph + clusters
         │
         ▼
   node & cluster forces          ← layout
         │
         ▼
   power-diagram partition        ← constraint (convex, disjoint cells)
         │
         ▼
   bubble field → marching squares → spline   ← shape (organic contour)
         │
         ▼
   separation solver + validator  ← constraint (authoritative verdict)
         │
         ▼
   published state ──► Sigma / PixiJS / Spiderweb
```

## Highlights

- **Isolation is a theorem, not a measurement.** Power-diagram cells are convex and
  interior-disjoint by construction; insetting is exact. A separate validator then
  checks the published polygons with real segment-to-segment distance.
- **Two isolation modes.** `strict-envelope` (convex, fast, lower density) and
  `strict-geometry` (concave, node-hugging, higher density). Both explicitly
  report failure instead of publishing illegal geometry.
- **Zero core dependencies.** Core / geometry / spatial / shape / constraint /
  layout import nothing outside the monorepo.
- **Deterministic.** Seeded PRNG, no `Math.random()`; identical input ⇒ identical
  dataset checksum and identical geometry.
- **Honest benchmarks.** Renderer time and core time are measured separately and
  reported separately; unavailable backends are recorded as failures with their
  real error message.

## Repository layout

```text
packages/
  core/            graph store (SoA), types, deterministic dataset generator
  geometry/        vector, polygon, distance, clipping, offset, power diagram
  spatial/         spatial hash, quadtree, broad phase
  shape/           scalar field, bubble field, marching squares, spline, contour
  constraint/      envelopes, separation solver, independent validator
  layout/          node force simulation, cluster layout, collision
  engine/          pipeline orchestration + published state
  renderer/        RendererAdapter contract
  renderer-sigma/  Sigma.js + Graphology adapter
  renderer-pixi/   PixiJS adapter (custom batched renderer)
  compute/         heterogeneous compute: contract, scheduler, worker pool, differ
  compute-wasm/    WASM backend package: loader, backend class, artifact build script
  compute-webgpu/  WebGPU compute kernels
  benchmark/       datasets, scenarios, metrics, runner, report
  playground/      interactive playground + benchmark dashboard
crate/
  compute-wasm/    Rust crate (Cargo.toml + kernels); its TypeScript package is
                   packages/compute-wasm
tests/
  unit/ geometry/ constraint/ layout/ integration/ regression/
docs/
  api.md           the single API and usage guide
```

## Install

```bash
npm install
```

This is an **npm workspaces** monorepo (not pnpm: pnpm 11's SQLite store index
fails in some restricted environments; npm workspaces are equivalent here).

## Build

```bash
npm run build          # all packages via tsdown (rolldown/oxc based)
```

Build order matters because packages consume each other's emitted types. If you
build from scratch, build in this order (also what `scripts/build-all.mjs` does):

```text
core → geometry → spatial → shape → constraint → layout → engine → renderer → benchmark
```

## Test

Type checking: `npm run typecheck` covers every tracked TypeScript file with `strict`,
`noUnusedLocals`, `noUnusedParameters` and `exactOptionalPropertyTypes`; the tree is clean
and contains no `@ts-ignore` or `@ts-expect-error` suppressions.

```bash
npm test               # everything
npm run test:unit
npm run test:geometry
npm run test:constraint
npm run test:layout
npm run test:integration
npm run test:regression
```

Test counts as of the last full run: **518 defined tests across 55 files — 488
passing, 0 expected-fail counterexamples, 30 skipped** (browser/WASM paths that need an
environment this run did not provide). Every violation found by the invariant audit was
either fixed or proved impossible, and every defect found by the property suite is fixed and
pinned by a regression test (see the defect register at the top of
`tests/regression/bug-history-properties.test.ts`). GPU paths are not skipped: Spiderweb runs
both WebGPU and WebGL2 in real Chrome, and Sigma's WebGL suite boots the real adapter in real
Chrome too (Playwright is a dev dependency, and the preview/verify scripts and browser tests
use it).

Key suites:

- `tests/invariants/invariants.test.ts` — 42 cataloged invariants (proofs and counterexamples
  live in the test names/comments): all 32 test blocks now pass. Every violation from the
  first audit was either fixed or proved impossible.
- `tests/regression/bug-history-properties.test.ts` — 20 historical defects turned into 28
  generalized properties (2,800 seeded cases) plus mutation guards. It also found and now
  pins fixes for a quadtree subtree loss, contour spline self-intersection, sparse/multi-lobe
  containment, and a proved-infeasible fixed-obstacle cage.
- `tests/bench/core-stages.test.ts` — per-stage core-cost benchmark; it prints the current
  stage timings and asserts frame validity.
- `tests/constraint/isolation.test.ts` — the isolation milestone gate: rectangles
  intersecting/touching/exactly-separated/slightly-under-separated, concave pairs,
  self-intersection, degenerate rings, nesting, an 8×8 dense grid, envelope
  spacing scaling, explicit collapse reporting, solver convergence and
  infeasibility.
- `tests/regression/` — property-based invariants (200 randomized configurations)
  plus named regression cases for every bug fixed during development.
- `tests/integration/engine-pipeline.test.ts` — end-to-end both isolation modes,
  incremental behaviour and drag round-trip.

## Run the playground

```bash
npm run playground:dev        # http://localhost:5173
```

The playground lets you:

- switch renderer (Sigma / PixiJS / **Spiderweb GPU**),
- **pause/resume animation** (also pauses the decoupled physics worker) and **hover a node**
  to see its id, cluster and world position,
- **pair it with a compute backend** (TypeScript / Rust-WASM / WASM-SIMD / WebGPU /
  auto). The choice drives the **live per-frame node-force step** (watch the
  “Force backend” metric), and Run compute check additionally benchmarks the hot
  kernels with a correctness check against the TypeScript reference. The Rust kernel
  builds a spatial grid and measures **1.2-1.5x faster than the optimized inline step**
  in isolated runs at 5k/20k nodes; under concurrent test load the two arms contend for
  the same cores and the ratio can invert, so the regression guard checks the grid
  structure rather than a single-run speed ratio. "auto" prefers WASM when it is
  available. See [docs/api.md](docs/api.md) §9 for the backend contract and routing.
- choose dataset scale and seed,
- switch isolation mode and minimum spacing live,
- show hard boundaries,
- **hide cross-cluster edges** (a presentation-only switch: the graph, layout and
  validation keep every edge; only the drawing drops bridges — the Edges metric
  shows "drawn / total"),
- run a per-backend benchmark and compare FPS / mean / P95 side by side,
- and see the **validation verdict at all times** — a failed isolation check is
  shown in red and listed, never hidden.

## Run benchmarks

### Core cost (Node, headless)

```bash
npm run build
node --expose-gc benchmark/dist/run-node.mjs \
  --scales small,medium --scenarios dynamic-layout,constraint-stress \
  --json bench-results/node.json --md bench-results/node.md
```

This measures layout, geometry, solver and validation cost with a headless
reference renderer. It does **not** measure GPU rendering and does not claim to.

### Renderer cost (real browser)

```bash
node scripts/bench-browser.mjs --backends pixi,sigma --scales small,medium
```

Boots the Vite harness, drives real adapters in the system Chrome via Playwright,
and writes `bench-results/browser-bench.json` + `.md`. A backend that cannot
initialize is recorded with its actual error.

## Measured results (this machine)

Real Chrome, `strict-envelope`, spacing 24 px, seed 12345, identical dataset for
every backend (checksums match exactly). The tuning knobs and backend policy are
summarized in [docs/api.md](docs/api.md) §9 and §13.

**Static render (renderer cost only)**

| Backend | 1k nodes FPS | 5k nodes FPS | mean ms @5k |
|---|---:|---:|---:|
| PixiJS (custom) | **2076** | **2007** | 0.50 |
| Sigma.js | 101 | 16 | 60.82 |

**Dynamic layout (full pipeline: forces + regions + solve + validate + render)**

| Backend | 1k nodes FPS | 5k nodes FPS | mean ms @5k |
|---|---:|---:|---:|
| PixiJS | **79.8** | **10.7** | 93.73 |
| Sigma.js | 42.4 | 5.4 | 186.42 |

**Zero invalid frames across every measured run.** The bottleneck at 5k nodes is
**core work** (node forces ~29 ms + contour generation ~16 ms), not rendering —
which is why the recommended next step is moving the core pipeline to a worker.

## Using the engine

```ts
import { PartitionGraphEngine } from "@partitiongraph/engine";
import { generateDataset } from "@partitiongraph/core";
import { createAdapter } from "@partitiongraph/renderer-pixi";

const dataset = generateDataset({ scale: "medium", nodes: 5000, edges: 15000, clusters: 30, seed: 12345 });

const engine = new PartitionGraphEngine(dataset.graph, {
  isolationMode: "strict-envelope",
  minimumSpacing: 24,
});

const adapter = createAdapter();               // or renderer-sigma / renderer-pixi / spiderweb
await adapter.initialize({
  container: document.getElementById("stage")!,
  width: 1280,
  height: 800,
  handlers: {
    onDragStart: (id) => engine.beginDrag(id),
    onDragMove: (id, x, y) => engine.dragNode(id, x, y),
    onDragEnd: (id, x, y) => { engine.dragNode(id, x, y); engine.endDrag(id); },
    onViewportChange: (vp) => engine.setViewport(vp),
  },
});
adapter.setGraph(engine.getSnapshot());

function frame() {
  const f = engine.tick();                     // layout → geometry → solve → validate
  adapter.applyFrame({ /* nodes, edges, regions, viewport, dirty */ ... });
  if (!f.valid) console.warn("isolation failed", f.validation.violations);
  requestAnimationFrame(frame);
}
frame();
```

## Guarantees and their limits

**Guaranteed**

- Regions published as `valid` have had their hard boundaries checked by
  segment-level polygon distance against every other region.
- `strict-envelope` regions satisfy the configured spacing by construction.
- A failed solve publishes `valid: false` with the violations attached.
- Dataset generation is deterministic for a given seed.

**Not guaranteed**

- Visual contour *aesthetics*: the bubble field is heuristic; shapes are organic
  but not optimal.
- Global layout optimality: the force simulation converges to a local equilibrium.
- Frame-rate targets on arbitrary hardware — measured numbers are in
  `bench-results/` for the machine and browser actually used.


## Heterogeneous compute

The engine can run its numeric kernels on several backends and picks one per
kernel and problem size:

```text
TypeScript (reference + fallback)   ts-worker (off-main-thread)
Rust/WASM (SIMD only)                WASM threads (SharedArrayBuffer)
WebGPU compute (bubble field, node/force simulation, collision candidates)
```

- `packages/compute` — contract, capabilities detection, scheduler, worker pool,
  cross-backend correctness differ.
- Every backend returns `DispatchResult`; **nothing throws**. A missing GPU is a
  reported value, never an empty frame.
- `constraint-projection` (geometry legality) is **pinned to a trusted CPU**
  backend by policy — isolation can never depend on GPU float ordering.
- Accelerated backends are validated against the TypeScript reference with
  declared tolerances (`exact` for same-order CPU, `1e-3` relative-to-peak for GPU).

### Measured compute results

| Kernel | TypeScript | Rust/WASM | winner |
|---|---:|---:|---|
| force-simulation (2k nodes, engine) | 10.71 ms | 3.45 ms | **WASM 3.10x** |
| collision-candidates (600) | 0.40 ms | 0.12 ms | **WASM 3.28x** |
| polygon-distance-batch (120) | 0.40 ms | 0.24 ms | **WASM 1.63x** |
| bubble-field (4k cells) | 3.03 ms | 5.78 ms | TypeScript |
| marching-squares (4k cells) | 0.035 ms | 0.019 ms | **WASM 1.82x** |
| constraint-projection | 0.017 ms | 0.003 ms | **WASM 5.63x** |

The WASM backend ships **only the SIMD artifact**. Ten of its eleven kernels are
bit-identical to the TypeScript reference; the bubble-field SIMD splat reassociates
float additions and is verified at a declared `1e-4` absolute tolerance instead. It
covers 11 kernels — the original six plus polygon intersection, polygon offset, spatial
hash, spline and vector ops. On WebGPU,
**nine kernels are shipped and verified on GPU** (bubble-field, force-simulation, collision-candidates, vector-ops, spline, polygon-offset, polygon-distance, polygon-intersection, spatial-hash)
(force matches the reference to 3.05e-5 max abs diff at 1,200 nodes; collision's pair set
is exact) — the backend/scheduler notes are in [docs/api.md](docs/api.md) §9. WASM **loses**
the bubble field, with the cause measured: Rust's wasm `exp` runs at ~51.7 Mexp/s vs
V8's ~101.7 Mexp/s. A lookup-table `exp` would win but would break bit-equality, so
the trade was made explicitly in favour of exactness.

| WebGPU bubble field | cells | TypeScript | GPU | speedup |
|---|---:|---:|---:|---:|
| 64x64 | 4,096 | 4-10 ms | 3-4 ms | ~1x (noise) |
| 256x256 | 65,536 | 65-84 ms | 3.3-5.7 ms | **12-25x** |
| 512x512 | 262,144 | 238-286 ms | 9.3-12.3 ms | **20-28x** |
| 1024x1024 | 1,048,576 | 968-1134 ms | 32-35 ms | **30-35x** |

Verified on a real Intel Gen-12LP GPU in Chrome, with max relative difference
1.8e-4 against the CPU reference.

WebGPU also runs **node (force) simulation** and **collision candidates**, both verified
for correctness: force matches the reference to **3.05e-5** max absolute difference at
1,200 nodes with 0 violations, and collision's pair set is exact (759/759). GPU force is
nevertheless **slower end-to-end than CPU at these sizes** (75.8 ms vs 5.3 ms at 1,200
nodes — the host rebuilds CSR lists and pays a round trip each step), so the scheduler
keeps force on WASM; the GPU path exists and is correct, it is simply not the fast
choice here.

WASM **loses** the bubble field and the worker
backend is 2-5x slower per op — both reported rather than hidden.

See [docs/api.md](docs/api.md) §9 for how the scheduler routes kernels and reports honest
negatives (the worker backend is 2-5x *slower* per op than in-process because it must copy
its inputs), and which algorithms are genuinely worth a GPU.

```bash
node --expose-gc benchmark/dist/run-compute-bench.mjs --iterations 8 --nodes 2000
```
## Documentation

- [API and usage guide](docs/api.md) — the single maintained document: declarative API,
  engine, renderers, interaction recipes, compute backends, workers, geometry primitives,
  benchmarking, performance knobs and stability policy.

## License

MIT.
