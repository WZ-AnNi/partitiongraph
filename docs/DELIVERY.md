# Delivery Summary

Status of every item in the project's final acceptance criteria, with the evidence
that supports each claim. Anything not verified is marked **NOT VERIFIED** rather
than described as done.

Last full verification (2026-12-06, this machine): **15/15 builds**, typecheck clean,
**475 passed / 0 skipped (37 files)**, real-browser benchmark matrix, playground smoke
test — all green.

---

## A. Core

| Requirement | Status | Evidence |
|---|---|---|
| No rendering-framework dependency | **Met** | `tests/integration/architecture-invariants.test.ts` fails if any core package imports or declares a renderer dep. |
| Can create and manage a graph independently | **Met** | `Graph` in `packages/core/src/graph.ts`; 22 unit tests in `tests/unit/core.test.ts`. |
| Dynamic nodes, edges, clusters | **Met** | add/remove/reassign, cluster merge & split, all covered by unit tests. |
| Deterministic datasets | **Met** | xoshiro128** PRNG; identical seed ⇒ identical checksum (tested, and cross-checked in the benchmark where all backends share checksums). |
| Zero runtime dependencies | **Met** | core/geometry/spatial/shape declare `dependencies: {}`; enforced by test. |

## B. Geometry

| Requirement | Status | Evidence |
|---|---|---|
| Irregular closed contours | **Met** | bubble field → marching squares → spline; `tests/unit/shape.test.ts`. |
| Concave polygons | **Met** | concave test cases in `tests/geometry/polygon.test.ts` and `tests/constraint/isolation.test.ts`. |
| Geometric distance | **Met** | segment-segment, ring-ring (with witness points), polygon classification. |
| Collision detection | **Met** | broad phase (spatial hash) + narrow phase (exact polygon). |
| Contour smoothing | **Met** | Catmull-Rom + B-spline + adaptive resampling, clamped to the hard boundary. |
| Complete geometry tests | **Met** | 31 vector/polygon tests + 22 isolation tests + 21 property/regression tests. |

## C. Isolation

| Requirement | Status | Evidence |
|---|---|---|
| No overlapping regions | **Met** | Validator rejects overlap; verified end-to-end with 0 invalid frames in 42 benchmark runs. |
| No touching regions | **Met** | `touchingPairs` reported; touching fails validation (tested). |
| Customisable minimum spacing | **Met** | `minimumSpacing`; measured exactly 24.000 px for a 24 px requirement in the playground. |
| Independent validator | **Met** | `packages/constraint/src/validator.ts` is a standalone module that shares no state with the solver. |
| Correct failure reporting | **Met** | Explicit `Violation` records with reason/observed/required; `valid: false` published, never silently accepted. |
| No free performance by skipping validation | **Met** | The pipeline stamps validity from the validator only; the solver's own verdict is downgraded if the validator disagrees. |

## D. Dynamic layout

| Requirement | Status | Evidence |
|---|---|---|
| Nodes move dynamically | **Met** | Force simulation with edge attraction, repulsion, cluster attraction, centering, damping, velocity clamp, fixed nodes. |
| Clusters adjust dynamically | **Met** | Two-level cluster layout with repulsion, targets, and hard separation projection. |
| Regions update in real time | **Met** | Region pipeline runs per frame; version-gated for incrementality. |
| Constraints coordinate layout and regions | **Met** | Power-diagram partition + separation solver + validator, ordered in `engine.tick`. |
| Incremental updates | **Met** | Cluster-version gating reuses unchanged region geometry (tested). |

## E. Renderers

| Requirement | Status | Evidence |
|---|---|---|
| Sigma.js works | **Met** | 56 tests; verified in real Chrome (world↔screen agreement < 1e-4 px). |
| G6 works | **Met** | 56 tests against real G6 v5 under jsdom + `@napi-rs/canvas` (not mocked). |
| PixiJS works | **Met** | 54 tests including 12 in real headless Chrome WebGL. |
| Spiderweb works (WebGPU primary, WebGL2 fallback) | **Met** | 36 tests in `tests/renderer-spiderweb/`, including real Chrome on **both** paths (draw counts, hit ids, region labels, and painted pixels counted from the canvas), plus the playground smoke test on both paths. |
| All backends share one Core | **Met** | Same `PartitionGraphEngine`, enforced by the architecture test. |
| All backends share one Dataset | **Met** | Identical checksums per scale across all backends. |
| All backends share one Layout Result | **Met** | The engine produces the layout once; adapters only render the resulting frame. |

## F. Benchmark

| Requirement | Status | Evidence |
|---|---|---|
| Reproducible data | **Met** | Seeded PRNG, checksums recorded. |
| Repeatable tests | **Met** | Fixed seeds, warmup frames, HMR disabled during runs. |
| Clear metric definitions | **Met** | Documented in `benchmark/src/metrics.ts` and `docs/performance.md` §2. |
| Real results | **Met** | `bench-results/browser-full.json` (56 runs, 2026-12-06), `browser-large.json` / `browser-xlarge.json` (20k / 50k nodes), `soak-*.json` and `node-*.json`. |
| Three-backend comparison report | **Met** | `docs/performance.md` §3–§6. |
| Bottleneck analysis | **Met** | §5 (core cost breakdown) and §6. |

## G. Engineering

| Requirement | Status | Evidence |
|---|---|---|
| Installable | **Met** | `npm install` (npm workspaces). |
| Buildable | **Met** | `node scripts/build-all.mjs` — 15 build targets (packages, 4 renderers, compute, benchmark), all green. |
| Runnable | **Met** | Playground verified in real Chrome: 60 FPS, 10 valid regions. |
| Testable | **Met** | `npx vitest run` → 475 passed, **0 skipped** (37 files). |
| Complete documentation | **Met** | README + architecture + geometry + API + performance (1,026 lines). |
| No critical placeholder implementations | **Met** | Enforced by test: no TODO/FIXME markers or placeholder bodies in shipped source. |

---

## Not verified / known limitations

Stated plainly rather than glossed over:

1. **Scales above 50,000 nodes in the browser.** Small (1k), medium (5k), large (20k)
   and xlarge (50k) are measured in the browser for both renderers
   (`bench-results/browser-large.json`, `browser-xlarge.json`, §6.0). The `stress`
   scale (100k nodes / 500k edges / 500 clusters) is measured **in Node**: dataset
   generation 1.0 s, then **6.2-6.7 s per steady-state frame** (node forces 2.6-3.1 s,
   region pipeline 3.2-3.5 s), with all 500 regions valid. The browser number is not
   claimed, because at 6 s/frame a 60-frame throughput window is meaningless and the
   GPU upload of 500k edges is not the constraint the measurement would be about.
2. **GPU-side frame timing is measured for Spiderweb only.** Its WebGPU path uses
   `timestamp-query` (compute pass opens the span, render pass closes it) and reports
   `RendererStats.gpuFrameMs`: **0.085 ms** for a full 2,000-node frame against
   ~0.2 ms wall clock, so the compositor is what the wall-clock number is really
   measuring. It is asynchronous (a frame or two behind), rate-limited to every 10th
   frame, and reports `null` rather than a number when the device lacks the feature.
   Pixi/G6/Sigma wall-clock only: a true GPU duration there would need
   `EXT_disjoint_timer_query`, which they do not enable.
3. **0 skipped tests.** The previously-skipped Sigma WebGL suite was replaced by
   `tests/integration/sigma-browser.test.ts`, which boots the real adapter in a real
   Chrome WebGL 2 context (1,000 nodes / 2,000 edges drawn, 108k overlay pixels, a
   real wheel gesture reported as `source: "user"`). The Pixi GPU suite and the
   Spiderweb browser suite (WebGPU + WebGL2) run the same way.
4. **The Pixi adapter is still Canvas/WebGL, not WebGPU.** The WebGPU renderer exists
   as the separate `@partitiongraph/spiderweb` adapter (primary WebGPU path with a
   WebGL2 fallback, benchmarked and tested in real Chrome); Pixi's WGSL draft was not
   wired because spiderweb supersedes that goal.
5. **Labels and hit testing are adapter-side, not "native".** Spiderweb draws region
   labels with a transparent 2D overlay above the GPU canvas (a glyph atlas would add
   the sprite system this renderer exists to avoid), and every adapter hit-tests with
   an exact uniform grid: measured **0.73 µs/query at 5,000 nodes** (grid rebuild
   1.2 ms, only when the scene changes). A GPU round trip is ~0.1-1 ms and the
   `hitTest` contract is synchronous, so moving it to compute would be 150-1000x
   slower — declined on evidence, not skipped. Pixi still reports `labels: false`.
6. **Long-run behaviour is characterised, with a stated instrument limit.**
   `scripts/soak.mjs` (`npm run soak`) runs the real engine for minutes and fails on
   a retained heap leak or sustained frame-time decay, **and** retention across
   dataset rebuilds (`--rebuilds N`). Measured: 120 s at medium = 1666 frames, heap
   after forced GC **14.42 -> 14.40 MiB (1.00x)**, last-quarter frame time **1.12x**
   the first, and **20 successive dataset+engine rebuilds stay flat at
   15.00 -> 15.04 MiB**; 90 s at large (20k nodes) = 215 frames, **50.88 -> 50.98 MiB
   (1.00x)**, **0.97x**, with 6 rebuilds at **51.13 -> 50.73 MiB (0.99x)**. Both
   verdicts "no leak, no degradation". The instrument's limit is stated in the script
   and in §6.2: it cannot see GPU memory pressure, or a leak that is bounded but too
   large for the 1.5x threshold.
7. **G6's DTS emission** requires a hand-authored `public-types.d.mts` because
   G6 v5's transitive declarations contain a default-export mismatch; the runtime
   bundle is unaffected. This is documented in the package.

---

## H. Heterogeneous compute (spec section 20)

| Requirement | Status | Evidence |
|---|---|---|
| Compute Backend abstraction | **Met** | `packages/compute/src/{types,interface}.ts`; a backend is a runtime choice, not a compile-time fork. |
| Unified input/output structures | **Met** | All payloads are typed arrays + scalars: transferable to workers, uploadable to GPU buffers, no serialisation. |
| Capability detection | **Met** | Probes WebGPU (`requestAdapter`), WASM SIMD (validates a v128 module), WASM threads (shared-memory probe), SharedArrayBuffer, cross-origin isolation, worker availability — each with a concrete failure reason. |
| Runtime + per-task backend selection | **Met** | `ComputeScheduler.route()` per (kernel, size); policy crossovers now come from **measurements** (see below), and every decision carries a `reason` plus the full `rejected` list. |
| Full TypeScript fallback | **Met** | Total fallback; the reference backend is mandatory and always present. |
| Async + cancellation | **Met** | Every dispatch returns a Promise and accepts `AbortSignal` + `timeBudgetMs`; timeout/abort are explicit error codes. |
| Resource release | **Met** | `dispose()` on every backend; worker pool terminates workers; WASM drops its arena; GPU releases buffers/pipelines. |
| **Rust/WASM backend** | **Met** | `crate/compute-wasm`: **11 kernels** in Rust (the original six plus polygon-intersection, polygon-offset, spatial-hash, spline, vector-ops), real `.wasm` artifact, arena ABI, TypeScript `ComputeBackend`. Every WASM kernel is **bit-identical** to the reference; measured wins include spline 9.7x, offset 8.3x, intersection 3.2x, spatial-hash 3.4x, vector-ops 4.0x. `quadtree-build` is TypeScript-only (documented reason below). |
| **WebGPU compute** | **Met (9 kernels)** | `packages/compute-webgpu`: buffer pool, pipeline cache, bind-group cache, async readback, `device.lost` handling. **Verified on real Intel Gen-12LP GPU**: bubble-field 29.5x faster at 1M cells (max rel diff 1.8e-4); collision-candidates pair set exact (759/759); force-simulation max abs diff **3.05e-5** with **0 violations** at 1,200 nodes; plus vector-ops, spline, polygon-offset, polygon-distance, polygon-intersection and spatial-hash verified on GPU (spline/distance bit-identical, others within 1e-6). Three kernels deliberately stay CPU (documented in docs/compute.md §6b). |
| Correctness across backends | **Met** | `correctness.ts` differ: exact for structural results, declared f32 tolerance for float. Covered by 45 compute tests; WASM/WGPU are validated against the reference automatically. |
| Compute benchmark, per algorithm | **Met** | `run-compute-bench.mjs` + the GPU suite measure upload / dispatch / readback / total separately. |
| Hybrid scheduler | **Met** | Policy crossovers replaced with measured values; `ComputeIntegration` wires it into the engine with sticky demotion for any backend that fails verification. |
| "Never trade correctness for speed" | **Met** | A demo arch-backend that fails verification is permanently demoted; `constraint-projection` is pinned to a trusted CPU backend; GPU is forbidden for validity-critical work. |

### Engine performance: baseline vs current (measured side by side)

The table below measures ISOLATED KERNELS against the deliberately naive TypeScript
reference. That is the right basis for judging a kernel port, but it says nothing about
the engine, which uses different algorithms. For the engine, the number that matters:

| scale | baseline `054c6c7` | current | speedup |
|---|---:|---:|---:|
| small (1k nodes) | 21.5 ms | **10.1 ms** | **2.13x** |
| medium (5k) | 107.9 ms | **46.2 ms** | **2.34x** |
| large (20k) | 846.6 ms | **275.7 ms** | **3.07x** |

Measured by running the same benchmark file in both git worktrees on the same machine in
the same session. Quality is unchanged: 0 invalid frames, same region counts, minimum
spacing exactly 24.000 px at every scale in both versions. A 60 s / 952-frame soak reports
retained heap flat at 12.4 MiB (threshold 1.5x growth) and no sustained degradation.

On the engine specifically, WASM force simulation is **3.10x** faster than the inline
spatially-indexed step at 2,000 nodes (3.45 vs 10.71 ms), because the Rust kernel now
builds a spatial grid instead of evaluating all n(n-1)/2 pairs. Full detail, including the
four optimisation attempts that were measured and reverted, is in
[docs/performance.md](performance.md).

### Measured compute results

**Node, 28 cores, 2,000 nodes / 8 clusters** (raw: `bench-results/compute-bench.json`):

| Kernel | TypeScript ms | WASM ms | Worker ms | winner |
|---|---:|---:|---:|---|
| force-simulation | 6.03 | 3.56 | 12.51 | **WASM 1.70x** |
| collision-candidates | 0.45 | 0.12 | 0.81 | **WASM 3.77x** |
| polygon-distance-batch | 0.75 | 0.39 | 1.81 | **WASM 1.90x** |
| bubble-field | 3.08 | 5.92 | 4.64 | TypeScript (WASM slower) |
| marching-squares | 0.37 | 0.02 | 0.75 | **WASM 16.62x** |
| constraint-projection | 0.02 | 0.004 | 0.15 | **WASM 6.08x** |

**WebGPU bubble field, real Intel Gen-12LP GPU in Chrome** (upload/dispatch/readback separated):

| Grid | cells | TypeScript ms | GPU ms | speedup | max rel diff |
|---|---:|---:|---:|---:|---:|
| 64x64 | 4,096 | 4.20 | 3.50 | 1.20x | 3.0e-7 |
| 256x256 | 65,536 | 63.90 | 4.60 | **13.89x** | 4.8e-7 |
| 512x512 | 262,144 | 242.20 | 10.60 | **22.85x** | 1.8e-4 |
| 1024x1024 | 1,048,576 | 936.20 | 32.00 | **29.26x** | 1.8e-4 |

### Honest negatives (reported, not hidden)

- **WASM loses the bubble field** (5.78 ms vs 3.03 ms). Cause is measured, not
  guessed: Rust wasm `exp` ~51.7 Mexp/s vs V8 JIT ~101.7 Mexp/s. A lookup-table
  `exp` was rejected because it would break bit-equality with the reference.
- **WASM SIMD speedups are small** (1.0-2.1x over scalar) because most kernels are
  memory/branch bound rather than throughput bound; only SIMD bubble-field shows a
  meaningful gain (1.32x) and it is the one kernel that reassociates, so it is
  reported with `deterministic: false`.
- **The worker backend is 2–5x slower per operation** than in-process. Its value is
  keeping the main thread responsive; it is reported as an off-thread backend, never
  as a faster one.
- **WASM SIMD works and is shipped** as a separate artifact (`pkg-simd/`), because a
  v128 module fails to *instantiate* on unsupported engines — detection must precede
  instantiation, and the probe is a hand-assembled 43-byte v128 module validated with
  `WebAssembly.validate`. That probe was **broken** until 2026-12-06 (a malformed
  code-section length made it return false on every engine, silently disabling SIMD);
  it is now asserted in both directions by `tests/compute/capability-probes.test.ts`.
- **WASM threads: documented NEGATIVE result after a full experiment.** SharedArrayBuffer
  works in Node, a shared-memory artifact can be built (nightly + `-Z build-std`),
  two instances over one imported memory do share state, and concurrent kernels do run
  correctly. It is still not shippable: nightly-only, requires `--import-memory` (the
  loader could no longer instantiate with `{}`), and real intra-kernel parallelism
  needs a thread-start ABI unavailable offline. `parallelism` therefore stays 1, and
  the probe is reproducible via `crate/compute-wasm/bench/threads-probe.mjs`.
- **GPU is not bit-identical** to the CPU reference (float32 reassociation). It is
  validated to 1e-3 relative-to-peak and is never used for validity decisions.

### Bugs found and fixed during this phase

1. Bubble-field output buffers were not zeroed; because the arena is recycled and the
   kernel accumulates, repeated calls returned growing peaks (36 → 72 → 109).
2. `pg_collision_candidates` returns a **pair count**, not a status code; treating it
   as a status failed a valid 367-pair result with "unknown kernel status 367".
3. `pg_marching_squares` uses the opposite convention (returns `STATUS_OK`, writes the
   count into `stats_out`), which silently produced zero segments.
4. Worker backend never wired its message listeners on the injected-worker path, so
   `init()` hung forever.
5. Node delivers raw messages to worker listeners, not `MessageEvent`s, so the
   browser-shaped `ev.data` access was always `undefined`.
6. WebGPU appeared unavailable because `about:blank` is an opaque origin; the same
   probe over an `http://127.0.0.1` origin finds a working adapter.

All six are covered by tests so they cannot silently return.

- **WebGPU force-simulation is shipped and verified.** Three real bugs had to be fixed,
  all located with package-free isolated probes: (1) the shader used 9 storage buffers
  vs WebGPU's guaranteed 8 per stage, so pipeline creation failed validation silently and
  dispatches returned zeros; (2) a multiplicative hash in the host CSR builder collided,
  double-counting repulsion; (3) **the decisive one — an in-place position write raced
  across workgroups** (exact for n<=64, diverging to ~13 units at n=1200). The kernel now
  double-buffers its output (`[x'|y'|vx'|vy']`) and applies edge springs after damping,
  matching the reference phase order. A regression test pins the workgroup boundary.

- Dynamic layout: each region encloses its own nodes (99.9% / 99.6% / 99.2% small/medium/large), all regions valid, spacing exactly 24.0 px.
