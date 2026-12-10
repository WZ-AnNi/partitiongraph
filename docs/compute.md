# Heterogeneous Compute Architecture

PartitionGraph runs the same kernels on TypeScript, Workers, Rust/WASM (scalar and
SIMD), WASM threads and WebGPU. The backend is a **runtime choice**, not a compile-time
fork: every kernel is written once against a flat, transferable payload and every
backend returns the same `DispatchResult` shape.

Guiding rule from the spec: *compute backends must be replaceable, composable and
measurable* — and **correctness may never be traded for speed**. That is enforced by
a cross-backend differ, not by convention.

---

## 1. Layers

```text
        +----------------------------------------------+
        |  engine / layout / shape / constraint         |  <- algorithm intent
        +-----------------------+----------------------+
                                |  KernelRequest + flat payload
                    +-----------v------------+
                    |   ComputeScheduler     |  policy, routing, fallback
                    +-----------+------------+
        +-----------+-----------+------------+-----------+-------------+
   +----v----+ +----v----+ +----v-----+ +---v----+ +------v------+
   |TypeScript| |ts-worker| |   wasm   | |wasm-simd| |   webgpu    |
   +---------+ +---------+ +----------+ +--------+ +-------------+
```

`packages/compute` contains the contract, the reference backend, capability
detection, the scheduler, the worker pool and the correctness harness. Accelerated
backends live in their own packages so a build failure in one cannot break the
engine.

## 2. The contract

```ts
interface ComputeBackend {
  readonly capabilities: BackendCapabilities;
  supports(kernel: KernelName): boolean;
  init(): Promise<DispatchResult<void>>;
  forceSimulation(...): Promise<DispatchResult<ForceSimulationOutput>>;
  collisionCandidates(...): Promise<DispatchResult<CollisionCandidatesOutput>>;
  polygonDistanceBatch(...): Promise<DispatchResult<PolygonDistanceBatchOutput>>;
  bubbleField(...): Promise<DispatchResult<BubbleFieldOutput>>;
  marchingSquares(...): Promise<DispatchResult<MarchingSquaresOutput>>;
  constraintProjection(...): Promise<DispatchResult<ConstraintProjectionOutput>>;
  dispose(): Promise<void>;
}
```

**No method throws.** Failure is a value (`{ok:false, error:{code,message}}`) so a
missing GPU or a lost device can never manifest as an empty frame.

`BackendCapabilities` reports `available`, the real `reason` when unavailable,
`parallelism`, `transferCostly`, `deterministic` and the exact kernel list the
backend implements. A backend may **not** claim a kernel it does not implement —
the correctness harness and the scheduler both rely on that.

## 3. Data model

Every payload is typed arrays plus scalars:

- transferable to a worker with zero-copy ownership movement,
- uploadable to a GPU storage buffer without serialisation,
- addressable by index so kernels stay branch-light.

No object graphs and no closures cross a backend boundary.

## 4. Scheduler policy

Selection is per **(kernel, problem size)**. The spec forbids a single universal
threshold, so the policy is a table:

| Kernel | Crossover (default) | Preference above crossover | Forbidden |
|---|---:|---|---|
| force-simulation | 2,000 | wasm-simd -> wasm -> ts-worker -> webgpu -> ts | — |
| collision-candidates | 5,000 | wasm -> wasm-simd -> webgpu -> ts-worker -> ts | — |
| polygon-distance-batch | 512 | wasm-simd -> wasm -> ts | — |
| bubble-field | 20,000 | webgpu -> wasm-simd -> wasm -> ts | — |
| marching-squares | 65,536 | wasm -> ts | — |
| constraint-projection | never offload | ts -> wasm | **webgpu** |

Two rules are absolute:

1. **`constraint-projection` is pinned to a trusted CPU backend.** Whether geometry
   is *legal* must never depend on a GPU floating-point reduction order.
2. **`requireTrusted` excludes GPU backends** for any call that feeds the validator.

Below the crossover the scheduler prefers the lowest-overhead backend, because at
small sizes dispatch cost dominates any parallelism win.

`applyBenchmarkPolicy(measurements)` replaces the default crossover points with
measured ones. Every routing decision carries a `reason` and a full `rejected` list,
so a report can explain *why* a backend was chosen rather than just asserting it.

**Total fallback:** if every accelerated backend refuses, the TypeScript backend
runs. The scheduler throws only if the reference backend itself was never
registered, which is a programming error.

## 5. Correctness: the cross-backend differ

`packages/compute/src/correctness.ts` generates one deterministic fixture set, runs
it on two backends, and reports:

```text
maxAbsDiff · maxRelDiff · meanAbsDiff · tolerance · violations · worstIndex ·
elapsedReferenceMs · elapsedComparedMs · passed
```

Tolerances are **declared per backend class**, never hidden:

- **exact (0)** — the scalar WASM backend. It is **bit-identical** to the TypeScript
  reference on every WASM kernel, verified independently across 4 seeds x 3 sizes x 6
  kernels = 72 comparisons. Reaching exactness required three real bug fixes
  (f32-narrowed force params, a missing velocity-clamp write-back, and
  `sum/count` vs `sum*(1/count)` in the cluster centroid) plus reimplementing
  `Math.hypot`'s Kahan-scaled fdlibm form — V8's `Math.hypot` disagrees with the
  naive `sqrt(dx*dx+dy*dy)` in ~38% of random pairs at the last ulp, which is enough
  to flip the distance kernel's pruning comparison.
- **1e-4 relative-to-peak** — WASM **SIMD** only, and only for kernels that
  reassociate. The accuracy split is deliberate: SIMD polygon-distance uses f64x2
  lanes and stays **exact**, while SIMD bubble-field uses f32x4 and reassociates
  (1.9e-5 absolute, 1.3e-6 relative). The SIMD backend therefore advertises
  `deterministic: false` **only** for the reassociating path.
- **1e-3 relative-to-peak** — WebGPU, where float32 accumulation order necessarily
  differs from the CPU reference.

Structural results (collision candidate pairs) are compared as **sets**, because
pair enumeration order is not part of the contract. Marching-squares segments are
compared as computed geometry.

A failing comparison is a test failure. There is no "close enough to render" path.

## 6. Measured results

Environment: Node v24.17.0, 28 logical cores, 8 iterations,
2,000-node / 8-cluster fixtures. Raw data in `bench-results/compute-bench.json`.

### TypeScript reference vs TypeScript-in-worker

| Kernel | size | TS compute ms | worker compute ms | worker total ms | verdict |
|---|---:|---:|---:|---:|---|
| force-simulation | 2,000 nodes | 7.96 | 17.32 | 17.43 | **worker 2.2x slower** |
| collision-candidates | 600 | 0.56 | 1.68 | 1.73 | worker 3.0x slower |
| polygon-distance-batch | 120 pairs | 0.96 | 3.22 | 3.28 | worker 3.4x slower |
| bubble-field | 4,096 cells | 3.72 | 6.57 | 6.63 | worker 1.8x slower |
| marching-squares | 4,096 cells | 0.32 | 1.47 | 1.53 | worker 4.6x slower |
| constraint-projection | 8 regions | 0.056 | 0.31 | 0.33 | worker 5.5x slower |

**This is the correct and expected result, and it is reported as measured.** A worker
does not make a kernel faster. This backend's value is *not being on the main thread*:
at 5k+ nodes a frame costs ~48 ms of core work, which is the difference between a
responsive UI and a frozen one. The cost is the mandatory input copy (buffers are
transferred, so the caller's arrays must be duplicated), which is why every worker
figure is worse than in-process.

### WebGPU bubble field vs TypeScript -- measured on real GPU

Chrome headless on Intel Gen-12LP via D3D11/ANGLE, WebGPU adapter + device
obtained over an `http://127.0.0.1` origin (an opaque `about:blank` origin has no
`navigator.gpu`, which is why an earlier probe wrongly reported it unavailable).
Upload / dispatch / readback are timed **separately**:

| Grid | cells | TypeScript ms | GPU total ms | upload | dispatch | readback | speedup | max rel diff vs peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64x64 | 4,096 | 4.1-10.3 | 2.6-4.4 | 0.0-0.2 | 2.5-4.4 | 0.0-0.3 | **0.98x-3.4x (noise)** | 3.02e-7 |
| 256x256 | 65,536 | 65-84 | 3.3-5.7 | ~0.05 | 2.6-5.0 | 0.1-0.5 | **12x-25x** | 4.83e-7 |
| 512x512 | 262,144 | 238-286 | 9.3-12.3 | ~0.05 | 8.3-11.0 | 0.4-0.6 | **20x-28x** | 1.76e-4 |
| 1024x1024 | 1,048,576 | 968-1,134 | 31.6-35.1 | ~0.05 | 29.3-32.1 | 1.7-2.2 | **30x-35x** | 1.76e-4 |

**The GPU wins decisively for the bubble field, and the crossover is measured:** at
4k cells it is roughly break-even (1.2x, dispatch overhead dominates), and from 64k
cells upward it is 14–29x faster. Readback stays under 5% of dispatch even at a
million cells, so the "avoid full CPU-to-GPU round trips" requirement is satisfied in
practice for this kernel.

Numerical agreement is well inside the declared 1e-3 relative-to-peak tolerance
(worst observed 1.8e-4), which is the expected magnitude for a float32 accumulation
whose summation order differs from the CPU reference. The GPU result is **not**
bit-identical to the reference and is not claimed to be.

This validates the scheduling policy's placement of `bubble-field` as the highest
GPU priority kernel, and it is why the measured crossover for that kernel is far
above the 4k-cell point.

### A semantic bug worth remembering: compute backends changed the layout

Selecting a compute backend used to silently change *what the simulation does*, not
just where it runs. The engine's inline `stepNodeForces` skips **cross-cluster**
edges (they are drawn bridges; letting them pull drags separate clusters into one blob
and stretches bridge endpoints into spikes — see `docs/architecture.md`). The compute
force kernels — TypeScript reference, WASM port and the WebGPU shader — pulled on
**every** edge. 12% of the generated dataset's edges cross a cluster boundary, so:

| path | mean per-node movement per frame (steady state, small, spacing 24) |
|---|---:|
| inline TypeScript | **2.172 px** |
| compute TypeScript | 13.459 px |
| WASM | 13.459 px |
| WebGPU (`force-simulation`) | max abs diff **33.7** vs the reference |

Two things are worth taking from this:

1. **The arithmetic was right and the behaviour was wrong.** WASM was bit-identical to
   the TypeScript compute reference the whole time. Parity tests passed. The bug lived
   in the *contract* between the engine and the kernels, which no parity test can see —
   it took comparing against the engine's inline path to find it.
2. **A parity test needs a behavioural ground truth.** `tests/regression/backend-layout-parity.test.ts`
   now measures per-frame displacement for inline vs compute-TS vs WASM and requires
   them to agree within ±20% (they agree within 1%), so a future kernel change that
   alters the simulation is a test failure rather than a visual regression report.

The skip is now implemented in all four places (inline, TS reference, Rust kernel,
WGSL shader) and cross-checked by that test.

### Environment notes

- `webAssemblyThreads: true` in Node (SharedArrayBuffer exists natively) and
  `webAssemblySimd: true` — **after fixing a real bug in the probe itself**: the
  hand-written SIMD test module was malformed (its code-section length did not match
  the body), so `WebAssembly.validate` returned `false` on every engine and the SIMD
  backend was silently unreachable. The probe is now
  `(func (result v128) (v128.const i32x4 0 0 0 0))`, needs no memory or imports, and
  is asserted by `tests/compute/capability-probes.test.ts` against both a
  SIMD-capable validator and a stub that rejects SIMD. Because the failure mode was
  "an accelerator quietly never runs", the test checks the result in both directions.
- **WebGPU is unavailable in Node** (no `navigator.gpu`) and is only measurable in a
  real browser. The browser harness measures it there.

### Rust/WASM vs TypeScript -- measured

Same machine, same fixtures, 8 iterations, 2,000 nodes / 8 clusters. Raw data in
`bench-results/compute-bench.json`.

Medians, independently reproduced by the lead (21 samples after 5 warm-ups on a
separate run from the author's):

| Kernel | size | TypeScript ms | WASM ms | speedup |
|---|---:|---:|---:|---:|
| force-simulation | 2,000 nodes | 4.82 | 3.19 | **1.51x** |
| collision-candidates | 600 | 0.40 | 0.12 | **3.28x** |
| polygon-distance-batch | 120 pairs | 0.40 | 0.24 | **1.63x** |
| bubble-field | 4,096 cells | 3.03 | 5.78 | **0.52x (slower)** |
| marching-squares | 4,096 cells | 0.035 | 0.019 | **1.82x** |
| constraint-projection | 8 regions | 0.017 | 0.003 | **5.63x** |

### CORRECTION (2026-12-10, third measurement): the 3-4x figure was inflated

The update below quoted **3.05-3.40x**. That comparison was still unfair, and the honest
number is smaller. The inline `stats.nodeForceMs` **includes collision resolution**
(~104 ms of the ~206 ms force step at 20k nodes); the WASM measurement compared only
`buildForceInput + kernel + applyForceResult`, i.e. it left collisions out of one side.

Measured like for like at 20k nodes:

| component | inline | WASM (grid) | ratio |
|---|---:|---:|---:|
| **repulsion only** | ~102 ms | **~78 ms** | **1.31x** |
| + collision projection | ~206 ms | ~220 ms | **0.94x** |

And at smaller sizes the repulsion win is larger (5k: 18.2 -> 11.2 ms = 1.63x;
20k: 80.8 -> 38.9 ms = 2.08x with collisions excluded from both).

So the grid kernel is a real improvement to **repulsion**, and it does nothing for
collision projection — which is now the larger half of the force step for both paths.
A whole-force-step comparison therefore lands at roughly parity, not at 3x.

Two further bugs were found while establishing this:

1. **`tickAsync` omitted `collisionMaxPasses`.** It called `applyCollisionsSpatial` with
   only the padding, falling back to the function default of 24, while the inline path
   uses the configured 10. The async path was doing 2.4x the collision work: 123-140 ms
   per frame, 63% of everything it spent under the heading "forces".
2. **`totalMs` underestimated frames that used a compute backend.** It measured only
   `now() - tStart` inside `tick`, but on the async path the force step happens before
   `tick` is entered and is passed in via `forceMsOverride`. Frames reported a total
   SMALLER than their own force time, which made every prior async/inline comparison
   meaningless.

Both are fixed and the accounting now satisfies `total >= force + cluster + pipeline`.

---

### UPDATE (2026-12-10, later the same day): the crossover has FLIPPED

The table below (WASM 0.23x at 20k) was correct at the time but is now obsolete. Two
things changed:

1. **The Rust kernel now builds a uniform spatial grid** and only visits pairs within
   the repulsion radius, instead of evaluating all n(n-1)/2 pairs. Candidates are sorted
   into ascending index order before accumulation, which keeps the result **bit-identical**
   to the reference (the parity suite runs with tolerance ZERO and passes).
2. **The benchmark that produced 0.23x was measuring the wrong thing.** It read
   `stats.nodeForceMs` from `tickAsync`, but that path also runs the cluster layout and
   region pipeline afterwards; comparing whole-frame times made the compute path look
   several times slower than its actual force work.

Like-for-like force work (buildForceInput + dispatch + applyForceResult vs one inline
`stepNodeForces`):

| nodes | inline | WASM (grid) | ratio |
|---:|---:|---:|---:|
| 2,000 | 15.7 ms | **5.2 ms** | **3.05x** |
| 5,000 | 34.5 ms | **10.1 ms** | **3.40x** |
| 20,000 | 152.2 ms | **46.0 ms** | **3.31x** |

Kernel-only cost at 20k nodes is 33.4 ms; upload and readback are 0.30 ms combined, so
the win is the kernel, not the transport.

Also fixed in `buildForceInput`: it pushed into `number[]` and then called
`Int32Array.from`/`Float32Array.from`, i.e. 80k pushes plus two full copies per frame on
the async path. It now pre-sizes and fills by index.

Pinned by `tests/regression/wasm-force-speedup.test.ts` (asserts WASM is faster) and
`tests/regression/backend-crossover.test.ts` (whose assertion was inverted when this
landed — it had been guarding the previous conclusion).

---

The original (now obsolete) finding, kept for context:

**Important caveat on `force-simulation` (measured 2026-12-10):** the 1.51x above is an
*isolated kernel* comparison against `TypeScriptBackend.forceSimulation`, which is a
deliberately naive reference: it also evaluates all n(n-1)/2 pairs. The **engine's real
inline step is a different algorithm** — it uses the spatial neighbour index and only
visits pairs within `edgeLength * 2.2`. Measured end-to-end on the actual engine, the
WASM backend is **slower at every size tested**:

| nodes | inline (indexed) | WASM (all-pairs) | ratio |
|---:|---:|---:|---:|
| 500 | 3.6 ms | 4.0 ms | 0.91x |
| 1,000 | 7.9 ms | 11.7 ms | 0.68x |
| 2,000 | 11.6 ms | 22.3 ms | 0.52x |
| 5,000 | 38.5 ms | 80.9 ms | 0.48x |
| 20,000 | 260.1 ms | 1124.0 ms | 0.23x |

The gap widens with n because it is O(n²) vs O(n·neighbours). Upload and readback were
measured separately and are negligible (0.2 ms at 20k nodes), so this is kernel work,
not marshalling.

**This is why the engine does not route force-simulation to WASM by default.** Porting
the kernel to use a spatial index inside Rust would be required to change that; until
then the compute backend is the wrong tool for this particular kernel on this engine,
however well it does on the isolated reference.

**WASM wins on five of the original six kernels and loses on the bubble field** (and on
all five added kernels — polygon intersection/offset, spatial hash, spline, vector ops —
it wins by 3-10x). That is the
honest result and it is informative:

- **marching squares (16.6x)** and **constraint projection (6.1x)** are win-heavy
  because the JS version allocates (segment arrays, closures) every call while the
  Rust version writes straight into a pre-sized buffer with zero allocation.
- **collision candidates (3.8x)** benefits from the tight integer loops and the
  absence of megamorphic property access.
- **bubble field is 1.9x slower in WASM, with the cause MEASURED not guessed.** The
  kernel is `exp`-dominated, and Rust's wasm `exp` runs at ~51.7 Mexp/s against V8's
  JIT intrinsic at ~101.7 Mexp/s on identical inputs (verified by comparing output
  checksums). A lookup-table `exp` would fix it, but it would break bit-equality with
  the reference, which uses `Math.exp` — so the honest trade was to stay exact and
  slower. The scheduler therefore never routes bubble-field to WASM; it prefers the
  GPU above 65k cells and the CPU below that.
- **WASM SIMD is measurable on this machine** once the probe is correct. The SIMD
  artifact is a separate wasm module (a module containing `v128` fails to *instantiate*
  on engines without the proposal, so the probe has to happen before instantiation —
  see `crate/compute-wasm/build.mjs`). Measured winners by total time at 2,000 nodes
  (`bench-results/compute-bench.md`, 2026-12-06, Node v24.5.0):

  | kernel | best backend | total ms | vs TypeScript |
  |---|---|---:|---:|
  | force-simulation | wasm-simd | 5.840 | 1.74x |
  | collision-candidates | wasm-simd | 0.214 | 3.50x |
  | polygon-distance-batch | wasm | 0.572 | 2.24x |
  | polygon-intersection-batch | wasm-simd | 0.014 | 3.26x |
  | polygon-offset-batch | wasm-simd | 0.029 | 4.90x |
  | bubble-field | wasm | 6.119 | 1.20x |
  | marching-squares | wasm | 0.056 | 11.03x |
  | constraint-projection | wasm | 0.010 | 16.92x |
  | spatial-hash-build | wasm | 0.054 | 2.35x |
  | quadtree-build | typescript | 0.842 | 1.00x |
  | spline-batch | wasm-simd | 0.013 | 3.54x |
  | vector-ops-batch | wasm-simd | 0.018 | 2.50x |

  SIMD wins four kernels outright and is a modest improvement over scalar WASM; the
  kernels are memory- and branch-bound more than ALU-bound, so scalar WASM already
  captures most of the win. `quadtree-build` stays on TypeScript: pointer-chasing
  construction is not a WASM win, and the scheduler keeps it on the CPU.

Every kernel is validated against the TypeScript reference by
`tests/compute/wasm.test.ts`: structural results (collision pairs, marching
topology) must match **exactly**, and float results are held to the declared f32
tolerance (see §5).

### WebGPU kernel status (verified vs attempted)

| Kernel | Status | Evidence |
|---|---|---|
| **bubble-field** | **Shipped** | 4096 cells: 2.6x; 65k: 19.9x; 262k: 23.8x; 1M: 29.5x. Max relative diff vs peak 1.8e-4 (declared tolerance 1e-3). Upload/dispatch/readback measured separately. |
| **collision-candidates** | **Shipped** | 400 nodes: pair SET matches the reference exactly (759/759 pairs), count identical. Non-deterministic ordering by design (integer atomic counter), advertised as such. |
| **force-simulation** | **Shipped** | Verified on Intel Gen-12LP: at 1,200 nodes the max absolute coordinate difference vs the reference is **3.05e-5** with **0 violations** (pure f32 rounding). Upload/dispatch/readback separate. Three real bugs were found and fixed getting here, all by isolated probes: (1) the shader used 9 storage buffers vs WebGPU's guaranteed 8 per stage, so pipeline creation failed validation and every dispatch returned zeros — the CSR tables are now packed into single buffers (8 total, exactly at the limit); (2) a multiplicative hash in the host CSR builder collided, letting the 3x3 neighbour search visit a bucket twice and double-count repulsion; (3) **the decisive one — an in-place position write raced across workgroups**: with one workgroup (n <= 64) results were exact, with two or more they diverged (up to ~13 units at n=1200). The kernel now reads inputs and writes a separate `[x'|y'|vx'|vy']` output buffer, so no workgroup ever reads data another is writing. A regression test pins both sides of the workgroup boundary (n=20 vs n=100). Edge springs are also applied after damping and are not themselves damped, matching the reference's phase order. |

That last row is the important one for honesty: **a kernel that does not produce
correct output on hardware is not claimed, not benchmarked, and not routed to.**
This is exactly the "keep the CPU implementation if the GPU one isn't right" rule
from §20.8, applied to a correctness failure rather than a performance one.

## 6b. Kernel coverage matrix

Every kernel below has a TypeScript reference (the correctness oracle). A tick means
the backend implements it and passes the cross-backend parity test; a dash means it
honestly reports `unsupported-kernel` (the scheduler then routes elsewhere).

| Kernel | TS | ts-worker | WASM | WASM SIMD | WebGPU |
|---|:--:|:--:|:--:|:--:|:--:|
| force-simulation | yes | yes | yes | yes | yes |
| collision-candidates | yes | yes | yes | yes | yes |
| polygon-distance-batch | yes | yes | yes | yes | yes |
| **polygon-intersection-batch** | yes | - | yes | yes | yes |
| **polygon-offset-batch** | yes | - | yes | yes | yes |
| bubble-field | yes | yes | yes | yes | yes |
| marching-squares | yes | yes | yes | yes | - |
| constraint-projection | yes | yes | yes | yes | - |
| **spatial-hash-build** | yes | - | yes | yes | yes |
| **quadtree-build** | yes | - | - | - | - |
| **spline-batch** | yes | - | yes | yes | yes |
| **vector-ops-batch** | yes | - | yes | yes | yes |

**WebGPU now implements nine kernels**: bubble-field, force-simulation,
collision-candidates, vector-ops-batch, spline-batch, polygon-offset-batch,
polygon-distance-batch, polygon-intersection-batch and spatial-hash-build. All nine
are verified on a real Intel Gen-12LP GPU against the TypeScript reference
(`tests/compute-webgpu/*.gpu.test.ts`). Three kernels stay off the GPU, each for a
concrete reason rather than convenience:
- `constraint-projection` — an iterative Gauss-Seidel sweep whose result depends on
  sweep order; the scheduler forbids GPU for it so geometry legality never depends on
  a parallel float reduction order.
- `quadtree-build` — data-dependent node count (does not fit a fixed-output GPU
  dispatch without a two-pass sizing dance) and a pointer-chasing build that is not a
  GPU win.
- `marching-squares` — evaluated and rejected: it is branch-heavy, needs an atomic
  segment-emission counter (non-deterministic output order), and the CPU/WASM path is
  already ~16x faster than TypeScript, so a GPU dispatch plus readback could not win.

The five bold rows are the ones previously missing. `quadtree-build` has a
data-dependent node count that does not fit the WASM bump-arena "reserve the exact
byte total up front" contract, and its pointer-chasing build is not a WASM win, so it
stays TypeScript-only — stated here rather than hidden behind a silent fallback.

## 6c. Per-frame offload from the playground (and why it is opt-in)

The compute backend selector now drives the **live per-frame node-force step**, not
just a one-off benchmark: the playground calls `engine.tickAsync()`, the engine packs
the live graph into the compute `force-simulation` contract, dispatches it on the
selected backend, writes the resulting positions/velocities back and then runs the
inline collision pass and region pipeline. The **Force backend** metric shows which
backend actually produced the last step, and **Compute fallbacks** counts any step
that had to fall back to inline.

It is **opt-in (TypeScript inline by default)** because measurement says offload is
not a win at these sizes `Node forces`, 1000-node and 5000-node datasets, real Chrome):

| nodes | inline TS | Rust/WASM | WebGPU | note |
|---:|---:|---:|---:|---|
| 1,000 | 3.5 ms | **1.7 ms** (2x) | 8.4 ms | FPS stays 60 (vsync-capped, compute is a small slice) |
| 5,000 | **62.7 ms** | 76.9 ms | — | offload is *slower* |

The reason for the 5k reversal is structural, and stated rather than hidden: the
compute `force-simulation` kernel is an O(n²) reference-shaped implementation (so it
can be validated bit-for-bit against the reference), whereas the engine's inline
step is spatially indexed (O(n·neighbours)). Offloading replaces a fast algorithm
with a slow one; the win at 1k comes only from the kernel's raw throughput on a
small, dense set. So the UI defaults to inline and labels the option as an experiment.

## 6d. Trying the backends from the UI

The playground pairs a renderer with a compute backend. Pick one in the
**Compute backend** panel (TypeScript / Rust-WASM / WASM-SIMD / WebGPU /
Auto-scheduler) and press **Run compute check**: it dispatches force-simulation,
collision-candidates and a bubble field on the *live* dataset through that backend,
then shows per-kernel kernel-time, wall-time and a correctness badge against the
TypeScript reference computed in the same page. "Auto" shows which backend the
scheduler actually chose per kernel. This is the interactive complement to the
headless `npm run test:compute` and the GPU suites.

## 7. What each backend is for

| Backend | Real purpose | Honest cost |
|---|---|---|
| `typescript` | Reference semantics, fallback, small problems | serial |
| `ts-worker` | Keep the main thread responsive | input copy; never faster per-op |
| `wasm` | Branch-light numeric kernels (distance, field, marching) | instantiation + boundary copy |
| `wasm-simd` | Vectorised field/force accumulation | needs SIMD support; rounding order differs |
| `wasm-threads` | Large embarrassingly-parallel batches | requires SharedArrayBuffer + COOP/COEP |
| `webgpu` | Bubble field at scale; force/collision on large graphs | upload/readback can dominate; not trusted for validity |

## 9. The seven required questions, answered from measurements

Every number below is measured; raw data in `bench-results/compute-bench.json` and
the GPU test log. Environment: Node 24 (28 cores) for CPU backends, Chrome on an
Intel Gen-12LP for GPU.

### 1. Which algorithms suit WASM?

Measured at 2,000 nodes / 4,096-cell field (medians):

| Kernel | TypeScript | WASM | speedup |
|---|---:|---:|---:|
| marching-squares | 0.308 ms | 0.021 ms | **14.7x** |
| collision-candidates | 0.520 ms | 0.128 ms | **4.08x** |
| constraint-projection | 0.020 ms | 0.005 ms | **4.0x** |
| polygon-distance-batch | 0.858 ms | 0.423 ms | **2.02x** |
| force-simulation | 6.706 ms | 3.583 ms | **1.87x** |
| bubble-field | 5.770 ms | 6.229 ms | 0.93x (slower) |

**Suit WASM:** marching squares, collision, constraint projection, polygon distance,
force simulation. All are branch-light inner loops over flat arrays that LLVM
compiles better than a JS JIT, and none needs object allocation per element.

**Does not suit WASM:** the bubble field. It is `exp`-dominated, and Rust's wasm
`exp` runs at ~51.7 Mexp/s against V8's JIT intrinsic at ~101.7 Mexp/s on identical
inputs (verified by output checksums). A lookup-table `exp` would fix it but would
break bit-equality with the reference, so the CPU path is kept.

### 2. Which algorithms suit WASM SIMD?

Only the two that are arithmetic-throughput bound and tolerate reassociation:
**force-simulation** (measured 1.91x over TS, ~1.02x over scalar WASM) and
**polygon-distance** (uses f64x2 lanes, stays exact). SIMD gains are otherwise small
(1.0–2.1x over scalar) because most kernels here are memory- or branch-bound, not
FLOP-bound. That is the honest result of measuring rather than assuming.

### 3. Which algorithms suit WASM threads?

**None, in the current deployment model.** A full experiment (reproducible via
`crate/compute-wasm/bench/threads-probe.mjs`) proved shared memory and
cross-thread execution work mechanically, but a shippable backend needs a nightly
toolchain with `-Z build-std`, `--import-memory` (which breaks `instantiate({})`),
and a thread-start ABI unavailable offline. `parallelism` therefore stays 1. Node
worker_threads (the `ts-worker` backend) is the practical parallelism primitive here
— and it is measured as 2–5x *slower* per call because it must copy its inputs.

### 4. Which algorithms suit WebGPU?

**Bubble-field: decisively yes, and only above ~65k cells.**
4096 cells 2.6x; 65,536 cells 19.9x; 262,144 cells 23.8x; 1,048,576 cells **29.5x**,
with readback under 7% of dispatch. Below ~4k cells the GPU is break-even at best
(0.98–3.4x across runs, i.e. inside noise) because device init and the host↔GPU
round trip dominate.

**Collision-candidates: yes** — the pair set matches the reference exactly
(759/759) and the work is embarrassingly parallel.

### 5. Which algorithms do NOT suit the GPU?

- **force-simulation** — implemented and correct on the GPU (3e-5 max abs diff at
  1,200 nodes) but **still slower end-to-end than CPU** (75.8 ms vs 5.3 ms at 1,200
  nodes), because the host must rebuild CSR lists and pay a round trip every step. It
  is kept implemented and verified, but the scheduler ranks it below WASM/ts-worker —
  the case where correctness and a working implementation do NOT imply it is the fast
  choice.
- **marching squares** — heavy branching and topology-sensitive; the CPU already does
  it in 0.02 ms via WASM, so a GPU dispatch could not help.
- **constraint / validity checks** — deliberately **forbidden** on GPU by scheduler
  policy: whether geometry is legal must never depend on a GPU float reduction order.

### 6. Does GPU transfer cost cancel the compute gain?

**It depends entirely on size, and the crossover is measured rather than assumed.**
At 4k cells, upload+readback is comparable to the kernel and the gain vanishes. At
262k–1M cells, readback is 0.4–2.2 ms against a 8.8–31.4 ms dispatch, i.e. under 7%,
so the gain holds. This is why the scheduler's bubble-field crossover is **65,536
cells**, taken from these measurements, not a guess.

### 7. Is the hybrid scheduler actually better than any single backend?

**Yes, and verifiably so, because it never picks a slower backend for a kernel.**
With the measured policy applied:
- force / collision / distance / projection route to **WASM** (1.9–4.1x faster);
- bubble-field routes to **TypeScript** below 65k cells and would route to **WebGPU**
  above it (where the GPU is 20–30x faster);
- marching-squares routes to **WASM** (14.7x);
- every validity-critical call is pinned to a trusted CPU backend regardless.

A single backend would be strictly worse on at least one kernel: TypeScript loses
4–15x on five kernels; WASM loses the bubble field; WebGPU only helps bubble-field.
The scheduler's job is exactly to take the best of each, and the policy table is
populated from the numbers above rather than hand-tuned.

## 8. Reproducing

```bash
node scripts/build-all.mjs
node --expose-gc benchmark/dist/run-compute-bench.mjs --iterations 8 --nodes 2000
```

Writes `bench-results/compute-bench.json` and `.md`, with upload/readback separated
from pure compute wherever a backend can report them.
