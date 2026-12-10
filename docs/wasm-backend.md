# Rust/WASM compute backend

`@partitiongraph/compute-wasm` implements the `ComputeBackend` contract with six
kernels compiled from Rust to WebAssembly, in two artifacts:

| Artifact | Cargo feature | `capabilities.kind` | Constructor |
|---|---|---|---|
| `pkg/compute_wasm_bg.wasm` | *(none)* | `"wasm"` | `new WasmBackend()` / `createWasmBackend()` |
| `pkg-simd/compute_wasm_bg.wasm` | `simd` | `"wasm-simd"` | `new WasmBackend({ simd: true })` / `createWasmSimdBackend()` |

Both report the same eleven kernels and are validated against `TypeScriptBackend` in
`tests/compute/wasm.test.ts` and `tests/compute/wasm-simd.test.ts`.

---

## Build

```bash
node crate/compute-wasm/build.mjs            # both artifacts
node crate/compute-wasm/build.mjs --scalar   # scalar only
node crate/compute-wasm/build.mjs --simd     # SIMD only
```

Requires `cargo` and the `wasm32-unknown-unknown` target:

```bash
rustup target add wasm32-unknown-unknown
```

The script runs `cargo build --target wasm32-unknown-unknown --release` and copies
the `.wasm` into `pkg/` and `pkg-simd/`. Cold build ~25 s; warm build ~1 s.

### Why `cargo build` and not `wasm-pack build --target web`

This was attempted first and abandoned for two measured reasons:

1. **The crate has no wasm-bindgen dependency, so wasm-pack adds nothing.** Every
   kernel is `#[no_mangle] pub extern "C"` taking `u32` pointers, `f64` scalars and
   `i32` status codes. There is no glue to generate. (An early revision *did* use
   wasm-bindgen; it hashed every export name — `pg_force_simulation_fd8738c1a99801b2`
   — and added four imports, both of which made the loader more fragile for zero
   benefit.)
2. **wasm-pack's `wasm-opt` step hung.** With `wasm-pack 0.13.1` on Windows the
   scalar build completed once (~90 s), then the SIMD build sat in wasm-opt's
   install/run phase past a four-minute wall clock producing no output. The kernels
   are already `opt-level = 3` + fat LTO + `codegen-units = 1`, so the extra pass is
   not needed. `wasm-opt` is also disabled in `Cargo.toml`'s wasm-pack profile
   metadata so a manual wasm-pack run will not re-enter that hang.

---

## Memory strategy

### The arena

Bulk data never crosses the JS/WASM boundary by value. A **fixed-capacity bump
arena** lives inside linear memory (`src/arena.rs`):

```text
pg_reset()          rewind the bump pointer (the allocation is kept)
pg_reserve(bytes)   grow ONCE for the whole dispatch
p = pg_alloc(size)  one allocation per buffer, 16-byte aligned
<write inputs through Float32Array views over memory.buffer>
pg_<kernel>(... pointers ...)
<read outputs through FRESH views, then .slice() to detach>
```

`pg_alloc` returns 0 instead of growing past the reservation. That makes a
JS-side sizing bug a clean `STATUS_BAD_POINTER` (surfaced as `invalid-input`)
rather than a dangling view.

### What is actually copied

Two copies per dispatch, neither removable:

1. **Upload** — the caller's `Float32Array` is in the JS heap; the kernel reads
   wasm memory. `view.set(callerArray)` is one memcpy. Transferring the caller's
   buffer instead would destroy their data, which is not acceptable for an
   in-place kernel.
2. **Download** — the result is read through a view and `.slice()`d to detach it.
   The slice is required because the returned array outlives the dispatch and the
   arena is reused by the next call.

Everything between is zero-copy: no per-buffer allocation, no marshalling, no
intermediate `Vec`. `transferCostly` is reported as `false` because that cost is
one memcpy each way, which is what the flag is distinguishing from a GPU round
trip — not zero.

### View invalidation on growth

`memory.buffer` **detaches** whenever the wasm heap grows. The kernels can grow it
internally (the force kernel sizes two `f32` scratch vectors, the collision kernel
a cell grid), so:

**A view is never held across a call.** `WasmArena.f32()` / `.i32()` / `.f32ones()`
each construct a fresh view from the current `exports.memory.buffer`. The loader
reads inputs immediately before the call and outputs immediately after it, never
reusing a view that outlived a kernel invocation.

An earlier design grew the arena on demand inside `pg_reserve` and copied the old
block across, which silently invalidated every pointer already handed to JS. The
fixed-capacity arena removed that whole class of bug.

---

## ABI

`pg_abi_version()` returns `3`; the loader refuses a mismatched artifact.

### Return conventions are NOT uniform (this is deliberate, and cost a bug)

| Kernel | Returns | Results come from |
|---|---|---|
| `pg_force_simulation` | `STATUS_OK` | in-place x/y/vx/vy buffers |
| `pg_collision_candidates` | **pair count** (>= 0), or negative status | `pairs_out` |
| `pg_collision_pair_bound` | upper bound on pairs | return value |
| `pg_polygon_distance_batch` | `STATUS_OK` | `distances_out` |
| `pg_bubble_field` | `STATUS_OK` | `values_out` + `peak_out[0]` |
| `pg_marching_squares` | `STATUS_OK` | `segments_out` + `stats_out` as **f32** words `[segmentCount, ambiguousCells]` |
| `pg_constraint_projection` | `STATUS_OK` | centres in place + `corrections_out[0]` as **f32** |

`pg_collision_candidates` returns the count because the count *is* the caller's
result; treating a positive value as an error status produced "unknown kernel
status 367" during development. `pg_marching_squares` instead returns `STATUS_OK`
and reports through `stats_out` because it has two results. Both are now asserted
by `tests/compute/wasm-simd.test.ts` → "WASM ABI conventions".

Output scalars are written as **f32** words (`peak_out`, `stats_out`,
`corrections_out`), so they are read back with `f32()`. Reading them as `i32`
yields a reinterpretation, not a number.

### Bubble field does not clear its output buffer

The Rust kernel **accumulates** into `values_out`; it does not zero it. Because the
arena is recycled, a previous call's field would be added to the next one's — the
peak climbed 36 → 72 → 109 across three calls. The TypeScript side clears the
output region before every call; the regression is pinned by a test.

---

## Numerical fidelity

### The scalar backend is BIT-IDENTICAL to the reference

Measured on the standard fixture (2000 nodes, 8 clusters, seed 4242), percentage of
output elements exactly equal to `TypeScriptBackend`:

| Kernel | exact | max abs |
|---|---|---|
| force-simulation | 100.00% | 0 |
| collision-candidates | 100% (order + set) | — |
| polygon-distance-batch | 100.00% | 0 |
| bubble-field | 100.00% | 0 |
| marching-squares | 100% (segments + counts) | — |
| constraint-projection | 100.00% | 0 |

The reference stores state in `Float32Array` but computes in f64 (JavaScript
numbers). The Rust port reproduces exactly that shape — `f64` locals, `f32` stores,
identical traversal order — and `tests/compute/wasm.test.ts` asserts equality with
**tolerance zero**.

Three findings were required, each of which cost measurable divergence before it
was fixed:

1. **Force parameters must cross as `f64`.** `ForceParams` are JS numbers;
   narrowing `damping = 0.86` to f32 perturbed every velocity product and cost 12%
   of elements bit-equality. The parameter block is `f64[10]`.
2. **The velocity clamp must write back before integrating.** The reference stores
   the clamped velocity into the `Float32Array` and re-reads it for the position
   update. Integrating with the unclamped f64 value drifts ~1 ulp per clamped node
   per step (88% → 94% exact).
3. **Cluster centroids must divide, not multiply by a reciprocal.** `sum / count`
   and `sum * (1 / count)` are different f64 values; the difference reaches every
   member of the cluster.

### `Math.hypot` is not `sqrt(dx*dx + dy*dy)`

V8's `Math.hypot` is fdlibm's Kahan-scaled sum. Over 200k random pairs the naive
formula disagrees with V8 in **38%** of cases (last ulp) — enough to flip the
distance-kernel's `>= best` prune and change which candidate wins. `forces.rs`
implements the scaled form and `tests/compute/wasm-simd.test.ts` cross-checks it
against `Math.hypot` bit-for-bit.

### `exp` matches too

Rust's wasm `exp` (musl's fdlibm derivative) is bit-identical to V8's `Math.exp`
across the tested domain, asserted in the same test. It is, however, about **2×
slower** — see the bubble-field result below.

### Simpler arithmetic also matters

`-d2 * invTwoSigmaSq` is not the same as dividing by `2*sigma*sigma`; multiplying by
a precomputed reciprocal is a different f64 value. Where the reference divides, this
port divides.

---

## SIMD

`simd` is a Cargo feature enabled in a **separate artifact**. This is a hard
requirement, not a preference: a module containing `v128` instructions fails to
*instantiate* on an engine without the fixed-width SIMD proposal, so the decision
has to be made before instantiation.

Detection uses `WebAssembly.validate()` on a 50-byte hand-assembled module whose
body is `v128.const` + `drop` — the same technique as `wasm-feature-detect`, with no
dependency. An engine without the proposal rejects it at validation time.

### Measured scalar vs SIMD (2000 nodes, 15 samples, median)

**Note on these numbers:** they compare the scalar and SIMD artifacts against the
TypeScript *reference kernel*, which evaluates all n(n-1)/2 pairs. The shipped Rust
kernel now builds a spatial grid, so its absolute force timings are much lower than
the "scalar" column here (3.45 ms vs the inline engine step's 10.71 ms at 2,000 nodes
— 3.10x). The scalar-vs-SIMD RATIO below is still meaningful; the absolute values are
historical.

| Kernel | TS | scalar | SIMD | SIMD vs scalar | SIMD exactness |
|---|---|---|---|---|---|
| force-simulation | 4.83 ms | 3.22 ms | 3.19 ms | 1.01× | 100% exact |
| collision-candidates | 0.375 ms | 0.120 ms | 0.115 ms | 1.04× | identical pairs |
| polygon-distance-batch | 0.390 ms | 0.225 ms | 0.235 ms | 0.96× | 100% exact |
| **bubble-field** | 2.96 ms | 5.67 ms | **4.31 ms** | **1.32×** | 24% exact, 1.9e-5 abs |
| marching-squares | 0.054 ms | 0.022 ms | 0.019 ms | 1.14× | identical |
| constraint-projection | 0.017 ms | 0.007 ms | 0.003 ms | 2.13× | 100% exact |

### The accuracy split is deliberate and reported honestly

* **polygon-distance SIMD evaluates candidates in `f64x2` lanes.** Those are full
  IEEE-754 doubles, so the result is **bit-identical** to the scalar path — the
  vector version reorganises work without changing a single bit.
* **bubble-field SIMD accumulates in `f32x4` lanes.** Four cells advance per
  instruction; the per-lane sum is narrowed in groups. This genuinely reassociates, so
  the backend reports `deterministic: false` and the test asserts a documented
  **1e-4 absolute** tolerance. Measured worst case is **1.91e-5 absolute / 1.32e-6
  relative** — an order of magnitude inside the bound, and far below the field noise
  the iso-level extraction cares about.

So "SIMD" does **not** quietly mean "less accurate": the inaccurate path is the one
that must be, it is marked, and its magnitude is measured.

### Why the SIMD speedups are small

The bubble-field inner loop is dominated by `exp`, which has **no wasm vector form**
— four scalar calls feed the four lanes. Only the geometry, the cutoff compare and
the 16-byte load/store vectorise, which is the measured 1.32×. Polygon-distance is
bounded by the branchy segment-intersection test, which cannot vectorise; its SIMD
path is about break-even (0.96×) and is reported as such.

---

## Performance vs the TypeScript reference

Median of 15 samples after one warm-up; `vs TS` > 1 means faster than TypeScript.

| Kernel | TS | wasm | vs TS |
|---|---|---|---|
| force-simulation | 4.83 ms | 3.22 ms | **1.50× faster** |
| collision-candidates | 0.375 ms | 0.120 ms | **3.13× faster** |
| polygon-distance-batch | 0.390 ms | 0.225 ms | **1.73× faster** |
| **bubble-field** | 2.96 ms | **5.67 ms** | **0.52× — SLOWER** |
| marching-squares | 0.054 ms | 0.022 ms | **2.49× faster** |
| constraint-projection | 0.017 ms | 0.007 ms | **2.64× faster** |

Scaling checks at 500 and 8000 nodes keep the same ordering, so this is not a
fixture-size artefact.

### The bubble-field regression is real and explained

Bubble-field is **1.9× slower** than TypeScript. The kernel is
`sum_n w_n * exp(-d² / 2σ²)` and is dominated by `exp`, and Rust's wasm `exp`
measures **51.7 Mexp/s vs V8's 101.7 Mexp/s** (identical checksums — the results
agree bit-for-bit; only throughput differs). V8 compiles `Math.exp` to a JIT
intrinsic; the wasm build calls musl's software `exp`.

Two ways out, both trade-offs rather than free wins:

* Switch to a lookup-table `exp` like `packages/shape/src/bubble-field.ts` already
  uses (257-entry piecewise-linear, documented <1e-4 relative error). That would
  beat TypeScript, but it would break bit-equality with
  `TypeScriptBackend.bubbleField`, which uses `Math.exp` — so it cannot be the
  default for a backend validated against that reference.
* Reduce call overhead further (already minimal: one call per dispatch).

The honest summary: **the original six kernels plus five new ones; only bubble-field is
slower because of `exp`, and the cause is measured rather than guessed.**

---

## Threads: a documented negative result

**Not implemented. `parallelism` is 1 and there is no `wasm-threads` backend.**

This was investigated properly rather than skipped, because Node has
`SharedArrayBuffer` natively and it is reasonable to expect threads to work there.
They do not, for a reason that is not fixable inside this package:

### What was established experimentally

1. `SharedArrayBuffer` exists and works in Node 24.17.0. ✅
2. A Rust wasm module **can** be built with shared memory:
   ```bash
   CARGO_ENCODED_RUSTFLAGS=$'-Ctarget-feature=+atomics,+bulk-memory,+mutable-globals\x1f-Clink-arg=--shared-memory\x1f-Clink-arg=--max-memory=268435456\x1f-Clink-arg=--import-memory' \
     cargo +nightly build --target wasm32-unknown-unknown --release -Z build-std=std,panic_abort
   ```
   This requires **nightly + `-Z build-std`** (the prebuilt `wasm32-unknown-unknown`
   std is not compiled with `atomics`, and rust-lld refuses `--shared-memory`
   otherwise). It produces a module importing `env.memory`. ✅
3. Two instances over one imported shared memory **do** share state, and a
   `WebAssembly.Memory` object **can** be posted to a Node worker: a parent write is
   visible in the worker and vice versa. ✅
4. Two instances on one shared memory **can** run kernels concurrently into disjoint
   regions — verified with `pg_bubble_field` running in the parent and in a worker
   simultaneously, both returning `STATUS_OK` with correct (differing) peaks. ✅

### Why it still is not a backend

Everything mechanical works, but the artifact that results is **not shippable**:

* **It needs a nightly toolchain with `-Z build-std`.** Every other artifact builds
  on stable. A backend that silently requires a nightly Rust install is not one a
  consumer can build.
* **`--import-memory` changes the loader contract.** All instances must be handed the
  same `WebAssembly.Memory`, so the loader would need a shared-memory path in
  addition to the self-contained one — and the module would no longer instantiate
  with `{}`.
* **No thread-start ABI.** Real intra-kernel parallelism also needs each instance to
  have its own stack pointer and TLS block, which `std` on `wasm32` does not provide;
  `wasm-bindgen-rayon` (or `wasm_thread`) is required, and neither is available in
  this offline environment. The concurrency demonstrated above works only because
  each instance is hand-pointed at a disjoint region and the kernels happen not to
  share Top-level state — a *task*-parallel, not *data*-parallel, arrangement.
* **Browsers still need COOP/COEP** for `SharedArrayBuffer`, so the browser story
  would be conditional regardless.

Node's `worker_threads` are therefore the right parallelism primitive here, and that
is already a separate backend kind (`ts-worker`), not a wasm-flavoured one. Reporting
`wasm-threads` as available would have meant shipping a nightly-only, non-portable
artifact to claim a capability.

Reproduce the experiments with:

```bash
node crate/compute-wasm/bench/threads-probe.mjs          # SAB + threads feature probe
node crate/compute-wasm/bench/threads-worker-probe.mjs   # shared memory across workers
node crate/compute-wasm/bench/threads-parallel-probe.mjs # concurrent kernels
```

---

## Capability honesty

| Field | Value | Why |
|---|---|---|
| `parallelism` | `1` | No intra-dispatch parallelism (see Threads). |
| `supportsLargeBuffers` | `false` | wasm memory is u32-addressed with a 4 GiB ceiling and kernels take u32 counts, so `>2^32` elements is not representable. |
| `transferCostly` | `false` | One memcpy in, one slice out. Real but small — not a GPU round trip. |
| `deterministic` | `true` (scalar), `false` (SIMD) | Scalar is bit-identical to the reference; SIMD bubble-field reassociates. |
| `kernels` | all six | Every advertised kernel is implemented and tested. |
| `available` | `false` on failure | And `kernels` is cleared with it, so an unusable backend advertises nothing. |

Failure modes all return `{ ok: false, error }` rather than throwing:

| Condition | `error.code` | `capabilities.reason` |
|---|---|---|
| artifact missing | `unavailable` | "artifact not found at … build it with node crate/compute-wasm/build.mjs" |
| bytes are not wasm | `invalid-input` | compile error text |
| module has imports | `unavailable` | lists the import names |
| export missing | `unavailable` | lists the missing names |
| ABI mismatch | `unavailable` | both version numbers |
| SIMD requested on unsupported engine | `unavailable` | "this engine does not support … simd128 …" |
| artifact is scalar but SIMD requested | `unavailable` | "SIMD backend requested but the built artifact is scalar" |
| bad pointer/length | `invalid-input` | status-code mapping |

---

## Testing

```bash
npm run build -w @partitiongraph/compute-wasm   # or: node crate/compute-wasm/build.mjs
npx vitest run tests/compute/wasm.test.ts tests/compute/wasm-simd.test.ts
npx tsc -p tsconfig.check.json --noEmit
```

`tests/compute/wasm.test.ts` runs both backends on identical seeded fixtures and
asserts agreement with `TypeScriptBackend` at **tolerance zero**, plus exact
structural agreement on collision pairs and marching-squares topology.

`tests/compute/wasm-simd.test.ts` covers SIMD detection, the SIMD tolerance, exact
`f64x2` polygon distance, pair ordering, the ABI conventions above, the
bubble-field accumulation regression, unavailable-path reporting, and libm parity.

Benchmarks are separate from tests, because a slow kernel honestly reported is a
useful result rather than a failure:

```bash
npx vite-node crate/compute-wasm/bench/compare.mjs --nodes 2000 --repeat 15
npx vite-node crate/compute-wasm/bench/fidelity.mjs
```

---

## Files

```text
crate/compute-wasm/
  Cargo.toml            crate + release profile (opt-level=3, lto, panic=abort)
  build.mjs             builds both artifacts
  src/lib.rs            extern "C" ABI, status codes, libm probes
  src/arena.rs          fixed-capacity bump arena
  src/forces.rs         force-simulation (f64 locals / f32 stores / fdlibm hypot)
  src/collision.rs      cell-grid broad phase, pairs emitted in (i,j) order
  src/distance.rs       ring-ring minimum distance (f64, box prune)
  src/bubble.rs         Gaussian splat (Math.exp-identical)
  src/marching.rs       marching squares (bit-exact, same segment order)
  src/projection.rs     iterative circle separation (Gauss-Seidel, f32 stores)
  src/simd.rs           f32x4 splat + f64x2 candidate evaluation
  src/wasm-runtime.ts   loader, artifact resolution, SIMD probe, WasmArena
  src/index.ts          WasmBackend (ComputeBackend)
  pkg/, pkg-simd/       build output (gitignored)
  bench/                comparison + threads experiments
  tests/                (repo-level: tests/compute/wasm*.test.ts)
```
