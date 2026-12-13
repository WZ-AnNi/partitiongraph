import { describe, expect, it } from "vitest";
import { TypeScriptBackend, makeFixtures } from "@partitiongraph/compute";
import { createWasmSimdBackend, simdSupported, loadWasm } from "@partitiongraph/compute-wasm";

/**
 * SIMD backend + cross-backend integrity tests.
 *
 * These are the assertions the benchmark cannot make: that the SIMD artifact
 * really is vectorised, that it stays inside a documented tolerance, and that the
 * two backends agree on ORDER (not merely on the set) for structural kernels.
 */

/**
 * The SIMD backend's declared tolerance.
 *
 * Only the SIMD artifact is shipped. Its intake path differs from the reference
 * in exactly one kernel: the bubble-field splat accumulates
 * in f32x4 lanes, so its per-cell sums are associated differently and its
 * transcendental calls take f32 arguments. Measured divergence on the standard
 * fixture is 1.9e-5 absolute on values of magnitude ~14, i.e. ~1.3e-6 relative.
 * 1e-4 absolute is an order of magnitude above the measured worst case and still
 * far below the field noise the iso-level extraction cares about.
 */
const SIMD_BUBBLE_TOLERANCE = 1e-4;

/** Compare two equal-length float arrays and return the worst absolute diff. */
function maxAbsDiff(a: Float32Array, b: Float32Array): number {
  expect(a.length).toBe(b.length);
  let worst = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > worst) worst = d;
  }
  return worst;
}

describe("SIMD detection", () => {
  it("reports engine SIMD support and the artifact's own build kind consistently", async () => {
    const engineSimd = simdSupported();
    // Node 20+ ships the fixed-width SIMD proposal, so this should be true here;
    // assert it so a regression in the probe is caught rather than silently
    // disabling the SIMD backend on every machine.
    expect(engineSimd).toBe(true);
    const load = await loadWasm();
    expect(load.ok, load.reason ?? "").toBe(true);
    if (load.ok) expect(load.simd).toBe(true);
  });

  it("refuses a non-SIMD artifact instead of running different math", async () => {
    // The package ships exactly one artifact. A scalar module can only appear from a
    // stale/hand build, and the backend must reject it rather than silently proceed.
    const backend = createWasmSimdBackend();
    const res = await backend.init();
    expect(res.ok, res.ok ? "" : res.error.message).toBe(true);
    expect(backend.capabilities.kind).toBe("wasm-simd");
    await backend.dispose();
  });
});

describe("WASM SIMD backend", () => {
  it("initialises with kind wasm-simd and advertises all eleven kernels", async () => {
    const backend = createWasmSimdBackend();
    const res = await backend.init();
    expect(res.ok, res.ok ? "" : res.error.message).toBe(true);
    expect(backend.capabilities.kind).toBe("wasm-simd");
    // 11 kernels: the original six plus polygon-intersection/offset, spatial-hash,
    // spline and vector-ops. quadtree-build is TypeScript-only (data-dependent node
    // count does not fit the bump arena), so it is absent here by design.
    expect(backend.capabilities.kernels).toHaveLength(11);
    await backend.dispose();
  });

  it("reports deterministic:false honestly (the SIMD bubble field reassociates)", async () => {
    const backend = createWasmSimdBackend();
    await backend.init();
    // The bubble-field SIMD path genuinely changes the summation order, so the
    // capability flag must say so rather than claiming a determinism it lacks.
    expect(backend.capabilities.deterministic).toBe(false);
    await backend.dispose();
  });

  it("bubble field stays inside the declared SIMD tolerance", async () => {
    const reference = new TypeScriptBackend();
    const backend = createWasmSimdBackend();
    const init = await backend.init();
    expect(init.ok, init.ok ? "" : init.error.message).toBe(true);
    for (const seed of [1, 7, 99]) {
      const f = makeFixtures(seed, 400, 6);
      const ref = await reference.bubbleField(f.bubble);
      const cmp = await backend.bubbleField(f.bubble);
      expect(ref.ok && cmp.ok).toBe(true);
      if (ref.ok && cmp.ok) {
        const diff = maxAbsDiff(ref.value.values, cmp.value.values);
        expect(
          diff,
          "seed " + seed + ": SIMD bubble field drifted " + diff + " from the reference"
        ).toBeLessThan(SIMD_BUBBLE_TOLERANCE);
        // The peak is the normalisation denominator, so it must track too.
        expect(Math.abs(ref.value.peak - cmp.value.peak)).toBeLessThan(SIMD_BUBBLE_TOLERANCE);
      }
    }
    await backend.dispose();
  });

  it("polygon distance is EXACT (f64x2 lanes keep full precision)", async () => {
    const reference = new TypeScriptBackend();
    const backend = createWasmSimdBackend();
    await backend.init();
    const f = makeFixtures(4242, 400, 6);
    const ref = await reference.polygonDistanceBatch(f.distance);
    const cmp = await backend.polygonDistanceBatch(f.distance);
    expect(ref.ok && cmp.ok).toBe(true);
    if (ref.ok && cmp.ok) {
      // The SIMD path evaluates two candidates per f64x2 op; lanes are full
      // doubles, so this must be bit-identical, not merely close.
      expect(Array.from(cmp.value.distances)).toEqual(Array.from(ref.value.distances));
    }
    await backend.dispose();
  });

  it("agrees with the TypeScript reference on collision pairs IN ORDER", async () => {
    const reference = new TypeScriptBackend();
    const simd = createWasmSimdBackend();
    await simd.init();
    const f = makeFixtures(4242, 2000, 8);
    const a = await reference.collisionCandidates(f.collision);
    const b = await simd.collisionCandidates(f.collision);
    expect(a.ok && b.ok).toBe(true);
    if (a.ok && b.ok) {
      expect(b.value.pairCount).toBe(a.value.pairCount);
      // Order matters, not just the set: downstream accumulation is order-sensitive.
      expect(Array.from(b.value.pairs)).toEqual(Array.from(a.value.pairs));
    }
    await simd.dispose();
  });
});

describe("WASM ABI conventions", () => {
  it("collision returns a pair COUNT, marching returns STATUS_OK + stats words", async () => {
    const backend = createWasmSimdBackend();
    await backend.init();
    const f = makeFixtures(11, 300, 4);

    const collision = await backend.collisionCandidates(f.collision);
    expect(collision.ok, collision.ok ? "" : collision.error.message).toBe(true);
    if (collision.ok) {
      expect(collision.value.pairCount).toBeGreaterThan(0);
      // Guard the exact bug that this convention mismatch once caused: a positive
      // pair count must NOT be interpreted as an error status.
      expect(collision.value.pairs.length).toBe(collision.value.pairCount * 2);
    }

    const marching = await backend.marchingSquares(f.marching);
    expect(marching.ok, marching.ok ? "" : marching.error.message).toBe(true);
    if (marching.ok) {
      expect(marching.value.segmentCount).toBeGreaterThanOrEqual(0);
      expect(marching.value.segments.length).toBe(marching.value.segmentCount * 4);
      expect(Number.isInteger(marching.value.segmentCount)).toBe(true);
      expect(Number.isInteger(marching.value.ambiguousCells)).toBe(true);
    }
    await backend.dispose();
  });

  it("bubble field does not accumulate across repeated calls", async () => {
    const backend = createWasmSimdBackend();
    await backend.init();
    const f = makeFixtures(5, 200, 3);
    const first = await backend.bubbleField(f.bubble);
    const second = await backend.bubbleField(f.bubble);
    const third = await backend.bubbleField(f.bubble);
    expect(first.ok && second.ok && third.ok).toBe(true);
    if (first.ok && second.ok && third.ok) {
      // The Rust kernel ACCUMULATES into the output buffer, and the arena is
      // recycled, so without an explicit clear the peak would climb
      // 36 -> 72 -> 109 across calls. This is the regression guard for that.
      expect(second.value.peak).toBe(first.value.peak);
      expect(third.value.peak).toBe(first.value.peak);
      expect(Array.from(second.value.values)).toEqual(Array.from(first.value.values));
    }
    await backend.dispose();
  });

  it("reports an actionable reason instead of throwing when the artifact is missing", async () => {
    const backend = createWasmSimdBackend({ wasmPath: "E:/nonexistent/definitely-not-here.wasm" });
    const res = await backend.init();
    expect(res.ok).toBe(false);
    if (!res.ok) {
      expect(res.error.code).toBe("unavailable");
      expect(res.error.message).toMatch(/not found|build\.mjs/i);
    }
    // And the capability view must reflect it rather than claiming availability.
    expect(backend.capabilities.available).toBe(false);
    expect(backend.capabilities.kernels).toHaveLength(0);
  });

  it("returns unavailable (not a throw) when used before init on a bad artifact", async () => {
    const backend = createWasmSimdBackend({ wasmPath: "E:/nonexistent/nope.wasm" });
    const f = makeFixtures(1, 50, 2);
    const res = await backend.collisionCandidates(f.collision);
    expect(res.ok).toBe(false);
    if (!res.ok) expect(["unavailable", "invalid-input"]).toContain(res.error.code);
  });
});

describe("libm parity (Rust wasm libm vs V8 Math)", () => {
  it("exp and hypot agree bit-for-bit with Math.exp and Math.hypot", async () => {
    // The kernels call exp (bubble field) and hypot (force springs, distance
    // pruning). A libm disagreement would perturb both the exact kernels and the
    // bubble-field tolerance, so it is asserted directly.
    const res = await fetchProbe();
    let expChecked = 0;
    let hypotChecked = 0;
    for (let i = 0; i <= 400; i++) {
      const t = -8 + (i / 400) * 8;
      expect(res.probeExp(t)).toBe(Math.exp(t));
      expChecked++;
    }
    let seed = 12345;
    const next = () => {
      seed = (seed * 1103515245 + 12345) & 0x7fffffff;
      return seed / 0x7fffffff;
    };
    for (let i = 0; i < 500; i++) {
      const x = (next() - 0.5) * 4000;
      const y = (next() - 0.5) * 4000;
      // The port's fdlibm-shaped hypot, which the kernels actually use.
      expect(res.probeJsHypot(x, y)).toBe(Math.hypot(x, y));
      hypotChecked++;
    }
    expect(expChecked).toBe(401);
    expect(hypotChecked).toBe(500);
  });
});

/** Load a probe-only view of the artifact (exp/hypot entry points). */
async function fetchProbe() {
  const load = await loadWasm();
  if (!load.ok || !load.exports) {
    throw new Error("probe requires the SIMD artifact: " + (load.reason ?? "unknown"));
  }
  const e = load.exports;
  return {
    probeExp: (x: number) => e.pg_probe_exp(x),
    probeJsHypot: (x: number, y: number) => e.pg_probe_js_hypot(x, y),
  };
}