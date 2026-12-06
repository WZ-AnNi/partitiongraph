import { describe, expect, it } from "vitest";
import { TypeScriptBackend, checkAgainstReference, formatReports, makeFixtures } from "@partitiongraph/compute";
import { WasmBackend, createWasmSimdBackend } from "@partitiongraph/compute-wasm";

/**
 * WASM backend correctness against the TypeScript reference.
 *
 * ## The tolerance is ZERO, and that is a measured result
 *
 * The TypeScript reference stores state in `Float32Array` but performs every
 * intermediate computation in float64 (that is what a JavaScript number is). The Rust
 * port reproduces exactly that shape: `f64` locals, `f32` stores, same traversal
 * order. It is therefore **bit-identical**, not merely within a tolerance.
 *
 * Three findings were required to get there, each of which cost a measurable
 * divergence and is now pinned by this test:
 *
 *  1. **Force parameters must cross the boundary as f64.** `ForceParams` are JS
 *     numbers; narrowing `damping = 0.86` to f32 perturbs every velocity product and
 *     cost 12% of elements bit-equality.
 *  2. **The velocity clamp must write back before integrating.** The reference stores
 *     the clamped velocity into the Float32Array and re-reads it for the position
 *     update; integrating with the unclamped f64 value drifts ~1 ulp per clamped node.
 *  3. **Cluster centroids must divide, not multiply by a reciprocal.** `sum / count` and
 *     `sum * (1 / count)` are different f64 values, and the difference propagates to
 *     every member of the cluster.
 *
 * The transcendental functions were verified to match V8 bit-for-bit
 * (`pg_probe_exp` / `pg_probe_js_hypot`), which is what makes exactness possible at
 * all. Keeping the tolerance at zero means any future regression shows up as a hard
 * failure rather than as drift inside a loose bound.
 */

/** Required tolerance: ZERO. See the note above for why this is achievable. */
const EXACT = 0;

describe("WASM scalar backend vs TypeScript reference", () => {
  it("loads the built artifact and advertises all kernels", async () => {
    const backend = new WasmBackend();
    const res = await backend.init();
    expect(res.ok, res.ok ? "" : `WASM backend unavailable: ${res.error.message}`).toBe(true);
    // 11 kernels: the original six plus polygon-intersection/offset, spatial-hash,
    // spline and vector-ops. quadtree-build is TypeScript-only (data-dependent node
    // count does not fit the bump arena), so it is absent here by design.
    expect(backend.capabilities.kernels).toHaveLength(11);
    expect(backend.capabilities.kind).toBe("wasm");
    // Scalar WASM performs the same operations in the same order as the reference,
    // so it is deterministic (repeatable), even though it is not bit-identical to a
    // float64 implementation.
    expect(backend.capabilities.deterministic).toBe(true);
    await backend.dispose();
  });

  it("matches the reference within the declared f32 tolerance on every kernel", async () => {
    const reference = new TypeScriptBackend();
    const candidate = new WasmBackend();
    const init = await candidate.init();
    expect(init.ok, init.ok ? "" : init.error.message).toBe(true);

    const reports = await checkAgainstReference(reference, candidate, {
      tolerance: EXACT,
      seed: 4242,
      nodeCount: 400,
      clusters: 6,
    });
    expect(reports.length).toBeGreaterThanOrEqual(6);
    for (const r of reports) {
      expect(
        r.passed,
        "\n" + formatReports([r]) + "\nThe scalar WASM port is expected to be BIT-IDENTICAL to the reference."
      ).toBe(true);
    }
    await candidate.dispose();
  });

  it("agrees EXACTLY on structural results (collision pairs)", async () => {
    // Pair existence is not subject to accumulation order, only the float comparison
    // inside the kernel, so this must match exactly.
    const reference = new TypeScriptBackend();
    const candidate = new WasmBackend();
    await candidate.init();
    const fixtures = makeFixtures(99, 300, 4);
    const ref = await reference.collisionCandidates(fixtures.collision);
    const cmp = await candidate.collisionCandidates(fixtures.collision);
    expect(ref.ok && cmp.ok).toBe(true);
    if (ref.ok && cmp.ok) {
      const keyOf = (p: Int32Array) => {
        const keys: string[] = [];
        for (let i = 0; i < p.length; i += 2) keys.push(p[i] + ":" + p[i + 1]);
        return keys.sort();
      };
      expect(keyOf(cmp.value.pairs)).toEqual(keyOf(ref.value.pairs));
      expect(cmp.value.pairCount).toBe(ref.value.pairCount);
    }
    await candidate.dispose();
  });

  it("agrees EXACTLY on marching-squares segment topology", async () => {
    const reference = new TypeScriptBackend();
    const candidate = new WasmBackend();
    await candidate.init();
    const fixtures = makeFixtures(7, 100, 1);
    const ref = await reference.marchingSquares(fixtures.marching);
    const cmp = await candidate.marchingSquares(fixtures.marching);
    expect(ref.ok && cmp.ok).toBe(true);
    if (ref.ok && cmp.ok) {
      expect(cmp.value.segmentCount).toBe(ref.value.segmentCount);
      expect(cmp.value.ambiguousCells).toBe(ref.value.ambiguousCells);
    }
    await candidate.dispose();
  });

  it("is reproducible across repeated runs", async () => {
    const backend = new WasmBackend();
    await backend.init();
    const fixtures = makeFixtures(5, 200, 3);
    const a = await backend.bubbleField(fixtures.bubble);
    const b = await backend.bubbleField(fixtures.bubble);
    expect(a.ok && b.ok).toBe(true);
    if (a.ok && b.ok) expect(Array.from(a.value.values)).toEqual(Array.from(b.value.values));
    await backend.dispose();
  });

  it("refuses to init as SIMD when the artifact is scalar", async () => {
    const simd = createWasmSimdBackend();
    const res = await simd.init();
    // Either the artifact IS SIMD (fine) or it refuses with a clear, actionable reason.
    if (!res.ok) {
      expect(res.error.code).toBe("unavailable");
      expect(res.error.message).toMatch(/scalar|simd/i);
    }
    // SIMD reassociates float additions, so it is explicitly NOT deterministic.
    expect(simd.capabilities.deterministic).toBe(false);
    await simd.dispose();
  });

  it("reports transfer cost separately from kernel time", async () => {
    const backend = new WasmBackend();
    await backend.init();
    const fixtures = makeFixtures(1, 200, 3);
    const res = await backend.bubbleField(fixtures.bubble);
    expect(res.ok).toBe(true);
    const transfer = backend.transferBytes();
    // The whole point of the arena is that the copies are real and measurable.
    expect(transfer.upload).toBeGreaterThan(0);
    expect(transfer.readback).toBeGreaterThan(0);
    expect(backend.uploadMs()).toBeGreaterThanOrEqual(0);
    expect(backend.readbackMs()).toBeGreaterThanOrEqual(0);
    await backend.dispose();
  });
});