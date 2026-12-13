import { describe, expect, it } from "vitest";
import { TypeScriptBackend, checkAgainstReference, formatReports, makeFixtures } from "@partitiongraph/compute";
import { createWasmSimdBackend } from "@partitiongraph/compute-wasm";

/**
 * WASM backend correctness against the TypeScript reference.
 *
 * There is exactly one WASM artifact (SIMD), so this file covers it directly. The
 * TypeScript reference stores state in `Float32Array` but performs intermediate
 * computations in float64. The Rust port reproduces that shape for every kernel
 * except the bubble-field SIMD splat, which accumulates in f32x4 lanes and therefore
 * reassociates: that kernel is checked against a declared 1e-4 tolerance, the rest
 * are exact.
 *
 * Structural results (collision pairs, marching topology, polygon-distance pairs)
 * are not accumulation-order sensitive and must match exactly regardless.
 */

/** Declared tolerance for the one kernel that reassociates (bubble-field). */
const SIMD_TOLERANCE = 1e-4;

describe("WASM SIMD backend vs TypeScript reference", () => {
  it("loads the built artifact and advertises all kernels", async () => {
    const backend = createWasmSimdBackend();
    const res = await backend.init();
    expect(res.ok, res.ok ? "" : `WASM backend unavailable: ${res.error.message}`).toBe(true);
    // 11 kernels: the original six plus polygon-intersection/offset, spatial-hash,
    // spline and vector-ops. quadtree-build is TypeScript-only (data-dependent node
    // count does not fit the bump arena), so it is absent here by design.
    expect(backend.capabilities.kernels).toHaveLength(11);
    expect(backend.capabilities.kind).toBe("wasm-simd");
    // The SIMD bubble-field kernel reassociates, so the backend reports honestly.
    expect(backend.capabilities.deterministic).toBe(false);
    await backend.dispose();
  });

  it("matches the reference within the declared tolerance on every kernel", async () => {
    const reference = new TypeScriptBackend();
    const candidate = createWasmSimdBackend();
    const init = await candidate.init();
    expect(init.ok, init.ok ? "" : init.error.message).toBe(true);

    const reports = await checkAgainstReference(reference, candidate, {
      tolerance: SIMD_TOLERANCE,
      seed: 4242,
      nodeCount: 400,
      clusters: 6,
    });
    expect(reports.length).toBeGreaterThanOrEqual(6);
    for (const r of reports) {
      expect(r.passed, "\n" + formatReports([r])).toBe(true);
    }
    await candidate.dispose();
  });

  it("agrees EXACTLY on structural results (collision pairs)", async () => {
    // Pair existence is not subject to accumulation order, only the float comparison
    // inside the kernel, so this must match exactly.
    const reference = new TypeScriptBackend();
    const candidate = createWasmSimdBackend();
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
    const candidate = createWasmSimdBackend();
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
    const backend = createWasmSimdBackend();
    await backend.init();
    const fixtures = makeFixtures(5, 200, 3);
    const a = await backend.bubbleField(fixtures.bubble);
    const b = await backend.bubbleField(fixtures.bubble);
    expect(a.ok && b.ok).toBe(true);
    if (a.ok && b.ok) expect(Array.from(a.value.values)).toEqual(Array.from(b.value.values));
    await backend.dispose();
  });

  it("reports transfer cost separately from kernel time", async () => {
    const backend = createWasmSimdBackend();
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
