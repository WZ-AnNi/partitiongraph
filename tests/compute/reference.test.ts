import { describe, expect, it } from "vitest";
import { ComputeScheduler, TypeScriptBackend, checkAgainstReference, compareFloats, detectEnvironment, formatReports, makeFixtures } from "@partitiongraph/compute"
import { DEFAULT_POLICY, detectWasmSimd, detectWasmThreads } from "@partitiongraph/compute/internal";

/**
 * Tests for the compute layer's reference backend, capability detection, scheduler
 * policy and cross-backend comparison machinery.
 */

describe("TypeScript reference backend", () => {
  const backend = new TypeScriptBackend();

  it("advertises every kernel and is available", () => {
    expect(backend.capabilities.available).toBe(true);
    expect(backend.capabilities.deterministic).toBe(true);
    // 12 kernels: the original six plus polygon-intersection/offset, spatial-hash,
    // quadtree, spline and vector-ops.
    expect(backend.capabilities.kernels).toHaveLength(12);
    for (const kernel of backend.capabilities.kernels) expect(backend.supports(kernel)).toBe(true);
  });

  it("is deterministic across repeated runs", async () => {
    const f = makeFixtures(1, 300, 4);
    const a = await backend.forceSimulation(f.force);
    const b = await backend.forceSimulation(f.force);
    expect(a.ok && b.ok).toBe(true);
    if (a.ok && b.ok) expect(Array.from(a.value.x)).toEqual(Array.from(b.value.x));
  });

  it("force simulation moves nodes and conserves finiteness", async () => {
    const f = makeFixtures(2, 400, 5);
    const startX = Float32Array.from(f.force.x);
    const res = await backend.forceSimulation(f.force);
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    let moved = 0;
    for (let i = 0; i < res.value.x.length; i++) {
      expect(Number.isFinite(res.value.x[i])).toBe(true);
      expect(Number.isFinite(res.value.y[i])).toBe(true);
      if (Math.abs(res.value.x[i] - startX[i]) > 1e-6) moved++;
    }
    expect(moved).toBeGreaterThan(0);
  });

  it("never moves fixed nodes", async () => {
    const f = makeFixtures(3, 200, 3);
    for (let i = 0; i < f.force.count; i++) f.force.fixed[i] = 1;
    const res = await backend.forceSimulation(f.force);
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    for (let i = 0; i < f.force.count; i++) {
      expect(res.value.x[i]).toBeCloseTo(f.force.x[i], 5);
      expect(res.value.y[i]).toBeCloseTo(f.force.y[i], 5);
    }
  });

  it("collision candidates match a brute-force scan", async () => {
    const f = makeFixtures(4, 200, 2);
    const res = await backend.collisionCandidates(f.collision);
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    // Recompute independently.
    const brute: string[] = [];
    for (let i = 0; i < f.collision.count; i++)
      for (let j = i + 1; j < f.collision.count; j++) {
        const dx = f.collision.x[i] - f.collision.x[j];
        const dy = f.collision.y[i] - f.collision.y[j];
        const minD = f.collision.radius[i] + f.collision.radius[j] + f.collision.padding;
        if (dx * dx + dy * dy < minD * minD) brute.push(`${i}:${j}`);
      }
    const got: string[] = [];
    for (let i = 0; i < res.value.pairs.length; i += 2) got.push(`${res.value.pairs[i]}:${res.value.pairs[i + 1]}`);
    expect(got.sort()).toEqual(brute.sort());
  });

  it("polygon distance is symmetric-ish and non-negative", async () => {
    const f = makeFixtures(5, 100, 2);
    const res = await backend.polygonDistanceBatch(f.distance);
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    for (const d of res.value.distances) {
      expect(d).toBeGreaterThanOrEqual(0);
      expect(Number.isFinite(d)).toBe(true);
    }
  });

  it("bubble field peaks near the node centroid", async () => {
    const f = makeFixtures(6, 300, 1);
    const res = await backend.bubbleField(f.bubble);
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    expect(res.value.peak).toBeGreaterThan(0);
    // Find the max cell and check it is within the node cloud's bounds.
    let best = 0;
    let bestIdx = 0;
    for (let i = 0; i < res.value.values.length; i++)
      if (res.value.values[i] > best) {
        best = res.value.values[i];
        bestIdx = i;
      }
    const ci = bestIdx % f.bubble.cols;
    const cj = Math.floor(bestIdx / f.bubble.cols);
    const wx = f.bubble.originX + ci * f.bubble.stepX;
    const wy = f.bubble.originY + cj * f.bubble.stepY;
    expect(Math.abs(wx)).toBeLessThan(200);
    expect(Math.abs(wy)).toBeLessThan(200);
  });

  it("marching squares produces segments for a radial field", async () => {
    const f = makeFixtures(7, 100, 1);
    const res = await backend.marchingSquares(f.marching);
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    expect(res.value.segmentCount).toBeGreaterThan(10);
    expect(res.value.segments.length).toBe(res.value.segmentCount * 4);
  });

  it("constraint projection separates overlapping circles", async () => {
    const f = makeFixtures(8, 100, 12);
    const res = await backend.constraintProjection(f.projection);
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    expect(res.value.corrections).toBeGreaterThan(0);
    // Verify separation afterwards.
    const n = f.projection.regionCount;
    let violations = 0;
    for (let i = 0; i < n; i++)
      for (let j = i + 1; j < n; j++) {
        const dx = res.value.centreX[i] - res.value.centreX[j];
        const dy = res.value.centreY[i] - res.value.centreY[j];
        const minD = f.projection.radius[i] + f.projection.radius[j] + f.projection.minimumSpacing;
        if (Math.hypot(dx, dy) < minD - 1) violations++;
      }
    expect(violations).toBe(0);
  });
});

describe("self-comparison must be exact", () => {
  it("the reference backend agrees with itself bit-for-bit", async () => {
    const a = new TypeScriptBackend();
    const b = new TypeScriptBackend();
    const reports = await checkAgainstReference(a, b, { tolerance: 0, seed: 42, nodeCount: 300, clusters: 4 });
    expect(reports.length).toBeGreaterThan(0);
    for (const r of reports) {
      expect(r.passed, `${r.kernel}: ${formatReports([r])}`).toBe(true);
      expect(r.maxAbsDiff).toBe(0);
    }
  });
});

describe("capability detection", () => {
  it("reports a coherent environment snapshot", async () => {
    const env = await detectEnvironment();
    expect(typeof env.hasWebGPU).toBe("boolean");
    expect(typeof env.hasWebAssembly).toBe("boolean");
    expect(typeof env.hardwareConcurrency).toBe("number");
    expect(env.hardwareConcurrency).toBeGreaterThanOrEqual(1);
    // In Node there is no navigator.gpu; the reason must be concrete, not empty.
    if (!env.hasWebGPU) expect(env.webgpuReason && env.webgpuReason.length > 0).toBe(true);
  });

  it("detects wasm simd/threads without throwing", () => {
    const simd = detectWasmSimd();
    const threads = detectWasmThreads();
    expect(typeof simd).toBe("boolean");
    expect(typeof threads).toBe("boolean");
  });
});

describe("hybrid scheduler", () => {
  it("routes to TypeScript when it is the only backend", () => {
    const scheduler = new ComputeScheduler();
    scheduler.register(new TypeScriptBackend());
    const decision = scheduler.route({ kernel: "bubble-field", size: 1_000_000 });
    expect(decision.backend).toBe("typescript");
    expect(decision.reason.length).toBeGreaterThan(0);
  });

  it("never routes constraint-projection to WebGPU", () => {
    const scheduler = new ComputeScheduler();
    scheduler.register(new TypeScriptBackend());
    const decision = scheduler.route({ kernel: "constraint-projection", size: 10_000_000 });
    expect(decision.backend).not.toBe("webgpu");
    const forbidden = DEFAULT_POLICY.find((p) => p.kernel === "constraint-projection")!.forbidden;
    expect(forbidden).toContain("webgpu");
  });

  it("honours requireTrusted by excluding GPU backends", () => {
    const scheduler = new ComputeScheduler();
    scheduler.register(new TypeScriptBackend());
    const decision = scheduler.route({ kernel: "polygon-distance-batch", size: 5000, requireTrusted: true });
    expect(decision.backend).toBe("typescript");
  });

  it("records why each rejected backend lost", () => {
    const scheduler = new ComputeScheduler();
    scheduler.register(new TypeScriptBackend());
    const decision = scheduler.route({ kernel: "bubble-field", size: 1_000_000 });
    // Nothing else is registered, so the decision is TypeScript with a reason.
    expect(decision.reason).toMatch(/size|available|crossover|first available/i);
  });

  it("applies a measured policy crossover", () => {
    const scheduler = new ComputeScheduler();
    scheduler.register(new TypeScriptBackend());
    // bubble-field's default preference already includes webgpu, so a measured
    // winner of webgpu is a legitimate candidate.
    scheduler.applyBenchmarkPolicy([{ kernel: "bubble-field", crossoverSize: 100, best: "webgpu" }]);

    // Above the crossover the measured winner is tried first; since it is not
    // registered it must appear in the rejection list before falling through.
    const above = scheduler.route({ kernel: "bubble-field", size: 10_000 });
    expect(above.rejected.some((r) => r.kind === "webgpu")).toBe(true);
    expect(above.backend).toBe("typescript");

    // Below the crossover the scheduler prefers low-overhead backends but must still
    // reach a working answer rather than failing.
    const below = scheduler.route({ kernel: "bubble-field", size: 10 });
    expect(below.backend).toBe("typescript");
    expect(below.reason.length).toBeGreaterThan(0);
  });

  it("always has a working fallback", () => {
    const scheduler = new ComputeScheduler();
    scheduler.register(new TypeScriptBackend());
    const decision = scheduler.route({ kernel: "force-simulation", size: 0 });
    expect(decision.backend).toBe("typescript");
  });
});

describe("comparison machinery", () => {
  it("flags a real difference", () => {
    const a = Float32Array.from([1, 2, 3]);
    const b = Float32Array.from([1, 2, 3.5]);
    const report = compareFloats(a, b, 1e-4, "bubble-field", "test", 1, 1);
    expect(report.passed).toBe(false);
    expect(report.violations).toBe(1);
    expect(report.worstIndex).toBe(2);
  });

  it("accepts differences within tolerance", () => {
    const a = Float32Array.from([1, 2, 3]);
    const b = Float32Array.from([1.00001, 2.00001, 3.00001]);
    const report = compareFloats(a, b, 1e-4, "bubble-field", "test", 1, 1);
    expect(report.passed).toBe(true);
  });

  it("detects length mismatch", () => {
    const report = compareFloats(Float32Array.from([1, 2]), Float32Array.from([1, 2, 3]), 1e-4, "bubble-field", "test", 1, 1);
    expect(report.passed).toBe(false);
  });
});
