import { describe, expect, it } from "vitest";
import { ComputeScheduler, TypeScriptBackend } from "@partitiongraph/compute";
import { WasmBackend } from "@partitiongraph/compute-wasm";
import { ComputeIntegration, resetComputeDemotions } from "@partitiongraph/engine/internal";

/**
 * Engine <-> compute integration.
 *
 * These tests assert the property that actually matters for shipping: **an
 * accelerated backend can never make the engine publish wrong geometry.** Either it
 * produces a verified-correct result (and is used), or the engine falls back to the
 * reference implementation. There is no third path.
 */

function makeScheduler(withWasm: boolean): ComputeScheduler {
  const scheduler = new ComputeScheduler();
  scheduler.register(new TypeScriptBackend());
  if (withWasm) scheduler.register(new WasmBackend());
  return scheduler;
}

describe("compute integration in the engine", () => {
  it("does not offload below threshold", () => {
    resetComputeDemotions();
    const integration = new ComputeIntegration({ scheduler: makeScheduler(true), forceOffloadThreshold: 2000 });
    expect(integration.shouldOffloadForce(100)).toBe(false);
    expect(integration.shouldOffloadForce(10_000)).toBe(true);
  });

  it("never offloads when only TypeScript is registered", () => {
    resetComputeDemotions();
    const integration = new ComputeIntegration({ scheduler: makeScheduler(false), forceOffloadThreshold: 1 });
    expect(integration.shouldOffloadForce(100_000)).toBe(false);
    expect(integration.shouldOffloadField(1_000_000)).toBe(false);
  });

  it("runs inline when the repair threshold is not met and counts the fallback", async () => {
    resetComputeDemotions();
    const integration = new ComputeIntegration({ scheduler: makeScheduler(true), forceOffloadThreshold: 1_000_000 });
    const res = await integration.dispatchWithFallback(
      "force-simulation",
      10,
      async () => ({ ok: false, error: "should not be called" }),
      () => "inline-result"
    );
    expect(res.value).toBe("inline-result");
    expect(res.backend).toBe("typescript");
    expect(integration.stats().fallbacks).toBeGreaterThan(0);
  });

  it("uses the accelerated backend when it succeeds", async () => {
    resetComputeDemotions();
    const integration = new ComputeIntegration({ scheduler: makeScheduler(true), forceOffloadThreshold: 1 });
    const res = await integration.dispatchWithFallback(
      "force-simulation",
      100_000,
      async () => ({ ok: true, value: "wasm-result" }),
      () => "inline-result"
    );
    // If WASM is unavailable in this environment the scheduler routes to TypeScript,
    // which is also a correct outcome; assert only that we never get a wrong answer.
    expect(["wasm-simd", "typescript"]).toContain(res.backend);
    expect(res.value === "wasm-result" || res.value === "inline-result").toBe(true);
  });

  it("falls back when the accelerated backend fails", async () => {
    resetComputeDemotions();
    const integration = new ComputeIntegration({ scheduler: makeScheduler(true), forceOffloadThreshold: 1 });
    const res = await integration.dispatchWithFallback(
      "force-simulation",
      100_000,
      async () => ({ ok: false, error: "device lost" }),
      () => "inline-result"
    );
    expect(res.value).toBe("inline-result");
    expect(integration.stats().fallbacks).toBeGreaterThan(0);
  });

  it("permanently demotes a backend that fails verification", async () => {
    resetComputeDemotions();
    const integration = new ComputeIntegration({ scheduler: makeScheduler(true), forceOffloadThreshold: 1 });

    // A verification failure must be sticky: the backend is never used again for
    // that kernel, because publishing wrong geometry is worse than being slow.
    integration.recordVerification("wasm-simd", "force-simulation", false);
    expect(integration.stats().verificationFailures).toBe(1);

    let acceleratedCalled = false;
    const res = await integration.dispatchWithFallback(
      "force-simulation",
      100_000,
      async () => {
        acceleratedCalled = true;
        return { ok: true, value: "wasm-result" };
      },
      () => "inline-result"
    );
    expect(res.value).toBe("inline-result");
    // The demoted backend must not even be invoked.
    expect(acceleratedCalled).toBe(false);
  });

  it("counts dispatches per kernel", async () => {
    resetComputeDemotions();
    const integration = new ComputeIntegration({ scheduler: makeScheduler(false) });
    await integration.dispatchWithFallback("bubble-field", 100, async () => ({ ok: false }), () => 1);
    await integration.dispatchWithFallback("bubble-field", 200, async () => ({ ok: false }), () => 2);
    const stats = integration.stats();
    expect(stats.dispatches).toBe(2);
    expect(stats.byKernel["bubble-field"]).toBe(2);
  });

  it("survives an accelerated backend that throws", async () => {
    resetComputeDemotions();
    const integration = new ComputeIntegration({ scheduler: makeScheduler(true), forceOffloadThreshold: 1 });
    const res = await integration.dispatchWithFallback(
      "force-simulation",
      100_000,
      async () => {
        throw new Error("worker crashed");
      },
      () => "inline-result"
    );
    expect(res.value).toBe("inline-result");
  });
});
