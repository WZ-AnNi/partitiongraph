import { describe, expect, it } from "vitest";
import { detectWasmSimd, detectWasmThreads } from "../../packages/compute/src/capabilities.js";

/**
 * These probes decide whether an entire accelerated backend is reachable. A probe
 * that is wrong in the "false" direction is invisible (the backend is simply never
 * used), which is exactly how a malformed SIMD module shipped unnoticed.
 */
describe("capability probes", () => {
  it("detects SIMD on an engine that supports it", () => {
    // Node >= 16 supports the fixed-width SIMD proposal.
    expect(typeof WebAssembly.validate).toBe("function");
    expect(detectWasmSimd()).toBe(true);
  });

  it("does not report SIMD support for a runtime without it", () => {
    // Simulate an engine without SIMD by validating against a validator that only
    // accepts plain modules: the probe must follow the validator's answer.
    const real = WebAssembly.validate;
    const stub = (bytes: BufferSource): boolean => {
      const view = new Uint8Array(bytes as ArrayBuffer);
      return !Array.from(view).includes(0xfd);
    };
    (WebAssembly as unknown as { validate: typeof stub }).validate = stub;
    try {
      expect(detectWasmSimd()).toBe(false);
    } finally {
      (WebAssembly as unknown as { validate: typeof real }).validate = real;
    }
    expect(detectWasmSimd()).toBe(true);
  });

  it("detects shared-memory/threads support", () => {
    expect(detectWasmThreads()).toBe(true);
  });
});
