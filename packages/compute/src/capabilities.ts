import type { BackendKind, BackendCapabilities } from "./types.js";

/**
 * Environment capability detection.
 *
 * The scheduler must never *assume* a backend exists. Each probe answers a precise
 * question about the runtime and reports the real reason when the answer is no.
 * A probe is cheap, side-effect free and safe to call on the main thread (it must
 * not compile shaders or instantiate wasm).
 */

export interface EnvironmentInfo {
  readonly hasWebGPU: boolean;
  readonly webgpuReason?: string;
  readonly hasSharedArrayBuffer: boolean;
  readonly sharedArrayBufferReason?: string;
  readonly crossOriginIsolated: boolean;
  readonly hasWorker: boolean;
  readonly hasWebAssembly: boolean;
  readonly webAssemblySimd: boolean;
  readonly webAssemblyThreads: boolean;
  readonly isNode: boolean;
  readonly isSecureContext: boolean;
  readonly hardwareConcurrency: number;
}

/**
 * Detect WebAssembly SIMD support by validating a module that contains exactly one
 * SIMD instruction.
 *
 * The probe is `(func (result v128) (v128.const i32x4 0 0 0 0))`:
 *   - type section: () -> v128
 *   - func section: one function, type 0
 *   - code section: body = [0 locals, `0xfd 0x0c` (v128.const) + 16 zero bytes, end]
 *
 * Using `v128.const` keeps the probe self-contained: it needs no memory, no
 * exports and no imports, so a runtime that rejects it can only be rejecting the
 * SIMD opcode itself. An earlier hand-written probe in this file had a malformed
 * code section (the body length did not match the bytes) and therefore validated
 * as `false` on every engine — which made the SIMD backend silently unreachable.
 * The bytes below are asserted by a test against real `WebAssembly.validate`.
 */
export function detectWasmSimd(): boolean {
  if (typeof WebAssembly === "undefined" || typeof WebAssembly.validate !== "function") return false;
  const simdTest = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
    0x03, 0x02, 0x01, 0x00,
    0x0a, 0x16, 0x01, 0x14, 0x00,
    0xfd, 0x0c,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x0b,
  ]);
  try {
    return WebAssembly.validate(simdTest);
  } catch {
    return false;
  }
}

/** Detect WebAssembly threads (shared memory + atomics) support. */
export function detectWasmThreads(): boolean {
  if (typeof WebAssembly === "undefined" || typeof WebAssembly.validate !== "function") return false;
  // Module with a shared memory declaration (max required for shared).
  const threadsTest = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x05, 0x04, 0x01, 0x03, 0x01, 0x01,
  ]);
  try {
    return WebAssembly.validate(threadsTest);
  } catch {
    return false;
  }
}

/** Snapshot the runtime's compute-related capabilities. */
export async function detectEnvironment(): Promise<EnvironmentInfo> {
  const g = globalThis as unknown as {
    navigator?: { gpu?: unknown; hardwareConcurrency?: number };
    crossOriginIsolated?: boolean;
    Worker?: unknown;
    WebAssembly?: unknown;
    SharedArrayBuffer?: unknown;
    process?: { versions?: { node?: string } };
    isSecureContext?: boolean;
  };

  const isNode = typeof g.process?.versions?.node === "string";
  let hasWebGPU = false;
  let webgpuReason: string | undefined;
  if (!g.navigator?.gpu) {
    webgpuReason = isNode ? "Node.js has no navigator.gpu" : "navigator.gpu is undefined (needs a secure context and a WebGPU-capable browser)";
  } else {
    try {
      const nav = g.navigator as unknown as { gpu: { requestAdapter(): Promise<unknown> } };
      const adapter = await nav.gpu.requestAdapter();
      hasWebGPU = adapter !== null && adapter !== undefined;
      if (!hasWebGPU) webgpuReason = "requestAdapter() returned null (no compatible GPU adapter)";
    } catch (err) {
      webgpuReason = `requestAdapter() threw: ${err instanceof Error ? err.message : String(err)}`;
    }
  }

  const hasSharedArrayBuffer = typeof (g as { SharedArrayBuffer?: unknown }).SharedArrayBuffer !== "undefined";
  let sharedArrayBufferReason: string | undefined;
  if (!hasSharedArrayBuffer) {
    sharedArrayBufferReason = "SharedArrayBuffer is undefined (requires cross-origin isolation or Node.js)";
  } else if (!isNode && g.crossOriginIsolated !== true) {
    sharedArrayBufferReason =
      "SharedArrayBuffer exists but the page is not cross-origin isolated (needs COOP: same-origin + COEP: require-corp headers)";
  }

  return {
    hasWebGPU,
    webgpuReason,
    hasSharedArrayBuffer,
    sharedArrayBufferReason,
    crossOriginIsolated: g.crossOriginIsolated === true,
    hasWorker: typeof g.Worker !== "undefined",
    hasWebAssembly: typeof g.WebAssembly !== "undefined",
    webAssemblySimd: detectWasmSimd(),
    webAssemblyThreads: detectWasmThreads() && hasSharedArrayBuffer,
    isNode,
    isSecureContext: g.isSecureContext === true,
    hardwareConcurrency: g.navigator?.hardwareConcurrency ?? 1,
  };
}

/** Build a capabilities record for a backend that cannot run, with a real reason. */
export function unavailable(kind: BackendKind, reason: string, kernels: BackendCapabilities["kernels"] = []): BackendCapabilities {
  return {
    kind,
    available: false,
    reason,
    parallelism: 0,
    supportsLargeBuffers: false,
    transferCostly: false,
    deterministic: false,
    kernels,
  };
}
