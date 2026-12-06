/**
 * WASM runtime: instantiation and the linear-memory arena.
 *
 * ## Memory strategy
 *
 * Bulk data never crosses the JS/WASM boundary by value. The loader owns a **bump
 * arena** inside WASM linear memory:
 *
 * ```text
 *   pg_reset()                     rewind the bump pointer (memory is kept)
 *   pg_reserve(bytes)              grow the arena once for the whole call
 *   p = pg_alloc(size)             one allocation per buffer
 *   <write inputs through Float32Array views over memory.buffer>
 *   pg_<kernel>(... pointers ...)
 *   <read outputs through fresh views, then .slice() to detach>
 * ```
 *
 * Reusing the arena across calls is what makes this backend competitive: a growing
 * allocator would thrash linear memory. **Views must be re-created after every
 * possible growth** — a WebAssembly.Memory buffer detaches when it grows, so a
 * cached Float32Array would silently point at detached memory.
 *
 * ## Loading
 *
 * Works in both Node (fs) and the browser (fetch). The loader refuses an artifact
 * whose pg_abi_version differs from the one it was compiled against, so a stale
 * .wasm fails loudly instead of producing wrong numbers.
 */


/**
 * Probe whether this engine supports the WebAssembly fixed-width SIMD proposal.
 *
 * `WebAssembly.validate` on a hand-assembled module containing a single
 * `v128.const` is the same technique `wasm-feature-detect` uses, without the
 * dependency. The module is `() -> ()`: a type section, one function, an export,
 * and a body that builds a v128 and drops it. An engine without the proposal
 * fails VALIDATION (not instantiation), which is exactly the guarantee needed
 * before choosing the SIMD artifact — a module containing v128 opcodes cannot be
 * instantiated at all on such an engine, so the decision must happen first.
 *
 * Cached: feature support cannot change within a process.
 */
let simdCache: boolean | undefined;
export function simdSupported(): boolean {
  if (simdCache !== undefined) return simdCache;
  try {
    simdCache = WebAssembly.validate(
      new Uint8Array([
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // type: () -> ()
        0x03, 0x02, 0x01, 0x00, // one function, type 0
        0x07, 0x05, 0x01, 0x01, 0x66, 0x00, 0x00, // export "f"
        0x0a, 0x17, 0x01, 0x15, 0x00, // code: body len 0x15, 0 locals
        0xfd, 0x0c, // v128.const
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x1a, // drop
        0x0b, // end
      ])
    );
  } catch {
    simdCache = false;
  }
  return simdCache;
}
/** Must match ABI_VERSION in the Rust source. */
export const EXPECTED_ABI_VERSION = 3;

/** Kernel status codes, mirrored from lib.rs. */
export const STATUS = {
  OK: 0,
  BAD_POINTER: -1,
  BAD_LENGTH: -2,
  BAD_ARGUMENT: -3,
  OUTPUT_TOO_SMALL: -4,
} as const;

export interface WasmExports {
  readonly memory: WebAssembly.Memory;
  pg_abi_version(): number;
  pg_simd_kind(): number;
  pg_reset(): void;
  pg_reserve(bytes: number): number;
  pg_alloc(size: number): number;
  pg_base(): number;
  pg_capacity(): number;
  pg_collision_pair_bound(n: number, x: number, y: number, radius: number, padding: number): number;
  pg_force_simulation(
    n: number, x: number, y: number, vx: number, vy: number, radius: number, mass: number,
    fixed: number, cluster: number, edgeEndpoints: number, edgeCount: number, edgeWeight: number, params: number
  ): number;
  pg_collision_candidates(
    n: number, x: number, y: number, radius: number, cellSize: number, padding: number, pairsOut: number, maxPairs: number
  ): number;
  pg_polygon_distance_batch(
    vertices: number, vertexCount: number, ringSizes: number, ringCount: number,
    pairs: number, pairCount: number, distancesOut: number, useSimd: number
  ): number;
  pg_bubble_field(
    nodeCount: number, nodeX: number, nodeY: number, nodeWeight: number, cols: number, rows: number,
    originX: number, originY: number, stepX: number, stepY: number, sigma: number, cutoff: number,
    valuesOut: number, peakOut: number, useSimd: number
  ): number;
  pg_marching_squares(
    cols: number, rows: number, values: number, isoLevel: number, insideAbove: number,
    originX: number, originY: number, stepX: number, stepY: number,
    segmentsOut: number, maxSegments: number, statsOut: number
  ): number;
  pg_constraint_projection(
    n: number, centreX: number, centreY: number, radius: number, minimumSpacing: number,
    iterations: number, relaxation: number, correctionsOut: number
  ): number;
  pg_vector_ops(n: number, a: number, b: number, alpha: number, out: number, dotOut: number): number;
  pg_spline_batch(
    vertices: number, vertCount: number, sizes: number, ringCount: number,
    outVertices: number, outSizes: number
  ): number;
  pg_spatial_hash_build(
    n: number, x: number, y: number, cellSize: number, buckets: number,
    bucketOf: number, sortedOrder: number, sortedBucket: number
  ): number;
  pg_polygon_intersection_batch(
    vertices: number, vertCount: number, sizes: number, ringCount: number,
    pairs: number, pairCount: number, flags: number, hitsOut: number
  ): number;
  pg_polygon_offset_batch(
    vertices: number, vertCount: number, sizes: number, ringCount: number,
    deltas: number, miterLimit: number, out: number
  ): number;
  // libm parity probes: exported so tests can prove Rust's wasm libm matches V8's
  // Math.* bit-for-bit, which is what makes the scalar backend bit-identical.
  pg_probe_exp(x: number): number;
  pg_probe_hypot(x: number, y: number): number;
  pg_probe_js_hypot(x: number, y: number): number;
  pg_probe_sin(x: number): number;
  pg_probe_cos(x: number): number;
}

export interface WasmLoadResult {
  readonly ok: boolean;
  readonly exports?: WasmExports;
  readonly simd: boolean;
  readonly reason?: string;
}

/**
 * Candidate URLs for the .wasm artifact.
 *
 * This module is imported from two layouts: `src/` during tests (via the tsconfig
 * alias) and `dist/` when published. The artifact lives in `pkg/` next to `src/`,
 * i.e. two levels up from `dist/` and one level up from `src/`. Both are tried so a
 * test and a shipped build find the same file.
 */
function artifactUrls(simd: boolean): URL[] {
  const dir = simd ? "pkg-simd" : "pkg";
  // `import.meta.url` differs between the test runner (which may serve modules from
  // a virtual path) and a built package, so directory walking is not reliable on its
  // own. Enumerate the plausible anchor points explicitly.
  const urls: URL[] = [];
  try {
    urls.push(new URL("../" + dir + "/compute_wasm_bg.wasm", import.meta.url));
    urls.push(new URL("../../" + dir + "/compute_wasm_bg.wasm", import.meta.url));
  } catch {
    // ignore
  }
  // Node also gets a filesystem search rooted at the working directory and at the
  // known package location, which is robust regardless of how the module was loaded.
  const g = globalThis as unknown as { process?: { cwd?: () => string } };
  const cwd = g.process?.cwd?.();
  if (cwd) {
    // The crate now lives at <repo>/crate/compute-wasm (outside packages/). Try the
    // working directory itself, the crate location, and the legacy packages/ path so
    // an old checkout still resolves.
    for (const base of [cwd, cwd + "/crate/compute-wasm", cwd + "/packages/compute-wasm"]) {
      const candidate = new URL("file:///" + (base + "/" + dir + "/compute_wasm_bg.wasm").replace(/\\/g, "/").replace(/^\//, ""));
      urls.push(candidate);
    }
  }
  return urls;
}

async function readArtifact(options: LoadOptions): Promise<ArrayBuffer | null> {
  const g = globalThis as unknown as { process?: { versions?: { node?: string } }; fetch?: typeof fetch };
  const isNode = typeof g.process?.versions?.node === "string";
  const { readFile } = await import("node:fs/promises");
  const { fileURLToPath } = await import("node:url");
  // An explicit override always wins, so a test or a benchmark can point at a
  // fixture artifact without depending on the directory layout.
  if (options.bytes) return options.bytes;
  for (const url of artifactUrls(options.simd === true)) {
    try {
      if (isNode) {
        const bytes = await readFile(fileURLToPath(url));
        return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
      }
      if (typeof g.fetch === "function") {
        const res = await g.fetch(url.href);
        if (res.ok) return await res.arrayBuffer();
      }
    } catch {
      // try the next layout
    }
  }
  return null;
}

/** Read artifact bytes from an explicit path (Node) or URL (browser). */
async function readExplicit(pathOrUrl: string | URL): Promise<ArrayBuffer | null> {
  const g = globalThis as unknown as { process?: { versions?: { node?: string } }; fetch?: typeof fetch };
  const isNode = typeof g.process?.versions?.node === "string";
  try {
    if (isNode) {
      const { readFile } = await import("node:fs/promises");
      const { fileURLToPath } = await import("node:url");
      const p = pathOrUrl instanceof URL ? fileURLToPath(pathOrUrl) : pathOrUrl;
      const bytes = await readFile(p);
      return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
    }
    const url = pathOrUrl instanceof URL ? pathOrUrl.href : pathOrUrl;
    const res = await g.fetch!(url);
    return res.ok ? await res.arrayBuffer() : null;
  } catch {
    return null;
  }
}

/**
 * Instantiate the WASM artifact.
 *
 * The Rust kernels are plain extern C exports, so the only import the module needs
 * is wasm-bindgen's externref-table init hook. We supply a no-op directly rather
 * than loading generated JS glue, which would cost a second fetch and a copy.
 */
export interface LoadOptions {
  /** Select the SIMD artifact (pkg-simd/) instead of the scalar one (pkg/). */
  readonly simd?: boolean;
  /** Explicit path or URL to the artifact; overrides the search. */
  readonly wasmPath?: string | URL;
  /** Explicit artifact bytes; overrides everything else. */
  readonly bytes?: ArrayBuffer;
}

export async function loadWasm(options: LoadOptions = {}): Promise<WasmLoadResult> {
  if (typeof WebAssembly === "undefined") {
    return { ok: false, simd: false, reason: "WebAssembly is not available in this environment" };
  }
  let bytes: ArrayBuffer | null;
  if (options.bytes) {
    bytes = options.bytes;
  } else if (options.wasmPath !== undefined) {
    bytes = await readExplicit(options.wasmPath);
  } else {
    bytes = await readArtifact(options);
  }
  if (!bytes) {
    const dir = options.simd === true ? "pkg-simd" : "pkg";
    return {
      ok: false,
      simd: false,
      reason:
        "WASM artifact not found at ../" + dir + "/compute_wasm_bg.wasm - build it with " +
        "node crate/compute-wasm/build.mjs (requires cargo + the wasm32-unknown-unknown target)",
    };
  }
  try {
    const module = await WebAssembly.compile(bytes);
    // The crate exports plain extern "C" kernels and has no wasm-bindgen
    // dependency, so the module has ZERO imports and instantiates with {}. If a
    // module with imports is ever handed to this loader, instantiation fails with a
    // precise message rather than trapping later.
    if (WebAssembly.Module.imports(module).length > 0) {
      const names = WebAssembly.Module.imports(module).map((i) => i.module + "." + i.name);
      return {
        ok: false,
        simd: false,
        reason:
          "WASM artifact unexpectedly has imports (" + names.join(", ") + "); " +
          "this loader expects the self-contained raw-export build from build.mjs",
      };
    }
    const instance = await WebAssembly.instantiate(module, {});
    const exports = instance.exports as unknown as WasmExports;
    const abi = exports.pg_abi_version();
    if (abi !== EXPECTED_ABI_VERSION) {
      return {
        ok: false,
        simd: false,
        reason: "WASM ABI version mismatch: artifact reports " + abi + ", loader expects " + EXPECTED_ABI_VERSION + ". Rebuild the artifact.",
      };
    }
    return { ok: true, exports, simd: exports.pg_simd_kind() === 1 };
  } catch (err) {
    return {
      ok: false,
      simd: false,
      reason: "WASM instantiation failed: " + (err instanceof Error ? err.message : String(err)),
    };
  }
}

/**
 * Arena-backed scratch allocator.
 *
 * One instance per backend. begin() rewinds, then each alloc reserves exactly what
 * the caller asked for. Every accessor returns a FRESH view, so a buffer growth
 * during the call cannot leave a detached array in use.
 */
export class WasmArena {
  constructor(private readonly exports: WasmExports) {}

  /** Rewind the bump pointer. Memory is retained, so repeated calls are cheap. */
  begin(): void {
    this.exports.pg_reset();
  }

  /** Reserve capacity for a whole call up-front. */
  reserve(bytes: number): void {
    this.exports.pg_reserve(Math.max(8, bytes | 0));
  }

  /** Allocate from the arena and return a pointer.
   *  The exact reservation via reserve() should make failure impossible; if it does
   *  happen we grow once and retry rather than returning a null pointer to a kernel.
   */
  alloc(bytes: number): number {
    const size = Math.max(8, bytes | 0);
    const ptr = this.exports.pg_alloc(size);
    if (ptr === 0) {
      this.exports.pg_reserve(size);
      const retry = this.exports.pg_alloc(size);
      if (retry === 0) throw new Error('WASM arena exhausted: could not allocate ' + size + ' bytes');
      return retry;
    }
    return ptr;
  }

  /** Fresh Float32Array view over linear memory (never cache across allocs). */
  f32(ptr: number, length: number): Float32Array {
    return new Float32Array(this.exports.memory.buffer, ptr, length);
  }

  /** Fresh Float64Array view (used for the f64 parameter block). */
  f64(ptr: number, length: number): Float64Array {
    return new Float64Array(this.exports.memory.buffer, ptr, length);
  }

  /** Fresh Int32Array view. */
  i32(ptr: number, length: number): Int32Array {
    return new Int32Array(this.exports.memory.buffer, ptr, length);
  }

  /** Fresh Uint8Array view. */
  u8(ptr: number, length: number): Uint8Array {
    return new Uint8Array(this.exports.memory.buffer, ptr, length);
  }

  memoryBytes(): number {
    return this.exports.memory.buffer.byteLength;
  }
}