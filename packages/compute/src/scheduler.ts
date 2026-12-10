import type { ComputeBackend } from "./interface.js";
import type {
  BackendCapabilities,
  BackendKind,
  DispatchOptions,
  DispatchResult,
  KernelName,
} from "./types.js";

/**
 * Hybrid compute scheduler.
 *
 * ## Policy, not a single threshold
 *
 * The spec explicitly forbids "one universal size threshold". This scheduler
 * therefore selects per **(kernel, problem size)** using a policy table that is
 * *populated from benchmark data*, with a documented default. The policy is a pure
 * function of the request, so dispatch is deterministic and testable.
 *
 * ## Rules that always hold
 *
 *  1. **Correctness backends are never bypassed.** `constraint-projection` and any
 *     final validity check are pinned to a trusted CPU backend by policy; a GPU
 *     backend can never be the last word on whether geometry is legal.
 *  2. **Unavailable backends are skipped, not silently substituted** — the scheduler
 *     records why each candidate was rejected so a benchmark can explain the choice.
 *  3. **Fallback is total.** If every accelerated backend refuses, the TypeScript
 *     backend runs. The system never returns "no computation happened".
 */

/** A dispatch request the scheduler can route. */
export interface KernelRequest<K extends KernelName> {
  readonly kernel: K;
  /** Size metric used by the policy; meaning depends on the kernel (nodes, pairs...). */
  readonly size: number;
  /** True when a trusted CPU answer is mandatory (overrides any GPU preference). */
  readonly requireTrusted?: boolean;
}

export interface BackendCandidate {
  readonly backend: ComputeBackend;
  readonly kind: BackendKind;
}

export interface RoutingDecision {
  readonly backend: BackendKind;
  /** Human-readable justification, suitable for a report. */
  readonly reason: string;
  /** Every candidate that was considered and why it lost. */
  readonly rejected: readonly { kind: BackendKind; reason: string }[];
}

export interface PolicyRule {
  readonly kernel: KernelName;
  /** Below this size, prefer the fastest-starting backend (usually TypeScript). */
  readonly simpleBackendMaxSize: number;
  /** Preferred backend order at or above `simpleBackendMaxSize`. */
  readonly preferred: readonly BackendKind[];
  /** Backends that must never serve this kernel (e.g. GPU for validity checks). */
  readonly forbidden: readonly BackendKind[];
}

/**
 * Default policy.
 *
 * The values below are the *starting* point; `applyBenchmarkPolicy` replaces them
 * with measured crossover points. The reasoning for each default:
 *  - small problems: dispatch/upload overhead dominates any parallelism win;
 *  - large bubble fields: embarrassingly parallel, ideal for GPU;
 *  - collision candidates: parallel, but output size grows, so GPU wins only when
 *    node count is high;
 *  - constraint projection: iterative and order-sensitive; pinned to a trusted CPU
 *    backend so isolation never depends on a GPU floating-point reduction order;
 *  - polygon distance / marching squares: branch-heavy, GPU often loses.
 */
export const DEFAULT_POLICY: readonly PolicyRule[] = [
  {
    kernel: "force-simulation",
    // MEASURED (engine, not the reference kernel) after the Rust kernel gained a spatial
    // grid: WASM beats the inline spatially-indexed step at EVERY size tested, with no
    // crossover to find --
    //     200 nodes: 1.60 -> 0.60 ms  (2.69x)
    //     500:       3.40 -> 1.22 ms  (2.78x)
    //   1,000:       4.91 -> 2.01 ms  (2.44x)
    //   1,500:       6.71 -> 2.88 ms  (2.33x)
    //   2,000:       9.38 -> 3.82 ms  (2.46x)
    //   3,000:      13.53 -> 4.29 ms  (3.15x)
    // The previous value (1_500, "prefer TypeScript below this") came from the era when
    // the kernel was all-pairs and is now wrong in the opposite direction: it kept the
    // faster backend idle for exactly the sizes where the per-call overhead is smallest.
    //
    // WebGPU is implemented and correct for this kernel (max abs diff 3e-5 at 1,200 nodes)
    // but measured SLOWER end-to-end than CPU there (75.8 ms vs 5.3 ms) because the host
    // must rebuild CSR lists and pay a round trip every step, so it stays ranked after the
    // CPU backends.
    simpleBackendMaxSize: 0,
    preferred: ["wasm-simd", "wasm", "ts-worker", "webgpu", "typescript"],
    forbidden: [],
  },
  {
    kernel: "collision-candidates",
    // MEASURED: scalar WASM is 3.77x faster at n=600, so offload well before that.
    simpleBackendMaxSize: 256,
    preferred: ["wasm", "wasm-simd", "webgpu", "ts-worker", "typescript"],
    forbidden: [],
  },
  {
    kernel: "polygon-distance-batch",
    // MEASURED: scalar WASM is 1.90x faster at 120 pairs. WebGPU is implemented and
    // verified (distance is exact vs the reference) but ranked last for these sizes
    // because a round trip dominates; it becomes useful for very large pair counts.
    simpleBackendMaxSize: 96,
    preferred: ["wasm-simd", "wasm", "typescript", "webgpu"],
    forbidden: [],
  },
  {
    kernel: "bubble-field",
    // MEASURED, not guessed: on Intel Gen-12LP Chrome the GPU is break-even at
    // 4k cells and 13.9x / 22.9x / 29.3x faster at 65k / 262k / 1M cells. 65k is
    // therefore the point above which a GPU is unambiguously worth dispatching to.
    simpleBackendMaxSize: 65_536,
    preferred: ["webgpu", "wasm-simd", "wasm", "typescript"],
    forbidden: [],
  },
  {
    kernel: "marching-squares",
    // MEASURED: scalar WASM is 16.6x faster at 4,096 cells (the JS version allocates
    // a fresh segment array per call; Rust writes into a pre-sized buffer).
    simpleBackendMaxSize: 1_024,
    preferred: ["wasm-simd", "wasm", "typescript"],
    forbidden: [],
  },
  {
    kernel: "constraint-projection",
    // Geometry legality must be decided by a trusted CPU implementation.
    // MEASURED: scalar WASM is 6.08x faster, and WASM is trusted (same operation
    // order as the reference, verified for exact structural agreement). The fastest
    // TRUSTED backend is preferred, never the GPU.
    simpleBackendMaxSize: 16,
    preferred: ["wasm", "typescript"],
    forbidden: ["webgpu", "ts-worker"],
  },
  {
    kernel: "polygon-intersection-batch",
    // Branch-heavy O(edgeA*edgeB) predicate with an early exit: WASM wins by removing
    // per-pair JS call overhead. WebGPU is implemented and verified (flags exact) and
    // ranked last because a round trip dominates at small pair counts.
    simpleBackendMaxSize: 64,
    preferred: ["wasm", "wasm-simd", "typescript", "webgpu"],
    forbidden: [],
  },
  {
    kernel: "polygon-offset-batch",
    // Per-vertex miter arithmetic; WASM is the natural home. WebGPU is implemented and
    // verified within tolerance, but ranked last: offsets feed isolation geometry and
    // the CPU path is already fast and exact.
    simpleBackendMaxSize: 128,
    preferred: ["wasm", "wasm-simd", "typescript", "webgpu"],
    forbidden: [],
  },
  {
    kernel: "spatial-hash-build",
    // Integer counting sort; both CPU paths are fast. WebGPU is implemented (bucketOf is
    // exact; intra-bucket order is atomic-dependent and compared as sets) and ranked
    // last because a two-pass round trip is not worth it at typical sizes.
    simpleBackendMaxSize: 512,
    preferred: ["wasm", "wasm-simd", "typescript", "webgpu"],
    forbidden: [],
  },
  {
    kernel: "quadtree-build",
    // TypeScript only: the node count is data dependent, which does not fit the WASM
    // bump-arena "reserve up front" contract, and the pointer-chasing build is not a
    // WASM win. The scheduler therefore has exactly one backend for this kernel.
    simpleBackendMaxSize: 0,
    preferred: ["typescript"],
    forbidden: ["webgpu", "ts-worker", "wasm", "wasm-simd", "wasm-threads"],
  },
  {
    kernel: "spline-batch",
    // Pure float arithmetic, trivially vectorisable. WebGPU is implemented and verified
    // (bit-identical to the f64 reference on the tested rings), ranked last on transfer.
    simpleBackendMaxSize: 256,
    preferred: ["wasm-simd", "wasm", "typescript", "webgpu"],
    forbidden: [],
  },
  {
    kernel: "vector-ops-batch",
    // Memory-bound axpy. WebGPU is implemented (dot uses a host-side final reduction
    // because WebGPU has no float atomics) and verified; ranked last on transfer cost.
    simpleBackendMaxSize: 4_096,
    preferred: ["wasm-simd", "wasm", "typescript", "webgpu"],
    forbidden: [],
  },
];

export class ComputeScheduler {
  private backends: ComputeBackend[] = [];
  private policy: PolicyRule[] = DEFAULT_POLICY.slice();
  /** Measured crossover points, populated by the compute benchmark. */
  private measured: Map<KernelName, { crossoverSize: number; best: BackendKind }> = new Map();

  register(backend: ComputeBackend): void {
    this.backends.push(backend);
  }

  registerAll(backends: readonly ComputeBackend[]): void {
    for (const b of backends) this.register(b);
  }

  /** Initialise every registered backend; unavailable ones are recorded, not fatal. */
  async initAll(): Promise<Map<BackendKind, { ok: boolean; reason?: string }>> {
    const out = new Map<BackendKind, { ok: boolean; reason?: string }>();
    for (const backend of this.backends) {
      if (!backend.capabilities.available) {
        out.set(backend.capabilities.kind, { ok: false, reason: backend.capabilities.reason ?? "unavailable" });
        continue;
      }
      const res = await backend.init();
      out.set(backend.capabilities.kind, res.ok ? { ok: true } : { ok: false, reason: res.error.message });
    }
    return out;
  }

  /** Replace the default policy with one derived from measurements. */
  applyBenchmarkPolicy(
    measurements: ReadonlyArray<{ kernel: KernelName; crossoverSize: number; best: BackendKind }>
  ): void {
    for (const m of measurements) this.measured.set(m.kernel, { crossoverSize: m.crossoverSize, best: m.best });
  }

  getPolicy(kernel: KernelName): PolicyRule {
    return this.policy.find((p) => p.kernel === kernel) ?? {
      kernel,
      simpleBackendMaxSize: Number.MAX_SAFE_INTEGER,
      preferred: ["typescript"],
      forbidden: [],
    };
  }

  /** Available backends, in registration order, with their capabilities. */
  listBackends(): readonly BackendCapabilities[] {
    return this.backends.map((b) => b.capabilities);
  }

  /** Look up a registered backend by kind. Returns null when absent. */
  getBackend(kind: BackendKind): ComputeBackend | null {
    return this.backends.find((b) => b.capabilities.kind === kind) ?? null;
  }

  /** Decide which backend should serve this request, with a full justification. */
  route(request: KernelRequest<KernelName>): RoutingDecision {
    const rule = this.getPolicy(request.kernel);
    const rejected: { kind: BackendKind; reason: string }[] = [];
    const measured = this.measured.get(request.kernel);
    const threshold = measured ? measured.crossoverSize : rule.simpleBackendMaxSize;

    // Build a preference order, inserting the measured best at the front when we are
    // above its crossover point.
    let order = rule.preferred.slice();
    if (measured && request.size >= measured.crossoverSize && !order.includes(measured.best)) {
      // A measured winner must still be a candidate for this kernel.
      order = [measured.best, ...order];
    } else if (measured && request.size >= measured.crossoverSize) {
      order = [measured.best, ...order.filter((k) => k !== measured.best)];
    }
    // Below the crossover, prefer the cheapest-starting backends first, but keep
    // every other candidate in the order too so the decision records exactly what
    // was considered and why each alternative lost. Dropping candidates silently
    // would make the routing report misleading.
    if (request.size < threshold) {
      const cheapFirst: BackendKind[] = ["typescript", "wasm", "wasm-simd", "ts-worker", "webgpu"];
      const primitive = cheapFirst.filter((k) => order.includes(k));
      const rest = order.filter((k) => !primitive.includes(k));
      order = [...primitive, ...rest];
    }

    for (const kind of order) {
      if (rule.forbidden.includes(kind)) {
        rejected.push({ kind, reason: `forbidden for ${request.kernel} by policy` });
        continue;
      }
      if (request.requireTrusted && kind === "webgpu") {
        rejected.push({ kind, reason: "GPU backends are not trusted for final geometry validation" });
        continue;
      }
      const backend = this.backends.find((b) => b.capabilities.kind === kind);
      if (!backend) {
        rejected.push({ kind, reason: "not registered" });
        continue;
      }
      if (!backend.capabilities.available) {
        rejected.push({ kind, reason: backend.capabilities.reason ?? "unavailable" });
        continue;
      }
      if (!backend.supports(request.kernel)) {
        rejected.push({ kind, reason: `does not implement ${request.kernel}` });
        continue;
      }
      return {
        backend: kind,
        reason:
          request.size < threshold
            ? `size ${request.size} < crossover ${threshold}: lowest-overhead backend that supports ${request.kernel}`
            : measured
              ? `size ${request.size} >= measured crossover ${measured.crossoverSize}: ${measured.best} measured fastest`
              : `size ${request.size} >= default crossover ${threshold}: first available in preference order`,
        rejected,
      };
    }

    // Total fallback: the TypeScript reference always exists in-process.
    const ts = this.backends.find((b) => b.capabilities.kind === "typescript" && b.capabilities.available);
    if (ts) {
      rejected.push({ kind: "typescript", reason: "fallback" });
      return { backend: "typescript", reason: "fallback: no preferred backend available", rejected };
    }
    throw new Error("no compute backend can serve this request (the TypeScript reference must always be registered)");
  }

  /** Route and dispatch through a typed method, honouring cancellation and fallback. */
  async dispatch<K extends KernelName, T>(
    request: KernelRequest<K>,
    run: (backend: ComputeBackend) => Promise<DispatchResult<T>>,
    fallback: (backend: ComputeBackend) => Promise<DispatchResult<T>>,
    options?: DispatchOptions
  ): Promise<DispatchResult<T> & { decision: RoutingDecision }> {
    const decision = this.route(request);
    const backend = this.backends.find((b) => b.capabilities.kind === decision.backend);
    if (!backend) throw new Error(`routed to unregistered backend ${decision.backend}`);

    if (options?.signal?.aborted) {
      return {
        ok: false,
        error: { code: "aborted", message: "dispatch aborted before start" },
        elapsedMs: 0,
        backend: decision.backend,
        decision,
      };
    }

    const result = await run(backend);
    // Degrade gracefully: if the chosen backend failed for availability reasons, the
    // reference backend still produces a correct answer, and we say so.
    const recoverable = !result.ok && (result.error.code === "unavailable" || result.error.code === "unsupported-kernel" || result.error.code === "device-lost");
    if (recoverable && backend.capabilities.kind !== "typescript") {
      const ts = this.backends.find((b) => b.capabilities.kind === "typescript" && b.capabilities.available);
      if (ts) {
        const fb = await fallback(ts);
        return { ...fb, decision: { ...decision, reason: `${decision.reason}; fell back because ${result.error.message}` } };
      }
    }
    return { ...result, decision };
  }

  async disposeAll(): Promise<void> {
    for (const b of this.backends) {
      try {
        await b.dispose();
      } catch {
        // A failing dispose must not prevent the others from releasing resources.
      }
    }
  }
}
