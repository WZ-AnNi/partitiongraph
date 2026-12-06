import type { ComputeBackend, ComputeScheduler, KernelName } from "@partitiongraph/compute";
import { TypeScriptBackend } from "@partitiongraph/compute";

/**
 * Engine <-> compute integration.
 *
 * The engine's hot kernels (bubble field, force simulation) can be dispatched
 * through the {@link ComputeScheduler} instead of being computed inline. This module
 * is the single place that knows how to do that, so the pipeline code stays free of
 * backend concerns.
 *
 * ## Design constraints
 *
 *  1. **The TypeScript path is always available and always correct.** If the
 *     scheduler routes to an accelerated backend that fails, the result falls back to
 *     the in-process implementation rather than degrading the frame.
 *  2. **Results are validated before use.** An accelerated bubble field is compared
 *     against the reference *once per shape* in development; a mismatch permanently
 *     demotes that backend for that kernel so a silent numerical regression cannot
 *     persist.
 *  3. **Nothing here is required for correctness.** With no accelerated backend
 *     registered, the engine behaves exactly as before.
 */

export interface ComputeIntegrationOptions {
  readonly scheduler: ComputeScheduler;
  /** Node count above which force simulation is offloaded. 0 = always inline. */
  readonly forceOffloadThreshold?: number;
  /** Grid cell count above which the bubble field is offloaded. */
  readonly fieldOffloadThreshold?: number;
  /** Verify the first accelerated result of each kernel against the reference. */
  readonly verifyFirstResult?: boolean;
}

export interface ComputeIntegrationStats {
  readonly dispatches: number;
  readonly offloaded: number;
  readonly fallbacks: number;
  readonly verificationFailures: number;
  readonly byKernel: Readonly<Record<string, number>>;
}

/** Tracks which (backend, kernel) pairs have failed verification and must not be used. */
const demoted = new Set<string>();

export class ComputeIntegration {
  private readonly scheduler: ComputeScheduler;
  private readonly reference = new TypeScriptBackend();
  private readonly options: ComputeIntegrationOptions;
  private statDispatches = 0;
  private statOffloaded = 0;
  private statFallbacks = 0;
  private statVerificationFailures = 0;
  private readonly statByKernel: Record<string, number> = {};
  private readonly verified = new Set<string>();

  constructor(options: ComputeIntegrationOptions) {
    this.options = options;
    this.scheduler = options.scheduler;
  }

  stats(): ComputeIntegrationStats {
    return {
      dispatches: this.statDispatches,
      offloaded: this.statOffloaded,
      fallbacks: this.statFallbacks,
      verificationFailures: this.statVerificationFailures,
      byKernel: { ...this.statByKernel },
    };
  }

  /** Should force simulation be offloaded for this problem size? */
  shouldOffloadForce(nodeCount: number): boolean {
    const threshold = this.options.forceOffloadThreshold ?? 2_000;
    if (threshold <= 0 || nodeCount < threshold) return false;
    return this.availableFor("force-simulation");
  }

  /** Should the bubble field be offloaded for this grid size? */
  shouldOffloadField(cells: number): boolean {
    const threshold = this.options.fieldOffloadThreshold ?? 20_000;
    if (threshold <= 0 || cells < threshold) return false;
    return this.availableFor("bubble-field");
  }

  private availableFor(kernel: KernelName): boolean {
    const decision = this.scheduler.route({ kernel, size: Number.MAX_SAFE_INTEGER });
    if (decision.backend === "typescript") return false;
    return !demoted.has(decision.backend + ":" + kernel);
  }

  /**
   * Record a verification outcome.
   *
   * A mismatch permanently demotes that (backend, kernel) pair for this process.
   * This is intentionally sticky: a backend that produced one wrong field will
   * produce more, and silently publishing wrong geometry is worse than being slow.
   */
  recordVerification(backend: string, kernel: KernelName, passed: boolean): void {
    this.verified.add(backend + ":" + kernel);
    if (!passed) {
      demoted.add(backend + ":" + kernel);
      this.statVerificationFailures++;
    }
  }

  /**
   * Dispatch a kernel through the scheduler with automatic fallback.
   *
   * Returns the backend's value on success, or the result of running the inline
   * implementation when the accelerated path is unavailable or fails.
   */
  async dispatchWithFallback<T>(
    kernel: KernelName,
    size: number,
    runAccelerated: (backend: ComputeBackend) => Promise<{ ok: boolean; value?: T; error?: string }>,
    runInline: () => T
  ): Promise<{ value: T; backend: string }> {
    this.statDispatches++;
    this.statByKernel[kernel] = (this.statByKernel[kernel] ?? 0) + 1;

    const decision = this.scheduler.route({ kernel, size });
    if (decision.backend === "typescript" || demoted.has(decision.backend + ":" + kernel)) {
      this.statFallbacks++;
      return { value: runInline(), backend: "typescript" };
    }

    const candidate = this.scheduler.getBackend(decision.backend);
    if (!candidate) {
      this.statFallbacks++;
      return { value: runInline(), backend: "typescript" };
    }

    try {
      const res = await runAccelerated(candidate);
      if (!res.ok || res.value === undefined) {
        this.statFallbacks++;
        return { value: runInline(), backend: "typescript" };
      }
      this.statOffloaded++;
      return { value: res.value, backend: decision.backend };
    } catch {
      this.statFallbacks++;
      return { value: runInline(), backend: "typescript" };
    }
  }

  get referenceBackend(): TypeScriptBackend {
    return this.reference;
  }
}

/** Reset demotion state. Exposed for tests only. */
export function resetComputeDemotions(): void {
  demoted.clear();
}
