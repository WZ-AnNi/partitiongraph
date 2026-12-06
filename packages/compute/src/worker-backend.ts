import type { ComputeBackend } from "./interface.js";
import type {
  BackendCapabilities,
  BubbleFieldInput,
  BubbleFieldOutput,
  CollisionCandidatesInput,
  CollisionCandidatesOutput,
  ConstraintProjectionInput,
  ConstraintProjectionOutput,
  DispatchError,
  DispatchOptions,
  DispatchResult,
  ForceSimulationInput,
  ForceSimulationOutput,
  KernelName,
  MarchingSquaresInput,
  MarchingSquaresOutput,
  PolygonDistanceBatchInput,
  PolygonDistanceBatchOutput,
  PolygonIntersectionBatchInput,
  PolygonIntersectionBatchOutput,
  PolygonOffsetBatchInput,
  PolygonOffsetBatchOutput,
  SpatialHashBuildInput,
  SpatialHashBuildOutput,
  QuadtreeBuildInput,
  QuadtreeBuildOutput,
  SplineBatchInput,
  SplineBatchOutput,
  VectorOpsBatchInput,
  VectorOpsBatchOutput,
} from "./types.js";
import { TypeScriptBackend } from "./typescript-backend.js";
import type { WorkerRequest, WorkerResponse, WorkerResult } from "./worker-protocol.js";
import { collectTransferables } from "./worker-protocol.js";

/**
 * Worker-pool compute backend.
 *
 * ## What this actually buys
 *
 * A worker does **not** make a kernel faster — the reference kernels are already
 * the CPU implementation. What it buys is *non-blocking execution*: the main thread
 * stays responsive while layout/geometry runs, which is the real problem at 5k+
 * nodes where a frame exceeds 16ms.
 *
 * This is measured and reported honestly as "off-thread", never as "faster".
 *
 * ## Design
 *
 *  - A fixed pool of `poolSize` workers, each running `worker-entry`.
 *  - Buffers are **transferred**, not cloned, so there is no copy cost — but
 *    ownership moves, so every call copies its input first (the caller's arrays must
 *    survive). That copy is the honest cost of this backend and is reported.
 *  - Requests are matched to responses by monotonic id; abort rejects the pending
 *    promise without killing the worker (the worker finishes and its result is
 *    discarded).
 *  - If workers are unavailable (no `Worker` global, e.g. Node without
 *    `worker_threads` shim), the backend reports `available: false` with the reason
 *    and every dispatch returns `unavailable` — it does *not* silently run
 *    synchronously and pretend to be off-thread.
 */

const KERNELS: readonly KernelName[] = [
  "force-simulation",
  "collision-candidates",
  "polygon-distance-batch",
  "bubble-field",
  "marching-squares",
  "constraint-projection",
];

interface Pending {
  resolve(response: WorkerResponse): void;
  reject(error: DispatchError): void;
  timer?: ReturnType<typeof setTimeout>;
  aborted: boolean;
}

/** Minimal structural type for a Worker, so this compiles under DOM and WebWorker libs. */
interface WorkerLike {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  terminate(): void;
  addEventListener(type: "message", listener: (ev: { data: WorkerResponse }) => void): void;
  addEventListener(type: "error", listener: (ev: { message?: string }) => void): void;
}

export interface WorkerBackendOptions {
  /** Number of workers. Defaults to hardwareConcurrency - 1, clamped to [1, 8]. */
  readonly poolSize?: number;
  /** Factory creating a Worker for the given entry URL. */
  readonly createWorker?: () => WorkerLike;
  /** URL of the built worker entry. */
  readonly workerUrl?: string | URL;
}

export class WorkerBackend implements ComputeBackend {
  readonly capabilities: BackendCapabilities;
  private readonly options: WorkerBackendOptions;
  private readonly pool: WorkerLike[] = [];
  private readonly pending = new Map<number, Pending>();
  private nextId = 1;
  private nextWorker = 0;
  private initialised = false;
  private readonly transferCost = new Map<KernelName, number>();
  private static readonly FALLBACK = new TypeScriptBackend();

  constructor(options: WorkerBackendOptions = {}) {
    this.options = options;
    const size = this.resolvePoolSize();
    const hasWorker = typeof (globalThis as { Worker?: unknown }).Worker !== "undefined" || options.createWorker !== undefined;
    this.capabilities = hasWorker
      ? {
          kind: "ts-worker",
          available: true,
          parallelism: size,
          supportsLargeBuffers: true,
          transferCostly: false,
          // The kernels are the same reference implementation, so results are
          // bit-identical to the TypeScript backend.
          deterministic: true,
          kernels: KERNELS,
        }
      : {
          kind: "ts-worker",
          available: false,
          reason:
            "no Worker global available and no createWorker factory supplied (Node needs a worker_threads shim; browsers need a built worker entry)",
          parallelism: 0,
          supportsLargeBuffers: false,
          transferCostly: false,
          deterministic: true,
          kernels: KERNELS,
        };
  }

  private resolvePoolSize(): number {
    if (this.options.poolSize !== undefined) return Math.max(1, Math.min(32, this.options.poolSize));
    const hc = (globalThis as { navigator?: { hardwareConcurrency?: number } }).navigator?.hardwareConcurrency ?? 2;
    return Math.max(1, Math.min(8, hc - 1));
  }

  supports(kernel: KernelName): boolean {
    return KERNELS.includes(kernel);
  }

  async init(): Promise<DispatchResult<void>> {
    const started = performanceNow();
    if (!this.capabilities.available) {
      return {
        ok: false,
        error: { code: "unavailable", message: this.capabilities.reason ?? "worker backend unavailable" },
        elapsedMs: 0,
        backend: "ts-worker",
      };
    }
    if (this.initialised) {
      return { ok: true, value: undefined, elapsedMs: performanceNow() - started, backend: "ts-worker" };
    }
    try {
      for (let i = 0; i < this.capabilities.parallelism; i++) {
        const worker = this.spawn();
        this.pool.push(worker);
        // Wait for readiness so the first dispatch does not race initialisation.
        await this.send(worker, { type: "init", id: this.nextId++ });
      }
      this.initialised = true;
      return { ok: true, value: undefined, elapsedMs: performanceNow() - started, backend: "ts-worker" };
    } catch (err) {
      return {
        ok: false,
        error: { code: "unavailable", message: `worker pool init failed: ${err instanceof Error ? err.message : String(err)}` },
        elapsedMs: performanceNow() - started,
        backend: "ts-worker",
      };
    }
  }

  private spawn(): WorkerLike {
    // The listeners MUST be attached for both construction paths. Returning an
    // injected worker early without wiring them silently drops every response and
    // makes init() hang forever — a real defect caught while benchmarking.
    const worker = this.options.createWorker
      ? this.options.createWorker()
      : (() => {
          const url = this.options.workerUrl ?? new URL("./worker-entry.js", import.meta.url);
          const WorkerCtor = (
            globalThis as unknown as { Worker: new (url: URL | string, opts?: { type?: string }) => WorkerLike }
          ).Worker;
          return new WorkerCtor(url, { type: "module" });
        })();
    worker.addEventListener("message", (ev) => this.onMessage(ev.data));
    worker.addEventListener("error", (ev) => this.onWorkerError(ev.message ?? "worker error"));
    return worker;
  }

  private onMessage(response: WorkerResponse): void {
    const pending = this.pending.get(response.id);
    if (!pending) return;
    this.pending.delete(response.id);
    if (pending.timer) clearTimeout(pending.timer);
    if (pending.aborted) {
      pending.reject({ code: "aborted", message: "dispatch aborted" });
      return;
    }
    pending.resolve(response);
  }

  private onWorkerError(message: string): void {
    for (const [id, pending] of this.pending) {
      if (pending.timer) clearTimeout(pending.timer);
      pending.reject({ code: "device-lost", message });
      this.pending.delete(id);
    }
  }

  private send(worker: WorkerLike, request: WorkerRequest, options?: DispatchOptions): Promise<WorkerResponse> {
    return new Promise<WorkerResponse>((resolve, reject) => {
      const entry: Pending = { resolve, reject, aborted: false };
      if (options?.timeBudgetMs) {
        entry.timer = setTimeout(() => {
          const p = this.pending.get(request.id);
          if (p) {
            p.aborted = true;
            this.pending.delete(request.id);
            reject({ code: "timeout", message: `dispatch exceeded ${options.timeBudgetMs}ms` });
          }
        }, options.timeBudgetMs);
      }
      if (options?.signal) {
        options.signal.addEventListener(
          "abort",
          () => {
            const p = this.pending.get(request.id);
            if (p) {
              p.aborted = true;
              this.pending.delete(request.id);
              if (p.timer) clearTimeout(p.timer);
              reject({ code: "aborted", message: "dispatch aborted" });
            }
          },
          { once: true }
        );
      }
      this.pending.set(request.id, entry);
      worker.postMessage(request, collectTransferables(request));
    });
  }

  /** Round-robin worker selection. */
  private pick(): WorkerLike {
    const worker = this.pool[this.nextWorker % this.pool.length];
    this.nextWorker++;
    return worker;
  }

  private noteTransfer(kernel: KernelName, bytes: number): void {
    this.transferCost.set(kernel, (this.transferCost.get(kernel) ?? 0) + bytes);
  }

  /** Measured bytes copied into workers per kernel (the honest overhead of this backend). */
  transferBytes(kernel: KernelName): number {
    return this.transferCost.get(kernel) ?? 0;
  }

  // -- kernel dispatch -------------------------------------------------------

  private async run(
    kernel: KernelName,
    payload: WorkerRequest extends { type: "dispatch"; payload: infer P } ? P : never,
    options?: DispatchOptions
  ): Promise<DispatchResult<WorkerResult>> {
    const started = performanceNow();
    if (!this.capabilities.available || !this.initialised) {
      return {
        ok: false,
        error: { code: "unavailable", message: this.capabilities.reason ?? "worker backend not initialised" },
        elapsedMs: performanceNow() - started,
        backend: "ts-worker",
      };
    }
    try {
      const response = await this.send(this.pick(), { type: "dispatch", id: this.nextId++, kernel, payload }, options);
      const elapsed = performanceNow() - started;
      if (response.type === "error") {
        return { ok: false, error: { code: response.code as DispatchError["code"], message: response.message }, elapsedMs: elapsed, backend: "ts-worker" };
      }
      if (response.type !== "result") {
        return { ok: false, error: { code: "invalid-input", message: `unexpected worker response ${response.type}` }, elapsedMs: elapsed, backend: "ts-worker" };
      }
      return { ok: true, value: response.result, elapsedMs: elapsed, backend: "ts-worker" };
    } catch (err) {
      const e = err as DispatchError | Error;
      const code = "code" in e && typeof (e as DispatchError).code === "string" ? (e as DispatchError).code : "unavailable";
      const message = "message" in e && typeof (e as DispatchError).message === "string" ? (e as DispatchError).message : String(err);
      return { ok: false, error: { code: code as DispatchError["code"], message }, elapsedMs: performanceNow() - started, backend: "ts-worker" };
    }
  }

  async forceSimulation(input: ForceSimulationInput, options?: DispatchOptions): Promise<DispatchResult<ForceSimulationOutput>> {
    // The caller's arrays must survive the transfer, so copy them (counted as cost).
    const payload = {
      kernel: "force-simulation" as const,
      input: {
        count: input.count,
        x: Float32Array.from(input.x),
        y: Float32Array.from(input.y),
        vx: Float32Array.from(input.vx),
        vy: Float32Array.from(input.vy),
        radius: Float32Array.from(input.radius),
        mass: Float32Array.from(input.mass),
        fixed: Uint8Array.from(input.fixed),
        cluster: Int32Array.from(input.cluster),
        edgeEndpoints: Int32Array.from(input.edgeEndpoints),
        edgeWeight: Float32Array.from(input.edgeWeight),
        params: input.params,
      },
    };
    this.noteTransfer(
      "force-simulation",
      payload.input.x.byteLength * 6 + payload.input.fixed.byteLength + payload.input.cluster.byteLength + payload.input.edgeEndpoints.byteLength
    );
    const res = await this.run("force-simulation", payload as never, options);
    if (!res.ok) return res;
    const v = res.value;
    if (v.kernel !== "force-simulation") {
      return { ok: false, error: { code: "invalid-input", message: "worker returned wrong kernel result" }, elapsedMs: res.elapsedMs, backend: "ts-worker" };
    }
    return { ok: true, value: { x: v.x, y: v.y, vx: v.vx, vy: v.vy }, elapsedMs: res.elapsedMs, backend: "ts-worker" };
  }

  async collisionCandidates(input: CollisionCandidatesInput, options?: DispatchOptions): Promise<DispatchResult<CollisionCandidatesOutput>> {
    const payload = {
      kernel: "collision-candidates" as const,
      input: {
        count: input.count,
        x: Float32Array.from(input.x),
        y: Float32Array.from(input.y),
        radius: Float32Array.from(input.radius),
        cellSize: input.cellSize,
        padding: input.padding,
      },
    };
    this.noteTransfer("collision-candidates", payload.input.x.byteLength * 3);
    const res = await this.run("collision-candidates", payload as never, options);
    if (!res.ok) return res;
    const v = res.value;
    if (v.kernel !== "collision-candidates") {
      return { ok: false, error: { code: "invalid-input", message: "worker returned wrong kernel result" }, elapsedMs: res.elapsedMs, backend: "ts-worker" };
    }
    return { ok: true, value: { pairs: v.pairs, pairCount: v.pairCount }, elapsedMs: res.elapsedMs, backend: "ts-worker" };
  }

  async polygonDistanceBatch(input: PolygonDistanceBatchInput, options?: DispatchOptions): Promise<DispatchResult<PolygonDistanceBatchOutput>> {
    const payload = {
      kernel: "polygon-distance-batch" as const,
      input: {
        vertices: Float32Array.from(input.vertices),
        ringSizes: Int32Array.from(input.ringSizes),
        pairs: Int32Array.from(input.pairs),
      },
    };
    this.noteTransfer("polygon-distance-batch", payload.input.vertices.byteLength + payload.input.pairs.byteLength);
    const res = await this.run("polygon-distance-batch", payload as never, options);
    if (!res.ok) return res;
    const v = res.value;
    if (v.kernel !== "polygon-distance-batch") {
      return { ok: false, error: { code: "invalid-input", message: "worker returned wrong kernel result" }, elapsedMs: res.elapsedMs, backend: "ts-worker" };
    }
    return { ok: true, value: { distances: v.distances }, elapsedMs: res.elapsedMs, backend: "ts-worker" };
  }

  async bubbleField(input: BubbleFieldInput, options?: DispatchOptions): Promise<DispatchResult<BubbleFieldOutput>> {
    const payload = {
      kernel: "bubble-field" as const,
      input: {
        nodeCount: input.nodeCount,
        nodeX: Float32Array.from(input.nodeX),
        nodeY: Float32Array.from(input.nodeY),
        nodeWeight: Float32Array.from(input.nodeWeight),
        cols: input.cols,
        rows: input.rows,
        originX: input.originX,
        originY: input.originY,
        stepX: input.stepX,
        stepY: input.stepY,
        sigma: input.sigma,
        cutoff: input.cutoff,
      },
    };
    this.noteTransfer("bubble-field", payload.input.nodeX.byteLength * 3);
    const res = await this.run("bubble-field", payload as never, options);
    if (!res.ok) return res;
    const v = res.value;
    if (v.kernel !== "bubble-field") {
      return { ok: false, error: { code: "invalid-input", message: "worker returned wrong kernel result" }, elapsedMs: res.elapsedMs, backend: "ts-worker" };
    }
    return { ok: true, value: { values: v.values, peak: v.peak }, elapsedMs: res.elapsedMs, backend: "ts-worker" };
  }

  async marchingSquares(input: MarchingSquaresInput, options?: DispatchOptions): Promise<DispatchResult<MarchingSquaresOutput>> {
    const payload = {
      kernel: "marching-squares" as const,
      input: {
        cols: input.cols,
        rows: input.rows,
        values: Float32Array.from(input.values),
        isoLevel: input.isoLevel,
        insideAbove: input.insideAbove,
        originX: input.originX,
        originY: input.originY,
        stepX: input.stepX,
        stepY: input.stepY,
      },
    };
    this.noteTransfer("marching-squares", payload.input.values.byteLength);
    const res = await this.run("marching-squares", payload as never, options);
    if (!res.ok) return res;
    const v = res.value;
    if (v.kernel !== "marching-squares") {
      return { ok: false, error: { code: "invalid-input", message: "worker returned wrong kernel result" }, elapsedMs: res.elapsedMs, backend: "ts-worker" };
    }
    return { ok: true, value: { segments: v.segments, segmentCount: v.segmentCount, ambiguousCells: v.ambiguousCells }, elapsedMs: res.elapsedMs, backend: "ts-worker" };
  }

  async constraintProjection(input: ConstraintProjectionInput, options?: DispatchOptions): Promise<DispatchResult<ConstraintProjectionOutput>> {
    const payload = {
      kernel: "constraint-projection" as const,
      input: {
        regionCount: input.regionCount,
        centreX: Float32Array.from(input.centreX),
        centreY: Float32Array.from(input.centreY),
        radius: Float32Array.from(input.radius),
        minimumSpacing: input.minimumSpacing,
        iterations: input.iterations,
        relaxation: input.relaxation,
      },
    };
    this.noteTransfer("constraint-projection", payload.input.centreX.byteLength * 3);
    const res = await this.run("constraint-projection", payload as never, options);
    if (!res.ok) return res;
    const v = res.value;
    if (v.kernel !== "constraint-projection") {
      return { ok: false, error: { code: "invalid-input", message: "worker returned wrong kernel result" }, elapsedMs: res.elapsedMs, backend: "ts-worker" };
    }
    return { ok: true, value: { centreX: v.centreX, centreY: v.centreY, corrections: v.corrections }, elapsedMs: res.elapsedMs, backend: "ts-worker" };
  }


  private unsupportedKernel<T>(kernel: KernelName): DispatchResult<T> {
    return {
      ok: false,
      error: { code: "unsupported-kernel", message: `not implemented in the ts-worker backend: ${kernel}` },
      elapsedMs: 0,
      backend: "ts-worker",
    };
  }
  async polygonIntersectionBatch(_i: PolygonIntersectionBatchInput, _o?: DispatchOptions): Promise<DispatchResult<PolygonIntersectionBatchOutput>> { return this.unsupportedKernel("polygon-intersection-batch"); }
  async polygonOffsetBatch(_i: PolygonOffsetBatchInput, _o?: DispatchOptions): Promise<DispatchResult<PolygonOffsetBatchOutput>> { return this.unsupportedKernel("polygon-offset-batch"); }
  async spatialHashBuild(_i: SpatialHashBuildInput, _o?: DispatchOptions): Promise<DispatchResult<SpatialHashBuildOutput>> { return this.unsupportedKernel("spatial-hash-build"); }
  async quadtreeBuild(_i: QuadtreeBuildInput, _o?: DispatchOptions): Promise<DispatchResult<QuadtreeBuildOutput>> { return this.unsupportedKernel("quadtree-build"); }
  async splineBatch(_i: SplineBatchInput, _o?: DispatchOptions): Promise<DispatchResult<SplineBatchOutput>> { return this.unsupportedKernel("spline-batch"); }
  async vectorOpsBatch(_i: VectorOpsBatchInput, _o?: DispatchOptions): Promise<DispatchResult<VectorOpsBatchOutput>> { return this.unsupportedKernel("vector-ops-batch"); }

  async dispose(): Promise<void> {
    for (const worker of this.pool) {
      try {
        worker.terminate();
      } catch {
        // ignore
      }
    }
    this.pool.length = 0;
    this.pending.clear();
    this.initialised = false;
  }

  /** Reference kernels available synchronously for the benchmark's baseline column. */
  static reference(): TypeScriptBackend {
    return WorkerBackend.FALLBACK;
  }
}

function performanceNow(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}
