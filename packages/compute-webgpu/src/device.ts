/**
 * WebGPU device lifecycle, buffer pooling and cache management.
 *
 * ## Why this module exists as its own layer
 *
 * A WebGPU backend that creates a device, buffers and pipelines per dispatch is
 * dominated by setup cost and leaks GPU memory. Everything expensive is therefore
 * owned here, once per backend instance:
 *
 *  - **One device**, requested lazily and rebuilt after a loss.
 *  - **A buffer pool** that reuses allocations by `(usage, size class)`.
 *  - **A pipeline cache** keyed by a stable string.
 *  - **A bind-group cache** keyed by the pipeline plus the exact buffers bound,
 *    so a stable working set reuses one bind group across dispatches.
 *
 * ## Device loss is a state, not an exception
 *
 * `device.lost` resolves when the GPU process dies or the device is destroyed. The
 * promise is observed once, at creation, and turned into a sticky
 * {@link GpuDeviceManager.lostReason}. Every dispatch checks it and fails with
 * `device-lost` carrying that reason, instead of producing garbage silently.
 *
 * ## WebGPU types
 *
 * TypeScript's DOM lib does not ship WebGPU types and this repo deliberately takes
 * no dependency on `@webgpu/types`. The handful of members actually used are
 * declared below as minimal structural interfaces; anything reached through
 * `navigator.gpu` is cast at that single boundary. Usage/map-mode constants are
 * numeric literals so this module never touches the `GPUBufferUsage` globals.
 */

// ---------------------------------------------------------------------------
// Minimal structural WebGPU surface (only what this backend uses)
// ---------------------------------------------------------------------------

/** GPU buffer usage bits, matching the WebGPU spec values. */
export const GPU_BUFFER_USAGE = {
  MAP_READ: 0x0001,
  MAP_WRITE: 0x0002,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
  INDIRECT: 0x0100,
  QUERY_RESOLVE: 0x0200,
} as const;

/** GPU map mode bits, matching the WebGPU spec values. */
export const GPU_MAP_MODE = { READ: 0x0001, WRITE: 0x0002 } as const;

export interface GpuBufferLike {
  readonly size: number;
  readonly usage: number;
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

export interface GpuShaderModuleLike {
  readonly __brand?: "GPUShaderModule";
}

export interface GpuBindGroupLayoutLike {
  readonly __brand?: "GPUBindGroupLayout";
}

export interface GpuBindGroupLike {
  readonly __brand?: "GPUBindGroup";
}

export interface GpuComputePipelineLike {
  getBindGroupLayout(index: number): GpuBindGroupLayoutLike;
}

export interface GpuCommandBufferLike {
  readonly __brand?: "GPUCommandBuffer";
}

export interface GpuComputePassLike {
  setPipeline(pipeline: GpuComputePipelineLike): void;
  setBindGroup(index: number, bindGroup: GpuBindGroupLike): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

export interface GpuCommandEncoderLike {
  beginComputePass(descriptor?: { label?: string }): GpuComputePassLike;
  copyBufferToBuffer(
    source: GpuBufferLike,
    sourceOffset: number,
    destination: GpuBufferLike,
    destinationOffset: number,
    size: number
  ): void;
  finish(): GpuCommandBufferLike;
}

export interface GpuQueueLike {
  writeBuffer(
    buffer: GpuBufferLike,
    bufferOffset: number,
    data: ArrayBufferView | ArrayBuffer,
    dataOffset?: number,
    size?: number
  ): void;
  submit(commandBuffers: readonly GpuCommandBufferLike[]): void;
  onSubmittedWorkDone(): Promise<void>;
}

export interface GpuDeviceLostInfoLike {
  readonly reason?: string;
  readonly message?: string;
}

export interface GpuLimitsLike {
  readonly maxStorageBufferBindingSize?: number;
  readonly maxBufferSize?: number;
  readonly maxComputeWorkgroupsPerDimension?: number;
  readonly maxComputeInvocationsPerWorkgroup?: number;
}

export interface GpuDeviceLike {
  readonly queue: GpuQueueLike;
  readonly lost: Promise<GpuDeviceLostInfoLike>;
  readonly limits?: GpuLimitsLike;
  createBuffer(descriptor: { label?: string; size: number; usage: number; mappedAtCreation?: boolean }): GpuBufferLike;
  createShaderModule(descriptor: { label?: string; code: string }): GpuShaderModuleLike;
  createComputePipeline(descriptor: {
    label?: string;
    layout: "auto" | unknown;
    compute: { module: GpuShaderModuleLike; entryPoint: string };
  }): GpuComputePipelineLike;
  createBindGroup(descriptor: {
    label?: string;
    layout: GpuBindGroupLayoutLike;
    entries: readonly { binding: number; resource: { buffer: GpuBufferLike; offset?: number; size?: number } }[];
  }): GpuBindGroupLike;
  createCommandEncoder(descriptor?: { label?: string }): GpuCommandEncoderLike;
  destroy(): void;
}

export interface GpuAdapterInfoLike {
  readonly vendor?: string;
  readonly architecture?: string;
  readonly device?: string;
  readonly description?: string;
}

export interface GpuAdapterLike {
  readonly features?: Iterable<string>;
  readonly limits?: GpuLimitsLike;
  readonly info?: GpuAdapterInfoLike;
  requestDevice(descriptor?: { label?: string }): Promise<GpuDeviceLike>;
}

export interface GpuLike {
  requestAdapter(options?: { powerPreference?: string; forceFallbackAdapter?: boolean }): Promise<GpuAdapterLike | null>;
  getPreferredCanvasFormat?(): string;
}

/** Read `navigator.gpu` without assuming it exists (Node, unsupported browsers). */
export function getNavigatorGpu(): GpuLike | undefined {
  const g = globalThis as unknown as { navigator?: { gpu?: unknown } };
  const gpu = g.navigator?.gpu;
  return gpu ? (gpu as GpuLike) : undefined;
}

/**
 * Copy the adapter identity into a plain object.
 *
 * `GPUAdapter.info` exposes its members as prototype getters in Chromium, so
 * `{ ...info }` and `JSON.stringify(info)` both produce `{}` - verified against
 * system Chrome, where spreading reported an empty adapter while the named getters
 * reported `intel` / `gen-12lp`. Each field is therefore read through its getter.
 */
export function readAdapterInfo(adapter: GpuAdapterLike): GpuAdapterInfoLike {
  const info = adapter.info;
  if (!info) return {};
  const read = (key: "vendor" | "architecture" | "device" | "description"): string | undefined => {
    try {
      const value = info[key];
      return typeof value === "string" && value.length > 0 ? value : undefined;
    } catch {
      return undefined;
    }
  };
  return {
    vendor: read("vendor"),
    architecture: read("architecture"),
    device: read("device"),
    description: read("description"),
  };
}

// ---------------------------------------------------------------------------
// Device manager
// ---------------------------------------------------------------------------

/** Outcome of bringing the device up. */
export type GpuInitResult =
  | { readonly ok: true; readonly adapterInfo: GpuAdapterInfoLike; readonly features: readonly string[] }
  | {
      readonly ok: false;
      readonly code: "unavailable" | "device-lost" | "out-of-memory";
      readonly message: string;
    };

export type GpuDeviceState = "idle" | "ready" | "lost" | "disposed";

export interface GpuPoolStats {
  /** Buffers currently handed out. */
  readonly checkedOut: number;
  /** Buffers sitting in the pool for reuse. */
  readonly pooled: number;
  /** Bytes retained by pooled buffers. */
  readonly pooledBytes: number;
  /** Buffers created over the manager's lifetime. */
  readonly created: number;
  /** Acquire requests served from the pool rather than a fresh allocation. */
  readonly reused: number;
  readonly pipelines: number;
  readonly bindGroups: number;
}

/** Soft cap on retained pooled bytes, so a one-off huge dispatch cannot pin memory. */
const DEFAULT_MAX_POOLED_BYTES = 64 * 1024 * 1024;

/**
 * Conservative WebGPU baseline limits, used before a device exists.
 *
 * These are the spec's guaranteed minimums, not this hardware's capabilities - the
 * real adapter limits replace them once `init()` succeeds.
 */
const DEFAULT_LIMITS: GpuLimitsLike = {
  maxStorageBufferBindingSize: 128 * 1024 * 1024,
  maxBufferSize: 256 * 1024 * 1024,
  maxComputeWorkgroupsPerDimension: 65535,
  maxComputeInvocationsPerWorkgroup: 256,
};

/** Smallest bucket used by the pool, so tiny allocations do not thrash. */
const MIN_BUCKET_BYTES = 256;

function bucketSize(byteSize: number): number {
  const aligned = Math.max(MIN_BUCKET_BYTES, Math.ceil(byteSize / 4) * 4);
  // Round up to the next power of two so near-identical requests share a buffer.
  return 2 ** Math.ceil(Math.log2(aligned));
}

function now(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}

/**
 * Owns the GPU device and every long-lived GPU object derived from it.
 *
 * Callers must await a single `init()`; dispatches issued afterwards reuse the same
 * device. Dispatches after `dispose()` fail fast rather than using a destroyed device.
 */
export class GpuDeviceManager {
  private adapter: GpuAdapterLike | null = null;
  private device: GpuDeviceLike | null = null;
  private stateValue: GpuDeviceState = "idle";
  private adapterInfoValue: GpuAdapterInfoLike = {};
  private featuresValue: readonly string[] = [];
  private lostReasonValue: string | null = null;

  private readonly pooled = new Map<string, GpuBufferLike[]>();
  private readonly checkedOut = new Set<GpuBufferLike>();
  private readonly bufferIds = new WeakMap<GpuBufferLike, number>();
  private readonly pipelines = new Map<string, GpuComputePipelineLike>();
  private readonly bindGroups = new Map<string, GpuBindGroupLike>();
  private nextBufferId = 1;
  private pooledBytesTotal = 0;
  private createdCount = 0;
  private reusedCount = 0;
  private readonly maxPooledBytes: number;

  constructor(options: { readonly maxPooledBytes?: number } = {}) {
    this.maxPooledBytes = options.maxPooledBytes ?? DEFAULT_MAX_POOLED_BYTES;
  }

  get deviceState(): GpuDeviceState {
    return this.stateValue;
  }

  /** Why the device was lost, if it was. Sticky until a successful re-init. */
  get lostReason(): string | null {
    return this.lostReasonValue;
  }

  get isReady(): boolean {
    return this.stateValue === "ready" && this.device !== null;
  }

  get adapterInfo(): GpuAdapterInfoLike {
    return this.adapterInfoValue;
  }

  get features(): readonly string[] {
    return this.featuresValue;
  }

  /** The live device. Throws if called before a successful init - never returns null silently. */
  requireDevice(): GpuDeviceLike {
    if (!this.device || this.stateValue !== "ready") {
      const why =
        this.stateValue === "lost" ? ` (device lost: ${this.lostReasonValue ?? "unknown reason"})` : "";
      throw new Error(`WebGPU device is not ready${why}`);
    }
    return this.device;
  }

  /** Adapter limits, or the WebGPU baseline defaults before a device exists. */
  limits(): GpuLimitsLike {
    return this.adapter?.limits ?? DEFAULT_LIMITS;
  }

  /**
   * Request an adapter and device.
   *
   * Returns a value instead of throwing so the backend can surface the real reason
   * (`navigator.gpu` missing, `requestAdapter()` returning null, `requestDevice`
   * rejecting) as a `DispatchError` rather than an opaque exception.
   */
  async init(): Promise<GpuInitResult> {
    if (this.stateValue === "disposed") {
      return { ok: false, code: "unavailable", message: "WebGPU device manager has been disposed" };
    }
    if (this.stateValue === "ready" && this.device) {
      return { ok: true, adapterInfo: this.adapterInfoValue, features: this.featuresValue };
    }

    const gpu = getNavigatorGpu();
    if (!gpu) {
      this.stateValue = "idle";
      return {
        ok: false,
        code: "unavailable",
        message: "navigator.gpu is undefined (requires a WebGPU-capable browser and a secure context)",
      };
    }

    let adapter: GpuAdapterLike | null;
    try {
      adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
    } catch (err) {
      return {
        ok: false,
        code: "unavailable",
        message: `navigator.gpu.requestAdapter() threw: ${err instanceof Error ? err.message : String(err)}`,
      };
    }
    if (!adapter) {
      return {
        ok: false,
        code: "unavailable",
        message: "navigator.gpu.requestAdapter() returned null (no compatible GPU adapter)",
      };
    }

    let device: GpuDeviceLike;
    try {
      // Request the adapter's per-stage storage-buffer limit when it exceeds the
      // guaranteed 8. Shipped kernels stay within 8 so they run everywhere; asking for
      // more only avoids a needless ceiling for future kernels.
      let requiredLimits: Record<string, number> | undefined;
      try {
        const lim = (adapter as unknown as { limits?: { maxStorageBuffersPerShaderStage?: number } }).limits;
        const want = lim?.maxStorageBuffersPerShaderStage;
        if (typeof want === "number" && want > 8) requiredLimits = { maxStorageBuffersPerShaderStage: want };
      } catch {
        requiredLimits = undefined;
      }
      device = await adapter.requestDevice({
        label: "partitiongraph-compute-webgpu",
        ...(requiredLimits ? { requiredLimits } : {}),
      } as { label?: string });
    } catch (err) {
      return {
        ok: false,
        code: "unavailable",
        message: `adapter.requestDevice() rejected: ${err instanceof Error ? err.message : String(err)}`,
      };
    }

    this.adapter = adapter;
    this.device = device;
    this.adapterInfoValue = readAdapterInfo(adapter);
    this.featuresValue = adapter.features ? Array.from(adapter.features) : [];
    this.stateValue = "ready";
    this.lostReasonValue = null;

    // Observe loss once. The handler only flips state; nothing is retried implicitly,
    // because the caller owns the decision to rebuild.
    void device.lost.then(
      (info) => {
        // A `destroy()` we initiated also resolves this promise; dispose() already set
        // the state to "disposed" and must not be downgraded to "lost".
        if (this.stateValue === "disposed") return;
        this.stateValue = "lost";
        this.lostReasonValue = describeLoss(info);
        this.pipelines.clear();
        this.bindGroups.clear();
        // Buffers belonging to a dead device are unusable; drop them without touching
        // destroy() (a no-op on an already-lost device).
        this.pooled.clear();
        this.checkedOut.clear();
        this.pooledBytesTotal = 0;
      },
      (err: unknown) => {
        if (this.stateValue === "disposed") return;
        this.stateValue = "lost";
        this.lostReasonValue = `device.lost rejected: ${err instanceof Error ? err.message : String(err)}`;
      }
    );

    return { ok: true, adapterInfo: this.adapterInfoValue, features: this.featuresValue };
  }

  /**
   * Acquire a buffer of at least `byteSize`, reusing a pooled one when possible.
   *
   * The returned buffer may be larger than requested; callers address it by their own
   * logical size and never assume `buffer.size === byteSize`.
   */
  acquireBuffer(byteSize: number, usage: number, label?: string): GpuBufferLike {
    const device = this.requireDevice();
    if (!Number.isFinite(byteSize) || byteSize <= 0) {
      throw new Error(`acquireBuffer: byteSize must be a positive finite number, got ${byteSize}`);
    }
    const bucket = bucketSize(byteSize);
    const key = `${usage}:${bucket}`;
    const bucketList = this.pooled.get(key);
    if (bucketList && bucketList.length > 0) {
      const buffer = bucketList.pop() as GpuBufferLike;
      this.pooledBytesTotal -= buffer.size;
      this.checkedOut.add(buffer);
      this.reusedCount++;
      return buffer;
    }
    const buffer = device.createBuffer({ label: label ?? `pooled-${bucket}`, size: bucket, usage });
    this.bufferIds.set(buffer, this.nextBufferId++);
    this.checkedOut.add(buffer);
    this.createdCount++;
    return buffer;
  }

  /** Return a buffer to the pool (or destroy it when the pool is full). */
  releaseBuffer(buffer: GpuBufferLike): void {
    if (!this.checkedOut.delete(buffer)) return;
    if (this.stateValue !== "ready") {
      // Dead device: destroying is pointless but harmless; just forget it.
      return;
    }
    const key = `${buffer.usage}:${buffer.size}`;
    if (this.pooledBytesTotal + buffer.size > this.maxPooledBytes) {
      buffer.destroy();
      return;
    }
    const list = this.pooled.get(key) ?? [];
    list.push(buffer);
    this.pooled.set(key, list);
    this.pooledBytesTotal += buffer.size;
  }

  /** Identity of a buffer, used to key bind groups by the buffers actually bound. */
  bufferId(buffer: GpuBufferLike): number {
    const existing = this.bufferIds.get(buffer);
    if (existing !== undefined) return existing;
    const id = this.nextBufferId++;
    this.bufferIds.set(buffer, id);
    return id;
  }

  /** Whether a pipeline with this key is already compiled. */
  hasPipeline(key: string): boolean {
    return this.pipelines.has(key);
  }

  /** Get or compile a compute pipeline for `key`. Compilation is cached forever. */
  getPipeline(key: string, create: () => GpuComputePipelineLike): GpuComputePipelineLike {
    const cached = this.pipelines.get(key);
    if (cached) return cached;
    const pipeline = create();
    this.pipelines.set(key, pipeline);
    return pipeline;
  }

  /** Get or create a bind group for `key`. */
  getBindGroup(key: string, create: () => GpuBindGroupLike): GpuBindGroupLike {
    const cached = this.bindGroups.get(key);
    if (cached) return cached;
    const bindGroup = create();
    this.bindGroups.set(key, bindGroup);
    return bindGroup;
  }

  stats(): GpuPoolStats {
    let pooledCount = 0;
    for (const list of this.pooled.values()) pooledCount += list.length;
    return {
      checkedOut: this.checkedOut.size,
      pooled: pooledCount,
      pooledBytes: this.pooledBytesTotal,
      created: this.createdCount,
      reused: this.reusedCount,
      pipelines: this.pipelines.size,
      bindGroups: this.bindGroups.size,
    };
  }

  /** Destroy every buffer, drop caches and tear the device down. Idempotent. */
  dispose(): void {
    if (this.stateValue === "disposed") return;
    this.stateValue = "disposed";
    for (const list of this.pooled.values()) for (const buffer of list) buffer.destroy();
    this.pooled.clear();
    for (const buffer of this.checkedOut) buffer.destroy();
    this.checkedOut.clear();
    this.pooledBytesTotal = 0;
    this.pipelines.clear();
    this.bindGroups.clear();
    this.device?.destroy();
    this.device = null;
    this.adapter = null;
    // adapterInfoValue is intentionally kept: it records which adapter ran, holds no
    // GPU resources, and stays useful after teardown.
  }
}

function describeLoss(info: GpuDeviceLostInfoLike): string {
  const reason = info.reason ? String(info.reason) : "unknown";
  const message = info.message ? String(info.message) : "no message from the GPU process";
  return `device lost (reason: ${reason}): ${message}`;
}

/** Convenience: time a block in milliseconds. */
export function measureMs<T>(fn: () => T): { value: T; ms: number } {
  const started = now();
  const value = fn();
  return { value, ms: now() - started };
}
