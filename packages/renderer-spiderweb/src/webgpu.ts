/**
 * WebGPU backend for the spiderweb renderer.
 *
 * Specialised to PartitionGraph on purpose: it assumes exactly four kinds of
 * primitive (SDF node instances, two segment batches, one triangle batch) and does
 * them in five draw calls. No general scene graph, no sprites, no paths.
 *
 * The COMPUTE pipeline is load-bearing, not decorative: it takes the raw node array
 * (x, y, radius, colour) and produces the render instance buffer, transforming each
 * node to clip space and zeroing the radius of nodes outside the viewport. So the
 * CPU uploads raw world data once and never transforms a coordinate or culls a node.
 */

const RENDER_WGSL = `
struct Uniforms {
  clip: vec4<f32>,   // sx, sy, tx, ty  (world -> clip)
  size: vec2<f32>,   // CSS pixels
  zoom: f32,
  edgeHalfPx: f32,   // edge pass only; ignored by the others
  edgeColor: vec4<f32>, // edge pass only (unpacked RGBA)
};
@group(0) @binding(0) var<uniform> u: Uniforms;

fn quadCorner(i: u32) -> vec2<f32> {
  switch i {
    case 0u: { return vec2<f32>(-1.0, -1.0); }
    case 1u: { return vec2<f32>( 1.0, -1.0); }
    case 2u: { return vec2<f32>( 1.0,  1.0); }
    case 3u: { return vec2<f32>(-1.0, -1.0); }
    case 4u: { return vec2<f32>( 1.0,  1.0); }
    default: { return vec2<f32>(-1.0,  1.0); }
  }
}

fn toClip(p: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(p.x * u.clip.x + u.clip.z, p.y * u.clip.y + u.clip.w);
}

struct NOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) color: vec4<f32>,
};

@vertex
fn vsNode(@builtin(vertex_index) vi: u32, @location(0) p: vec3<f32>, @location(1) packed: u32) -> NOut {
  var o: NOut;
  if (p.z <= 0.0) {          // culled by the compute pass
    o.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    o.uv = vec2<f32>(0.0, 0.0);
    o.color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return o;
  }
  let c = quadCorner(vi);
  let rPx = max(1.5, p.z * u.zoom);
  let off = vec2<f32>(c.x * rPx * 2.0 / u.size.x, c.y * rPx * -2.0 / u.size.y);
  o.pos = vec4<f32>(toClip(p.xy) + off, 0.0, 1.0);
  o.uv = c;
  o.color = unpack4x8unorm(packed);
  return o;
}

@fragment
fn fsNode(ino: NOut) -> @location(0) vec4<f32> {
  let d = length(ino.uv);
  let fw = max(fwidth(d), 1e-5);
  let a = 1.0 - smoothstep(1.0 - fw, 1.0, d);
  if (a <= 0.0) { discard; }
  return vec4<f32>(ino.color.rgb, ino.color.a * a);
}

struct SOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) side: f32,
  @location(1) color: vec4<f32>,
};

@vertex
fn vsSeg(@builtin(vertex_index) vi: u32, @location(0) seg: vec4<f32>, @location(1) halfPx: f32, @location(2) packed: u32) -> SOut {
  let a = seg.xy;
  let b = seg.zw;
  var dir = b - a;
  var len = length(dir);
  if (len < 1e-6) { dir = vec2<f32>(1.0, 0.0); len = 1.0; }
  dir = dir / len;
  let nrm = vec2<f32>(-dir.y, dir.x);
  let hw = halfPx / max(u.zoom, 1e-6);
  let ext = dir * hw;
  let c = quadCorner(vi);
  let t = (c.x + 1.0) * 0.5;
  let p = mix(a - ext, b + ext, t) + nrm * (c.y * hw);
  var o: SOut;
  o.pos = vec4<f32>(toClip(p), 0.0, 1.0);
  o.side = c.y;
  o.color = unpack4x8unorm(packed);
  return o;
}

@fragment
fn fsSeg(ino: SOut) -> @location(0) vec4<f32> {
  let fw = max(fwidth(ino.side), 1e-5);
  let a = 1.0 - smoothstep(1.0 - fw, 1.0, abs(ino.side));
  if (a <= 0.0) { discard; }
  return vec4<f32>(ino.color.rgb, ino.color.a * a);
}

struct FOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec4<f32>,
};

@vertex
fn vsFill(@location(0) p: vec2<f32>, @location(1) packed: u32) -> FOut {
  var o: FOut;
  o.pos = vec4<f32>(toClip(p), 0.0, 1.0);
  o.color = unpack4x8unorm(packed);
  return o;
}

@fragment
fn fsFill(ino: FOut) -> @location(0) vec4<f32> {
  return ino.color;
}
`;

const COMPUTE_WGSL = `
struct CParams {
  n: u32,
  sx: f32,
  sy: f32,
  tx: f32,
  ty: f32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};
@group(0) @binding(0) var<uniform> cp: CParams;
@group(0) @binding(1) var<storage, read> raw: array<u32>;
@group(0) @binding(2) var<storage, read_write> inst: array<u32>;

// One invocation per node: transform to clip space and cull off-screen nodes by
// zeroing their radius (the vertex shader then emits a degenerate triangle).
@compute @workgroup_size(64)
fn prep(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= cp.n) { return; }
  let base = g.x * 4u;
  let x = bitcast<f32>(raw[base]);
  let y = bitcast<f32>(raw[base + 1u]);
  let r = bitcast<f32>(raw[base + 2u]);
  let col = raw[base + 3u];
  let cx = x * cp.sx + cp.tx;
  let cy = y * cp.sy + cp.ty;
  var rr = r;
  if (cx < -1.3 || cx > 1.3 || cy < -1.3 || cy > 1.3) { rr = 0.0; }
  inst[base] = bitcast<u32>(x);
  inst[base + 1u] = bitcast<u32>(y);
  inst[base + 2u] = bitcast<u32>(rr);
  inst[base + 3u] = col;
}
`;

/**
 * Indexed edge pipeline: one instance per edge carrying only (source, target) node
 * indices. Positions are fetched from the node storage buffer, so a frame with an
 * unchanged topology uploads nothing at all for edges.
 */
const EDGE_WGSL = `
struct EParams {
  clip: vec4<f32>,
  size: vec2<f32>,
  zoom: f32,
  halfPx: f32,
  color: vec4<f32>,
};
@group(0) @binding(0) var<uniform> ep: EParams;
// Same buffer the node compute pass reads: vec4(x, y, radius, packedColorBits).
@group(0) @binding(1) var<storage, read> nodes: array<vec4<f32>>;

fn eQuadCorner(i: u32) -> vec2<f32> {
  switch i {
    case 0u: { return vec2<f32>(-1.0, -1.0); }
    case 1u: { return vec2<f32>( 1.0, -1.0); }
    case 2u: { return vec2<f32>( 1.0,  1.0); }
    case 3u: { return vec2<f32>(-1.0, -1.0); }
    case 4u: { return vec2<f32>( 1.0,  1.0); }
    default: { return vec2<f32>(-1.0,  1.0); }
  }
}

fn eToClip(p: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(p.x * ep.clip.x + ep.clip.z, p.y * ep.clip.y + ep.clip.w);
}

struct EOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) side: f32,
  @location(1) color: vec4<f32>,
};

@vertex
fn vsEdge(@builtin(vertex_index) vi: u32, @location(0) src: u32, @location(1) dst: u32) -> EOut {
  let a = nodes[src].xy;
  let b = nodes[dst].xy;
  var dir = b - a;
  var len = length(dir);
  if (len < 1e-6) { dir = vec2<f32>(1.0, 0.0); len = 1.0; }
  dir = dir / len;
  let nrm = vec2<f32>(-dir.y, dir.x);
  let hw = ep.halfPx / max(ep.zoom, 1e-6);
  let ext = dir * hw;
  let c = eQuadCorner(vi);
  let t = (c.x + 1.0) * 0.5;
  let p = mix(a - ext, b + ext, t) + nrm * (c.y * hw);
  var o: EOut;
  o.pos = vec4<f32>(eToClip(p), 0.0, 1.0);
  o.side = c.y;
  o.color = ep.color;
  return o;
}

@fragment
fn fsEdge(ino: EOut) -> @location(0) vec4<f32> {
  let fw = max(fwidth(ino.side), 1e-5);
  let a = 1.0 - smoothstep(1.0 - fw, 1.0, abs(ino.side));
  if (a <= 0.0) { discard; }
  return vec4<f32>(ino.color.rgb, ino.color.a * a);
}
`;

export interface UniformData {
  readonly clip: readonly [number, number, number, number];
  readonly size: readonly [number, number];
  readonly zoom: number;
  /** Screen-space half width of an edge in CSS pixels (default 0.75). */
  readonly edgeHalfPx?: number;
}

export interface SceneLike {
  readonly nodeCount: number;
  readonly nodeXyr: Float32Array;
  readonly nodeColor: Uint32Array;
  /** Interleaved (x, y, radius, packedColour) — exactly the GPU instance layout. */
  readonly nodeInstance: Float32Array;
  readonly edgeCount: number;
  readonly edgeEnds: Uint32Array;
  readonly edgeColorPacked: number;
  readonly edgeTopology: number;
  readonly revision: number;
  readonly fillVertexCount: number;
  readonly fillXy: Float32Array;
  readonly fillColor: Uint32Array;
  readonly fillInstance: Float32Array;
  readonly strokeCount: number;
  readonly strokeSeg: Float32Array;
  readonly strokeColor: Uint32Array;
  readonly strokeInstance: Float32Array;
  /** Bumped when outline geometry is rebuilt (camera changes do not touch it). */
  readonly strokeRevision: number;
  /** Bumped when fill geometry is rebuilt. */
  readonly fillRevision: number;
  readonly hardCount: number;
  readonly hardSeg: Float32Array;
  readonly hardColor: Uint32Array;
}

interface Slot {
  buffer: GPUBuffer;
  capacity: number;
  /** Monotonic identity; changes whenever the buffer is replaced. */
  generation: number;
}

const U_UNIFORM = 0x40 | 0x08;
import { cullSegmentsInto, cullTrianglesInto, viewportRect } from "./frustum.js";

const U_INSTANCE = 0x80 | 0x20 | 0x08;
const U_RAW = 0x80 | 0x08;

export class WebGpuBackend {
  readonly kind = "webgpu" as const;
  private readonly device: GPUDevice;
  private readonly context: GPUCanvasContext;
  private readonly canvas: HTMLCanvasElement;

  private readonly uniformBuffer: GPUBuffer;
  /** clip(4) + size(2) + zoom + edgeHalfPx + edgeColor(4) = 12 floats. */
  private readonly uniformScratch = new Float32Array(12);
  private readonly cullParams: GPUBuffer;
  private readonly cullScratch = new Float32Array(8);

  private readonly nodePipeline: GPURenderPipeline;
  private readonly edgePipeline: GPURenderPipeline;
  private readonly segPipeline: GPURenderPipeline;
  private readonly fillPipeline: GPURenderPipeline;
  private readonly prepPipeline: GPUComputePipeline;

  private readonly nodeBind: GPUBindGroup;
  private readonly segBind: GPUBindGroup;
  private readonly fillBind: GPUBindGroup;
  private prepBind: GPUBindGroup | null = null;
  private prepBindKey = "";
  private edgeBind: GPUBindGroup | null = null;
  private edgeBindKey = "";
  /** Last uploaded edge topology generation (0 = never) and the slot that holds it. */
  private uploadedEdgeTopology = -1;
  private uploadedEdgeSlotGen = -1;
  /** Outline geometry revision resident in the GPU buffer. */
  private uploadedStrokeRevision = -1;
  /**
   * 2D viewport culling for the outline batch: scratch buffer + cache key.
   *
   * Unlike node positions, region strokes are NOT culled by the GPU prep pass: at zoom
   * >= 1 only ~1% of segments are on screen, yet all of them were drawn. Re-packing just
   * the visible instances avoids that work. The key includes the clip transform because
   * panning changes visibility without touching strokeRevision.
   */
  private culledStroke: Float32Array<ArrayBuffer> = new Float32Array(0);
  private culledStrokeCount = 0;
  private strokeCullKey = "";
  /** Fill (triangle) cull scratch and cache key. Same idea as the outline cull. */
  private culledFill: Float32Array<ArrayBuffer> = new Float32Array(0);
  private culledFillVertexCount = 0;
  private fillCullKey = "";
  /** Fill geometry revision resident in the GPU buffer. */
  private uploadedFillRevision = -1;

  /** GPU timing via timestamp-query; null when the adapter/device lacks the feature. */
  private querySet: GPUQuerySet | null = null;
  private queryResolve: GPUBuffer | null = null;
  private queryRead: GPUBuffer | null = null;
  private querySlotFrames = 0;
  /** True while a mapAsync readback is outstanding (the staging buffer is mapped). */
  private timingInFlight = false;
  /** Last resolved GPU duration in ms (null until the first successful readback). */
  private gpuFrameMs: number | null = null;
  /** Pipeline stats need timestamp writes enabled on the pass. */
  private readonly timestampsEnabled: boolean;

  private readonly slots = new Map<string, Slot>();
  /** Replaced buffers: destroyed only at teardown, never while a submit may use them. */
  private readonly retired: GPUBuffer[] = [];
  private nextGeneration = 1;
  private readonly stages = new Map<string, Float32Array<ArrayBuffer>>();
  private width = 800;
  private height = 600;
  private drawCalls = 0;

  private constructor(
    device: GPUDevice,
    context: GPUCanvasContext,
    format: GPUTextureFormat,
    canvas: HTMLCanvasElement,
    timestampsEnabled: boolean
  ) {
    this.device = device;
    this.timestampsEnabled = timestampsEnabled;
    this.context = context;
    this.canvas = canvas;
    // 48 bytes: clip(16) + size(8) + zoom(4) + edgeHalfPx(4) + edgeColor(16).
    this.uniformBuffer = device.createBuffer({ size: 48, usage: U_UNIFORM });
    this.cullParams = device.createBuffer({ size: 32, usage: U_UNIFORM });

    const module = device.createShaderModule({ label: "spiderweb", code: RENDER_WGSL });
    const blend: GPUBlendState = {
      color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
      alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
    };
    const target: GPUColorTargetState = { format, blend };

    const nodeInstances: GPUVertexBufferLayout = {
      arrayStride: 16,
      stepMode: "instance",
      attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x3" },
        { shaderLocation: 1, offset: 12, format: "uint32" },
      ],
    };
    const segInstances: GPUVertexBufferLayout = {
      arrayStride: 32,
      stepMode: "instance",
      attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x4" },
        { shaderLocation: 1, offset: 16, format: "float32" },
        { shaderLocation: 2, offset: 20, format: "uint32" },
      ],
    };
    // Edge instances carry ONLY the two node indices (8 bytes): positions come from
    // the node storage buffer, so the edge batch has no per-frame upload.
    const edgeInstances: GPUVertexBufferLayout = {
      arrayStride: 8,
      stepMode: "instance",
      attributes: [
        { shaderLocation: 0, offset: 0, format: "uint32" },
        { shaderLocation: 1, offset: 4, format: "uint32" },
      ],
    };
    const fillVertices: GPUVertexBufferLayout = {
      arrayStride: 12,
      stepMode: "vertex",
      attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x2" },
        { shaderLocation: 1, offset: 8, format: "uint32" },
      ],
    };

    this.nodePipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: { module, entryPoint: "vsNode", buffers: [nodeInstances] },
      fragment: { module, entryPoint: "fsNode", targets: [target] },
      primitive: { topology: "triangle-list" },
    });
    this.segPipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: { module, entryPoint: "vsSeg", buffers: [segInstances] },
      fragment: { module, entryPoint: "fsSeg", targets: [target] },
      primitive: { topology: "triangle-list" },
    });
    this.edgePipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: { module: device.createShaderModule({ label: "spiderweb-edges", code: EDGE_WGSL }), entryPoint: "vsEdge", buffers: [edgeInstances] },
      fragment: { module: device.createShaderModule({ label: "spiderweb-edges", code: EDGE_WGSL }), entryPoint: "fsEdge", targets: [target] },
      primitive: { topology: "triangle-list" },
    });
    this.fillPipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: { module, entryPoint: "vsFill", buffers: [fillVertices] },
      fragment: { module, entryPoint: "fsFill", targets: [target] },
      primitive: { topology: "triangle-list" },
    });
    this.prepPipeline = device.createComputePipeline({
      layout: "auto",
      compute: {
        module: device.createShaderModule({ label: "spiderweb-prep", code: COMPUTE_WGSL }),
        entryPoint: "prep",
      },
    });

    // Each "auto" pipeline gets its OWN bind-group layout, so one bind group cannot be
    // shared across them (that is a silent validation failure). Create one per pipeline.
    const uniformEntry = [{ binding: 0, resource: { buffer: this.uniformBuffer } }];
    this.nodeBind = device.createBindGroup({ layout: this.nodePipeline.getBindGroupLayout(0), entries: uniformEntry });
    this.segBind = device.createBindGroup({ layout: this.segPipeline.getBindGroupLayout(0), entries: uniformEntry });
    this.fillBind = device.createBindGroup({ layout: this.fillPipeline.getBindGroupLayout(0), entries: uniformEntry });
  }

  static async create(canvas: HTMLCanvasElement, width: number, height: number, dpr: number): Promise<WebGpuBackend> {
    const gpu = (navigator as unknown as { gpu?: GPU }).gpu;
    if (!gpu) throw new Error("navigator.gpu is unavailable");
    const adapter = await gpu.requestAdapter();
    if (!adapter) throw new Error("no WebGPU adapter available");
    // GPU timing is opt-in per the WebGPU spec; ask for it and degrade honestly when
    // the adapter does not offer it (do not fabricate a GPU number from wall clock).
    const canTime = adapter.features.has("timestamp-query");
    const device = await adapter.requestDevice({
      requiredFeatures: canTime ? (["timestamp-query"] as GPUFeatureName[]) : [],
    });
    const timestampsEnabled = canTime && device.features.has("timestamp-query");
    const context = canvas.getContext("webgpu") as GPUCanvasContext | null;
    if (!context) throw new Error('canvas.getContext("webgpu") returned null');
    const format = gpu.getPreferredCanvasFormat();
    context.configure({ device, format, alphaMode: "opaque" });
    const backend = new WebGpuBackend(device, context, format, canvas, timestampsEnabled);
    backend.initTiming();
    backend.resize(width, height, dpr);
    return backend;
  }

  get lastDrawCalls(): number {
    return this.drawCalls;
  }

  /** True when this device can report GPU timings. */
  get canMeasureGpuTime(): boolean {
    return this.timestampsEnabled;
  }

  /** Last measured GPU duration in ms, or null when unavailable / not yet read. */
  get lastGpuFrameMs(): number | null {
    return this.gpuFrameMs;
  }

  /** Create the timestamp query set and its staging buffers. No-op when unsupported. */
  private initTiming(): void {
    if (!this.timestampsEnabled) return;
    this.querySet = this.device.createQuerySet({ type: "timestamp", count: 2 });
    // Usage flags matter and are validated: a buffer holding a resolved query set
    // needs QUERY_RESOLVE (0x0200) *and* COPY_SRC (0x0004) so it can be copied out,
    // and the staging buffer needs MAP_READ (0x0001) which may only be combined with
    // COPY_DST (0x0008). Earlier values here (VERTEX|COPY_DST, MAP_READ|COPY_SRC)
    // failed validation, which silently broke the whole frame.
    this.queryResolve = this.device.createBuffer({
      size: 16,
      usage: 0x0200 | 0x0004, // QUERY_RESOLVE | COPY_SRC
      label: "spiderweb:timing-resolve",
    });
    this.queryRead = this.device.createBuffer({
      size: 16,
      usage: 0x0001 | 0x0008, // MAP_READ | COPY_DST
      label: "spiderweb:timing-read",
    });
  }

  /**
   * Kick off the asynchronous read of the timestamps written by the last frame.
   *
   * WebGPU gives no synchronous timestamp read, so this must be a follow-up: after
   * resolve we copy to a mappable buffer and map it, then stash the delta. The value
   * therefore describes a frame one or two ticks old, which is the honest semantics —
   * it is documented on `RendererStats.gpuFrameMs`.
   */
  private async readTiming(): Promise<void> {
    const resolveBuf = this.queryResolve;
    const readBuf = this.queryRead;
    if (!resolveBuf || !readBuf || !this.querySet) return;
    try {
      await readBuf.mapAsync(0x0001 /* GPUMapMode.READ */);
      const data = new BigUint64Array(readBuf.getMappedRange());
      const begin = data[0];
      const end = data[1];
      readBuf.unmap();
      // Guard against a period of zero (some drivers report unavailable as 0/0).
      if (end > begin) this.gpuFrameMs = Number(end - begin) / 1e6;
    } catch {
      // A dropped readback must not throw into the frame loop; keep the last value.
    } finally {
      this.timingInFlight = false;
    }
  }

  resize(width: number, height: number, dpr: number): void {
    this.width = Math.max(1, Math.floor(width));
    this.height = Math.max(1, Math.floor(height));
    this.canvas.width = Math.max(1, Math.floor(this.width * dpr));
    this.canvas.height = Math.max(1, Math.floor(this.height * dpr));
    this.canvas.style.width = this.width + "px";
    this.canvas.style.height = this.height + "px";
  }

  private slot(name: string, bytes: number, usage: number): Slot {
    const have = this.slots.get(name);
    if (have && have.capacity >= bytes) return have;
    // Never destroy here: a previously submitted command buffer, or a cached bind
    // group from the last frame, may still reference the old buffer ("used in submit
    // while destroyed"). Retire it and reclaim at teardown; growth is geometric, so
    // the retained total stays below 2x the live size.
    if (have) this.retired.push(have.buffer);
    let capacity = Math.max(256, have ? have.capacity : 256);
    while (capacity < bytes) capacity *= 2;
    const buffer = this.device.createBuffer({ size: capacity, usage, label: "spiderweb:" + name });
    const slot: Slot = { buffer, capacity, generation: this.nextGeneration++ };
    this.slots.set(name, slot);
    return slot;
  }

  private stage(name: string, floats: number): Float32Array<ArrayBuffer> {
    const have = this.stages.get(name);
    if (have && have.length >= floats) return have;
    let size = Math.max(256, have ? have.length : 256);
    while (size < floats) size *= 2;
    const arr: Float32Array<ArrayBuffer> = new Float32Array(size);
    this.stages.set(name, arr);
    return arr;
  }

  /**
   * Draw one frame.
   *
   * `upload: false` means "the scene arrays are the same objects as last time"
   * (camera-only redraw). Then no vertex/index data is re-sent: the persistent GPU
   * buffers are reused and only the uniforms + the node compute pass rerun, because
   * culling depends on the camera. This is what turns a static/pan frame from a full
   * graph upload into a handful of draws.
   */
  draw(
    scene: SceneLike,
    background: readonly [number, number, number, number],
    uniforms: UniformData,
    opts: { readonly upload?: boolean } = {}
  ): void {
    const upload = opts.upload !== false;
    const u = this.uniformScratch;
    u[0] = uniforms.clip[0];
    u[1] = uniforms.clip[1];
    u[2] = uniforms.clip[2];
    u[3] = uniforms.clip[3];
    u[4] = uniforms.size[0];
    u[5] = uniforms.size[1];
    u[6] = uniforms.zoom;
    u[7] = uniforms.edgeHalfPx ?? 0.75;
    const packed = scene.edgeColorPacked >>> 0;
    u[8] = (packed & 0xff) / 255;
    u[9] = ((packed >>> 8) & 0xff) / 255;
    u[10] = ((packed >>> 16) & 0xff) / 255;
    u[11] = ((packed >>> 24) & 0xff) / 255;
    this.device.queue.writeBuffer(this.uniformBuffer, 0, u);

    // ---- node raw buffer (x, y, radius, packed colour) ----
    //
    // The scene now provides the interleaved (x, y, r, colour) layout directly, as
    // the single typed array the GPU wants. This used to be a per-node re-pack
    // (SoA -> AoS) here, on every uploading frame: measured as the dominant cost at
    // 50k nodes in-browser (pan frames that skip it run in 0.32 ms versus 15 ms for a
    // full rebuild). Writing the layout once, where the node arrays are already being
    // written, removes a whole extra pass and one 800 KB scratch buffer.
    const n = scene.nodeCount;
    const rawSlot = this.slot("raw", Math.max(16, n * 16), U_RAW);
    if (upload && n > 0) {
      this.device.queue.writeBuffer(rawSlot.buffer, 0, scene.nodeInstance.subarray(0, n * 4) as Float32Array<ArrayBuffer>);
    }
    const instSlot = this.slot("inst", Math.max(16, n * 16), U_INSTANCE);

    // ---- edge index buffer: uploaded only when the TOPOLOGY changed ----
    const m = scene.edgeCount;
    let edgeSlot: Slot | null = null;
    if (m > 0) {
      edgeSlot = this.slot("edgeIdx", Math.max(16, m * 8), U_INSTANCE);
      if (
        upload &&
        (scene.edgeTopology !== this.uploadedEdgeTopology || edgeSlot.generation !== this.uploadedEdgeSlotGen)
      ) {
        this.device.queue.writeBuffer(
          edgeSlot.buffer,
          0,
          scene.edgeEnds.subarray(0, m * 2) as Uint32Array<ArrayBuffer>
        );
        this.uploadedEdgeTopology = scene.edgeTopology;
        this.uploadedEdgeSlotGen = edgeSlot.generation;
      }
    }

    // ---- region outlines / hard boundaries (world-space segments, small) ----
    // Region outlines: only re-uploaded when the OUTLINE REVISION changes.
    //
    // Outlines are by far the largest per-frame upload at scale (200 regions produce
    // ~61k segments = ~2 MB at xlarge, more than the nodes). Their positions do not
    // depend on the camera at all: the half-width is a uniform (`u.edgeHalfPx`-style
    // path in the segment shader divides by zoom), so a pan or zoom reuses the buffer.
    // Keying the upload off `strokeRevision` (bumped only when outline geometry is
    // rebuilt) removes ~2 MB/frame during camera motion.
    // ---- 2D viewport culling of the outline batch --------------------------
    //
    // Pack only segments whose bounding box intersects the viewport. At zoom >= 1 on a
    // 20k-node graph, ~99% of outline segments are off screen but used to be drawn anyway.
    // The clip transform is part of the key so a pan re-packs without waiting for a
    // geometry revision bump.
    const strokeSlot = this.slot("strokes", Math.max(16, scene.strokeCount * 32), U_INSTANCE);
    const cullKey = scene.strokeRevision + ":" + uniforms.clip.join(",");
    if (scene.strokeCount > 0 && cullKey !== this.strokeCullKey) {
      const rect = viewportRect(uniforms.clip, uniforms.size[0], uniforms.size[1], 2);
      const res = cullSegmentsInto(scene.strokeInstance, scene.strokeCount, rect, this.culledStroke);
      this.culledStroke = res.out;
      this.culledStrokeCount = res.count;
      this.strokeCullKey = cullKey;
      // Upload the FULL 8 floats per visible instance. Uploading only 6 used to leave a
      // quarter of the buffer stale, which drew as detached ghost outlines.
      const view = new Float32Array(this.culledStroke.buffer as ArrayBuffer, 0, res.count * 8);
      this.device.queue.writeBuffer(strokeSlot.buffer, 0, view);
      this.uploadedStrokeRevision = scene.strokeRevision;
    }
    // Effective instance count used by the draw call below.
    const strokeDrawCount = scene.strokeCount > 0 ? this.culledStrokeCount : 0;
    // Hard boundaries are small and only drawn on request; keep the generic path.
    const seg = this.stage("seg", Math.max(16, scene.hardCount * 8));
    const segU = new Uint32Array(seg.buffer);
    const writeSeg = (count: number, data: Float32Array, color: Uint32Array, name: string): Slot => {
      const slot = this.slot(name, Math.max(16, count * 32), U_INSTANCE);
      if (upload && count > 0) {
        for (let i = 0; i < count; i++) {
          const b = i * 8;
          seg[b] = data[i * 5];
          seg[b + 1] = data[i * 5 + 1];
          seg[b + 2] = data[i * 5 + 2];
          seg[b + 3] = data[i * 5 + 3];
          seg[b + 4] = data[i * 5 + 4];
          segU[b + 5] = color[i];
        }
        this.device.queue.writeBuffer(slot.buffer, 0, seg.subarray(0, count * 8));
      }
      return slot;
    };
    const hardSlot = writeSeg(scene.hardCount, scene.hardSeg, scene.hardColor, "hard");

    // ---- region fills (with 2D viewport culling) ----
    const fvTotal = scene.fillVertexCount;
    const fillSlot = this.slot("fills", Math.max(16, fvTotal * 12), U_INSTANCE);
    const fillCullKey = scene.fillRevision + ":" + uniforms.clip.join(",");
    if (fvTotal > 0 && fillCullKey !== this.fillCullKey) {
      const rect = viewportRect(uniforms.clip, uniforms.size[0], uniforms.size[1], 2);
      const res = cullTrianglesInto(scene.fillInstance, Math.floor(fvTotal / 3), rect, this.culledFill);
      this.culledFill = res.out;
      this.culledFillVertexCount = res.count * 3;
      this.fillCullKey = fillCullKey;
      const view = new Float32Array(this.culledFill.buffer as ArrayBuffer, 0, this.culledFillVertexCount * 3);
      this.device.queue.writeBuffer(fillSlot.buffer, 0, view);
      this.uploadedFillRevision = scene.fillRevision;
    }
    const fillDrawCount = fvTotal > 0 ? this.culledFillVertexCount : 0;

    // ---- compute pass: transform + cull nodes on the GPU (always; camera may move) ----
    const cp = this.cullScratch;
    const cpU = new Uint32Array(cp.buffer);
    cpU[0] = n;
    cp[1] = uniforms.clip[0];
    cp[2] = uniforms.clip[1];
    cp[3] = uniforms.clip[2];
    cp[4] = uniforms.clip[3];
    this.device.queue.writeBuffer(this.cullParams, 0, cp);
    const key = rawSlot.generation + ":" + instSlot.generation;
    if (!this.prepBind || this.prepBindKey !== key) {
      this.prepBind = this.device.createBindGroup({
        layout: this.prepPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.cullParams } },
          { binding: 1, resource: { buffer: rawSlot.buffer } },
          { binding: 2, resource: { buffer: instSlot.buffer } },
        ],
      });
      this.prepBindKey = key;
    }

    // Edge bind group also depends on the raw buffer identity (storage binding).
    if (m > 0 && (!this.edgeBind || this.edgeBindKey !== rawSlot.generation.toString())) {
      this.edgeBind = this.device.createBindGroup({
        layout: this.edgePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuffer } },
          { binding: 1, resource: { buffer: rawSlot.buffer } },
        ],
      });
      this.edgeBindKey = rawSlot.generation.toString();
    }

    const encoder = this.device.createCommandEncoder({ label: "spiderweb" });
    // Measure roughly every 10th frame and never while the previous readback is still
    // in flight: submitting a copy into a mapped buffer is a validation error.
    const wantTiming = this.timestampsEnabled && this.querySet !== null && !this.timingInFlight;
    const timingPass = wantTiming && this.querySlotFrames++ % 10 === 0 ? this.querySet : null;
    if (n > 0) {
      const pass = encoder.beginComputePass({
        label: "spiderweb-prep",
        // Open the measured span at the start of the compute pass.
        timestampWrites: timingPass ? { querySet: timingPass, beginningOfPassWriteIndex: 0 } : undefined,
      });
      pass.setPipeline(this.prepPipeline);
      pass.setBindGroup(0, this.prepBind);
      pass.dispatchWorkgroups(Math.ceil(n / 64), 1, 1);
      pass.end();
    }

    const view = this.context.getCurrentTexture().createView();
    const render = encoder.beginRenderPass({
      // Close the measured span at the end of the render pass, so the number covers
      // the real GPU work of the frame (compute + draws), not just CPU submit time.
      timestampWrites: timingPass ? { querySet: timingPass, endOfPassWriteIndex: 1 } : undefined,
      colorAttachments: [{
        view,
        clearValue: { r: background[0], g: background[1], b: background[2], a: background[3] },
        loadOp: "clear",
        storeOp: "store",
      }],
    });
    let draws = 0;
    if (fillDrawCount > 0) {
      render.setPipeline(this.fillPipeline);
      render.setBindGroup(0, this.fillBind);
      render.setVertexBuffer(0, fillSlot.buffer);
      render.draw(fillDrawCount);
      draws++;
    }
    if (strokeDrawCount > 0) {
      render.setPipeline(this.segPipeline);
      render.setBindGroup(0, this.segBind);
      render.setVertexBuffer(0, strokeSlot.buffer);
      render.draw(6, strokeDrawCount);
      draws++;
    }
    if (m > 0 && edgeSlot && this.edgeBind) {
      render.setPipeline(this.edgePipeline);
      render.setBindGroup(0, this.edgeBind);
      render.setVertexBuffer(0, edgeSlot.buffer);
      render.draw(6, m);
      draws++;
    }
    if (n > 0) {
      render.setPipeline(this.nodePipeline);
      render.setBindGroup(0, this.nodeBind);
      render.setVertexBuffer(0, instSlot.buffer);
      render.draw(6, n);
      draws++;
    }
    if (scene.hardCount > 0) {
      render.setPipeline(this.segPipeline);
      render.setBindGroup(0, this.segBind);
      render.setVertexBuffer(0, hardSlot.buffer);
      render.draw(6, scene.hardCount);
      draws++;
    }
    render.end();
    if (timingPass) {
      // Resolve after the passes, then copy into the mappable staging buffer. This is
      // CPU-side scheduling only; the read itself is asynchronous below.
      encoder.resolveQuerySet(timingPass, 0, 2, this.queryResolve!, 0);
      encoder.copyBufferToBuffer(this.queryResolve!, 0, this.queryRead!, 0, 16);
    }
    this.device.queue.submit([encoder.finish()]);
    this.drawCalls = draws;
    if (timingPass) {
      // Mark in-flight *before* the readback starts so the next frame cannot schedule a
      // second copy into the same staging buffer.
      this.timingInFlight = true;
      void this.readTiming();
    }
  }

  destroy(): void {
    this.querySet?.destroy();
    this.queryResolve?.destroy();
    this.queryRead?.destroy();
    this.querySet = null;
    this.queryResolve = null;
    this.queryRead = null;
    for (const slot of this.slots.values()) slot.buffer.destroy();
    this.slots.clear();
    for (const buf of this.retired) {
      if (!buf) continue;
      try {
        buf.destroy();
      } catch {
        // already gone
      }
    }
    this.retired.length = 0;
    this.stages.clear();
    // Wait for queued work before dropping the device, so nothing is torn down mid-submit.
    void this.device.queue.onSubmittedWorkDone().finally(() => this.device.destroy());
  }
}
