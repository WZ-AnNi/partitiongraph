/**
 * WebGL2 fallback for the spiderweb renderer.
 *
 * Same scene arrays, same four primitive kinds, same draw order as the WebGPU path,
 * so switching down does not change a pixel of geometry — only the cost model. It
 * relies on WebGL2-core features only (instanced arrays, integer vertex attributes,
 * fwidth in GLSL ES 3.00): no extensions, no ANGLE fallbacks.
 */

import type { SceneLike, UniformData } from "./webgpu.js";

const QUAD = new Float32Array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1]);

const COMMON_VERT_HEADER = `#version 300 es
precision highp float;
precision highp int;
uniform vec4 uClip;
uniform vec2 uSize;
uniform float uZoom;
vec4 unpackColor(uint c) {
  return vec4(float(c & 255u), float((c >> 8u) & 255u), float((c >> 16u) & 255u), float((c >> 24u) & 255u)) / 255.0;
}
vec2 toClip(vec2 p) {
  return vec2(p.x * uClip.x + uClip.z, p.y * uClip.y + uClip.w);
}
`;

const NODE_VERT = COMMON_VERT_HEADER + `
layout(location = 0) in vec2 aCorner;
layout(location = 1) in vec3 aNode;
layout(location = 2) in uint aColor;
out vec2 vUV;
flat out vec4 vColor;
void main() {
  float rPx = max(1.5, aNode.z * uZoom);
  vec2 off = vec2(aCorner.x * rPx * 2.0 / uSize.x, aCorner.y * rPx * -2.0 / uSize.y);
  gl_Position = vec4(toClip(aNode.xy) + off, 0.0, 1.0);
  vUV = aCorner;
  vColor = unpackColor(aColor);
}
`;

const NODE_FRAG = `#version 300 es
precision highp float;
in vec2 vUV;
flat in vec4 vColor;
out vec4 outColor;
void main() {
  float d = length(vUV);
  float fw = max(fwidth(d), 1e-5);
  float a = 1.0 - smoothstep(1.0 - fw, 1.0, d);
  if (a <= 0.0) { discard; }
  outColor = vec4(vColor.rgb, vColor.a * a);
}
`;

const SEG_VERT = COMMON_VERT_HEADER + `
layout(location = 0) in vec2 aCorner;
layout(location = 1) in vec4 aSeg;
layout(location = 2) in float aHalf;
layout(location = 3) in uint aColor;
out float vSide;
flat out vec4 vColor;
void main() {
  vec2 a = aSeg.xy;
  vec2 b = aSeg.zw;
  vec2 dir = b - a;
  float len = length(dir);
  if (len < 1e-6) { dir = vec2(1.0, 0.0); len = 1.0; }
  dir = dir / len;
  vec2 nrm = vec2(-dir.y, dir.x);
  float hw = aHalf / max(uZoom, 1e-6);
  vec2 ext = dir * hw;
  float t = (aCorner.x + 1.0) * 0.5;
  vec2 p = mix(a - ext, b + ext, t) + nrm * (aCorner.y * hw);
  gl_Position = vec4(toClip(p), 0.0, 1.0);
  vSide = aCorner.y;
  vColor = unpackColor(aColor);
}
`;

const SEG_FRAG = `#version 300 es
precision highp float;
in float vSide;
flat in vec4 vColor;
out vec4 outColor;
void main() {
  float fw = max(fwidth(vSide), 1e-5);
  float a = 1.0 - smoothstep(1.0 - fw, 1.0, abs(vSide));
  if (a <= 0.0) { discard; }
  outColor = vec4(vColor.rgb, vColor.a * a);
}
`;

/**
 * Indexed edges on WebGL2: the instance carries only (source, target) and the node
 * positions are fetched from an RGBA32F texture. WebGL2 has no storage buffers, and
 * a texture is the cheapest portable way to read node data in a vertex shader.
 * Result: the edge batch is uploaded once per topology change, not every frame.
 */
const EDGE_VERT = COMMON_VERT_HEADER + `
uniform sampler2D uNodes;
uniform int uTexW;
uniform float uHalfPx;
uniform vec4 uEdgeColor;
layout(location = 0) in vec2 aCorner;
layout(location = 1) in uint aSrc;
layout(location = 2) in uint aDst;
out float vSide;
flat out vec4 vColor;
vec2 nodePos(uint idx) {
  ivec2 texel = ivec2(int(idx) % uTexW, int(idx) / uTexW);
  return texelFetch(uNodes, texel, 0).xy;
}
void main() {
  vec2 a = nodePos(aSrc);
  vec2 b = nodePos(aDst);
  vec2 dir = b - a;
  float len = length(dir);
  if (len < 1e-6) { dir = vec2(1.0, 0.0); len = 1.0; }
  dir = dir / len;
  vec2 nrm = vec2(-dir.y, dir.x);
  float hw = uHalfPx / max(uZoom, 1e-6);
  vec2 ext = dir * hw;
  float t = (aCorner.x + 1.0) * 0.5;
  vec2 p = mix(a - ext, b + ext, t) + nrm * (aCorner.y * hw);
  gl_Position = vec4(toClip(p), 0.0, 1.0);
  vSide = aCorner.y;
  vColor = uEdgeColor;
}
`;

const EDGE_FRAG = `#version 300 es
precision highp float;
in float vSide;
flat in vec4 vColor;
out vec4 outColor;
void main() {
  float fw = max(fwidth(vSide), 1e-5);
  float a = 1.0 - smoothstep(1.0 - fw, 1.0, abs(vSide));
  if (a <= 0.0) { discard; }
  outColor = vec4(vColor.rgb, vColor.a * a);
}
`;

const FILL_VERT = COMMON_VERT_HEADER + `
layout(location = 0) in vec2 aPos;
layout(location = 1) in uint aColor;
flat out vec4 vColor;
void main() {
  gl_Position = vec4(toClip(aPos), 0.0, 1.0);
  vColor = unpackColor(aColor);
}
`;

const FILL_FRAG = `#version 300 es
precision highp float;
flat in vec4 vColor;
out vec4 outColor;
void main() {
  outColor = vColor;
}
`;

interface Program {
  program: WebGLProgram;
  uClip: WebGLUniformLocation | null;
  uSize: WebGLUniformLocation | null;
  uZoom: WebGLUniformLocation | null;
  /** Edge program only. */
  uNodes?: WebGLUniformLocation | null;
  uTexW?: WebGLUniformLocation | null;
  uHalfPx?: WebGLUniformLocation | null;
  uEdgeColor?: WebGLUniformLocation | null;
}

function compile(gl: WebGL2RenderingContext, vert: string, frag: string, label: string): Program {
  const vs = gl.createShader(gl.VERTEX_SHADER)!;
  gl.shaderSource(vs, vert);
  gl.compileShader(vs);
  if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) {
    throw new Error(label + " vertex shader: " + (gl.getShaderInfoLog(vs) ?? "unknown"));
  }
  const fs = gl.createShader(gl.FRAGMENT_SHADER)!;
  gl.shaderSource(fs, frag);
  gl.compileShader(fs);
  if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
    throw new Error(label + " fragment shader: " + (gl.getShaderInfoLog(fs) ?? "unknown"));
  }
  const program = gl.createProgram()!;
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(label + " link: " + (gl.getProgramInfoLog(program) ?? "unknown"));
  }
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  return {
    program,
    uClip: gl.getUniformLocation(program, "uClip"),
    uSize: gl.getUniformLocation(program, "uSize"),
    uZoom: gl.getUniformLocation(program, "uZoom"),
    uNodes: gl.getUniformLocation(program, "uNodes"),
    uTexW: gl.getUniformLocation(program, "uTexW"),
    uHalfPx: gl.getUniformLocation(program, "uHalfPx"),
    uEdgeColor: gl.getUniformLocation(program, "uEdgeColor"),
  };
}

import { viewportRect } from "./frustum.js";

export class WebGl2Backend {
  readonly kind = "webgl2" as const;
  private readonly gl: WebGL2RenderingContext;
  private readonly canvas: HTMLCanvasElement;
  private readonly nodeProgram: Program;
  private readonly segProgram: Program;
  private readonly edgeProgram: Program;
  private readonly fillProgram: Program;
  /** Node positions for the indexed edge shader (RGBA32F, texelFetch). */
  private nodeTex: WebGLTexture | null = null;
  private nodeTexW = 1024;
  private nodeTexH = 0;
  private nodeScratch = new Float32Array(0);
  /** Scene revision already resident in the GPU objects (skip uploads when equal). */
  private uploadedRevision = -1;
  private uploadedEdgeTopology = -1;
  private edgeIndexBuffer: WebGLBuffer | null = null;
  private edgeIndexCount = 0;
  private readonly quadBuffer: WebGLBuffer;
  private buffers = new Map<string, WebGLBuffer>();
  private drawCalls = 0;
  private width = 800;
  private height = 600;

  private constructor(gl: WebGL2RenderingContext, canvas: HTMLCanvasElement) {
    this.gl = gl;
    this.canvas = canvas;
    this.nodeProgram = compile(gl, NODE_VERT, NODE_FRAG, "node");
    this.segProgram = compile(gl, SEG_VERT, SEG_FRAG, "segment");
    this.edgeProgram = compile(gl, EDGE_VERT, EDGE_FRAG, "edge");
    this.fillProgram = compile(gl, FILL_VERT, FILL_FRAG, "fill");
    this.quadBuffer = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, QUAD, gl.STATIC_DRAW);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  }

  static create(canvas: HTMLCanvasElement, width: number, height: number, dpr: number): WebGl2Backend {
    const gl = canvas.getContext("webgl2", {
      antialias: true,
      alpha: false,
      premultipliedAlpha: false,
      preserveDrawingBuffer: false,
      powerPreference: "high-performance",
    }) as WebGL2RenderingContext | null;
    if (!gl) throw new Error('canvas.getContext("webgl2") returned null');
    const backend = new WebGl2Backend(gl, canvas);
    backend.resize(width, height, dpr);
    return backend;
  }

  /** Clip transform used for the last viewport cull (camera changes re-pack buffers). */
  private cullClipKey = "";
  /** Effective draw counts after 2D viewport culling. */
  private culledFillVerts = 0;
  private culledStrokeCount = 0;

  get lastDrawCalls(): number {
    return this.drawCalls;
  }

  resize(width: number, height: number, dpr: number): void {
    this.width = Math.max(1, Math.floor(width));
    this.height = Math.max(1, Math.floor(height));
    this.canvas.width = Math.max(1, Math.floor(this.width * dpr));
    this.canvas.height = Math.max(1, Math.floor(this.height * dpr));
    this.canvas.style.width = this.width + "px";
    this.canvas.style.height = this.height + "px";
    this.gl.viewport(0, 0, this.canvas.width, this.canvas.height);
  }

  private buffer(name: string): WebGLBuffer {
    let b = this.buffers.get(name);
    if (!b) {
      b = this.gl.createBuffer()!;
      this.buffers.set(name, b);
    }
    return b;
  }

  private upload(name: string, data: Float32Array, used: number): WebGLBuffer {
    const gl = this.gl;
    const buf = this.buffer(name);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, data.subarray(0, used), gl.DYNAMIC_DRAW);
    return buf;
  }

  /**
   * Draw one frame.
   *
   * `upload: false` = the scene arrays are unchanged (camera-only redraw): no
   * bufferData for fills/strokes/nodes and no node-texture refresh. The persistent
   * GL objects already hold exactly this geometry.
   */
  draw(
    scene: SceneLike,
    background: readonly [number, number, number, number],
    uniforms: UniformData,
    opts: { readonly upload?: boolean } = {}
  ): void {
    const gl = this.gl;
    const upload = opts.upload !== false;
    if (upload) this.uploadedRevision = scene.revision;
    // Viewport culling depends on the camera, so a pan/zoom must re-pack even when the
    // scene content is unchanged (which is exactly when `upload` is false).
    const clipKey = uniforms.clip.join(",");
    const cullChanged = clipKey !== this.cullClipKey;
    const repack = upload || cullChanged;
    if (cullChanged) this.cullClipKey = clipKey;
    const cullRect = viewportRect(uniforms.clip, uniforms.size[0], uniforms.size[1], 2);
    gl.clearColor(background[0], background[1], background[2], background[3]);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(null);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);

    const setUniforms = (p: Program): void => {
      gl.uniform4f(p.uClip, uniforms.clip[0], uniforms.clip[1], uniforms.clip[2], uniforms.clip[3]);
      gl.uniform2f(p.uSize, uniforms.size[0], uniforms.size[1]);
      gl.uniform1f(p.uZoom, uniforms.zoom);
    };
    let draws = 0;

    // ---- region fills ----
    if (scene.fillVertexCount > 0) {
      const p = this.fillProgram;
      gl.useProgram(p.program);
      setUniforms(p);
      let buf = this.buffers.get("fill") ?? null;
      if (repack) {
        // Keep only triangles whose bbox touches the viewport; drawArrays needs whole
        // triangles, so test all three vertices at once and pack survivors contiguously.
        const src = scene.fillXy;
        const colors = scene.fillColor;
        const data = new Float32Array(scene.fillVertexCount * 3);
        const u = new Uint32Array(data.buffer);
        let out = 0;
        const rect = cullRect;
        for (let t = 0; t + 2 < scene.fillVertexCount; t += 3) {
          const x0 = src[t * 2], y0 = src[t * 2 + 1];
          const x1 = src[(t + 1) * 2], y1 = src[(t + 1) * 2 + 1];
          const x2 = src[(t + 2) * 2], y2 = src[(t + 2) * 2 + 1];
          const minX = Math.min(x0, x1, x2), maxX = Math.max(x0, x1, x2);
          const minY = Math.min(y0, y1, y2), maxY = Math.max(y0, y1, y2);
          if (maxX < rect.minX || minX > rect.maxX || maxY < rect.minY || minY > rect.maxY) continue;
          for (let k = 0; k < 3; k++) {
            const vi = t + k;
            data[out * 3] = src[vi * 2];
            data[out * 3 + 1] = src[vi * 2 + 1];
            u[out * 3 + 2] = colors[vi];
            out++;
          }
        }
        this.culledFillVerts = out;
        buf = this.upload("fill", data, out * 3);
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, buf!);
      gl.vertexAttribDivisor(0, 0);
      gl.vertexAttribDivisor(1, 0);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 12, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 12, 8);
      gl.drawArrays(gl.TRIANGLES, 0, this.culledFillVerts);
      draws++;
    }

    // ---- strokes / hard boundaries share the segment program ----
    const drawSegments = (count: number, segs: Float32Array, colors: Uint32Array, name: string, doCull = false): void => {
      if (count === 0) return;
      const p = this.segProgram;
      gl.useProgram(p.program);
      setUniforms(p);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuffer);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(0, 0);
      let buf = this.buffers.get(name) ?? null;
      let drawn = count;
      if (repack || (doCull && cullChanged)) {
        const data = new Float32Array(count * 8);
        const u = new Uint32Array(data.buffer);
        const rect = cullRect;
        let out = 0;
        for (let i = 0; i < count; i++) {
          const ax = segs[i * 5], ay = segs[i * 5 + 1];
          const bx = segs[i * 5 + 2], by = segs[i * 5 + 3];
          if (doCull) {
            const minX = ax < bx ? ax : bx, maxX = ax > bx ? ax : bx;
            const minY = ay < by ? ay : by, maxY = ay > by ? ay : by;
            if (maxX < rect.minX || minX > rect.maxX || maxY < rect.minY || minY > rect.maxY) continue;
          }
          const b = out * 8;
          data[b] = ax;
          data[b + 1] = ay;
          data[b + 2] = bx;
          data[b + 3] = by;
          data[b + 4] = segs[i * 5 + 4];
          u[b + 5] = colors[i];
          out++;
        }
        drawn = out;
        if (name === "strokes") this.culledStrokeCount = drawn;
        buf = this.upload(name, data, drawn * 8);
      } else if (doCull && name === "strokes") {
        drawn = this.culledStrokeCount;
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, buf!);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 32, 0);
      gl.vertexAttribDivisor(1, 1);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 32, 16);
      gl.vertexAttribDivisor(2, 1);
      gl.enableVertexAttribArray(3);
      gl.vertexAttribIPointer(3, 1, gl.UNSIGNED_INT, 32, 20);
      gl.vertexAttribDivisor(3, 1);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, drawn);
      draws++;
    };

    drawSegments(scene.strokeCount, scene.strokeSeg, scene.strokeColor, "strokes", true);

    // ---- nodes (also refresh the position texture the edge shader reads) ----
    if (scene.nodeCount > 0) {
      const p = this.nodeProgram;
      gl.useProgram(p.program);
      setUniforms(p);
      const count = scene.nodeCount;
      let buf = this.buffers.get("nodes") ?? null;
      if (upload) {
        // The scene already provides the interleaved instance layout, so this is a
        // straight upload instead of a per-frame SoA->AoS re-pack.
        buf = this.upload("nodes", scene.nodeInstance, count * 4);
        this.uploadNodeTexture(scene, count);
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuffer);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf!);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 16, 0);
      gl.vertexAttribDivisor(1, 1);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribIPointer(2, 1, gl.UNSIGNED_INT, 16, 12);
      gl.vertexAttribDivisor(2, 1);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, count);
      draws++;
    }

    // ---- edges: index-only instance buffer, positions from the node texture ----
    if (scene.edgeCount > 0 && this.nodeTex) {
      const p = this.edgeProgram;
      gl.useProgram(p.program);
      setUniforms(p);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.nodeTex);
      gl.uniform1i(p.uNodes ?? null, 0);
      gl.uniform1i(p.uTexW ?? null, this.nodeTexW);
      gl.uniform1f(p.uHalfPx ?? null, uniforms.edgeHalfPx ?? 0.75);
      const packed = scene.edgeColorPacked >>> 0;
      gl.uniform4f(
        p.uEdgeColor ?? null,
        (packed & 0xff) / 255,
        ((packed >>> 8) & 0xff) / 255,
        ((packed >>> 16) & 0xff) / 255,
        ((packed >>> 24) & 0xff) / 255
      );
      if (!this.edgeIndexBuffer) this.edgeIndexBuffer = gl.createBuffer()!;
      if (upload && (scene.edgeTopology !== this.uploadedEdgeTopology || this.edgeIndexCount !== scene.edgeCount)) {
        gl.bindBuffer(gl.ARRAY_BUFFER, this.edgeIndexBuffer);
        gl.bufferData(
          gl.ARRAY_BUFFER,
          scene.edgeEnds.subarray(0, scene.edgeCount * 2) as Uint32Array<ArrayBuffer>,
          gl.DYNAMIC_DRAW
        );
        this.uploadedEdgeTopology = scene.edgeTopology;
        this.edgeIndexCount = scene.edgeCount;
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuffer);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.edgeIndexBuffer);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 8, 0);
      gl.vertexAttribDivisor(1, 1);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribIPointer(2, 1, gl.UNSIGNED_INT, 8, 4);
      gl.vertexAttribDivisor(2, 1);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, scene.edgeCount);
      draws++;
    }

    drawSegments(scene.hardCount, scene.hardSeg, scene.hardColor, "hard");
    this.drawCalls = draws;
  }

  /** Upload node positions as an RGBA32F texture for the indexed edge shader. */
  private uploadNodeTexture(scene: SceneLike, count: number): void {
    const gl = this.gl;
    const w = this.nodeTexW;
    const h = Math.max(1, Math.ceil(count / w));
    if (!this.nodeTex) {
      this.nodeTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.nodeTex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      this.nodeTexH = 0;
    }
    gl.bindTexture(gl.TEXTURE_2D, this.nodeTex);
    const need = w * h * 4;
    if (this.nodeScratch.length < need) this.nodeScratch = new Float32Array(need);
    const data = this.nodeScratch;
    data.fill(0, 0, need);
    for (let i = 0; i < count; i++) {
      data[i * 4] = scene.nodeXyr[i * 3];
      data[i * 4 + 1] = scene.nodeXyr[i * 3 + 1];
      data[i * 4 + 2] = scene.nodeXyr[i * 3 + 2];
    }
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    if (this.nodeTexH !== h) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, data.subarray(0, need));
      this.nodeTexH = h;
    } else {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.FLOAT, data.subarray(0, need));
    }
  }

  destroy(): void {
    const gl = this.gl;
    for (const b of this.buffers.values()) gl.deleteBuffer(b);
    this.buffers.clear();
    gl.deleteBuffer(this.quadBuffer);
    if (this.edgeIndexBuffer) gl.deleteBuffer(this.edgeIndexBuffer);
    if (this.nodeTex) gl.deleteTexture(this.nodeTex);
    gl.deleteProgram(this.nodeProgram.program);
    gl.deleteProgram(this.segProgram.program);
    gl.deleteProgram(this.edgeProgram.program);
    gl.deleteProgram(this.fillProgram.program);
    const lose = gl.getExtension("WEBGL_lose_context");
    lose?.loseContext();
  }
}
