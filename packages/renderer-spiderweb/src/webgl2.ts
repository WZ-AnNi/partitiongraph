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
  };
}

export class WebGl2Backend {
  readonly kind = "webgl2" as const;
  private readonly gl: WebGL2RenderingContext;
  private readonly canvas: HTMLCanvasElement;
  private readonly nodeProgram: Program;
  private readonly segProgram: Program;
  private readonly fillProgram: Program;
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

  draw(scene: SceneLike, background: readonly [number, number, number, number], uniforms: UniformData): void {
    const gl = this.gl;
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
      const verts = scene.fillVertexCount;
      const data = new Float32Array(verts * 3);
      const u = new Uint32Array(data.buffer);
      for (let i = 0; i < verts; i++) {
        data[i * 3] = scene.fillXy[i * 2];
        data[i * 3 + 1] = scene.fillXy[i * 2 + 1];
        u[i * 3 + 2] = scene.fillColor[i];
      }
      const buf = this.upload("fill", data, verts * 3);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 12, 0);
      gl.vertexAttribDivisor(0, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 12, 8);
      gl.vertexAttribDivisor(1, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.drawArrays(gl.TRIANGLES, 0, verts);
      draws++;
    }

    // ---- strokes / edges / hard boundaries share the segment program ----
    const drawSegments = (count: number, segs: Float32Array, colors: Uint32Array, name: string): void => {
      if (count === 0) return;
      const p = this.segProgram;
      gl.useProgram(p.program);
      setUniforms(p);
      const data = new Float32Array(count * 8);
      const u = new Uint32Array(data.buffer);
      for (let i = 0; i < count; i++) {
        const b = i * 8;
        data[b] = segs[i * 5];
        data[b + 1] = segs[i * 5 + 1];
        data[b + 2] = segs[i * 5 + 2];
        data[b + 3] = segs[i * 5 + 3];
        data[b + 4] = segs[i * 5 + 4];
        u[b + 5] = colors[i];
      }
      // corner buffer (divisor 0)
      gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuffer);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(0, 0);
      // instance buffer (divisor 1)
      const buf = this.upload(name, data, count * 8);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 32, 0);
      gl.vertexAttribDivisor(1, 1);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 32, 16);
      gl.vertexAttribDivisor(2, 1);
      gl.enableVertexAttribArray(3);
      gl.vertexAttribIPointer(3, 1, gl.UNSIGNED_INT, 32, 20);
      gl.vertexAttribDivisor(3, 1);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, count);
      draws++;
    };

    drawSegments(scene.strokeCount, scene.strokeSeg, scene.strokeColor, "strokes");
    drawSegments(scene.edgeCount, scene.edgeSeg, scene.edgeColor, "edges");

    // ---- nodes ----
    if (scene.nodeCount > 0) {
      const p = this.nodeProgram;
      gl.useProgram(p.program);
      setUniforms(p);
      const count = scene.nodeCount;
      const data = new Float32Array(count * 4);
      const u = new Uint32Array(data.buffer);
      for (let i = 0; i < count; i++) {
        data[i * 4] = scene.nodeXyr[i * 3];
        data[i * 4 + 1] = scene.nodeXyr[i * 3 + 1];
        data[i * 4 + 2] = scene.nodeXyr[i * 3 + 2];
        u[i * 4 + 3] = scene.nodeColor[i];
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuffer);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(0, 0);
      const buf = this.upload("nodes", data, count * 4);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 16, 0);
      gl.vertexAttribDivisor(1, 1);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribIPointer(2, 1, gl.UNSIGNED_INT, 16, 12);
      gl.vertexAttribDivisor(2, 1);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, count);
      draws++;
    }

    drawSegments(scene.hardCount, scene.hardSeg, scene.hardColor, "hard");
    this.drawCalls = draws;
  }

  destroy(): void {
    const gl = this.gl;
    for (const b of this.buffers.values()) gl.deleteBuffer(b);
    this.buffers.clear();
    gl.deleteBuffer(this.quadBuffer);
    gl.deleteProgram(this.nodeProgram.program);
    gl.deleteProgram(this.segProgram.program);
    gl.deleteProgram(this.fillProgram.program);
    const lose = gl.getExtension("WEBGL_lose_context");
    lose?.loseContext();
  }
}
