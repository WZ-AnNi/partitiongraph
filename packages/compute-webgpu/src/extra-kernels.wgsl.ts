/**
 * WGSL for the extra compute kernels added to the WebGPU backend.
 *
 * Notes that shaped the design (learned the hard way elsewhere in this package):
 *  - WebGPU guarantees only 8 storage buffers per compute stage, so every entry
 *    point below stays at or under that count.
 *  - Workgroups have NO ordering guarantee, so no kernel writes a buffer that
 *    another workgroup reads. Outputs go to dedicated buffers (double-buffered).
 *  - Core WGSL has no f64: arithmetic is f32. The reference is f64, so GPU results
 *    are validated with a declared relative tolerance rather than bit-equality.
 *  - One invocation per RING for the ring kernels: polygon rings are small, and
 *    this removes any need for a vertex->ring index array.
 */

export const EXTRA_KERNELS_WGSL = /* wgsl */ `
struct VectorParams {
  n: u32,
  alpha: f32,
  _p0: u32,
  _p1: u32,
};
@group(0) @binding(0) var<uniform> vp: VectorParams;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> vout: array<f32>;
// partial[i] = a[i]*b[i]; the host sums this because WebGPU has no float atomics.
@group(0) @binding(4) var<storage, read_write> partial: array<f32>;

@compute @workgroup_size(64)
fn vector_ops(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= vp.n) { return; }
  let av = a[i];
  let bv = b[i];
  vout[i] = av * vp.alpha + bv;
  partial[i] = av * bv;
}

struct RingParams {
  ringCount: u32,
  vertCount: u32,
  _p0: u32,
  _p1: u32,
};
@group(0) @binding(0) var<uniform> rp: RingParams;
@group(0) @binding(1) var<storage, read> verts: array<f32>;
@group(0) @binding(2) var<storage, read> sizes: array<i32>;
@group(0) @binding(3) var<storage, read> offsets: array<i32>;
// outVertices is 4 * vertCount floats (each input vertex yields two output points).
@group(0) @binding(4) var<storage, read_write> outVerts: array<f32>;

@compute @workgroup_size(64)
fn spline_rings(@builtin(global_invocation_id) g: vec3<u32>) {
  let r = g.x;
  if (r >= rp.ringCount) { return; }
  let m = u32(sizes[r]);
  let base = u32(offsets[r]) * 2u;   // float index of the ring's first vertex
  let obase = base * 2u;             // 2m vertices * 2 floats = 4*m floats per ring
  for (var i: u32 = 0u; i < m; i = i + 1u) {
    let j = select(i + 1u, 0u, i + 1u == m);
    let ax = verts[base + i * 2u];
    let ay = verts[base + i * 2u + 1u];
    let bx = verts[base + j * 2u];
    let by = verts[base + j * 2u + 1u];
    outVerts[obase + i * 4u] = ax * 0.75 + bx * 0.25;
    outVerts[obase + i * 4u + 1u] = ay * 0.75 + by * 0.25;
    outVerts[obase + i * 4u + 2u] = ax * 0.25 + bx * 0.75;
    outVerts[obase + i * 4u + 3u] = ay * 0.25 + by * 0.75;
  }
}

struct OffsetParams {
  ringCount: u32,
  vertCount: u32,
  miterLimit: f32,
  _p0: u32,
};
@group(0) @binding(0) var<uniform> op: OffsetParams;
@group(0) @binding(1) var<storage, read> overts: array<f32>;
@group(0) @binding(2) var<storage, read> osizes: array<i32>;
@group(0) @binding(3) var<storage, read> ooffsets: array<i32>;
@group(0) @binding(4) var<storage, read> odeltas: array<f32>;
@group(0) @binding(5) var<storage, read_write> oout: array<f32>;

@compute @workgroup_size(64)
fn polygon_offset_rings(@builtin(global_invocation_id) g: vec3<u32>) {
  let r = g.x;
  if (r >= op.ringCount) { return; }
  let m = u32(osizes[r]);
  let delta = odeltas[r];
  let base = u32(ooffsets[r]) * 2u;
  // Copy through first so untouched vertices are still emitted.
  for (var t: u32 = 0u; t < m * 2u; t = t + 1u) { oout[base + t] = overts[base + t]; }
  if (m < 3u || delta == 0.0) { return; }
  var area2: f32 = 0.0;
  for (var i: u32 = 0u; i < m; i = i + 1u) {
    let j = select(i + 1u, 0u, i + 1u == m);
    area2 = area2 + overts[base + i * 2u] * overts[base + j * 2u + 1u]
                  - overts[base + j * 2u] * overts[base + i * 2u + 1u];
  }
  var sign: f32 = 1.0;
  if (area2 < 0.0) { sign = -1.0; }
  for (var i: u32 = 0u; i < m; i = i + 1u) {
    let ip = select(i - 1u, m - 1u, i == 0u);
    let inx = select(i + 1u, 0u, i + 1u == m);
    let px = overts[base + i * 2u];
    let py = overts[base + i * 2u + 1u];
    var e1x = px - overts[base + ip * 2u];
    var e1y = py - overts[base + ip * 2u + 1u];
    var e2x = overts[base + inx * 2u] - px;
    var e2y = overts[base + inx * 2u + 1u] - py;
    let l1 = sqrt(e1x * e1x + e1y * e1y);
    let l2 = sqrt(e2x * e2x + e2y * e2y);
    if (l1 == 0.0 || l2 == 0.0) { continue; }
    e1x = e1x / l1; e1y = e1y / l1;
    e2x = e2x / l2; e2y = e2y / l2;
    let n1x = e1y * sign; let n1y = -e1x * sign;
    let n2x = e2y * sign; let n2y = -e2x * sign;
    var mx = n1x + n2x; var my = n1y + n2y;
    let ml = sqrt(mx * mx + my * my);
    if (ml < 1e-12) { mx = n2x; my = n2y; } else { mx = mx / ml; my = my / ml; }
    var cosHalf = mx * n2x + my * n2y;
    if (cosHalf < 1e-6) { cosHalf = 1e-6; }
    var len = delta / cosHalf;
    let cap = abs(delta) * op.miterLimit;
    if (abs(len) > cap) { if (len > 0.0) { len = cap; } else { len = -cap; } }
    oout[base + i * 2u] = px + mx * len;
    oout[base + i * 2u + 1u] = py + my * len;
  }
}
`;

export const VECTOR_OPS_ENTRY_POINT = "vector_ops";
export const SPLINE_RINGS_ENTRY_POINT = "spline_rings";
export const POLYGON_OFFSET_RINGS_ENTRY_POINT = "polygon_offset_rings";
export const VECTOR_OPS_PIPELINE_KEY = "webgpu:vector-ops";
export const SPLINE_PIPELINE_KEY = "webgpu:spline";
export const POLYGON_OFFSET_PIPELINE_KEY = "webgpu:polygon-offset";
