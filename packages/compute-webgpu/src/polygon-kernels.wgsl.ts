/**
 * WGSL for the batched polygon kernels: ring-ring distance and boolean ring-ring
 * intersection. Each lives in its OWN module string so the two kernel entry points do
 * not have to share a global namespace (WGSL globals are module-scoped, so two
 * pipelines reading "vertices" in one module would collide).
 *
 * f32 only (core WGSL has no f64); validated against the f64 reference with a declared
 * relative tolerance.
 */

const SEG_HELPERS = /* wgsl */ `
fn orient2(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32) -> f32 {
  return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}
fn onSeg(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> bool {
  return min(ax, bx) <= px && px <= max(ax, bx) && min(ay, by) <= py && py <= max(ay, by);
}
fn segsIntersect(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32, dx: f32, dy: f32) -> bool {
  let d1 = orient2(cx, cy, dx, dy, ax, ay);
  let d2 = orient2(cx, cy, dx, dy, bx, by);
  let d3 = orient2(ax, ay, bx, by, cx, cy);
  let d4 = orient2(ax, ay, bx, by, dx, dy);
  if (((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0)) && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))) { return true; }
  if (d1 == 0.0 && onSeg(cx, cy, dx, dy, ax, ay)) { return true; }
  if (d2 == 0.0 && onSeg(cx, cy, dx, dy, bx, by)) { return true; }
  if (d3 == 0.0 && onSeg(ax, ay, bx, by, cx, cy)) { return true; }
  if (d4 == 0.0 && onSeg(ax, ay, bx, by, dx, dy)) { return true; }
  return false;
}
fn pointSegDist(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
  let abx = bx - ax; let aby = by - ay;
  let apx = px - ax; let apy = py - ay;
  let denom = abx * abx + aby * aby;
  var t = 0.0;
  if (denom > 0.0) { t = (apx * abx + apy * aby) / denom; }
  t = clamp(t, 0.0, 1.0);
  let dx = px - (ax + abx * t);
  let dy = py - (ay + aby * t);
  return sqrt(dx * dx + dy * dy);
}
fn segSegDist(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32, dx: f32, dy: f32) -> f32 {
  if (segsIntersect(ax, ay, bx, by, cx, cy, dx, dy)) { return 0.0; }
  var m = pointSegDist(ax, ay, cx, cy, dx, dy);
  m = min(m, pointSegDist(bx, by, cx, cy, dx, dy));
  m = min(m, pointSegDist(cx, cy, ax, ay, bx, by));
  m = min(m, pointSegDist(dx, dy, ax, ay, bx, by));
  return m;
}
`;

export const POLYGON_DISTANCE_WGSL = /* wgsl */ `
struct DParams { pairCount: u32, _p0: u32, _p1: u32, _p2: u32, };
@group(0) @binding(0) var<uniform> dp: DParams;
@group(0) @binding(1) var<storage, read> dverts: array<f32>;
@group(0) @binding(2) var<storage, read> dsizes: array<i32>;
@group(0) @binding(3) var<storage, read> doffsets: array<i32>;
@group(0) @binding(4) var<storage, read> dpairs: array<i32>;
@group(0) @binding(5) var<storage, read_write> dout: array<f32>;
` + SEG_HELPERS + /* wgsl */ `
@compute @workgroup_size(64)
fn polygon_distance_pairs(@builtin(global_invocation_id) g: vec3<u32>) {
  let p = g.x;
  if (p >= dp.pairCount) { return; }
  let ra = u32(dpairs[p * 2u]);
  let rb = u32(dpairs[p * 2u + 1u]);
  let ma = u32(dsizes[ra]);
  let mb = u32(dsizes[rb]);
  let ba = u32(doffsets[ra]) * 2u;
  let bb = u32(doffsets[rb]) * 2u;
  var best: f32 = 3.0e38;
  for (var i: u32 = 0u; i < ma; i = i + 1u) {
    let i2 = select(i + 1u, 0u, i + 1u == ma);
    let ax = dverts[ba + i * 2u]; let ay = dverts[ba + i * 2u + 1u];
    let bx = dverts[ba + i2 * 2u]; let by = dverts[ba + i2 * 2u + 1u];
    for (var j: u32 = 0u; j < mb; j = j + 1u) {
      let j2 = select(j + 1u, 0u, j + 1u == mb);
      let cx = dverts[bb + j * 2u]; let cy = dverts[bb + j * 2u + 1u];
      let dx = dverts[bb + j2 * 2u]; let dy = dverts[bb + j2 * 2u + 1u];
      best = min(best, segSegDist(ax, ay, bx, by, cx, cy, dx, dy));
      if (best == 0.0) { break; }
    }
    if (best == 0.0) { break; }
  }
  dout[p] = best;
}
`;

export const POLYGON_INTERSECTION_WGSL = /* wgsl */ `
struct IParams { pairCount: u32, _p0: u32, _p1: u32, _p2: u32, };
@group(0) @binding(0) var<uniform> ip: IParams;
@group(0) @binding(1) var<storage, read> iverts: array<f32>;
@group(0) @binding(2) var<storage, read> isizes: array<i32>;
@group(0) @binding(3) var<storage, read> ioffsets: array<i32>;
@group(0) @binding(4) var<storage, read> ipairs: array<i32>;
@group(0) @binding(5) var<storage, read_write> iflags: array<u32>;
@group(0) @binding(6) var<storage, read_write> icounter: atomic<u32>;
` + SEG_HELPERS + /* wgsl */ `
fn piPointInRing(px: f32, py: f32, base: u32, m: u32) -> bool {
  var inside = false;
  var j = m - 1u;
  for (var i: u32 = 0u; i < m; i = i + 1u) {
    let xi = iverts[base + i * 2u]; let yi = iverts[base + i * 2u + 1u];
    let xj = iverts[base + j * 2u]; let yj = iverts[base + j * 2u + 1u];
    if (orient2(xj, yj, xi, yi, px, py) == 0.0 && onSeg(xj, yj, xi, yi, px, py)) { return true; }
    if ((yi > py) != (yj > py)) {
      let xCross = ((xj - xi) * (py - yi)) / (yj - yi) + xi;
      if (px < xCross) { inside = !inside; }
    }
    j = i;
  }
  return inside;
}
@compute @workgroup_size(64)
fn polygon_intersection_pairs(@builtin(global_invocation_id) g: vec3<u32>) {
  let p = g.x;
  if (p >= ip.pairCount) { return; }
  let ra = u32(ipairs[p * 2u]);
  let rb = u32(ipairs[p * 2u + 1u]);
  let ma = u32(isizes[ra]);
  let mb = u32(isizes[rb]);
  let ba = u32(ioffsets[ra]) * 2u;
  let bb = u32(ioffsets[rb]) * 2u;
  var hit = false;
  // AABB reject first.
  var aminx = 3.0e38; var aminy = 3.0e38; var amaxx = -3.0e38; var amaxy = -3.0e38;
  for (var i: u32 = 0u; i < ma; i = i + 1u) {
    let x = iverts[ba + i * 2u]; let y = iverts[ba + i * 2u + 1u];
    aminx = min(aminx, x); amaxx = max(amaxx, x); aminy = min(aminy, y); amaxy = max(amaxy, y);
  }
  var bminx = 3.0e38; var bminy = 3.0e38; var bmaxx = -3.0e38; var bmaxy = -3.0e38;
  for (var j0: u32 = 0u; j0 < mb; j0 = j0 + 1u) {
    let x = iverts[bb + j0 * 2u]; let y = iverts[bb + j0 * 2u + 1u];
    bminx = min(bminx, x); bmaxx = max(bmaxx, x); bminy = min(bminy, y); bmaxy = max(bmaxy, y);
  }
  if (!(amaxx < bminx || bmaxx < aminx || amaxy < bminy || bmaxy < aminy)) {
    var broke = false;
    for (var i: u32 = 0u; i < ma; i = i + 1u) {
      let i2 = select(i + 1u, 0u, i + 1u == ma);
      let ax = iverts[ba + i * 2u]; let ay = iverts[ba + i * 2u + 1u];
      let bx = iverts[ba + i2 * 2u]; let by = iverts[ba + i2 * 2u + 1u];
      for (var j: u32 = 0u; j < mb; j = j + 1u) {
        let j2 = select(j + 1u, 0u, j + 1u == mb);
        let cx = iverts[bb + j * 2u]; let cy = iverts[bb + j * 2u + 1u];
        let dx = iverts[bb + j2 * 2u]; let dy = iverts[bb + j2 * 2u + 1u];
        if (segsIntersect(ax, ay, bx, by, cx, cy, dx, dy)) { hit = true; broke = true; break; }
      }
      if (broke) { break; }
    }
    if (!hit && ma > 0u && mb > 0u) {
      if (piPointInRing(iverts[bb], iverts[bb + 1u], ba, ma)) { hit = true; }
      else if (piPointInRing(iverts[ba], iverts[ba + 1u], bb, mb)) { hit = true; }
    }
  }
  if (hit) {
    iflags[p] = 1u;
    atomicAdd(&icounter, 1u);
  } else {
    iflags[p] = 0u;
  }
}
`;

export const POLYGON_DISTANCE_ENTRY_POINT = "polygon_distance_pairs";
export const POLYGON_INTERSECTION_ENTRY_POINT = "polygon_intersection_pairs";
export const POLYGON_DISTANCE_PIPELINE_KEY = "webgpu:polygon-distance";
export const POLYGON_INTERSECTION_PIPELINE_KEY = "webgpu:polygon-intersection";
