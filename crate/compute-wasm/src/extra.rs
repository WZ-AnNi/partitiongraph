//! Extra kernels: vector ops, Chaikin spline, spatial hash, polygon intersection,
//! polygon offset.
//!
//! Every function here is a line-for-line port of packages/compute/src/extra-kernels.ts.
//! The numeric contract is shared with the rest of the crate (see forces.rs): read
//! f32 inputs (widened to f64), do intermediate arithmetic in f64, store results back
//! as f32. f64::sqrt and JS Math.sqrt are both IEEE-754 correctly rounded, so results
//! are bit-identical rather than merely close.
//!
//! quadtree-build is deliberately NOT here: its output size (node count) is data
//! dependent, which does not fit the bump-arena "reserve the exact byte total up
//! front" contract without a two-pass sizing dance, and its pointer-chasing build is
//! not a WASM win. It stays on the TypeScript backend; see docs/wasm-backend.md.

use core::slice;

#[inline(always)]
fn d(v: f32) -> f64 {
    v as f64
}

pub unsafe fn u8s_mut<'a>(ptr: u32, len: usize) -> &'a mut [u8] {
    slice::from_raw_parts_mut(ptr as usize as *mut u8, len)
}

/// out[i] = a[i]*alpha + b[i]; returns sum(a[i]*b[i]).
pub fn vector_ops(a: &[f32], b: &[f32], alpha: f64, out: &mut [f32]) -> f64 {
    let n = a.len();
    let mut dot = 0.0f64;
    for i in 0..n {
        let av = d(a[i]);
        let bv = d(b[i]);
        out[i] = (av * alpha + bv) as f32;
        dot += av * bv;
    }
    dot
}

/// One Chaikin pass over each closed ring. vertices is interleaved x,y.
/// out_vertices must hold 2x the vertices; out_sizes[r] = 2 * sizes[r].
pub fn spline_batch(
    vertices: &[f32],
    sizes: &[i32],
    out_vertices: &mut [f32],
    out_sizes: &mut [i32],
) {
    let ring_count = sizes.len();
    let mut base_v = 0usize;
    let mut w = 0usize;
    for r in 0..ring_count {
        let m = sizes[r] as usize;
        out_sizes[r] = (m * 2) as i32;
        for i in 0..m {
            let j = if i + 1 == m { 0 } else { i + 1 };
            let ax = d(vertices[(base_v + i) * 2]);
            let ay = d(vertices[(base_v + i) * 2 + 1]);
            let bx = d(vertices[(base_v + j) * 2]);
            let by = d(vertices[(base_v + j) * 2 + 1]);
            out_vertices[w] = (ax * 0.75 + bx * 0.25) as f32;
            w += 1;
            out_vertices[w] = (ay * 0.75 + by * 0.25) as f32;
            w += 1;
            out_vertices[w] = (ax * 0.25 + bx * 0.75) as f32;
            w += 1;
            out_vertices[w] = (ay * 0.25 + by * 0.75) as f32;
            w += 1;
        }
        base_v += m;
    }
}

/// Deterministic uniform-grid hash + counting sort.
pub fn spatial_hash_build(
    n: usize,
    x: &[f32],
    y: &[f32],
    cell_size: f64,
    buckets: usize,
    bucket_of: &mut [i32],
    sorted_order: &mut [i32],
    sorted_bucket: &mut [i32],
) {
    let bcount = buckets as i64;
    let mut counts = vec![0i32; buckets];
    let _ = bcount;
    for i in 0..n {
        let cx = (d(x[i]) / cell_size).floor() as i32;
        let cy = (d(y[i]) / cell_size).floor() as i32;
        // 32-bit wrapping integer hash, identical to the TS Math.imul form and to WGSL
        // u32 arithmetic (see extra-kernels.ts).
        let ux = cx as u32;
        let uy = cy as u32;
        let h = ux.wrapping_mul(92837111u32) ^ uy.wrapping_mul(689287499u32);
        let b = (h % buckets as u32) as i32;
        bucket_of[i] = b;
        counts[b as usize] += 1;
    }
    let mut start = vec![0i32; buckets + 1];
    for b in 0..buckets {
        start[b + 1] = start[b] + counts[b];
    }
    let mut cursor = start[0..buckets].to_vec();
    for i in 0..n {
        let b = bucket_of[i] as usize;
        let dst = cursor[b] as usize;
        cursor[b] += 1;
        sorted_order[dst] = i as i32;
        sorted_bucket[dst] = b as i32;
    }
}

#[inline(always)]
fn orient(ax: f64, ay: f64, bx: f64, by: f64, cx: f64, cy: f64) -> f64 {
    (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
}

#[inline(always)]
fn on_segment(ax: f64, ay: f64, bx: f64, by: f64, px: f64, py: f64) -> bool {
    let minx = if ax < bx { ax } else { bx };
    let maxx = if ax > bx { ax } else { bx };
    let miny = if ay < by { ay } else { by };
    let maxy = if ay > by { ay } else { by };
    minx <= px && px <= maxx && miny <= py && py <= maxy
}

fn segs_intersect(ax: f64, ay: f64, bx: f64, by: f64, cx: f64, cy: f64, dx: f64, dy: f64) -> bool {
    let d1 = orient(cx, cy, dx, dy, ax, ay);
    let d2 = orient(cx, cy, dx, dy, bx, by);
    let d3 = orient(ax, ay, bx, by, cx, cy);
    let d4 = orient(ax, ay, bx, by, dx, dy);
    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return true;
    }
    if d1 == 0.0 && on_segment(cx, cy, dx, dy, ax, ay) {
        return true;
    }
    if d2 == 0.0 && on_segment(cx, cy, dx, dy, bx, by) {
        return true;
    }
    if d3 == 0.0 && on_segment(ax, ay, bx, by, cx, cy) {
        return true;
    }
    if d4 == 0.0 && on_segment(ax, ay, bx, by, dx, dy) {
        return true;
    }
    false
}

fn point_in_ring(px: f64, py: f64, v: &[f32], base: usize, m: usize) -> bool {
    let mut inside = false;
    let mut j = m - 1;
    for i in 0..m {
        let xi = d(v[base + i * 2]);
        let yi = d(v[base + i * 2 + 1]);
        let xj = d(v[base + j * 2]);
        let yj = d(v[base + j * 2 + 1]);
        if orient(xj, yj, xi, yi, px, py) == 0.0 && on_segment(xj, yj, xi, yi, px, py) {
            return true;
        }
        if (yi > py) != (yj > py) {
            let x_cross = ((xj - xi) * (py - yi)) / (yj - yi) + xi;
            if px < x_cross {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// flags[p] = 1 when the pair touches/overlaps. Returns the count of intersecting pairs.
pub fn polygon_intersection_batch(
    vertices: &[f32],
    sizes: &[i32],
    pairs: &[i32],
    flags: &mut [u8],
) -> i32 {
    let ring_count = sizes.len();
    let mut off = vec![0i32; ring_count + 1];
    for i in 0..ring_count {
        off[i + 1] = off[i] + sizes[i];
    }
    let pair_count = pairs.len() / 2;
    let mut hits = 0i32;
    for p in 0..pair_count {
        let ra = pairs[p * 2] as usize;
        let rb = pairs[p * 2 + 1] as usize;
        let ma = sizes[ra] as usize;
        let mb = sizes[rb] as usize;
        let ba = (off[ra] as usize) * 2;
        let bb = (off[rb] as usize) * 2;
        let mut hit = false;

        let mut aminx = f64::INFINITY;
        let mut aminy = f64::INFINITY;
        let mut amaxx = f64::NEG_INFINITY;
        let mut amaxy = f64::NEG_INFINITY;
        for i in 0..ma {
            let x = d(vertices[ba + i * 2]);
            let y = d(vertices[ba + i * 2 + 1]);
            if x < aminx { aminx = x; }
            if x > amaxx { amaxx = x; }
            if y < aminy { aminy = y; }
            if y > amaxy { amaxy = y; }
        }
        let mut bminx = f64::INFINITY;
        let mut bminy = f64::INFINITY;
        let mut bmaxx = f64::NEG_INFINITY;
        let mut bmaxy = f64::NEG_INFINITY;
        for i in 0..mb {
            let x = d(vertices[bb + i * 2]);
            let y = d(vertices[bb + i * 2 + 1]);
            if x < bminx { bminx = x; }
            if x > bmaxx { bmaxx = x; }
            if y < bminy { bminy = y; }
            if y > bmaxy { bmaxy = y; }
        }
        if !(amaxx < bminx || bmaxx < aminx || amaxy < bminy || bmaxy < aminy) {
            let mut broke = false;
            for i in 0..ma {
                let i2 = if i + 1 == ma { 0 } else { i + 1 };
                let ax = d(vertices[ba + i * 2]);
                let ay = d(vertices[ba + i * 2 + 1]);
                let bx = d(vertices[ba + i2 * 2]);
                let by = d(vertices[ba + i2 * 2 + 1]);
                for j in 0..mb {
                    let j2 = if j + 1 == mb { 0 } else { j + 1 };
                    let cx = d(vertices[bb + j * 2]);
                    let cy = d(vertices[bb + j * 2 + 1]);
                    let dx = d(vertices[bb + j2 * 2]);
                    let dy = d(vertices[bb + j2 * 2 + 1]);
                    if segs_intersect(ax, ay, bx, by, cx, cy, dx, dy) {
                        hit = true;
                        broke = true;
                        break;
                    }
                }
                if broke {
                    break;
                }
            }
            if !hit && ma > 0 && mb > 0 {
                if point_in_ring(d(vertices[bb]), d(vertices[bb + 1]), vertices, ba, ma) {
                    hit = true;
                } else if point_in_ring(d(vertices[ba]), d(vertices[ba + 1]), vertices, bb, mb) {
                    hit = true;
                }
            }
        }
        flags[p] = if hit { 1 } else { 0 };
        if hit {
            hits += 1;
        }
    }
    hits
}

/// Per-vertex mitered offset; writes exactly the input vertex count.
pub fn polygon_offset_batch(
    vertices: &[f32],
    sizes: &[i32],
    deltas: &[f32],
    miter_limit: f64,
    out: &mut [f32],
) {
    let ring_count = sizes.len();
    let mut off = vec![0i32; ring_count + 1];
    for i in 0..ring_count {
        off[i + 1] = off[i] + sizes[i];
    }
    for r in 0..ring_count {
        let m = sizes[r] as usize;
        let delta = d(deltas[r]);
        let base = (off[r] as usize) * 2;
        for i in 0..m * 2 {
            out[base + i] = vertices[base + i];
        }
        if m < 3 || delta == 0.0 {
            continue;
        }
        let mut area2 = 0.0f64;
        for i in 0..m {
            let j = if i + 1 == m { 0 } else { i + 1 };
            area2 += d(vertices[base + i * 2]) * d(vertices[base + j * 2 + 1])
                - d(vertices[base + j * 2]) * d(vertices[base + i * 2 + 1]);
        }
        let sign = if area2 >= 0.0 { 1.0 } else { -1.0 };
        for i in 0..m {
            let ip = if i == 0 { m - 1 } else { i - 1 };
            let inx = if i + 1 == m { 0 } else { i + 1 };
            let px = d(vertices[base + i * 2]);
            let py = d(vertices[base + i * 2 + 1]);
            let ppx = d(vertices[base + ip * 2]);
            let ppy = d(vertices[base + ip * 2 + 1]);
            let npx = d(vertices[base + inx * 2]);
            let npy = d(vertices[base + inx * 2 + 1]);
            let mut e1x = px - ppx;
            let mut e1y = py - ppy;
            let mut e2x = npx - px;
            let mut e2y = npy - py;
            let l1 = (e1x * e1x + e1y * e1y).sqrt();
            let l2 = (e2x * e2x + e2y * e2y).sqrt();
            if l1 == 0.0 || l2 == 0.0 {
                continue;
            }
            e1x /= l1;
            e1y /= l1;
            e2x /= l2;
            e2y /= l2;
            let n1x = e1y * sign;
            let n1y = -e1x * sign;
            let n2x = e2y * sign;
            let n2y = -e2x * sign;
            let mut mx = n1x + n2x;
            let mut my = n1y + n2y;
            let ml = (mx * mx + my * my).sqrt();
            if ml < 1e-12 {
                mx = n2x;
                my = n2y;
            } else {
                mx /= ml;
                my /= ml;
            }
            let mut cos_half = mx * n2x + my * n2y;
            if cos_half < 1e-6 {
                cos_half = 1e-6;
            }
            let mut len = delta / cos_half;
            let cap = delta.abs() * miter_limit;
            if len.abs() > cap {
                len = if len > 0.0 { cap } else { -cap };
            }
            out[base + i * 2] = (px + mx * len) as f32;
            out[base + i * 2 + 1] = (py + my * len) as f32;
        }
    }
}
