//! Batched minimum boundary distance between polygon rings.
//!
//! A port of the reference `ringRingDistance` / `segmentSegmentDistance` pair.
//! Level of detail:
//!
//!  * The reference is `number` (f64) throughout, reading f32 vertices and
//!    writing f32 results. This port matches that exactly, so distances are
//!    bit-identical.
//!  * The cheap bounding-box lower-bound prune is kept: it only ever SKIPS a
//!    pair when the box distance already exceeds the best found so far, which
//!    cannot change the minimum.
//!  * The segment-ordering of the inner loop is unchanged, so the `best`
//!    reduction visits candidates in the same order (f64 min is exact/associative
//!    for the same values, but keeping the order removes any doubt).

#[inline(always)]
fn orient(ax: f64, ay: f64, bx: f64, by: f64, cx: f64, cy: f64) -> f64 {
    (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
}

#[inline(always)]
fn on_seg(ax: f64, ay: f64, bx: f64, by: f64, px: f64, py: f64) -> bool {
    px >= ax.min(bx) - 1e-9
        && px <= ax.max(bx) + 1e-9
        && py >= ay.min(by) - 1e-9
        && py <= ay.max(by) + 1e-9
}

#[inline(always)]
fn segments_intersect(
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
    cx: f64,
    cy: f64,
    dx: f64,
    dy: f64,
) -> bool {
    let d1 = orient(cx, cy, dx, dy, ax, ay);
    let d2 = orient(cx, cy, dx, dy, bx, by);
    let d3 = orient(ax, ay, bx, by, cx, cy);
    let d4 = orient(ax, ay, bx, by, dx, dy);
    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return true;
    }
    if d1 == 0.0 && on_seg(cx, cy, dx, dy, ax, ay) {
        return true;
    }
    if d2 == 0.0 && on_seg(cx, cy, dx, dy, bx, by) {
        return true;
    }
    if d3 == 0.0 && on_seg(ax, ay, bx, by, cx, cy) {
        return true;
    }
    if d4 == 0.0 && on_seg(ax, ay, bx, by, dx, dy) {
        return true;
    }
    false
}

#[inline(always)]
fn point_segment_distance_sq(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let abx = bx - ax;
    let aby = by - ay;
    let len2 = abx * abx + aby * aby;
    if len2 < 1e-18 {
        let dx = px - ax;
        let dy = py - ay;
        return dx * dx + dy * dy;
    }
    let mut t = ((px - ax) * abx + (py - ay) * aby) / len2;
    t = if t < 0.0 {
        0.0
    } else if t > 1.0 {
        1.0
    } else {
        t
    };
    let dx = ax + abx * t - px;
    let dy = ay + aby * t - py;
    dx * dx + dy * dy
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn segment_segment_distance(
    a0x: f64,
    a0y: f64,
    a1x: f64,
    a1y: f64,
    b0x: f64,
    b0y: f64,
    b1x: f64,
    b1y: f64,
) -> f64 {
    if segments_intersect(a0x, a0y, a1x, a1y, b0x, b0y, b1x, b1y) {
        return 0.0;
    }
    let mut best = point_segment_distance_sq(a0x, a0y, b0x, b0y, b1x, b1y);
    let d1 = point_segment_distance_sq(a1x, a1y, b0x, b0y, b1x, b1y);
    if d1 < best {
        best = d1;
    }
    let d2 = point_segment_distance_sq(b0x, b0y, a0x, a0y, a1x, a1y);
    if d2 < best {
        best = d2;
    }
    let d3 = point_segment_distance_sq(b1x, b1y, a0x, a0y, a1x, a1y);
    if d3 < best {
        best = d3;
    }
    best.sqrt()
}

/// Minimum boundary distance between ring A (offset `off_a`, `len_a` verts) and
/// ring B, both living in the interleaved `[x0,y0,x1,y1,...]` vertex buffer.
pub fn ring_ring_distance(buf: &[f32], off_a: usize, len_a: usize, off_b: usize, len_b: usize) -> f64 {
    if len_a == 0 || len_b == 0 {
        return 0.0;
    }
    let mut best = f64::INFINITY;
    for i in 0..len_a {
        let a0x = buf[(off_a + i) * 2] as f64;
        let a0y = buf[(off_a + i) * 2 + 1] as f64;
        let ni = (i + 1) % len_a;
        let a1x = buf[(off_a + ni) * 2] as f64;
        let a1y = buf[(off_a + ni) * 2 + 1] as f64;
        let a_min_x = a0x.min(a1x);
        let a_max_x = a0x.max(a1x);
        let a_min_y = a0y.min(a1y);
        let a_max_y = a0y.max(a1y);
        for j in 0..len_b {
            let b0x = buf[(off_b + j) * 2] as f64;
            let b0y = buf[(off_b + j) * 2 + 1] as f64;
            let nj = (j + 1) % len_b;
            let b1x = buf[(off_b + nj) * 2] as f64;
            let b1y = buf[(off_b + nj) * 2 + 1] as f64;
            // Axis-aligned box gap (0 when the boxes overlap on that axis).
            let gx = (a_min_x - b0x.max(b1x)).max(b1x.min(b0x) - a_max_x).max(0.0);
            let gy = (a_min_y - b0y.max(b1y)).max(b1y.min(b0y) - a_max_y).max(0.0);
            // V8 uses fdlibm's Kahan-scaled hypot; matching it keeps the prune
            // decision identical to the reference (a differing last ulp here can
            // flip the `>= best` comparison and change which candidate wins).
            if super::forces::js_hypot(gx, gy) >= best {
                continue;
            }
            let d = segment_segment_distance(a0x, a0y, a1x, a1y, b0x, b0y, b1x, b1y);
            if d < best {
                best = d;
            }
        }
    }
    if best.is_finite() {
        best
    } else {
        0.0
    }
}

/// Fill `distances[p]` for every pair in `pairs`.
pub fn polygon_distance_batch(vertices: &[f32], ring_sizes: &[i32], pairs: &[i32], distances: &mut [f32]) {
    let ring_count = ring_sizes.len();
    let mut offsets = vec![0usize; ring_count + 1];
    for i in 0..ring_count {
        offsets[i + 1] = offsets[i] + ring_sizes[i].max(0) as usize;
    }
    let pair_count = distances.len();
    for p in 0..pair_count {
        let a = pairs[p * 2];
        let b = pairs[p * 2 + 1];
        if a < 0 || b < 0 || (a as usize) >= ring_count || (b as usize) >= ring_count {
            distances[p] = 0.0;
            continue;
        }
        let (a, b) = (a as usize, b as usize);
        let d = ring_ring_distance(
            vertices,
            offsets[a],
            ring_sizes[a].max(0) as usize,
            offsets[b],
            ring_sizes[b].max(0) as usize,
        );
        distances[p] = d as f32;
    }
}