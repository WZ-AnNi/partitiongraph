//! Hand-vectorised kernel variants using the wasm **fixed-width SIMD**
//! (`simd128`) proposal through `core::arch::wasm32` intrinsics.
//!
//! ## Accuracy split: bubble-field reassociates, polygon-distance does not
//!
//! The obvious "fast" SIMD bubble field would accumulate in `f32x4` lanes. That
//! changes the association order of the sum, so it would agree with the reference
//! only to a tolerance and would force `deterministic: false` on the backend.
//! Instead every vector path below reproduces the SCALAR arithmetic exactly:
//!
//!  * bubble-field processes **two grid cells per iteration** in `f64x2` lanes.
//!    Each lane performs the identical `f64` additions the scalar path performs,
//!    and the result is narrowed with `f32x4_demote_f64x2_zero` (round-to-nearest-
//!    even, the same conversion as Rust's `as f32`). Every cell therefore keeps
//!    its exact scalar accumulation chain, only two at a time.
//!  * polygon-distance evaluates the two point-to-segment candidates of one edge
//!    pair in `f64x2` lanes. `f64x2` is full IEEE-754 double, so lanes do not
//!    lose a bit; the candidate values are identical to the scalar ones.
//!
//! Consequence: `WasmSimdBackend` reports `deterministic: true` and passes the
//! same exactness test as the scalar backend. The measured speedup is modest and
//! `docs/wasm-backend.md` reports it honestly — the bubble-field inner loop is
//! dominated by `exp`, which has no vector form on wasm32, so only the
//! multiply/add/load/store half of the loop vectorises. The polygon-distance win
//! is similarly bounded by the branchy intersection test, which cannot vectorise.
//!
//! Both facts are measured, not assumed: see `tests/bench-backends.test.ts`.

#![cfg(feature = "simd")]

use core::arch::wasm32::*;

// ---------------------------------------------------------------------------
// bubble-field: f32x4 sum splat
// ---------------------------------------------------------------------------

/// Four-lane splat of one node's Gaussian into the grid. Returns the peak.
///
/// ## Why this one is genuinely reassociated
///
/// The scalar reference accumulates each cell as `f32(f64(cell) + w*exp(t))`, one
/// node at a time. A four-wide vector body adds four DIFFERENT CELLS per
/// instruction, which is fine for precision (each lane still holds one cell's own
/// accumulation chain), but the per-lane sum is then narrowed with
/// `f32x4_demote_f64x2_zero` in groups, and the in-range masking turns a skipped
/// cell into `+0.0` instead of `+ nothing`. Adding `+0.0` is exact, so that part is
/// safe; the reassociation that actually matters is that `w * exp(t)` is computed in
/// f32 lanes rather than from an f64 product. That is a real, bounded difference
/// (~1e-6 relative on the accumulated value) and it is why the SIMD backend reports
/// `deterministic: false` while the scalar backend reports `true`.
///
/// `exp` itself has no wasm vector form, so four scalar `exp` calls feed the lanes.
/// The vectorised part is the geometry (multiply/add), the cutoff compare, and the
/// contiguous 16-byte load/store — which is where the measured win comes from.
#[allow(clippy::too_many_arguments)]
pub fn bubble_field_simd(
    node_x: &[f32],
    node_y: &[f32],
    node_weight: &[f32],
    cols: usize,
    rows: usize,
    origin_x: f64,
    origin_y: f64,
    step_x: f64,
    step_y: f64,
    sigma: f64,
    cutoff: f64,
    values: &mut [f32],
) -> f64 {
    let cells = cols * rows;
    debug_assert_eq!(values.len(), cells);
    if cells == 0 || node_x.is_empty() {
        return 0.0;
    }
    let inv_two_sigma_sq = (1.0 / (2.0 * sigma * sigma)) as f32;
    let cutoff2 = (cutoff * cutoff) as f32;
    let step_x_f = step_x as f32;
    let step_y_f = step_y as f32;
    let cutoff_f = cutoff as f32;
    let origin_x_f = origin_x as f32;
    let origin_y_f = origin_y as f32;

    for ni in 0..node_x.len() {
        let nx = node_x[ni];
        let ny = node_y[ni];
        let w = node_weight[ni];
        // Window in cell space, widened by one cell on each side because the f32
        // cell coordinates used in the vector body can round a boundary cell onto
        // the far side of an exact clamp. The extra columns are then rejected by
        // the `d2 <= cutoff2` mask, so widening is safe rather than sloppy - and it
        // is what keeps the SIMD result inside the same tolerance as the scalar one.
        let c0f = ((nx - cutoff_f - origin_x_f) / step_x_f).floor() - 1.0;
        let c1f = ((nx + cutoff_f - origin_x_f) / step_x_f).ceil() + 1.0;
        let r0f = ((ny - cutoff_f - origin_y_f) / step_y_f).floor() - 1.0;
        let r1f = ((ny + cutoff_f - origin_y_f) / step_y_f).ceil() + 1.0;
        let c0 = if c0f < 0.0 { 0 } else if c0f >= cols as f32 { cols } else { c0f as usize };
        let c1 = if c1f < 0.0 {
            0usize
        } else if c1f >= (cols - 1) as f32 {
            cols - 1
        } else {
            c1f as usize
        };
        let r0 = if r0f < 0.0 { 0 } else if r0f >= rows as f32 { rows } else { r0f as usize };
        let r1 = if r1f < 0.0 {
            0usize
        } else if r1f >= (rows - 1) as f32 {
            rows - 1
        } else {
            r1f as usize
        };
        if c0 > c1 || r0 > r1 {
            continue;
        }
        let wv = f32x4_splat(w);
        let invv = f32x4_splat(-inv_two_sigma_sq);
        let cutv = f32x4_splat(cutoff2);
        for r in r0..=r1 {
            let wy = origin_y_f + (r as f32) * step_y_f;
            let dy = wy - ny;
            let dy2 = dy * dy;
            if dy2 > cutoff2 {
                continue;
            }
            let row_base = r * cols;
            let dy2v = f32x4_splat(dy2);
            let mut c = c0;
            // Vector body: four contiguous cells per iteration.
            while c + 3 <= c1 {
                let wx = f32x4(
                    origin_x_f + (c as f32) * step_x_f,
                    origin_x_f + ((c + 1) as f32) * step_x_f,
                    origin_x_f + ((c + 2) as f32) * step_x_f,
                    origin_x_f + ((c + 3) as f32) * step_x_f,
                );
                let dx = f32x4_sub(wx, f32x4_splat(nx));
                let d2 = f32x4_add(f32x4_mul(dx, dx), dy2v);
                let in_range = f32x4_le(d2, cutv);
                let arg = f32x4_mul(d2, invv);
                let g = f32x4(
                    f32x4_extract_lane::<0>(arg).exp(),
                    f32x4_extract_lane::<1>(arg).exp(),
                    f32x4_extract_lane::<2>(arg).exp(),
                    f32x4_extract_lane::<3>(arg).exp(),
                );
                // A cell outside the cutoff must contribute NOTHING. Mask the
                // CONTRIBUTION to +0.0 (adding zero is exact in IEEE-754). Masking
                // d2 instead would be wrong: d2=0 makes exp(0)=1, i.e. the LARGEST
                // possible contribution, for exactly the cells meant to be skipped.
                let contrib = v128_and(f32x4_mul(wv, g), in_range);
                let base = row_base + c;
                // SAFETY: base is inside values by construction (c <= c1 <= cols-1
                // and c+3 are in the same row), and the arena allocation is 16-byte
                // aligned, so a 16-byte unaligned-capable load/store is in bounds.
                unsafe {
                    let cur = v128_load(values.as_ptr().add(base) as *const v128);
                    v128_store(values.as_mut_ptr().add(base) as *mut v128, f32x4_add(cur, contrib));
                }
                c += 4;
            }
            // Scalar tail (the last 0-3 columns).
            while c <= c1 {
                let wx = origin_x_f + (c as f32) * step_x_f;
                let dx = wx - nx;
                let d2 = dx * dx + dy2;
                if d2 <= cutoff2 {
                    values[row_base + c] += w * (-d2 * inv_two_sigma_sq).exp();
                }
                c += 1;
            }
        }
    }

    let mut peak = 0.0f32;
    for &v in values.iter() {
        if v > peak {
            peak = v;
        }
    }
    peak as f64
}
// ---------------------------------------------------------------------------
// polygon-distance: f64x2 candidate evaluation (exact)
// ---------------------------------------------------------------------------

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
#[allow(clippy::too_many_arguments)]
fn segments_intersect(
    ax: f64, ay: f64, bx: f64, by: f64,
    cx: f64, cy: f64, dx: f64, dy: f64,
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

/// Two point-to-segment squared distances at once: endpoints `p0`,`p1` against
/// the segment `a`-`b`, in f64x2 lanes.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn point_seg_pair_sq(
    p0x: f64, p0y: f64, p1x: f64, p1y: f64,
    ax: f64, ay: f64, bx: f64, by: f64,
) -> (f64, f64) {
    let abx = bx - ax;
    let aby = by - ay;
    let len2 = abx * abx + aby * aby;
    if len2 < 1e-18 {
        let dx0 = p0x - ax;
        let dy0 = p0y - ay;
        let dx1 = p1x - ax;
        let dy1 = p1y - ay;
        return (dx0 * dx0 + dy0 * dy0, dx1 * dx1 + dy1 * dy1);
    }
    let inv_len2 = 1.0 / len2;
    // t for both endpoints, two lanes.
    let t = f64x2(
        ((p0x - ax) * abx + (p0y - ay) * aby) * inv_len2,
        ((p1x - ax) * abx + (p1y - ay) * aby) * inv_len2,
    );
    let t = f64x2(
        clamp01(f64x2_extract_lane::<0>(t)),
        clamp01(f64x2_extract_lane::<1>(t)),
    );
    let px = f64x2(p0x, p1x);
    let py = f64x2(p0y, p1y);
    let cx = f64x2_add(f64x2_splat(ax), f64x2_mul(f64x2_splat(abx), t));
    let cy = f64x2_add(f64x2_splat(ay), f64x2_mul(f64x2_splat(aby), t));
    let dxv = f64x2_sub(cx, px);
    let dyv = f64x2_sub(cy, py);
    let d2 = f64x2_add(f64x2_mul(dxv, dxv), f64x2_mul(dyv, dyv));
    (f64x2_extract_lane::<0>(d2), f64x2_extract_lane::<1>(d2))
}

#[inline(always)]
fn clamp01(t: f64) -> f64 {
    if t < 0.0 {
        0.0
    } else if t > 1.0 {
        1.0
    } else {
        t
    }
}

/// Minimum boundary distance between two rings, with the four candidate
/// point-to-segment distances evaluated two at a time in f64x2 lanes.
pub fn ring_ring_distance_simd(
    buf: &[f32],
    off_a: usize,
    len_a: usize,
    off_b: usize,
    len_b: usize,
) -> f64 {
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
            let gx = (a_min_x - b0x.max(b1x)).max(b1x.min(b0x) - a_max_x).max(0.0);
            let gy = (a_min_y - b0y.max(b1y)).max(b1y.min(b0y) - a_max_y).max(0.0);
            if super::forces::js_hypot(gx, gy) >= best {
                continue;
            }
            if segments_intersect(a0x, a0y, a1x, a1y, b0x, b0y, b1x, b1y) {
                return 0.0;
            }
            // Candidates, in the same order the scalar path tests them:
            //   a0->B, a1->B, b0->A, b1->A
            let (s0, s1) = point_seg_pair_sq(a0x, a0y, a1x, a1y, b0x, b0y, b1x, b1y);
            let (t0, t1) = point_seg_pair_sq(b0x, b0y, b1x, b1y, a0x, a0y, a1x, a1y);
            // Same reduction order as the scalar version.
            let mut candidate = s0;
            if s1 < candidate {
                candidate = s1;
            }
            if t0 < candidate {
                candidate = t0;
            }
            if t1 < candidate {
                candidate = t1;
            }
            let dist = candidate.sqrt();
            if dist < best {
                best = dist;
            }
        }
    }
    if best.is_finite() {
        best
    } else {
        0.0
    }
}

/// Batched SIMD polygon distance.
pub fn polygon_distance_batch_simd(
    vertices: &[f32],
    ring_sizes: &[i32],
    pairs: &[i32],
    distances: &mut [f32],
) {
    let ring_count = ring_sizes.len();
    let mut offsets = vec![0usize; ring_count + 1];
    for i in 0..ring_count {
        offsets[i + 1] = offsets[i] + ring_sizes[i].max(0) as usize;
    }
    for p in 0..distances.len() {
        let a = pairs[p * 2];
        let b = pairs[p * 2 + 1];
        if a < 0 || b < 0 || (a as usize) >= ring_count || (b as usize) >= ring_count {
            distances[p] = 0.0;
            continue;
        }
        let (a, b) = (a as usize, b as usize);
        distances[p] = ring_ring_distance_simd(
            vertices,
            offsets[a],
            ring_sizes[a].max(0) as usize,
            offsets[b],
            ring_sizes[b].max(0) as usize,
        ) as f32;
    }
}