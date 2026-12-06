//! Bubble field: F(x,y) = sum_n w_n * exp(-d_n^2 / (2*sigma^2)) splatted onto a
//! regular grid, truncated at `cutoff`.
//!
//! ## Fidelity note (this is the kernel where the two "references" differ)
//!
//! `packages/shape/src/bubble-field.ts` (the production shape builder) evaluates
//! the Gaussian through a 257-entry piecewise-linear `exp` lookup table, with a
//! documented "error below 1e-4 relative" tolerance, because on the JS main
//! thread `exp` is the inner-loop bottleneck there. The **compute contract** is
//! `TypeScriptBackend.bubbleField`, which calls `Math.exp` directly. This kernel
//! targets that contract, so it must reproduce `Math.exp` — and it does, because
//! Rust's `f64::exp` on wasm32 and V8's `Math.exp` are both fdlibm derivations.
//! `tests/libm-parity.test.ts` asserts bit-equality over 200k sampled arguments;
//! `js_exp` is the single place to swap in an explicit fdlibm port if a future
//! toolchain ever diverges.
//!
//! ## Arithmetic shape
//!
//! Mirrors the reference exactly: grid geometry in f64, per-cell accumulation
//! `values[i] = f32(f64(values[i]) + w * exp(...))` — the store-into-Float32Array
//! rounding is reproduced, and nodes are splatted in input order.
//!
//! Note the reference divides by `stepX`; it does NOT multiply by `1/stepX`. The
//! distinction matters: a reciprocal can move the last ulp and flip a `floor` /
//! `ceil` on an exact cell boundary, which would shift the splat window by one
//! cell. The division is kept.

/// The exponential used by the reference implementation.
#[inline(always)]
pub fn js_exp(x: f64) -> f64 {
    x.exp()
}

/// Splat every node's Gaussian into the grid. Returns the peak value.
///
/// The grid is `cols * rows`, row-major, with cell `(c, r)` at
/// `origin + (c*step_x, r*step_y)`.
#[allow(clippy::too_many_arguments)]
pub fn bubble_field(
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
    let inv_two_sigma_sq = 1.0 / (2.0 * sigma * sigma);
    let cutoff2 = cutoff * cutoff;

    for ni in 0..node_x.len() {
        let nx = node_x[ni] as f64;
        let ny = node_y[ni] as f64;
        let w = node_weight[ni] as f64;
        // Window in cell space, clipped to the grid exactly like the reference's
        // Math.max(0, floor(...)) / Math.min(cols-1, ceil(...)).
        let c0f = ((nx - cutoff - origin_x) / step_x).floor();
        let c1f = ((nx + cutoff - origin_x) / step_x).ceil();
        let r0f = ((ny - cutoff - origin_y) / step_y).floor();
        let r1f = ((ny + cutoff - origin_y) / step_y).ceil();
        let c0 = if !(c0f > 0.0) { 0usize } else if c0f >= cols as f64 { cols } else { c0f as usize };
        let c1 = if c1f < 0.0 {
            0usize
        } else if c1f >= (cols - 1) as f64 {
            cols - 1
        } else {
            c1f as usize
        };
        let r0 = if !(r0f > 0.0) { 0usize } else if r0f >= rows as f64 { rows } else { r0f as usize };
        let r1 = if r1f < 0.0 {
            0usize
        } else if r1f >= (rows - 1) as f64 {
            rows - 1
        } else {
            r1f as usize
        };
        if c0 > c1 || r0 > r1 {
            continue;
        }
        for r in r0..=r1 {
            let wy = origin_y + (r as f64) * step_y;
            let dy = wy - ny;
            let dy2 = dy * dy;
            if dy2 > cutoff2 {
                continue;
            }
            let row_base = r * cols;
            for c in c0..=c1 {
                let wx = origin_x + (c as f64) * step_x;
                let dx = wx - nx;
                let d2 = dx * dx + dy2;
                if d2 > cutoff2 {
                    continue;
                }
                let contribution = w * js_exp(-d2 * inv_two_sigma_sq);
                let cell = &mut values[row_base + c];
                *cell = (*cell as f64 + contribution) as f32;
            }
        }
    }

    let mut peak = 0.0f64;
    for &v in values.iter() {
        let v = v as f64;
        if v > peak {
            peak = v;
        }
    }
    peak
}
