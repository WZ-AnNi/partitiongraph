//! Force-simulation kernel — a line-for-line port of the TypeScript reference
//! (`packages/compute/src/typescript-backend.ts :: forceSimulation`).
//!
//! ## Numerical contract
//!
//! The reference reads `Float32Array` inputs (so every read is an f32 widened to
//! f64), does ALL intermediate arithmetic in JS `number` (f64), and stores back
//! into `Float32Array` (so every store rounds to f32, round-to-nearest-even).
//! This port keeps exactly that shape: f64 locals, f32 stores, identical
//! traversal order. That makes the two backends bit-identical, not merely
//! close — see `tests/backend-parity.test.ts`.
//!
//! The accumulation buffers fx/fy are f32 in the reference
//! (`new Float32Array(n)`), so pairwise impulses round to f32 on every
//! accumulation. Reproducing that rounding is what keeps the results exact;
//! accumulating in f64 would drift by ~1e-3 over a dense graph.

use core::slice;

/// Parameter block layout, mirrored by `PARAM_INDEX` in `src/index.ts`.
pub const P_EDGE_STRENGTH: usize = 0;
pub const P_EDGE_LENGTH: usize = 1;
pub const P_REPULSION_STRENGTH: usize = 2;
pub const P_REPULSION_MIN_DISTANCE: usize = 3;
pub const P_CLUSTER_STRENGTH: usize = 4;
pub const P_CENTERING_STRENGTH: usize = 5;
pub const P_DAMPING: usize = 6;
pub const P_MAX_VELOCITY: usize = 7;
pub const P_TIME_STEP: usize = 8;
pub const P_REPULSE_RADIUS: usize = 9;
pub const PARAM_COUNT: usize = 10;

#[inline(always)]
fn d(v: f32) -> f64 {
    v as f64
}

/// Advance the simulation one step, mutating x, y, vx, vy in place.
///
/// All node buffers are length n; `edge_endpoints` is 2 * edge_count and
/// `edge_weight` is edge_count.
#[allow(clippy::too_many_arguments)]
pub fn simulate(
    x: &mut [f32],
    y: &mut [f32],
    vx: &mut [f32],
    vy: &mut [f32],
    radius: &[f32],
    mass: &[f32],
    fixed: &[u8],
    cluster: &[i32],
    edge_endpoints: &[i32],
    edge_weight: &[f32],
    params: &[f64],
) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let edge_count = edge_weight.len();

    // Params are f64, NOT f32: they arrive as JavaScript numbers. Narrowing
    // damping (0.86) or any other rate to f32 perturbs every product downstream and
    // costs bit-equality with the reference.
    let edge_strength = params[P_EDGE_STRENGTH];
    let edge_length = params[P_EDGE_LENGTH];
    let repulsion_strength = params[P_REPULSION_STRENGTH];
    let repulsion_min_distance = params[P_REPULSION_MIN_DISTANCE];
    let cluster_strength = params[P_CLUSTER_STRENGTH];
    let centering_strength = params[P_CENTERING_STRENGTH];
    let damping = params[P_DAMPING];
    let max_velocity = params[P_MAX_VELOCITY];
    let time_step = params[P_TIME_STEP];
    let repulse_radius = params[P_REPULSE_RADIUS];

    // ---- 1. Cluster sums, in node-index order (the reference's single pass). ----
    let mut sum_x: Vec<f64> = Vec::new();
    let mut sum_y: Vec<f64> = Vec::new();
    let mut count: Vec<u32> = Vec::new();
    let mut slot_of_id: std::collections::HashMap<i32, usize> = std::collections::HashMap::new();
    for i in 0..n {
        let c = cluster[i];
        if c < 0 {
            continue;
        }
        let slot = match slot_of_id.get(&c) {
            Some(s) => *s,
            None => {
                let s = sum_x.len();
                slot_of_id.insert(c, s);
                sum_x.push(0.0);
                sum_y.push(0.0);
                count.push(0);
                s
            }
        };
        sum_x[slot] += d(x[i]);
        sum_y[slot] += d(y[i]);
        count[slot] += 1;
    }

    // ---- 2. Symmetric repulsion, each unordered pair once. ----
    let r2 = repulse_radius * repulse_radius;
    let min_d2 = repulsion_min_distance * repulsion_min_distance;
    let mut fx = vec![0.0f32; n];
    let mut fy = vec![0.0f32; n];
    {
        let xs: &[f32] = x;
        let ys: &[f32] = y;
        for i in 0..n {
            let xi = d(xs[i]);
            let yi = d(ys[i]);
            let mi = d(mass[i]);
            for j in (i + 1)..n {
                let dx = xi - d(xs[j]);
                let dy = yi - d(ys[j]);
                let d2 = dx * dx + dy * dy;
                if d2 > r2 || d2 < 1e-6 {
                    continue;
                }
                let f = repulsion_strength / if d2 > min_d2 { d2 } else { min_d2 };
                let inv_d = 1.0 / d2.sqrt();
                let px = dx * inv_d * f;
                let py = dy * inv_d * f;
                // f32 accumulate, exactly like the reference's Float32Array fx/fy.
                fx[i] = (d(fx[i]) + px * d(mass[j])) as f32;
                fy[i] = (d(fy[i]) + py * d(mass[j])) as f32;
                fx[j] = (d(fx[j]) - px * mi) as f32;
                fy[j] = (d(fy[j]) - py * mi) as f32;
            }
        }
    }
    // ---- 3. Centering + cluster attraction + damping. ----
    for i in 0..n {
        if fixed[i] != 0 {
            vx[i] = 0.0;
            vy[i] = 0.0;
            continue;
        }
        let m = d(mass[i]);
        let xi = d(x[i]);
        let yi = d(y[i]);
        let mut ax = d(fx[i]) - xi * centering_strength * m;
        let mut ay = d(fy[i]) - yi * centering_strength * m;
        let c = cluster[i];
        if c >= 0 {
            if let Some(slot) = slot_of_id.get(&c) {
                let cnt = count[*slot];
                if cnt > 1 {
                    // DIVIDE by cnt; do not multiply by a reciprocal. The reference
                    // writes (sum / cnt) and a reciprocal is a different f64 value,
                    // which shifts the centroid by an ulp and shows up as a one-ulp
                    // velocity drift on every member of the cluster.
                    let cx = sum_x[*slot] / (cnt as f64);
                    let cy = sum_y[*slot] / (cnt as f64);
                    ax += (cx - xi) * cluster_strength * m;
                    ay += (cy - yi) * cluster_strength * m;
                }
            }
        }
        vx[i] = ((d(vx[i]) + ax * time_step) * damping) as f32;
        vy[i] = ((d(vy[i]) + ay * time_step) * damping) as f32;
    }

    // ---- 4. Edge springs. ----
    for e in 0..edge_count {
        let s = edge_endpoints[e * 2];
        let t = edge_endpoints[e * 2 + 1];
        if s < 0 || t < 0 {
            continue;
        }
        let (s, t) = (s as usize, t as usize);
        if s >= n || t >= n {
            continue;
        }
        // Cross-cluster edges are drawn bridges, not layout constraints -- the engine's
        // inline layout skips them, and this port must match it exactly or selecting a
        // compute backend silently changes the layout (bridges drag clusters together
        // and stretch their endpoints into spikes). See the note in
        // packages/compute/src/typescript-backend.ts.
        if cluster[s] != cluster[t] {
            continue;
        }
        let dx = d(x[t]) - d(x[s]);
        let dy = d(y[t]) - d(y[s]);
        let mut dist = js_hypot(dx, dy);
        // JS: `Math.hypot(dx, dy) || 1e-6` — falsy covers 0 *and* NaN.
        if !(dist > 0.0) {
            dist = 1e-6;
        }
        let rest = edge_length + d(radius[s]) + d(radius[t]);
        let f = edge_strength * d(edge_weight[e]) * (dist - rest);
        let ux = dx / dist;
        let uy = dy / dist;
        let fixed_s = fixed[s] != 0;
        let fixed_t = fixed[t] != 0;
        let share = if fixed_s || fixed_t { 1.0 } else { 0.5 };
        if !fixed_s {
            vx[s] = (d(vx[s]) + ux * f * share) as f32;
            vy[s] = (d(vy[s]) + uy * f * share) as f32;
        }
        if !fixed_t {
            vx[t] = (d(vx[t]) - ux * f * share) as f32;
            vy[t] = (d(vy[t]) - uy * f * share) as f32;
        }
    }

    // ---- 5. Integrate with a velocity clamp. ----
    let max_v2 = max_velocity * max_velocity;
    for i in 0..n {
        if fixed[i] != 0 {
            continue;
        }
        let vxi = d(vx[i]);
        let vyi = d(vy[i]);
        let v2 = vxi * vxi + vyi * vyi;
        if v2 > max_v2 {
            let s = max_velocity / v2.sqrt();
            // The reference stores the clamped velocity into the Float32Array and
            // then RE-READS it for the position update. Integrating with the
            // unrounded f64 value instead would drift by ~1 ulp per clamped node
            // per step, which is exactly how this port first landed at 88% exact
            // instead of 100%.
            vx[i] = (vxi * s) as f32;
            vy[i] = (vyi * s) as f32;
        }
        // Read back through the f32 array: this is the value the reference uses.
        x[i] = (d(x[i]) + d(vx[i]) * time_step) as f32;
        y[i] = (d(y[i]) + d(vy[i]) * time_step) as f32;
    }
}

/// V8's `Math.hypot` is fdlibm's scaled Kahan sum, NOT `sqrt(dx*dx + dy*dy)`.
///
/// This was measured, not assumed: over 200k random pairs the naive formula
/// disagrees with V8's result in 38% of cases (last-ulp), while this port agrees
/// in 100%. See `tests/libm-parity.test.ts` for the live cross-check.
#[inline(always)]
pub fn js_hypot(x: f64, y: f64) -> f64 {
    let ax = x.abs();
    let ay = y.abs();
    let max = if ax > ay { ax } else { ay };
    if max == 0.0 {
        return 0.0;
    }
    if max.is_nan() {
        return f64::NAN;
    }
    if !max.is_finite() {
        return max;
    }
    let mut sum = 0.0f64;
    let mut comp = 0.0f64;
    for &a in &[x, y] {
        let n = a / max;
        let sq = n * n - comp;
        let t = sum + sq;
        comp = (t - sum) - sq;
        sum = t;
    }
    sum.sqrt() * max
}

/// Read `len` f32 values from a raw wasm-memory pointer.
///
/// # Safety
/// `ptr` must come from this module's arena and `len` must fit inside it;
/// `lib.rs` validates both against the linear-memory bound before calling.
pub unsafe fn f32s<'a>(ptr: u32, len: usize) -> &'a [f32] {
    slice::from_raw_parts(ptr as usize as *const f32, len)
}

/// # Safety
/// Same contract as [`f32s`].
pub unsafe fn f32s_mut<'a>(ptr: u32, len: usize) -> &'a mut [f32] {
    slice::from_raw_parts_mut(ptr as usize as *mut f32, len)
}

/// # Safety
/// Same contract as [`f32s`], for i32.
pub unsafe fn i32s<'a>(ptr: u32, len: usize) -> &'a [i32] {
    slice::from_raw_parts(ptr as usize as *const i32, len)
}

/// # Safety
/// Same contract as [`f32s`], for i32, mutable.
pub unsafe fn i32s_mut<'a>(ptr: u32, len: usize) -> &'a mut [i32] {
    slice::from_raw_parts_mut(ptr as usize as *mut i32, len)
}

/// # Safety
/// Same contract as [`f32s`], for f64.
pub unsafe fn f64s<'a>(ptr: u32, len: usize) -> &'a [f64] {
    slice::from_raw_parts(ptr as usize as *const f64, len)
}

/// # Safety
/// Same contract as [`f32s`], for u8.
pub unsafe fn u8s<'a>(ptr: u32, len: usize) -> &'a [u8] {
    slice::from_raw_parts(ptr as usize as *const u8, len)
}