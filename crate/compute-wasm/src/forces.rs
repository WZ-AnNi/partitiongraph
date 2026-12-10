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


/// Uniform spatial grid for neighbour queries.
///
/// The force kernel used to evaluate all n(n-1)/2 pairs, which is O(n^2) work regardless
/// of how sparse the graph is. The engine's inline step uses a grid and only evaluates
/// pairs within `repulse_radius`, which at 20k nodes means ~1.17M pairs instead of 200M
/// -- a 171x difference, and the reason the WASM backend measured 0.23x of the inline
/// path despite faster arithmetic.
///
/// This grid is a plain counting-sort bucket structure over a fixed rectangular domain:
/// no hashing, no resizing, deterministic order. Cell size equals the query radius, so a
/// query touches at most 3x3 cells.
struct Grid {
    /// Cell coordinate of the grid's minimum corner.
    min_cx: i32,
    min_cy: i32,
    cols: i32,
    rows: i32,
    cell: f64,
    /// Start offset of each cell in `items` (len = cols*rows + 1).
    start: Vec<u32>,
    /// Node indices, grouped by cell.
    items: Vec<u32>,
}

impl Grid {
    fn build(x: &[f32], y: &[f32], n: usize, cell: f64) -> Grid {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for i in 0..n {
            let xi = d(x[i]);
            let yi = d(y[i]);
            if xi < min_x {
                min_x = xi;
            }
            if yi < min_y {
                min_y = yi;
            }
            if xi > max_x {
                max_x = xi;
            }
            if yi > max_y {
                max_y = yi;
            }
        }
        if !min_x.is_finite() {
            min_x = 0.0;
            min_y = 0.0;
            max_x = 0.0;
            max_y = 0.0;
        }
        // One cell of slack on each side so a query near the border does not need clamping.
        let min_cx = (min_x / cell).floor() as i32 - 1;
        let min_cy = (min_y / cell).floor() as i32 - 1;
        let max_cx = (max_x / cell).floor() as i32 + 1;
        let max_cy = (max_y / cell).floor() as i32 + 1;
        let cols = (max_cx - min_cx + 1).max(1);
        let rows = (max_cy - min_cy + 1).max(1);
        let cell_count = (cols as usize) * (rows as usize);
        let mut start = vec![0u32; cell_count + 1];

        let cell_index = |xi: f64, yi: f64| -> usize {
            let cx = (xi / cell).floor() as i32 - min_cx;
            let cy = (yi / cell).floor() as i32 - min_cy;
            let cx = cx.clamp(0, cols - 1) as usize;
            let cy = cy.clamp(0, rows - 1) as usize;
            cy * cols as usize + cx
        };

        // Counting sort: count, prefix sum, scatter.
        for i in 0..n {
            let k = cell_index(d(x[i]), d(y[i]));
            start[k + 1] += 1;
        }
        for k in 0..cell_count {
            start[k + 1] += start[k];
        }
        let mut cursor = start[0..cell_count].to_vec();
        let mut items = vec![0u32; n];
        for i in 0..n {
            let k = cell_index(d(x[i]), d(y[i]));
            let dst = cursor[k] as usize;
            cursor[k] += 1;
            items[dst] = i as u32;
        }
        Grid { min_cx, min_cy, cols, rows, cell, start, items }
    }

    /// Visit every node index whose cell lies within `radius` of (cx, cy).
    ///
    /// The caller still has to do the exact distance test; this only narrows candidates
    /// to the cells the query circle can touch.
    #[inline]
    fn for_each_in_radius(&self, cx: f64, cy: f64, radius: f64, mut visit: impl FnMut(u32)) {
        let c0 = ((cx - radius) / self.cell).floor() as i32 - self.min_cx;
        let c1 = ((cx + radius) / self.cell).floor() as i32 - self.min_cx;
        let r0 = ((cy - radius) / self.cell).floor() as i32 - self.min_cy;
        let r1 = ((cy + radius) / self.cell).floor() as i32 - self.min_cy;
        let c0 = c0.clamp(0, self.cols - 1) as usize;
        let c1 = c1.clamp(0, self.cols - 1) as usize;
        let r0 = r0.clamp(0, self.rows - 1) as usize;
        let r1 = r1.clamp(0, self.rows - 1) as usize;
        for r in r0..=r1 {
            let row_base = r * self.cols as usize;
            for c in c0..=c1 {
                let k = row_base + c;
                let s = self.start[k] as usize;
                let e = self.start[k + 1] as usize;
                for p in s..e {
                    visit(self.items[p]);
                }
            }
        }
    }
}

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
        // Grid-accelerated neighbour search instead of all-pairs.
        //
        // Ordering note: this preserves the exact arithmetic the previous loop performed
        // for each unordered pair -- same dx/dy, same clamp, same accumulation into f32.
        // Only the SET of pair iterations changes (pairs beyond repulse_radius were
        // already skipped by the `d2 > r2` test), so the result is unchanged while the
        // work drops from O(n^2) to O(n * neighbours).
        let xs: &[f32] = x;
        let ys: &[f32] = y;
        let grid_cell = if repulse_radius > 0.0 { repulse_radius } else { 1.0 };
        let grid = Grid::build(xs, ys, n, grid_cell);
        // Scratch list of candidate indices, reused across nodes.
        let mut candidates: Vec<u32> = Vec::with_capacity(256);
        for i in 0..n {
            let xi = d(xs[i]);
            let yi = d(ys[i]);
            let mi = d(mass[i]);
            candidates.clear();
            grid.for_each_in_radius(xi, yi, repulse_radius, |j| candidates.push(j));
            // SORT the candidates into ascending index order.
            //
            // The reference (and this port's own previous version) visits pairs in
            // ascending j order, and the accumulation happens in f32, so a different
            // order rounds differently: without this sort the parity test measured
            // maxAbs=3.05e-5 against a contract of ZERO. Sorting restores bit-exactness
            // at the cost of one small sort per node.
            candidates.sort_unstable();
            for &j_u in candidates.iter() {
                let j = j_u as usize;
                if j <= i {
                    continue;
                }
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