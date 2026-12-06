//! Broad-phase collision candidates.
//!
//! The TypeScript reference is a deliberately obvious O(n^2) scan whose output
//! order is `(i, j)` lexicographic with `i < j`. Accelerated backends must agree
//! with it **exactly**, including pair ORDER (the engine feeds the pair list into
//! downstream narrow-phase code whose float accumulation is order-sensitive).
//!
//! This port therefore keeps the same lexicographic order but restricts the
//! inner loop to a spatial-hash neighbourhood. Two properties make the result
//! identical rather than merely equivalent:
//!
//!  * the candidate set is a SUPERSET (a cell-grid query can only miss a pair
//!    whose circles actually overlap if the cell size is too small, so the grid
//!    is sized from `max(radius) * 2 + padding` and each node queries the 3x3
//!    cell neighbourhood centred on itself with radius `r_i + r_max + padding`),
//!  * the surviving pairs are emitted in `i` then `j` ascending order, which is
//!    the reference's own iteration order.
//!
//! `cell_size` is honoured when the caller passes a sensible value; a value that
//! is too small to be a superset is widened to the safe bound (and the widened
//! value is what the backend reports in its capabilities diagnostics).

/// Emit pairs into `out` (flat `[i, j, ...]`, capacity `out.len()/2` pairs).
/// Returns the number of pairs written.
///
/// Truncation at capacity is reported by the return value exceeding capacity -
/// callers size the buffer from `pair_count_max` so truncation cannot happen in
/// practice; if it does the backend surfaces `invalid-input`.
pub fn candidates(
    x: &[f32],
    y: &[f32],
    radius: &[f32],
    cell_size: f64,
    padding: f64,
    out: &mut [i32],
) -> usize {
    let n = x.len();
    let capacity = out.len() / 2;
    if n < 2 || capacity == 0 {
        return 0;
    }

    let mut max_r = 0.0f32;
    for &r in radius {
        if r > max_r {
            max_r = r;
        }
    }
    let max_r = max_r as f64;
    let padding = if padding.is_finite() { padding } else { 0.0 };
    // Query radius: any overlapping partner must lie within r_i + r_max + padding.
    let reach = max_r * 2.0 + padding;
    let mut cell = if cell_size.is_finite() && cell_size > 0.0 { cell_size } else { reach.max(1.0) };
    if cell < reach {
        cell = reach;
    }
    if cell <= 0.0 {
        cell = 1.0;
    }
    let inv_cell = 1.0 / cell;

    // World bounds -> grid dimensions.
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for i in 0..n {
        let xi = x[i] as f64;
        let yi = y[i] as f64;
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
    if !min_x.is_finite() || !min_y.is_finite() {
        return 0;
    }
    let gcols = (((max_x - min_x) * inv_cell).floor() as i64 + 1).max(1) as usize;
    let grows = (((max_y - min_y) * inv_cell).floor() as i64 + 1).max(1) as usize;

    // Counting sort into cells: O(n) buckets, deterministic bucket order.
    let cell_count = match gcols.checked_mul(grows) {
        Some(c) if c > 0 && c <= 1usize << 26 => c,
        _ => 0,
    };
    if cell_count == 0 {
        // Degenerate extent: fall back to the reference's exact loop.
        return brute_force(x, y, radius, padding, out);
    }
    let mut starts = vec![0u32; cell_count + 1];
    let mut cell_of = vec![0u32; n];
    for i in 0..n {
        let gx = (((x[i] as f64 - min_x) * inv_cell).floor().max(0.0) as usize).min(gcols - 1);
        let gy = (((y[i] as f64 - min_y) * inv_cell).floor().max(0.0) as usize).min(grows - 1);
        let c = gy * gcols + gx;
        cell_of[i] = c as u32;
        starts[c + 1] += 1;
    }
    for c in 0..cell_count {
        starts[c + 1] += starts[c];
    }
    let mut cursor = starts.clone();
    let mut items = vec![0u32; n];
    for i in 0..n {
        let c = cell_of[i] as usize;
        items[cursor[c] as usize] = i as u32;
        cursor[c] += 1;
    }

    let cell_span = ((reach * inv_cell).ceil() as i64).max(1) as i64;
    let mut written = 0usize;
    // Per-i candidate scratch. Reused across i so the kernel does not allocate per
    // node; sized from the neighbourhood cell occupancy on first use.
    let mut row: Vec<u32> = Vec::new();

    for i in 0..n {
        let xi = x[i] as f64;
        let yi = y[i] as f64;
        let ri = radius[i] as f64;
        let gx = (((xi - min_x) * inv_cell).floor().max(0.0) as i64).min(gcols as i64 - 1);
        let gy = (((yi - min_y) * inv_cell).floor().max(0.0) as i64).min(grows as i64 - 1);

        // Gather every j > i in the neighbourhood, then SORT ascending before
        // emitting. The reference iterates (i, then j ascending), and downstream
        // stages accumulate f64 per pair, so pair ORDER is part of the result -
        // emitting hash-bucket order would match as a set but not bit-for-bit.
        row.clear();
        for cy in (gy - cell_span).max(0)..=(gy + cell_span).min(grows as i64 - 1) {
            for cx in (gx - cell_span).max(0)..=(gx + cell_span).min(gcols as i64 - 1) {
                let c = (cy as usize) * gcols + cx as usize;
                let lo = starts[c] as usize;
                let hi = starts[c + 1] as usize;
                for k in lo..hi {
                    let j = items[k];
                    if (j as usize) > i {
                        row.push(j);
                    }
                }
            }
        }
        // Insertion sort: neighbourhoods are small (a handful of nodes), so this
        // beats a comparison sort and keeps the kernel allocation-free.
        for a in 1..row.len() {
            let v = row[a];
            let mut b = a;
            while b > 0 && row[b - 1] > v {
                row[b] = row[b - 1];
                b -= 1;
            }
            row[b] = v;
        }

        for &jj in row.iter() {
            let j = jj as usize;
            let dx = xi - x[j] as f64;
            let dy = yi - y[j] as f64;
            let min_d = ri + radius[j] as f64 + padding;
            if dx * dx + dy * dy < min_d * min_d {
                if written >= capacity {
                    // Capacity exhausted: sentinel so the caller can grow and retry.
                    return usize::MAX;
                }
                out[written * 2] = i as i32;
                out[written * 2 + 1] = j as i32;
                written += 1;
            }
        }
    }
    written
}

fn brute_force(x: &[f32], y: &[f32], radius: &[f32], padding: f64, out: &mut [i32]) -> usize {
    let n = x.len();
    let capacity = out.len() / 2;
    let mut written = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = x[i] as f64 - x[j] as f64;
            let dy = y[i] as f64 - y[j] as f64;
            let min_d = radius[i] as f64 + radius[j] as f64 + padding;
            if dx * dx + dy * dy < min_d * min_d {
                if written >= capacity {
                    return usize::MAX;
                }
                out[written * 2] = i as i32;
                out[written * 2 + 1] = j as i32;
                written += 1;
            }
        }
    }
    written
}

/// Exact pair-count upper bound for the given candidate generation, so the TS
/// loader can size the output buffer without a retry loop.
pub fn pair_count_max(x: &[f32], y: &[f32], radius: &[f32], padding: f64) -> usize {
    let n = x.len();
    if n < 2 {
        return 0;
    }
    let mut max_r = 0.0f64;
    for &r in radius {
        let r = r as f64;
        if r > max_r {
            max_r = r;
        }
    }
    let padding = if padding.is_finite() { padding } else { 0.0 };
    let reach = max_r * 2.0 + padding;
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for i in 0..n {
        let xi = x[i] as f64;
        let yi = y[i] as f64;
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
    if !min_x.is_finite() || !min_y.is_finite() || reach <= 0.0 {
        return n.saturating_mul(n.saturating_sub(1)) / 2;
    }
    let gcols = (((max_x - min_x) / reach).floor() as i64 + 1).max(1) as usize;
    let grows = (((max_y - min_y) / reach).floor() as i64 + 1).max(1) as usize;
    let mut counts = vec![0u32; gcols * grows];
    for i in 0..n {
        let gx = (((x[i] as f64 - min_x) / reach).floor().max(0.0) as usize).min(gcols - 1);
        let gy = (((y[i] as f64 - min_y) / reach).floor().max(0.0) as usize).min(grows - 1);
        counts[gy * gcols + gx] += 1;
    }
    // Upper bound: every node in cell c can pair with everything in its 3x3
    // neighbourhood. Summing c*(c-1)/2 for pairs inside and c*d across cells is
    // a valid loose bound; clamp to n*(n-1)/2.
    let mut bound: u64 = 0;
    for gy in 0..grows {
        for gx in 0..gcols {
            let c = counts[gy * gcols + gx] as u64;
            bound += c * c.saturating_sub(1) / 2;
            for dy in 0..=1i64 {
                for dx in -1..=1i64 {
                    if dy == 0 && dx <= 0 {
                        continue;
                    }
                    let ny = gy as i64 + dy;
                    let nx = gx as i64 + dx;
                    if ny < 0 || nx < 0 || ny >= grows as i64 || nx >= gcols as i64 {
                        continue;
                    }
                    bound += c * counts[ny as usize * gcols + nx as usize] as u64;
                }
            }
        }
    }
    let all = (n as u64).saturating_mul(n.saturating_sub(1) as u64) / 2;
    bound.min(all) as usize
}