//! Constraint projection: iterative circle separation for region centres.
//!
//! Port of `TypeScriptBackend.constraintProjection`. The reference stores into
//! `Float32Array` on **every** correction (`cx[i] -= ux * push`), so the pairwise
//! loop sees f32-rounded positions and the trajectory depends on the Gauss-Seidel
//! sweep order. Both are reproduced exactly here, which is what makes the result
//! bit-identical rather than merely convergent.
//!
//! `Math.cos`/`Math.sin` are only touched on the (rare) exactly-coincident pair.
//! Rust's libm and V8's fdlibm agree bit-for-bit there too — asserted in
//! `tests/libm-parity.test.ts`.

/// Returns the number of pair corrections applied across all iterations.
pub fn constraint_projection(
    cx: &mut [f32],
    cy: &mut [f32],
    radius: &[f32],
    minimum_spacing: f64,
    iterations: usize,
    relaxation: f64,
) -> usize {
    let n = cx.len();
    let mut corrections = 0usize;

    for _ in 0..iterations {
        let mut moved = false;
        for i in 0..n {
            for j in (i + 1)..n {
                let dx = cx[j] as f64 - cx[i] as f64;
                let dy = cy[j] as f64 - cy[i] as f64;
                let min_d = radius[i] as f64 + radius[j] as f64 + minimum_spacing;
                let d2 = dx * dx + dy * dy;
                if d2 >= min_d * min_d {
                    continue;
                }
                let dist = d2.sqrt();
                let (ux, uy) = if dist < 1e-9 {
                    // Deterministic angle for coincident centres.
                    let angle = (((i as i64 * 7919 + j as i64 * 104729) % 1000) as f64 / 1000.0)
                        * core::f64::consts::PI
                        * 2.0;
                    (angle.cos(), angle.sin())
                } else {
                    (dx / dist, dy / dist)
                };
                let overlap = min_d - if dist < 1e-9 { 0.0 } else { dist };
                let push = (overlap / 2.0) * relaxation;
                cx[i] = (cx[i] as f64 - ux * push) as f32;
                cy[i] = (cy[i] as f64 - uy * push) as f32;
                cx[j] = (cx[j] as f64 + ux * push) as f32;
                cy[j] = (cy[j] as f64 + uy * push) as f32;
                corrections += 1;
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
    corrections
}
