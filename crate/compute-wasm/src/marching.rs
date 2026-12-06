//! Marching-squares contour extraction.
//!
//! Direct port of the reference. Every operation is IEEE-exact (+ - * /, `abs`,
//! comparisons), so the segment stream is **bit-identical**, not merely close:
//! the only floating-point subtleties are the `lerp` clamp and the `1e-12`
//! degenerate-slope guard, both reproduced literally.
//!
//! Ordering matters as much as values (the engine stitches segments into rings):
//! cells are visited row-major, and within an ambiguous cell the two segments are
//! emitted in the reference's order.

pub struct MarchingStats {
    pub segment_count: usize,
    pub ambiguous_cells: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn marching_squares(
    cols: usize,
    rows: usize,
    values: &[f32],
    iso_level: f64,
    inside_above: bool,
    origin_x: f64,
    origin_y: f64,
    step_x: f64,
    step_y: f64,
    out: &mut [f32],
) -> MarchingStats {
    let max_segments = out.len() / 4;
    let mut segment_count = 0usize;
    let mut ambiguous = 0usize;

    let px = |i: usize| origin_x + (i as f64) * step_x;
    let py = |j: usize| origin_y + (j as f64) * step_y;

    #[inline(always)]
    fn lerp(a: f64, b: f64, va: f64, vb: f64, iso: f64) -> f64 {
        let dv = vb - va;
        let t = if dv.abs() < 1e-12 { 0.5 } else { (iso - va) / dv };
        let t = if t < 0.0 { 0.0 } else if t > 1.0 { 1.0 } else { t };
        a + (b - a) * t
    }

    for j in 0..rows - 1 {
        for i in 0..cols - 1 {
            let a = values[j * cols + i] as f64;
            let b = values[j * cols + i + 1] as f64;
            let c = values[(j + 1) * cols + i + 1] as f64;
            let d = values[(j + 1) * cols + i] as f64;

            let mut code = 0u8;
            if if inside_above { a > iso_level } else { a < iso_level } {
                code |= 1;
            }
            if if inside_above { b > iso_level } else { b < iso_level } {
                code |= 2;
            }
            if if inside_above { c > iso_level } else { c < iso_level } {
                code |= 4;
            }
            if if inside_above { d > iso_level } else { d < iso_level } {
                code |= 8;
            }
            if code == 0 || code == 15 {
                continue;
            }

            let bottom_x = lerp(px(i), px(i + 1), a, b, iso_level);
            let bottom_y = py(j);
            let right_x = px(i + 1);
            let right_y = lerp(py(j), py(j + 1), b, c, iso_level);
            let top_x = lerp(px(i), px(i + 1), d, c, iso_level);
            let top_y = py(j + 1);
            let left_x = px(i);
            let left_y = lerp(py(j), py(j + 1), a, d, iso_level);

            let mut push = |x0: f64, y0: f64, x1: f64, y1: f64| {
                if segment_count < max_segments {
                    let o = segment_count * 4;
                    out[o] = x0 as f32;
                    out[o + 1] = y0 as f32;
                    out[o + 2] = x1 as f32;
                    out[o + 3] = y1 as f32;
                }
                segment_count += 1;
            };

            match code {
                1 => push(left_x, left_y, bottom_x, bottom_y),
                2 => push(bottom_x, bottom_y, right_x, right_y),
                3 => push(left_x, left_y, right_x, right_y),
                4 => push(right_x, right_y, top_x, top_y),
                5 => {
                    ambiguous += 1;
                    let avg = (a + b + c + d) / 4.0;
                    if (avg > iso_level) == inside_above {
                        push(left_x, left_y, top_x, top_y);
                        push(bottom_x, bottom_y, right_x, right_y);
                    } else {
                        push(left_x, left_y, bottom_x, bottom_y);
                        push(right_x, right_y, top_x, top_y);
                    }
                }
                6 => push(bottom_x, bottom_y, top_x, top_y),
                7 => push(left_x, left_y, top_x, top_y),
                8 => push(top_x, top_y, left_x, left_y),
                9 => push(top_x, top_y, bottom_x, bottom_y),
                10 => {
                    ambiguous += 1;
                    let avg = (a + b + c + d) / 4.0;
                    if (avg > iso_level) == inside_above {
                        push(left_x, left_y, bottom_x, bottom_y);
                        push(right_x, right_y, top_x, top_y);
                    } else {
                        push(left_x, left_y, top_x, top_y);
                        push(bottom_x, bottom_y, right_x, right_y);
                    }
                }
                11 => push(right_x, right_y, top_x, top_y),
                12 => push(right_x, right_y, left_x, left_y),
                13 => push(bottom_x, bottom_y, right_x, right_y),
                14 => push(left_x, left_y, bottom_x, bottom_y),
                _ => {}
            }
        }
    }

    MarchingStats {
        segment_count,
        ambiguous_cells: ambiguous,
    }
}
