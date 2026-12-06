//! Rust/WASM compute kernels for partitiongraph.
//!
//! See `src/index.ts` for the TypeScript `ComputeBackend` implementation and
//! `docs/wasm-backend.md` for the memory strategy, the SIMD split and the
//! measured thread findings.
//!
//! ## ABI (deliberately wasm-bindgen-free)
//!
//! Every kernel is `#[no_mangle] pub extern "C"`, taking and returning
//! `u32`/`f64`/`i32` only. Consequences, all of them useful:
//!
//!  * the module has **zero imports**, so it instantiates with `{}` in any
//!    engine, including one that has no JS glue loaded yet;
//!  * export names are stable (`pg_force_simulation`, not
//!    `pg_force_simulation_fd8738c1a99801b2`), so the loader can validate an
//!    artifact by name;
//!  * there is no wasm-bindgen-cli / wasm-opt step in the build, which on this
//!    toolchain is also what makes the build reliable (wasm-opt hangs on the
//!    SIMD artifact).
//!
//! Bulk data never crosses the boundary by value. The TS loader owns a bump
//! arena inside linear memory (`arena.rs`):
//!
//! ```text
//!   pg_reset()
//!   pg_reserve(input_bytes + output_bytes)
//!   ptr = pg_alloc(bytes)              // once per buffer
//!   <JS writes inputs through a Float32Array view over memory.buffer>
//!   status = pg_kernel(... ptrs ...)   // 0 on success, negative on reject
//!   <JS reads outputs through fresh views, then .slice() to detach>
//! ```
//!
//! A zero return from `pg_alloc` means the reservation was exceeded; the loader
//! reserves the exact byte total first, so that is a bug guard rather than a
//! control path.

mod arena;
mod bubble;
mod collision;
mod distance;
mod forces;
mod marching;
mod projection;
mod extra;

#[cfg(feature = "simd")]
mod simd;

pub use arena::*;

/// Kernel status codes shared with `src/index.ts` (`STATUS`).
pub const STATUS_OK: i32 = 0;
pub const STATUS_BAD_POINTER: i32 = -1;
pub const STATUS_BAD_LENGTH: i32 = -2;
pub const STATUS_BAD_ARGUMENT: i32 = -3;
pub const STATUS_OUTPUT_TOO_SMALL: i32 = -4;

/// ABI version; the TS loader refuses an artifact whose version differs.
pub const ABI_VERSION: u32 = 3;

#[no_mangle]
pub extern "C" fn pg_abi_version() -> u32 {
    ABI_VERSION
}

/// 1 = this artifact was built with the `simd` cargo feature, 0 = scalar build.
///
/// This reports what the ARTIFACT was compiled with, not what the engine supports;
/// the loader combines it with its own `simdSupported()` probe.
#[no_mangle]
pub extern "C" fn pg_simd_kind() -> u32 {
    if cfg!(feature = "simd") {
        1
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// force-simulation
// ---------------------------------------------------------------------------

/// Advance one simulation step. Mutates x/y/vx/vy in place.
///
/// Returns `STATUS_BAD_POINTER` when any pointer/length pair falls outside linear
/// memory (which is what makes a JS-side sizing bug a clean error instead of a
/// trap).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn pg_force_simulation(
    n: u32,
    x: u32,
    y: u32,
    vx: u32,
    vy: u32,
    radius: u32,
    mass: u32,
    fixed: u32,
    cluster: u32,
    edge_endpoints: u32,
    edge_count: u32,
    edge_weight: u32,
    params: u32,
) -> i32 {
    let n = n as usize;
    let ec = edge_count as usize;
    unsafe {
        if !all_f32(&[(x, n), (y, n), (vx, n), (vy, n), (radius, n), (mass, n)]) {
            return STATUS_BAD_POINTER;
        }
        if !all_f32(&[(edge_weight, ec)]) {
            return STATUS_BAD_POINTER;
        }
        // The parameter block is f64 (see forces.rs): JS numbers are f64 and must
        // not be narrowed, or every rate/damping product drifts off bit-equality.
        if !all_f64(&[(params, forces::PARAM_COUNT)]) {
            return STATUS_BAD_POINTER;
        }
        if !all_i32(&[(edge_endpoints, ec * 2), (cluster, n)]) || !all_u8(&[(fixed, n)]) {
            return STATUS_BAD_POINTER;
        }
        forces::simulate(
            forces::f32s_mut(x, n),
            forces::f32s_mut(y, n),
            forces::f32s_mut(vx, n),
            forces::f32s_mut(vy, n),
            forces::f32s(radius, n),
            forces::f32s(mass, n),
            forces::u8s(fixed, n),
            forces::i32s(cluster, n),
            forces::i32s(edge_endpoints, ec * 2),
            forces::f32s(edge_weight, ec),
            forces::f64s(params, forces::PARAM_COUNT),
        );
    }
    STATUS_OK
}

// ---------------------------------------------------------------------------
// collision-candidates
// ---------------------------------------------------------------------------

/// Exact upper bound on the pair count `pg_collision_candidates` can emit, so the
/// loader can size the output buffer without a retry loop.
#[no_mangle]
pub extern "C" fn pg_collision_pair_bound(n: u32, x: u32, y: u32, radius: u32, padding: f64) -> u32 {
    let n = n as usize;
    unsafe {
        if !all_f32(&[(x, n), (y, n), (radius, n)]) {
            return 0;
        }
        collision::pair_count_max(
            forces::f32s(x, n),
            forces::f32s(y, n),
            forces::f32s(radius, n),
            padding,
        )
        .min(u32::MAX as usize) as u32
    }
}

/// Returns the number of pairs written, or a negative status code.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn pg_collision_candidates(
    n: u32,
    x: u32,
    y: u32,
    radius: u32,
    cell_size: f64,
    padding: f64,
    pairs_out: u32,
    max_pairs: u32,
) -> i32 {
    let n = n as usize;
    let max_pairs = max_pairs as usize;
    unsafe {
        if !all_f32(&[(x, n), (y, n), (radius, n)]) {
            return STATUS_BAD_POINTER;
        }
        if !all_i32(&[(pairs_out, max_pairs * 2)]) {
            return STATUS_BAD_POINTER;
        }
        let written = collision::candidates(
            forces::f32s(x, n),
            forces::f32s(y, n),
            forces::f32s(radius, n),
            cell_size,
            padding,
            forces::i32s_mut(pairs_out, max_pairs * 2),
        );
        if written == usize::MAX {
            return STATUS_OUTPUT_TOO_SMALL;
        }
        written as i32
    }
}

// ---------------------------------------------------------------------------
// polygon-distance-batch
// ---------------------------------------------------------------------------

/// Fills `pair_count` distances. `use_simd` selects the f64x2 path when this
/// artifact was built with the `simd` feature (ignored otherwise).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn pg_polygon_distance_batch(
    vertices: u32,
    vertex_count: u32,
    ring_sizes: u32,
    ring_count: u32,
    pairs: u32,
    pair_count: u32,
    distances_out: u32,
    use_simd: u32,
) -> i32 {
    let vc = vertex_count as usize;
    let rc = ring_count as usize;
    let pc = pair_count as usize;
    unsafe {
        if !all_f32(&[(vertices, vc * 2), (distances_out, pc)]) {
            return STATUS_BAD_POINTER;
        }
        if !all_i32(&[(ring_sizes, rc), (pairs, pc * 2)]) {
            return STATUS_BAD_POINTER;
        }
        let verts = forces::f32s(vertices, vc * 2);
        let sizes = forces::i32s(ring_sizes, rc);
        let pair_slice = forces::i32s(pairs, pc * 2);
        let out = forces::f32s_mut(distances_out, pc);
        let _ = use_simd;
        #[cfg(feature = "simd")]
        {
            if use_simd != 0 {
                simd::polygon_distance_batch_simd(verts, sizes, pair_slice, out);
                return STATUS_OK;
            }
        }
        distance::polygon_distance_batch(verts, sizes, pair_slice, out);
    }
    STATUS_OK
}

// ---------------------------------------------------------------------------
// bubble-field
// ---------------------------------------------------------------------------

/// Splats every node's Gaussian into `values_out` (`cols * rows` floats, row
/// major) and writes the peak to `peak_out[0]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn pg_bubble_field(
    node_count: u32,
    node_x: u32,
    node_y: u32,
    node_weight: u32,
    cols: u32,
    rows: u32,
    origin_x: f64,
    origin_y: f64,
    step_x: f64,
    step_y: f64,
    sigma: f64,
    cutoff: f64,
    values_out: u32,
    peak_out: u32,
    use_simd: u32,
) -> i32 {
    let nc = node_count as usize;
    let cells = (cols as usize).saturating_mul(rows as usize);
    unsafe {
        if !all_f32(&[(node_x, nc), (node_y, nc), (node_weight, nc)]) {
            return STATUS_BAD_POINTER;
        }
        if !all_f32(&[(values_out, cells), (peak_out, 1)]) {
            return STATUS_BAD_POINTER;
        }
        if cols == 0 || rows == 0 || !(sigma > 0.0) || !(cutoff > 0.0) || !(step_x > 0.0) || !(step_y > 0.0) {
            return STATUS_BAD_ARGUMENT;
        }
        let nx = forces::f32s(node_x, nc);
        let ny = forces::f32s(node_y, nc);
        let nw = forces::f32s(node_weight, nc);
        let values = forces::f32s_mut(values_out, cells);
        let _ = use_simd;
        #[allow(unused_mut)]
        let mut peak = 0.0f64;
        #[allow(unused_mut)]
        let mut handled = false;
        #[cfg(feature = "simd")]
        {
            if use_simd != 0 {
                peak = simd::bubble_field_simd(
                    nx,
                    ny,
                    nw,
                    cols as usize,
                    rows as usize,
                    origin_x,
                    origin_y,
                    step_x,
                    step_y,
                    sigma,
                    cutoff,
                    values,
                );
                handled = true;
            }
        }
        if !handled {
            peak = bubble::bubble_field(
                nx,
                ny,
                nw,
                cols as usize,
                rows as usize,
                origin_x,
                origin_y,
                step_x,
                step_y,
                sigma,
                cutoff,
                values,
            );
        }
        forces::f32s_mut(peak_out, 1)[0] = peak as f32;
    }
    STATUS_OK
}

// ---------------------------------------------------------------------------
// marching-squares
// ---------------------------------------------------------------------------

/// Writes `4` floats per segment into `segments_out`, and
/// `[segmentCount, ambiguousCells]` into `stats_out`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn pg_marching_squares(
    cols: u32,
    rows: u32,
    values: u32,
    iso_level: f64,
    inside_above: u32,
    origin_x: f64,
    origin_y: f64,
    step_x: f64,
    step_y: f64,
    segments_out: u32,
    max_segments: u32,
    stats_out: u32,
) -> i32 {
    let cols = cols as usize;
    let rows = rows as usize;
    if cols < 2 || rows < 2 {
        return STATUS_BAD_ARGUMENT;
    }
    let cells = cols * rows;
    let max_segments = max_segments as usize;
    unsafe {
        if !all_f32(&[(values, cells)]) {
            return STATUS_BAD_POINTER;
        }
        if !all_f32(&[(segments_out, max_segments * 4), (stats_out, 2)]) {
            return STATUS_BAD_POINTER;
        }
        let stats = marching::marching_squares(
            cols,
            rows,
            forces::f32s(values, cells),
            iso_level,
            inside_above != 0,
            origin_x,
            origin_y,
            step_x,
            step_y,
            forces::f32s_mut(segments_out, max_segments * 4),
        );
        if stats.segment_count > max_segments {
            return STATUS_OUTPUT_TOO_SMALL;
        }
        let out = forces::f32s_mut(stats_out, 2);
        out[0] = stats.segment_count as f32;
        out[1] = stats.ambiguous_cells as f32;
    }
    STATUS_OK
}

// ---------------------------------------------------------------------------
// constraint-projection
// ---------------------------------------------------------------------------

/// Iterative circle separation. `corrections_out[0]` receives the pair-correction
/// count.
#[no_mangle]
pub extern "C" fn pg_constraint_projection(
    n: u32,
    centre_x: u32,
    centre_y: u32,
    radius: u32,
    minimum_spacing: f64,
    iterations: u32,
    relaxation: f64,
    corrections_out: u32,
) -> i32 {
    let n = n as usize;
    unsafe {
        if !all_f32(&[(centre_x, n), (centre_y, n), (radius, n)]) {
            return STATUS_BAD_POINTER;
        }
        if !all_f32(&[(corrections_out, 1)]) {
            return STATUS_BAD_POINTER;
        }
        let corrections = projection::constraint_projection(
            forces::f32s_mut(centre_x, n),
            forces::f32s_mut(centre_y, n),
            forces::f32s(radius, n),
            minimum_spacing,
            iterations as usize,
            relaxation,
        );
        forces::f32s_mut(corrections_out, 1)[0] = corrections as f32;
    }
    STATUS_OK
}

// ---------------------------------------------------------------------------
// pointer validation helpers
// ---------------------------------------------------------------------------

fn all_f32(bufs: &[(u32, usize)]) -> bool {
    bufs.iter().all(|(p, l)| arena::in_bounds(*p, *l, 4))
}
fn all_i32(bufs: &[(u32, usize)]) -> bool {
    bufs.iter().all(|(p, l)| arena::in_bounds(*p, *l, 4))
}
fn all_u8(bufs: &[(u32, usize)]) -> bool {
    bufs.iter().all(|(p, l)| arena::in_bounds(*p, *l, 1))
}
fn all_f64(bufs: &[(u32, usize)]) -> bool {
    bufs.iter().all(|(p, l)| arena::in_bounds(*p, *l, 8))
}

// ---------------------------------------------------------------------------
// libm parity probes
//
// These exist so tests/libm-parity.test.ts can prove, at runtime, that the math
// the kernels rely on agrees bit-for-bit between Rust's wasm libm and V8's
// Math.*. They are not used by the backend itself.
// ---------------------------------------------------------------------------

/// Rust's `exp`, for comparison against V8's `Math.exp`.
#[no_mangle]
pub extern "C" fn pg_probe_exp(x: f64) -> f64 {
    x.exp()
}

/// Rust's `hypot`, for comparison against V8's `Math.hypot`.
#[no_mangle]
pub extern "C" fn pg_probe_hypot(x: f64, y: f64) -> f64 {
    x.hypot(y)
}

/// The fdlibm-shaped `hypot` the kernels actually use.
#[no_mangle]
pub extern "C" fn pg_probe_js_hypot(x: f64, y: f64) -> f64 {
    forces::js_hypot(x, y)
}

/// Rust's `sin`, for comparison against V8's `Math.sin`.
#[no_mangle]
pub extern "C" fn pg_probe_sin(x: f64) -> f64 {
    x.sin()
}

/// Rust's `cos`, for comparison against V8's `Math.cos`.
#[no_mangle]
pub extern "C" fn pg_probe_cos(x: f64) -> f64 {
    x.cos()
}
// ---------------------------------------------------------------------------
// extra kernels (vector ops, spline, spatial hash, polygon intersection/offset)
// ---------------------------------------------------------------------------

/// out[i] = a[i]*alpha + b[i]; writes sum(a[i]*b[i]) to dot_out.
#[no_mangle]
pub extern "C" fn pg_vector_ops(n: u32, a: u32, b: u32, alpha: f64, out: u32, dot_out: u32) -> i32 {
    let n = n as usize;
    unsafe {
        if !all_f32(&[(a, n), (b, n), (out, n)]) {
            return STATUS_BAD_POINTER;
        }
        if !all_f64(&[(dot_out, 1)]) {
            return STATUS_BAD_POINTER;
        }
        let dot = extra::vector_ops(
            forces::f32s(a, n),
            forces::f32s(b, n),
            alpha,
            forces::f32s_mut(out, n),
        );
        *(dot_out as usize as *mut f64) = dot;
    }
    STATUS_OK
}

/// One Chaikin pass per ring. vert_count is the VERTEX count (vertices.len() / 2).
#[no_mangle]
pub extern "C" fn pg_spline_batch(
    vertices: u32,
    vert_count: u32,
    sizes: u32,
    ring_count: u32,
    out_vertices: u32,
    out_sizes: u32,
) -> i32 {
    let vc = vert_count as usize;
    let rc = ring_count as usize;
    unsafe {
        if !all_f32(&[(vertices, vc * 2)]) {
            return STATUS_BAD_POINTER;
        }
        if !all_i32(&[(sizes, rc)]) {
            return STATUS_BAD_POINTER;
        }
        // Output vertices are exactly twice the input vertices.
        if !all_f32(&[(out_vertices, vc * 4)]) || !all_i32(&[(out_sizes, rc)]) {
            return STATUS_BAD_POINTER;
        }
        extra::spline_batch(
            forces::f32s(vertices, vc * 2),
            forces::i32s(sizes, rc),
            forces::f32s_mut(out_vertices, vc * 4),
            forces::i32s_mut(out_sizes, rc),
        );
    }
    STATUS_OK
}

/// Deterministic uniform-grid hash + counting sort.
#[no_mangle]
pub extern "C" fn pg_spatial_hash_build(
    n: u32,
    x: u32,
    y: u32,
    cell_size: f64,
    buckets: u32,
    bucket_of: u32,
    sorted_order: u32,
    sorted_bucket: u32,
) -> i32 {
    let n = n as usize;
    let bk = buckets as usize;
    unsafe {
        if bk == 0 || !(cell_size > 0.0) {
            return STATUS_BAD_ARGUMENT;
        }
        if !all_f32(&[(x, n), (y, n)]) {
            return STATUS_BAD_POINTER;
        }
        if !all_i32(&[(bucket_of, n), (sorted_order, n), (sorted_bucket, n)]) {
            return STATUS_BAD_POINTER;
        }
        extra::spatial_hash_build(
            n,
            forces::f32s(x, n),
            forces::f32s(y, n),
            cell_size,
            bk,
            forces::i32s_mut(bucket_of, n),
            forces::i32s_mut(sorted_order, n),
            forces::i32s_mut(sorted_bucket, n),
        );
    }
    STATUS_OK
}

/// Boolean polygon intersection, batched. flags is one u8 per pair; hits_out is i32[1].
#[no_mangle]
pub extern "C" fn pg_polygon_intersection_batch(
    vertices: u32,
    vert_count: u32,
    sizes: u32,
    ring_count: u32,
    pairs: u32,
    pair_count: u32,
    flags: u32,
    hits_out: u32,
) -> i32 {
    let vc = vert_count as usize;
    let rc = ring_count as usize;
    let pc = pair_count as usize;
    unsafe {
        if !all_f32(&[(vertices, vc * 2)]) {
            return STATUS_BAD_POINTER;
        }
        if !all_i32(&[(sizes, rc), (pairs, pc * 2)]) {
            return STATUS_BAD_POINTER;
        }
        if !all_u8(&[(flags, pc)]) || !all_i32(&[(hits_out, 1)]) {
            return STATUS_BAD_POINTER;
        }
        let hits = extra::polygon_intersection_batch(
            forces::f32s(vertices, vc * 2),
            forces::i32s(sizes, rc),
            forces::i32s(pairs, pc * 2),
            extra::u8s_mut(flags, pc),
        );
        forces::i32s_mut(hits_out, 1)[0] = hits;
    }
    STATUS_OK
}

/// Per-vertex mitered polygon offset; output length equals input length.
#[no_mangle]
pub extern "C" fn pg_polygon_offset_batch(
    vertices: u32,
    vert_count: u32,
    sizes: u32,
    ring_count: u32,
    deltas: u32,
    miter_limit: f64,
    out: u32,
) -> i32 {
    let vc = vert_count as usize;
    let rc = ring_count as usize;
    unsafe {
        if !all_f32(&[(vertices, vc * 2), (out, vc * 2)]) {
            return STATUS_BAD_POINTER;
        }
        if !all_i32(&[(sizes, rc)]) || !all_f32(&[(deltas, rc)]) {
            return STATUS_BAD_POINTER;
        }
        extra::polygon_offset_batch(
            forces::f32s(vertices, vc * 2),
            forces::i32s(sizes, rc),
            forces::f32s(deltas, rc),
            miter_limit,
            forces::f32s_mut(out, vc * 2),
        );
    }
    STATUS_OK
}
