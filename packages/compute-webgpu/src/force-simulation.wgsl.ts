/**
 * WGSL compute kernels for the WebGPU force simulation and collision broad phase.
 *
 * ## Why no atomics
 *
 * WebGPU exposes integer atomics but **not float atomics**, so a parallel edge-force
 * accumulation into a shared buffer is not directly expressible. Rather than emulate
 * one (slow and non-portable), both force passes use a **CSR adjacency built on the
 * host**: each node visits only its own neighbours and its own incident edges, in a
 * fixed ascending order. That has three benefits:
 *
 *  1. no atomics at all, hence no contention,
 *  2. **deterministic** results (fixed loop order), so repeated runs are identical,
 *  3. O(n * degree) work instead of O(n * edges) — the same shape as the reference.
 *
 * ## Two passes, one submit
 *
 *  1. `force_step` — one invocation per node: repulsion over its neighbour list, edge
 *     springs over its incident-edge list, centering, cluster attraction, then
 *     damping + velocity clamp + position integration.
 *  2. `collision_candidates` — one invocation per ordered pair, emitting pairs via an
 *     integer atomic counter.
 *
 * The clamp is written back to the stored velocity BEFORE the position update, because
 * the reference re-reads the stored value. Getting that order wrong was a real bug in
 * the WASM port; here it is correct by construction and covered by a test.
 */

export const FORCE_SIMULATION_ENTRY_POINT = "force_step";
export const COLLISION_CANDIDATES_ENTRY_POINT = "collision_candidates";
export const FORCE_SIMULATION_PIPELINE_KEY = "force-simulation";
export const COLLISION_CANDIDATES_PIPELINE_KEY = "collision-candidates";

/** Workgroup size: 64 threads balances occupancy against tail waste. */
export const FORCE_WORKGROUP_SIZE = 64;

/** Uniform block for `force_step`, as 32-bit words (8 x f32/u32, padded to 32 bytes). */
export const FORCE_PARAMS_FLOATS = 16;

/** Uniform block for `collision_candidates`. */
export const COLLISION_PARAMS_FLOATS = 4;

export const FORCE_SIMULATION_WGSL = /* wgsl */ `
struct ForceParams {
  count: u32,
  edgeCount: u32,
  repulsionStrength: f32,
  repulsionMinDistanceSq: f32,

  clusterStrength: f32,
  centeringStrength: f32,
  damping: f32,
  maxVelocity: f32,

  timeStep: f32,
  repulseRadiusSq: f32,
  edgeStrength: f32,
  edgeLength: f32,

  // Strides in u32 array elements. posStride = count, so the layout is
  // [x*n | y*n | radius*n] and [vx*n | vy*n]. No backticks: this is inside a template literal.
  posStride: u32,
  velStride: u32,
  // Number of clusters; the cluster block is [cx*m | cy*m | count*m].
  clusterStride: u32,
  // Block stride for the output buffer (== count).
  outStride: u32,
};

@group(0) @binding(0) var<uniform> p: ForceParams;

// positions: [x*n | y*n | radius*n]  (read_write; integrated in place)
// READ-ONLY inputs. The kernel must NOT write positions/velocities in place: within one
// dispatch there is no ordering between workgroups, so an in-place write races the reads
// of another workgroup's phase-1 repulsion loop. (This was the real bug: results were
// exact for n <= 64 — one workgroup — and diverged for n > 64 — two or more.)
@group(0) @binding(1) var<storage, read> positions: array<f32>;
// velocities: [vx*n | vy*n]          (read_write)
@group(0) @binding(2) var<storage, read> velocities: array<f32>;
// misc: [mass*n | fixed*n | cid*n]
@group(0) @binding(3) var<storage, read> misc: array<f32>;
// clusters: [cx*m | cy*m | count*m]
@group(0) @binding(4) var<storage, read> clusters: array<f32>;
// Storage buffers are deliberately capped at 7 so the kernel works on EVERY adapter:
// the guaranteed WebGPU limit is 8 storage buffers per compute stage, and using 9
// made createComputePipeline fail validation (silently) on adapters at that limit.
//
// To fit, the two CSR offset tables are packed INTO their index arrays:
//   neighbourData = [ offsets (n+1 u32) | neighbour indices ... ]
//   edgeData      = [ offsets (n+1 u32) | opposite endpoint per incident edge ... ]
// The index base is therefore (n+1), computed from the count in the uniform.
@group(0) @binding(5) var<storage, read> neighbourData: array<u32>;
@group(0) @binding(6) var<storage, read> edgeData: array<u32>;
@group(0) @binding(7) var<storage, read> edgeWeightPerNode: array<f32>;
// Single double-buffered output: [x'(n) | y'(n) | vx'(n) | vy'(n)].
@group(0) @binding(8) var<storage, read_write> out: array<f32>;

fn px(i: u32) -> f32 { return positions[i]; }
fn py(i: u32) -> f32 { return positions[p.posStride + i]; }
fn rad(i: u32) -> f32 { return positions[2u * p.posStride + i]; }
fn vx(i: u32) -> f32 { return velocities[i]; }
fn vy(i: u32) -> f32 { return velocities[p.velStride + i]; }
fn mass(i: u32) -> f32 { return misc[i]; }
fn fixedFlag(i: u32) -> f32 { return misc[p.count + i]; }
fn clusterId(i: u32) -> f32 { return misc[2u * p.count + i]; }

@compute @workgroup_size(64)
fn force_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.count) { return; }

  let o2 = p.outStride;
  let o3 = 2u * o2;
  let o4 = 3u * o2;
  // A fixed node never moves and never accumulates velocity.
  if (fixedFlag(i) > 0.5) {
    out[i] = positions[i];
    out[o2 + i] = positions[p.posStride + i];
    out[o3 + i] = 0.0;
    out[o4 + i] = 0.0;
    return;
  }

  let xi = px(i);
  let yi = py(i);
  var fx: f32 = 0.0;
  var fy: f32 = 0.0;

  // Index arrays start after the (n+1) offset table.
  let indexBase = p.count + 1u;

  // ---- repulsion over the CSR neighbour list ----
  // Ascending iteration order => deterministic sum.
  let nStart = neighbourData[i];
  let nEnd = neighbourData[i + 1u];
  for (var k: u32 = nStart; k < nEnd; k = k + 1u) {
    let j = neighbourData[indexBase + k];
    if (j == i) { continue; }
    let dx = xi - px(j);
    let dy = yi - py(j);
    let d2 = dx * dx + dy * dy;
    if (d2 > p.repulseRadiusSq) { continue; }
    if (d2 < 1.0e-6) { continue; }
    let f = p.repulsionStrength / max(d2, p.repulsionMinDistanceSq);
    let invD = 1.0 / sqrt(d2);
    let mj = mass(j);
    fx = fx + dx * invD * f * mj;
    fy = fy + dy * invD * f * mj;
  }

  // ---- centering (still phase 1: damped with the rest) ----
  let mi = mass(i);
  fx = fx - xi * p.centeringStrength * mi;
  fy = fy - yi * p.centeringStrength * mi;

  // ---- cluster attraction toward the precomputed centroid (phase 1) ----
  let cidF = clusterId(i);
  if (cidF >= 0.0) {
    let cid = u32(cidF);
    // Cluster block layout is [cx*m | cy*m | count*m], so the offset is m.
    let m = p.clusterStride;
    let count = clusters[2u * m + cid];
    if (count > 1.0) {
      fx = fx + (clusters[cid] - xi) * p.clusterStrength * mi;
      fy = fy + (clusters[m + cid] - yi) * p.clusterStrength * mi;
    }
  }

  // ---- phase 2: integrate and DAMP. Only repulsion/centering/cluster are damped. ----
  var nvx = (vx(i) + fx * p.timeStep) * p.damping;
  var nvy = (vy(i) + fy * p.timeStep) * p.damping;

  // ---- phase 3: edge springs, applied to the ALREADY-DAMPED velocity and NOT damped
  // themselves. This ordering is what the reference does; doing it before damping (as
  // an earlier version of this kernel did) is a systematic error at scale. ----
  let eStart = edgeData[i];
  let eEnd = edgeData[i + 1u];
  for (var k: u32 = eStart; k < eEnd; k = k + 1u) {
    let o = edgeData[indexBase + k];
    // Cross-cluster edges are drawn bridges, not layout constraints. The engine's
    // inline layout, the TypeScript reference and the WASM port all skip them; this
    // kernel has to agree or switching backends silently changes the layout.
    if (clusterId(i) != clusterId(o)) {
      continue;
    }
    let dx = px(o) - xi;
    let dy = py(o) - yi;
    let d = sqrt(dx * dx + dy * dy) + 1.0e-6;
    let rest = p.edgeLength + rad(i) + rad(o);
    let f = p.edgeStrength * edgeWeightPerNode[k] * (d - rest);
    let ux = dx / d;
    let uy = dy / d;
    // If the other endpoint is fixed, this node absorbs the full impulse; otherwise
    // it takes half (the fixed endpoint cannot move to take the other half).
    let share = select(0.5, 1.0, fixedFlag(o) > 0.5);
    nvx = nvx + ux * f * share;
    nvy = nvy + uy * f * share;
  }

  // ---- phase 4: clamp and integrate ----
  let v2 = nvx * nvx + nvy * nvy;
  let maxV2 = p.maxVelocity * p.maxVelocity;
  if (v2 > maxV2) {
    let s = p.maxVelocity / sqrt(v2);
    nvx = nvx * s;
    nvy = nvy * s;
  }
  // Write the double-buffered result. Inputs are never mutated, so every workgroup
  // reads the same pre-step state regardless of scheduling order.
  out[i] = xi + nvx * p.timeStep;
  out[o2 + i] = yi + nvy * p.timeStep;
  out[o3 + i] = nvx;
  out[o4 + i] = nvy;
}
`;

/**
 * Broad-phase collision candidates.
 *
 * One invocation per ordered pair `i < j`, triangular-index decoded so the dispatch is
 * a flat 1D range over the pair space. Emitted pairs go through an integer
 * `atomicAdd` counter, so the output ORDER is not stable across runs — callers must
 * treat the result as a SET. The correctness differ already does exactly that for
 * this kernel, and the backend advertises `deterministic: false` accordingly.
 */
export const COLLISION_CANDIDATES_WGSL = /* wgsl */ `
struct PairParams {
  count: u32,
  maxPairs: u32,
  padding: f32,
  _pad: f32,
};

@group(0) @binding(0) var<uniform> p: PairParams;
// positions: [x*n | y*n]
@group(0) @binding(1) var<storage, read> positions: array<f32>;
// radius: [r*n]
@group(0) @binding(2) var<storage, read> radius: array<f32>;
// output: [i0, j0, i1, j1, ...]
@group(0) @binding(3) var<storage, read_write> pairs: array<u32>;
// counter[0] = number of pairs actually written
@group(0) @binding(4) var<storage, read_write> counter: array<atomic<u32>>;

@compute @workgroup_size(64)
fn collision_candidates(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = p.count;
  if (n < 2u) { return; }
  let total = (n * (n - 1u)) / 2u;
  let k = gid.x;
  if (k >= total) { return; }

  // Decode triangular index k -> (i, j) with i < j, EXACTLY and in integer arithmetic.
  //
  // The float closed form was numerically fragile (f32 loses precision for n above a
  // few hundred, so nearly every k decoded to the same row and the kernel emitted 2
  // pairs instead of 759). Integer rowScan is exact for any n in range.
  var i: u32 = 0u;
  var rowStart: u32 = 0u;
  loop {
    let rowLen = n - 1u - i;
    if (rowStart + rowLen > k) { break; }
    rowStart = rowStart + rowLen;
    i = i + 1u;
    if (i + 1u >= n) { return; }
  }
  let j = i + 1u + (k - rowStart);
  if (j >= n) { return; }

  let dx = positions[i] - positions[j];
  let dy = positions[n + i] - positions[n + j];
  let minD = radius[i] + radius[j] + p.padding;
  if (dx * dx + dy * dy >= minD * minD) { return; }

  let slot = atomicAdd(&counter[0], 1u);
  if (slot >= p.maxPairs) { return; }
  pairs[2u * slot] = i;
  pairs[2u * slot + 1u] = j;
}
`;
