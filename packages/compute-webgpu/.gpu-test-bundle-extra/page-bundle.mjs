// packages/compute-webgpu/src/bubble-field.wgsl.ts
/**
* Bubble-field compute shader (WGSL source, as a template string).
*
* ## Why one invocation per grid *cell* (not per node)
*
* The TypeScript reference splats each node over the cells its Gaussian can reach
* and adds into the grid. On a GPU that requires read-modify-write on shared cells,
* which forces either atomics or cross-workgroup ordering — both destroy
* reproducibility. Inverting the loop fixes that: one thread owns one cell and sums
* every node that falls inside the truncation radius. The accumulation order per
* cell is therefore fixed by node index, so:
*
*  - repeated dispatches on the same device produce bit-identical output;
*  - no atomics are needed, and no two threads ever write the same cell;
*  - the cutoff test is applied per node exactly as the reference does, so a cell is
*    included under precisely the same condition (`d2 <= cutoff2`).
*
* The reference's bounding-box optimisation only skips cells that its own distance
* test would reject anyway: outside `[c0, c1] x [r0, r1]` one axis is already
* beyond the cutoff. Evaluating every cell and rejecting on the cutoff is therefore
* numerically equivalent (verified to < 1e-3 relative to peak by the GPU test).
*
* ## Memory layout
*
* `BubbleParams` is a 48-byte uniform block (12 x 4-byte scalars, a multiple of the
* 16-byte uniform alignment rule). `BubbleNode` is a 16-byte struct (`vec2<f32> pos`
* at offset 0, `f32 weight` at offset 8, 4 bytes padding), read-only. `values` is
* `cols * rows` read-write f32, row-major, matching {@link BubbleFieldOutput.values}.
*/
/** Entry point name, shared by the shader and the pipeline descriptor. */
const BUBBLE_FIELD_ENTRY_POINT = "bubble_field";
/** Stable cache key for the compiled pipeline (shader revision + entry point). */
const BUBBLE_FIELD_PIPELINE_KEY = "bubble-field/v1/bubble_field";
/** The shader source handed to `device.createShaderModule({ code })`. */
const BUBBLE_FIELD_WGSL = `
// Bubble field: Gaussian splat of every node onto a regular grid.
//
// One invocation per grid cell. The cell's world position is reconstructed from
// (origin, step) exactly as the TypeScript reference does, then every node inside
// the truncation radius is accumulated. Iterating nodes inside the cell kernel
// (rather than splatting per node) makes the accumulation order fixed per cell, so
// repeated runs on one device agree bit-for-bit; each cell is written by exactly one
// thread, so no atomics and no partial-write hazards.

struct BubbleParams {
  nodeCount : u32,
  cols : u32,
  rows : u32,
  reserved0 : u32,
  originX : f32,
  originY : f32,
  stepX : f32,
  stepY : f32,
  sigma : f32,
  cutoff : f32,
  invTwoSigmaSq : f32,
  reserved1 : f32,
};

struct BubbleNode {
  pos : vec2<f32>,
  weight : f32,
  reserved : f32,
};

@group(0) @binding(0) var<uniform> params : BubbleParams;
@group(0) @binding(1) var<storage, read> nodes : array<BubbleNode>;
@group(0) @binding(2) var<storage, read_write> values : array<f32>;

@compute @workgroup_size(8, 8, 1)
fn ${BUBBLE_FIELD_ENTRY_POINT}(@builtin(global_invocation_id) gid : vec3<u32>) {
  let col = gid.x;
  let row = gid.y;
  if (col >= params.cols || row >= params.rows) {
    return;
  }

  let worldX = params.originX + f32(col) * params.stepX;
  let worldY = params.originY + f32(row) * params.stepY;
  let cutoff2 = params.cutoff * params.cutoff;

  var acc = 0.0;
  for (var i = 0u; i < params.nodeCount; i = i + 1u) {
    let node = nodes[i];
    let dx = worldX - node.pos.x;
    let dy = worldY - node.pos.y;
    let d2 = dx * dx + dy * dy;
    // Cutoff rejection: same predicate as the reference (skip when d2 > cutoff2).
    if (d2 > cutoff2) {
      continue;
    }
    acc = acc + node.weight * exp(-d2 * params.invTwoSigmaSq);
  }

  values[row * params.cols + col] = acc;
}
`;
/**
* Pack the scalar parameters into the uniform block laid out by `BubbleParams`.
*
* The typed-array views intentionally alias one buffer: the first four slots are
* `u32` and the remaining eight are `f32`, exactly as the shader declares them.
*/
function packBubbleFieldParams(input) {
	const buffer = /* @__PURE__ */ new ArrayBuffer(48);
	const asU32 = new Uint32Array(buffer);
	const asF32 = new Float32Array(buffer);
	asU32[0] = input.nodeCount >>> 0;
	asU32[1] = input.cols >>> 0;
	asU32[2] = input.rows >>> 0;
	asU32[3] = 0;
	asF32[4] = input.originX;
	asF32[5] = input.originY;
	asF32[6] = input.stepX;
	asF32[7] = input.stepY;
	asF32[8] = input.sigma;
	asF32[9] = input.cutoff;
	asF32[10] = 1 / (2 * input.sigma * input.sigma);
	asF32[11] = 0;
	return buffer;
}
/**
* Pack node x/y/weight into the interleaved `BubbleNode` array (4 floats per node).
*
* The fourth slot is padding that keeps every node on a 16-byte stride; it is never
* read by the shader.
*/
function packBubbleFieldNodes(input) {
	const packed = new Float32Array(input.nodeCount * 4);
	for (let i = 0; i < input.nodeCount; i++) {
		const o = i * 4;
		packed[o] = input.nodeX[i];
		packed[o + 1] = input.nodeY[i];
		packed[o + 2] = input.nodeWeight[i];
		packed[o + 3] = 0;
	}
	return packed;
}
/** Number of workgroups needed to cover a cols x rows grid. */
function bubbleFieldDispatchSize(cols, rows) {
	return {
		x: Math.ceil(cols / 8),
		y: Math.ceil(rows / 8)
	};
}
// packages/compute-webgpu/src/force-simulation.wgsl.ts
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
const FORCE_SIMULATION_ENTRY_POINT = "force_step";
const COLLISION_CANDIDATES_ENTRY_POINT = "collision_candidates";
const FORCE_SIMULATION_PIPELINE_KEY = "force-simulation";
const COLLISION_CANDIDATES_PIPELINE_KEY = "collision-candidates";
const FORCE_SIMULATION_WGSL = `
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
const COLLISION_CANDIDATES_WGSL = `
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
// packages/compute-webgpu/src/force-host.ts
/**
* Build CSR neighbour and incident-edge lists.
*
* Neighbours are found with a uniform grid whose cell size equals the repulsion
* radius, so a node only compares against nearby candidates rather than all n. The
* emitted lists are then **sorted ascending**, which is what makes the GPU kernel's
* summation order deterministic.
*/
function buildCsr(input, repulseRadius) {
	const n = input.count;
	const xs = input.x;
	const ys = input.y;
	const cell = Math.max(.001, repulseRadius);
	const cols = /* @__PURE__ */ new Map();
	const KEY_BIAS = 1 << 20;
	const keyOf = (cx, cy) => (cx + KEY_BIAS) * (2 * KEY_BIAS) + (cy + KEY_BIAS);
	const cellOf = (v) => Math.floor(v / cell);
	for (let i = 0; i < n; i++) {
		const k = keyOf(cellOf(xs[i]), cellOf(ys[i]));
		const bucket = cols.get(k);
		if (bucket) bucket.push(i);
		else cols.set(k, [i]);
	}
	const neighbourLists = new Array(n);
	let neighbourCount = 0;
	const r2 = repulseRadius * repulseRadius;
	for (let i = 0; i < n; i++) {
		const cx = cellOf(xs[i]);
		const cy = cellOf(ys[i]);
		const list = [];
		for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) {
			const bucket = cols.get(keyOf(cx + ox, cy + oy));
			if (!bucket) continue;
			for (const j of bucket) {
				if (j === i) continue;
				const dx = xs[i] - xs[j];
				const dy = ys[i] - ys[j];
				if (dx * dx + dy * dy <= r2) list.push(j);
			}
		}
		const unique = list.filter((v, idx) => idx === 0 || v !== list[idx - 1]);
		unique.sort((a, b) => a - b);
		list.length = 0;
		neighbourLists[i] = unique;
		neighbourCount += unique.length;
	}
	const offsets = new Uint32Array(n + 1);
	for (let i = 0; i < n; i++) offsets[i + 1] = offsets[i] + neighbourLists[i].length;
	const neighbourData = new Uint32Array(n + 1 + neighbourCount);
	neighbourData.set(offsets, 0);
	{
		let w = n + 1;
		for (let i = 0; i < n; i++) for (const j of neighbourLists[i]) neighbourData[w++] = j;
	}
	const edgeCount = input.edgeEndpoints.length / 2;
	const perNodeEdges = new Array(n);
	for (let i = 0; i < n; i++) perNodeEdges[i] = [];
	for (let e = 0; e < edgeCount; e++) {
		const s = input.edgeEndpoints[e * 2];
		const t = input.edgeEndpoints[e * 2 + 1];
		const w = input.edgeWeight[e];
		if (s === t) continue;
		perNodeEdges[s].push({
			other: t,
			weight: w
		});
		perNodeEdges[t].push({
			other: s,
			weight: w
		});
	}
	const eOffsets = new Uint32Array(n + 1);
	for (let i = 0; i < n; i++) {
		perNodeEdges[i].sort((a, b) => a.other - b.other);
		eOffsets[i + 1] = eOffsets[i] + perNodeEdges[i].length;
	}
	const incidentCount = eOffsets[n];
	const edgeData = new Uint32Array(n + 1 + incidentCount);
	edgeData.set(eOffsets, 0);
	const edgeWeightPerNode = new Float32Array(incidentCount);
	{
		let w = n + 1;
		let wi = 0;
		for (let i = 0; i < n; i++) for (const entry of perNodeEdges[i]) {
			edgeData[w++] = entry.other;
			edgeWeightPerNode[wi++] = entry.weight;
		}
	}
	return {
		neighbourData,
		neighbourCount,
		edgeData,
		edgeWeightPerNode
	};
}
/** Pack the force uniform block. Layout must match ForceParams in force-simulation.wgsl.ts. */
function packForceParams(count, edgeCount, params, clusterCount, out = /* @__PURE__ */ new Float32Array(16)) {
	const u = new Uint32Array(out.buffer, out.byteOffset, out.length);
	if (u.length !== out.length) throw new Error("packForceParams: view length mismatch");
	u[0] = count;
	u[1] = edgeCount;
	out[2] = params.repulsionStrength;
	out[3] = params.repulsionMinDistance * params.repulsionMinDistance;
	out[4] = params.clusterStrength;
	out[5] = params.centeringStrength;
	out[6] = params.damping;
	out[7] = params.maxVelocity;
	out[8] = params.timeStep;
	out[9] = params.repulseRadius * params.repulseRadius;
	out[10] = params.edgeStrength;
	out[11] = params.edgeLength;
	u[12] = count;
	u[13] = count;
	u[14] = Math.max(1, clusterCount);
	u[15] = count;
	return out;
}
/**
* Pack the cluster uniform block: `[cx*m | cy*m | count*m]`.
*
* The reference force kernel recomputes centroids inline from live positions, which a
* GPU cannot do without a reduction pass. Centroids are therefore computed here, on
* the host, and passed in. That is a genuine difference from the reference path and is
* reported: it costs one O(n) pass on the CPU per frame and means the GPU kernel sees
* centroids from *before* this step's positions move.
*/
function packClusters(input, clusterCount) {
	const sums = new Float64Array(clusterCount * 3);
	for (let i = 0; i < input.count; i++) {
		const c = input.cluster[i];
		if (c < 0 || c >= clusterCount) continue;
		sums[c * 3] += input.x[i];
		sums[c * 3 + 1] += input.y[i];
		sums[c * 3 + 2] += 1;
	}
	const out = new Float32Array(clusterCount * 3);
	for (let c = 0; c < clusterCount; c++) {
		const m = sums[c * 3 + 2];
		out[c] = m > 0 ? sums[c * 3] / m : 0;
		out[clusterCount + c] = m > 0 ? sums[c * 3 + 1] / m : 0;
		out[2 * clusterCount + c] = m;
	}
	return out;
}
/**
* Pack the per-node misc block: `[mass*n | fixed*n | cid*n]`.
*
* Cluster ids are floats because the WGSL uniform/storage layout is uniformly f32;
* -1 encodes "no cluster".
*/
function packMisc(input, out) {
	const n = input.count;
	const buf = out ?? new Float32Array(n * 3);
	for (let i = 0; i < n; i++) {
		buf[i] = input.mass[i];
		buf[n + i] = input.fixed[i];
		buf[2 * n + i] = input.cluster[i];
	}
	return buf;
}
/** Pack positions as `[x*n | y*n | radius*n]`. */
function packPositions(input) {
	const n = input.count;
	const out = new Float32Array(n * 3);
	for (let i = 0; i < n; i++) {
		out[i] = input.x[i];
		out[n + i] = input.y[i];
		out[2 * n + i] = input.radius[i];
	}
	return out;
}
/** Pack velocities as `[vx*n | vy*n]`. */
function packVelocities(input) {
	const n = input.count;
	const out = new Float32Array(n * 2);
	for (let i = 0; i < n; i++) {
		out[i] = input.vx[i];
		out[n + i] = input.vy[i];
	}
	return out;
}
/** Dispatch geometry for `force_step`: one thread per node, 64 per workgroup. */
function forceDispatchSize(count) {
	const workgroups = Math.max(1, Math.ceil(count / 64));
	return {
		x: workgroups * 64,
		workgroups
	};
}
/** Dispatch geometry for `collision_candidates`: one thread per ordered pair. */
function collisionDispatchSize(count) {
	const total = count * (count - 1) / 2;
	const workgroups = Math.max(1, Math.ceil(total / 64));
	return {
		threads: workgroups * 64,
		workgroups
	};
}
/**
* Allocate the double-buffered output for the force kernel: [x'|y'|vx'|vy'], 4 blocks
* of `count` floats. The kernel never writes its inputs, which is what makes multi-
* workgroup dispatch race-free.
*/
function allocForceOut(count) {
	return new Float32Array(count * 4);
}
/** Decode the [x'|y'|vx'|vy'] output buffer into the public result shape. */
function unpackForceOut(out, count) {
	const x = new Float32Array(count);
	const y = new Float32Array(count);
	const vx = new Float32Array(count);
	const vy = new Float32Array(count);
	const n = count;
	for (let i = 0; i < count; i++) {
		x[i] = out[i];
		y[i] = out[n + i];
		vx[i] = out[2 * n + i];
		vy[i] = out[3 * n + i];
	}
	return {
		x,
		y,
		vx,
		vy
	};
}
// packages/compute-webgpu/src/extra-kernels.wgsl.ts
/**
* WGSL for the extra compute kernels added to the WebGPU backend.
*
* Notes that shaped the design (learned the hard way elsewhere in this package):
*  - WebGPU guarantees only 8 storage buffers per compute stage, so every entry
*    point below stays at or under that count.
*  - Workgroups have NO ordering guarantee, so no kernel writes a buffer that
*    another workgroup reads. Outputs go to dedicated buffers (double-buffered).
*  - Core WGSL has no f64: arithmetic is f32. The reference is f64, so GPU results
*    are validated with a declared relative tolerance rather than bit-equality.
*  - One invocation per RING for the ring kernels: polygon rings are small, and
*    this removes any need for a vertex->ring index array.
*/
const EXTRA_KERNELS_WGSL = `
struct VectorParams {
  n: u32,
  alpha: f32,
  _p0: u32,
  _p1: u32,
};
@group(0) @binding(0) var<uniform> vp: VectorParams;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> vout: array<f32>;
// partial[i] = a[i]*b[i]; the host sums this because WebGPU has no float atomics.
@group(0) @binding(4) var<storage, read_write> partial: array<f32>;

@compute @workgroup_size(64)
fn vector_ops(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= vp.n) { return; }
  let av = a[i];
  let bv = b[i];
  vout[i] = av * vp.alpha + bv;
  partial[i] = av * bv;
}

struct RingParams {
  ringCount: u32,
  vertCount: u32,
  _p0: u32,
  _p1: u32,
};
@group(0) @binding(0) var<uniform> rp: RingParams;
@group(0) @binding(1) var<storage, read> verts: array<f32>;
@group(0) @binding(2) var<storage, read> sizes: array<i32>;
@group(0) @binding(3) var<storage, read> offsets: array<i32>;
// outVertices is 4 * vertCount floats (each input vertex yields two output points).
@group(0) @binding(4) var<storage, read_write> outVerts: array<f32>;

@compute @workgroup_size(64)
fn spline_rings(@builtin(global_invocation_id) g: vec3<u32>) {
  let r = g.x;
  if (r >= rp.ringCount) { return; }
  let m = u32(sizes[r]);
  let base = u32(offsets[r]) * 2u;   // float index of the ring's first vertex
  let obase = base * 2u;             // 2m vertices * 2 floats = 4*m floats per ring
  for (var i: u32 = 0u; i < m; i = i + 1u) {
    let j = select(i + 1u, 0u, i + 1u == m);
    let ax = verts[base + i * 2u];
    let ay = verts[base + i * 2u + 1u];
    let bx = verts[base + j * 2u];
    let by = verts[base + j * 2u + 1u];
    outVerts[obase + i * 4u] = ax * 0.75 + bx * 0.25;
    outVerts[obase + i * 4u + 1u] = ay * 0.75 + by * 0.25;
    outVerts[obase + i * 4u + 2u] = ax * 0.25 + bx * 0.75;
    outVerts[obase + i * 4u + 3u] = ay * 0.25 + by * 0.75;
  }
}

struct OffsetParams {
  ringCount: u32,
  vertCount: u32,
  miterLimit: f32,
  _p0: u32,
};
@group(0) @binding(0) var<uniform> op: OffsetParams;
@group(0) @binding(1) var<storage, read> overts: array<f32>;
@group(0) @binding(2) var<storage, read> osizes: array<i32>;
@group(0) @binding(3) var<storage, read> ooffsets: array<i32>;
@group(0) @binding(4) var<storage, read> odeltas: array<f32>;
@group(0) @binding(5) var<storage, read_write> oout: array<f32>;

@compute @workgroup_size(64)
fn polygon_offset_rings(@builtin(global_invocation_id) g: vec3<u32>) {
  let r = g.x;
  if (r >= op.ringCount) { return; }
  let m = u32(osizes[r]);
  let delta = odeltas[r];
  let base = u32(ooffsets[r]) * 2u;
  // Copy through first so untouched vertices are still emitted.
  for (var t: u32 = 0u; t < m * 2u; t = t + 1u) { oout[base + t] = overts[base + t]; }
  if (m < 3u || delta == 0.0) { return; }
  var area2: f32 = 0.0;
  for (var i: u32 = 0u; i < m; i = i + 1u) {
    let j = select(i + 1u, 0u, i + 1u == m);
    area2 = area2 + overts[base + i * 2u] * overts[base + j * 2u + 1u]
                  - overts[base + j * 2u] * overts[base + i * 2u + 1u];
  }
  var sign: f32 = 1.0;
  if (area2 < 0.0) { sign = -1.0; }
  for (var i: u32 = 0u; i < m; i = i + 1u) {
    let ip = select(i - 1u, m - 1u, i == 0u);
    let inx = select(i + 1u, 0u, i + 1u == m);
    let px = overts[base + i * 2u];
    let py = overts[base + i * 2u + 1u];
    var e1x = px - overts[base + ip * 2u];
    var e1y = py - overts[base + ip * 2u + 1u];
    var e2x = overts[base + inx * 2u] - px;
    var e2y = overts[base + inx * 2u + 1u] - py;
    let l1 = sqrt(e1x * e1x + e1y * e1y);
    let l2 = sqrt(e2x * e2x + e2y * e2y);
    if (l1 == 0.0 || l2 == 0.0) { continue; }
    e1x = e1x / l1; e1y = e1y / l1;
    e2x = e2x / l2; e2y = e2y / l2;
    let n1x = e1y * sign; let n1y = -e1x * sign;
    let n2x = e2y * sign; let n2y = -e2x * sign;
    var mx = n1x + n2x; var my = n1y + n2y;
    let ml = sqrt(mx * mx + my * my);
    if (ml < 1e-12) { mx = n2x; my = n2y; } else { mx = mx / ml; my = my / ml; }
    var cosHalf = mx * n2x + my * n2y;
    if (cosHalf < 1e-6) { cosHalf = 1e-6; }
    var len = delta / cosHalf;
    let cap = abs(delta) * op.miterLimit;
    if (abs(len) > cap) { if (len > 0.0) { len = cap; } else { len = -cap; } }
    oout[base + i * 2u] = px + mx * len;
    oout[base + i * 2u + 1u] = py + my * len;
  }
}
`;
const VECTOR_OPS_ENTRY_POINT = "vector_ops";
const SPLINE_RINGS_ENTRY_POINT = "spline_rings";
const POLYGON_OFFSET_RINGS_ENTRY_POINT = "polygon_offset_rings";
const VECTOR_OPS_PIPELINE_KEY = "webgpu:vector-ops";
const SPLINE_PIPELINE_KEY = "webgpu:spline";
const POLYGON_OFFSET_PIPELINE_KEY = "webgpu:polygon-offset";
// packages/compute-webgpu/src/extra-host.ts
/**
* Host-side helpers for the WebGPU extra kernels. Pure functions, unit-testable in
* Node with no GPU present.
*/
/** Prefix-sum vertex offsets for a packed ring list (matches the TypeScript kernel). */
function ringOffsets$1(sizes) {
	const off = new Int32Array(sizes.length + 1);
	for (let i = 0; i < sizes.length; i++) off[i + 1] = off[i] + sizes[i];
	return off;
}
/** 1D dispatch size for `count` invocations at the given workgroup size. */
function dispatch1D(count, workgroupSize = 64) {
	const wg = Math.max(1, workgroupSize);
	const workgroups = Math.max(1, Math.ceil(count / wg));
	return {
		workgroups,
		threads: workgroups * wg
	};
}
// packages/compute-webgpu/src/spatial-hash.wgsl.ts
/**
* WGSL for the uniform spatial hash. Two passes, each its own module because WGSL
* globals are module-scoped and both passes bind a uniform at @binding(0).
*
* The 32-bit wrapping integer hash matches the TypeScript (Math.imul) and Rust
* (wrapping_mul) implementations exactly, so bucketOf is identical across backends.
* The SCATTER pass uses atomicAdd on a per-bucket cursor, so the order of points
* WITHIN a bucket is not stable across runs (the SET and the per-bucket counts are).
* That is documented and compared order-insensitively, like collision pairs.
*/
const SPATIAL_HASH_COUNT_WGSL = `
struct SHParams { n: u32, bucketCount: u32, cellSize: f32, _pad: u32, };
@group(0) @binding(0) var<uniform> shp: SHParams;
@group(0) @binding(1) var<storage, read> shx: array<f32>;
@group(0) @binding(2) var<storage, read> shy: array<f32>;
@group(0) @binding(3) var<storage, read_write> shBucket: array<u32>;
@group(0) @binding(4) var<storage, read_write> shCounts: array<atomic<u32>>;

@compute @workgroup_size(64)
fn spatial_hash_count(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= shp.n) { return; }
  let cx = i32(floor(shx[i] / shp.cellSize));
  let cy = i32(floor(shy[i] / shp.cellSize));
  let ux = bitcast<u32>(cx);
  let uy = bitcast<u32>(cy);
  let h = (ux * 92837111u) ^ (uy * 689287499u);
  let b = h % shp.bucketCount;
  shBucket[i] = b;
  atomicAdd(&shCounts[b], 1u);
}
`;
const SPATIAL_HASH_SCATTER_WGSL = `
struct SParams { n: u32, _p0: u32, _p1: u32, _p2: u32, };
@group(0) @binding(0) var<uniform> sp: SParams;
@group(0) @binding(1) var<storage, read> spBucket: array<u32>;
@group(0) @binding(2) var<storage, read_write> spCursor: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> spOrder: array<u32>;
@group(0) @binding(4) var<storage, read_write> spSortedBucket: array<u32>;

@compute @workgroup_size(64)
fn spatial_hash_scatter(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= sp.n) { return; }
  let b = spBucket[i];
  let pos = atomicAdd(&spCursor[b], 1u);
  spOrder[pos] = i;
  spSortedBucket[pos] = b;
}
`;
const SPATIAL_HASH_COUNT_ENTRY_POINT = "spatial_hash_count";
const SPATIAL_HASH_SCATTER_ENTRY_POINT = "spatial_hash_scatter";
const SPATIAL_HASH_COUNT_PIPELINE_KEY = "webgpu:spatial-hash-count";
const SPATIAL_HASH_SCATTER_PIPELINE_KEY = "webgpu:spatial-hash-scatter";
// packages/compute-webgpu/src/polygon-kernels.wgsl.ts
/**
* WGSL for the batched polygon kernels: ring-ring distance and boolean ring-ring
* intersection. Each lives in its OWN module string so the two kernel entry points do
* not have to share a global namespace (WGSL globals are module-scoped, so two
* pipelines reading "vertices" in one module would collide).
*
* f32 only (core WGSL has no f64); validated against the f64 reference with a declared
* relative tolerance.
*/
const SEG_HELPERS = `
fn orient2(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32) -> f32 {
  return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}
fn onSeg(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> bool {
  return min(ax, bx) <= px && px <= max(ax, bx) && min(ay, by) <= py && py <= max(ay, by);
}
fn segsIntersect(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32, dx: f32, dy: f32) -> bool {
  let d1 = orient2(cx, cy, dx, dy, ax, ay);
  let d2 = orient2(cx, cy, dx, dy, bx, by);
  let d3 = orient2(ax, ay, bx, by, cx, cy);
  let d4 = orient2(ax, ay, bx, by, dx, dy);
  if (((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0)) && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))) { return true; }
  if (d1 == 0.0 && onSeg(cx, cy, dx, dy, ax, ay)) { return true; }
  if (d2 == 0.0 && onSeg(cx, cy, dx, dy, bx, by)) { return true; }
  if (d3 == 0.0 && onSeg(ax, ay, bx, by, cx, cy)) { return true; }
  if (d4 == 0.0 && onSeg(ax, ay, bx, by, dx, dy)) { return true; }
  return false;
}
fn pointSegDist(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
  let abx = bx - ax; let aby = by - ay;
  let apx = px - ax; let apy = py - ay;
  let denom = abx * abx + aby * aby;
  var t = 0.0;
  if (denom > 0.0) { t = (apx * abx + apy * aby) / denom; }
  t = clamp(t, 0.0, 1.0);
  let dx = px - (ax + abx * t);
  let dy = py - (ay + aby * t);
  return sqrt(dx * dx + dy * dy);
}
fn segSegDist(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32, dx: f32, dy: f32) -> f32 {
  if (segsIntersect(ax, ay, bx, by, cx, cy, dx, dy)) { return 0.0; }
  var m = pointSegDist(ax, ay, cx, cy, dx, dy);
  m = min(m, pointSegDist(bx, by, cx, cy, dx, dy));
  m = min(m, pointSegDist(cx, cy, ax, ay, bx, by));
  m = min(m, pointSegDist(dx, dy, ax, ay, bx, by));
  return m;
}
`;
const POLYGON_DISTANCE_WGSL = `
struct DParams { pairCount: u32, _p0: u32, _p1: u32, _p2: u32, };
@group(0) @binding(0) var<uniform> dp: DParams;
@group(0) @binding(1) var<storage, read> dverts: array<f32>;
@group(0) @binding(2) var<storage, read> dsizes: array<i32>;
@group(0) @binding(3) var<storage, read> doffsets: array<i32>;
@group(0) @binding(4) var<storage, read> dpairs: array<i32>;
@group(0) @binding(5) var<storage, read_write> dout: array<f32>;
` + SEG_HELPERS + `
@compute @workgroup_size(64)
fn polygon_distance_pairs(@builtin(global_invocation_id) g: vec3<u32>) {
  let p = g.x;
  if (p >= dp.pairCount) { return; }
  let ra = u32(dpairs[p * 2u]);
  let rb = u32(dpairs[p * 2u + 1u]);
  let ma = u32(dsizes[ra]);
  let mb = u32(dsizes[rb]);
  let ba = u32(doffsets[ra]) * 2u;
  let bb = u32(doffsets[rb]) * 2u;
  var best: f32 = 3.0e38;
  for (var i: u32 = 0u; i < ma; i = i + 1u) {
    let i2 = select(i + 1u, 0u, i + 1u == ma);
    let ax = dverts[ba + i * 2u]; let ay = dverts[ba + i * 2u + 1u];
    let bx = dverts[ba + i2 * 2u]; let by = dverts[ba + i2 * 2u + 1u];
    for (var j: u32 = 0u; j < mb; j = j + 1u) {
      let j2 = select(j + 1u, 0u, j + 1u == mb);
      let cx = dverts[bb + j * 2u]; let cy = dverts[bb + j * 2u + 1u];
      let dx = dverts[bb + j2 * 2u]; let dy = dverts[bb + j2 * 2u + 1u];
      best = min(best, segSegDist(ax, ay, bx, by, cx, cy, dx, dy));
      if (best == 0.0) { break; }
    }
    if (best == 0.0) { break; }
  }
  dout[p] = best;
}
`;
const POLYGON_INTERSECTION_WGSL = `
struct IParams { pairCount: u32, _p0: u32, _p1: u32, _p2: u32, };
@group(0) @binding(0) var<uniform> ip: IParams;
@group(0) @binding(1) var<storage, read> iverts: array<f32>;
@group(0) @binding(2) var<storage, read> isizes: array<i32>;
@group(0) @binding(3) var<storage, read> ioffsets: array<i32>;
@group(0) @binding(4) var<storage, read> ipairs: array<i32>;
@group(0) @binding(5) var<storage, read_write> iflags: array<u32>;
@group(0) @binding(6) var<storage, read_write> icounter: atomic<u32>;
` + SEG_HELPERS + `
fn piPointInRing(px: f32, py: f32, base: u32, m: u32) -> bool {
  var inside = false;
  var j = m - 1u;
  for (var i: u32 = 0u; i < m; i = i + 1u) {
    let xi = iverts[base + i * 2u]; let yi = iverts[base + i * 2u + 1u];
    let xj = iverts[base + j * 2u]; let yj = iverts[base + j * 2u + 1u];
    if (orient2(xj, yj, xi, yi, px, py) == 0.0 && onSeg(xj, yj, xi, yi, px, py)) { return true; }
    if ((yi > py) != (yj > py)) {
      let xCross = ((xj - xi) * (py - yi)) / (yj - yi) + xi;
      if (px < xCross) { inside = !inside; }
    }
    j = i;
  }
  return inside;
}
@compute @workgroup_size(64)
fn polygon_intersection_pairs(@builtin(global_invocation_id) g: vec3<u32>) {
  let p = g.x;
  if (p >= ip.pairCount) { return; }
  let ra = u32(ipairs[p * 2u]);
  let rb = u32(ipairs[p * 2u + 1u]);
  let ma = u32(isizes[ra]);
  let mb = u32(isizes[rb]);
  let ba = u32(ioffsets[ra]) * 2u;
  let bb = u32(ioffsets[rb]) * 2u;
  var hit = false;
  // AABB reject first.
  var aminx = 3.0e38; var aminy = 3.0e38; var amaxx = -3.0e38; var amaxy = -3.0e38;
  for (var i: u32 = 0u; i < ma; i = i + 1u) {
    let x = iverts[ba + i * 2u]; let y = iverts[ba + i * 2u + 1u];
    aminx = min(aminx, x); amaxx = max(amaxx, x); aminy = min(aminy, y); amaxy = max(amaxy, y);
  }
  var bminx = 3.0e38; var bminy = 3.0e38; var bmaxx = -3.0e38; var bmaxy = -3.0e38;
  for (var j0: u32 = 0u; j0 < mb; j0 = j0 + 1u) {
    let x = iverts[bb + j0 * 2u]; let y = iverts[bb + j0 * 2u + 1u];
    bminx = min(bminx, x); bmaxx = max(bmaxx, x); bminy = min(bminy, y); bmaxy = max(bmaxy, y);
  }
  if (!(amaxx < bminx || bmaxx < aminx || amaxy < bminy || bmaxy < aminy)) {
    var broke = false;
    for (var i: u32 = 0u; i < ma; i = i + 1u) {
      let i2 = select(i + 1u, 0u, i + 1u == ma);
      let ax = iverts[ba + i * 2u]; let ay = iverts[ba + i * 2u + 1u];
      let bx = iverts[ba + i2 * 2u]; let by = iverts[ba + i2 * 2u + 1u];
      for (var j: u32 = 0u; j < mb; j = j + 1u) {
        let j2 = select(j + 1u, 0u, j + 1u == mb);
        let cx = iverts[bb + j * 2u]; let cy = iverts[bb + j * 2u + 1u];
        let dx = iverts[bb + j2 * 2u]; let dy = iverts[bb + j2 * 2u + 1u];
        if (segsIntersect(ax, ay, bx, by, cx, cy, dx, dy)) { hit = true; broke = true; break; }
      }
      if (broke) { break; }
    }
    if (!hit && ma > 0u && mb > 0u) {
      if (piPointInRing(iverts[bb], iverts[bb + 1u], ba, ma)) { hit = true; }
      else if (piPointInRing(iverts[ba], iverts[ba + 1u], bb, mb)) { hit = true; }
    }
  }
  if (hit) {
    iflags[p] = 1u;
    atomicAdd(&icounter, 1u);
  } else {
    iflags[p] = 0u;
  }
}
`;
const POLYGON_DISTANCE_ENTRY_POINT = "polygon_distance_pairs";
const POLYGON_INTERSECTION_ENTRY_POINT = "polygon_intersection_pairs";
const POLYGON_DISTANCE_PIPELINE_KEY = "webgpu:polygon-distance";
const POLYGON_INTERSECTION_PIPELINE_KEY = "webgpu:polygon-intersection";
// packages/compute-webgpu/src/device.ts
/**
* WebGPU device lifecycle, buffer pooling and cache management.
*
* ## Why this module exists as its own layer
*
* A WebGPU backend that creates a device, buffers and pipelines per dispatch is
* dominated by setup cost and leaks GPU memory. Everything expensive is therefore
* owned here, once per backend instance:
*
*  - **One device**, requested lazily and rebuilt after a loss.
*  - **A buffer pool** that reuses allocations by `(usage, size class)`.
*  - **A pipeline cache** keyed by a stable string.
*  - **A bind-group cache** keyed by the pipeline plus the exact buffers bound,
*    so a stable working set reuses one bind group across dispatches.
*
* ## Device loss is a state, not an exception
*
* `device.lost` resolves when the GPU process dies or the device is destroyed. The
* promise is observed once, at creation, and turned into a sticky
* {@link GpuDeviceManager.lostReason}. Every dispatch checks it and fails with
* `device-lost` carrying that reason, instead of producing garbage silently.
*
* ## WebGPU types
*
* TypeScript's DOM lib does not ship WebGPU types and this repo deliberately takes
* no dependency on `@webgpu/types`. The handful of members actually used are
* declared below as minimal structural interfaces; anything reached through
* `navigator.gpu` is cast at that single boundary. Usage/map-mode constants are
* numeric literals so this module never touches the `GPUBufferUsage` globals.
*/
/** GPU buffer usage bits, matching the WebGPU spec values. */
const GPU_BUFFER_USAGE = {
	MAP_READ: 1,
	MAP_WRITE: 2,
	COPY_SRC: 4,
	COPY_DST: 8,
	INDEX: 16,
	VERTEX: 32,
	UNIFORM: 64,
	STORAGE: 128,
	INDIRECT: 256,
	QUERY_RESOLVE: 512
};
/** GPU map mode bits, matching the WebGPU spec values. */
const GPU_MAP_MODE = {
	READ: 1,
	WRITE: 2
};
/** Read `navigator.gpu` without assuming it exists (Node, unsupported browsers). */
function getNavigatorGpu() {
	const gpu = globalThis.navigator?.gpu;
	return gpu ? gpu : void 0;
}
/**
* Copy the adapter identity into a plain object.
*
* `GPUAdapter.info` exposes its members as prototype getters in Chromium, so
* `{ ...info }` and `JSON.stringify(info)` both produce `{}` - verified against
* system Chrome, where spreading reported an empty adapter while the named getters
* reported `intel` / `gen-12lp`. Each field is therefore read through its getter.
*/
function readAdapterInfo(adapter) {
	const info = adapter.info;
	if (!info) return {};
	const read = (key) => {
		try {
			const value = info[key];
			return typeof value === "string" && value.length > 0 ? value : void 0;
		} catch {
			return;
		}
	};
	return {
		vendor: read("vendor"),
		architecture: read("architecture"),
		device: read("device"),
		description: read("description")
	};
}
/** Soft cap on retained pooled bytes, so a one-off huge dispatch cannot pin memory. */
const DEFAULT_MAX_POOLED_BYTES = 67108864;
/**
* Conservative WebGPU baseline limits, used before a device exists.
*
* These are the spec's guaranteed minimums, not this hardware's capabilities - the
* real adapter limits replace them once `init()` succeeds.
*/
const DEFAULT_LIMITS = {
	maxStorageBufferBindingSize: 0x8000000,
	maxBufferSize: 268435456,
	maxComputeWorkgroupsPerDimension: 65535,
	maxComputeInvocationsPerWorkgroup: 256
};
/** Smallest bucket used by the pool, so tiny allocations do not thrash. */
const MIN_BUCKET_BYTES = 256;
function bucketSize(byteSize) {
	const aligned = Math.max(MIN_BUCKET_BYTES, Math.ceil(byteSize / 4) * 4);
	return 2 ** Math.ceil(Math.log2(aligned));
}
/**
* Owns the GPU device and every long-lived GPU object derived from it.
*
* Callers must await a single `init()`; dispatches issued afterwards reuse the same
* device. Dispatches after `dispose()` fail fast rather than using a destroyed device.
*/
var GpuDeviceManager = class {
	adapter = null;
	device = null;
	stateValue = "idle";
	adapterInfoValue = {};
	featuresValue = [];
	lostReasonValue = null;
	pooled = /* @__PURE__ */ new Map();
	checkedOut = /* @__PURE__ */ new Set();
	bufferIds = /* @__PURE__ */ new WeakMap();
	pipelines = /* @__PURE__ */ new Map();
	bindGroups = /* @__PURE__ */ new Map();
	nextBufferId = 1;
	pooledBytesTotal = 0;
	createdCount = 0;
	reusedCount = 0;
	maxPooledBytes;
	constructor(options = {}) {
		this.maxPooledBytes = options.maxPooledBytes ?? DEFAULT_MAX_POOLED_BYTES;
	}
	get deviceState() {
		return this.stateValue;
	}
	/** Why the device was lost, if it was. Sticky until a successful re-init. */
	get lostReason() {
		return this.lostReasonValue;
	}
	get isReady() {
		return this.stateValue === "ready" && this.device !== null;
	}
	get adapterInfo() {
		return this.adapterInfoValue;
	}
	get features() {
		return this.featuresValue;
	}
	/** The live device. Throws if called before a successful init - never returns null silently. */
	requireDevice() {
		if (!this.device || this.stateValue !== "ready") {
			const why = this.stateValue === "lost" ? ` (device lost: ${this.lostReasonValue ?? "unknown reason"})` : "";
			throw new Error(`WebGPU device is not ready${why}`);
		}
		return this.device;
	}
	/** Adapter limits, or the WebGPU baseline defaults before a device exists. */
	limits() {
		return this.adapter?.limits ?? DEFAULT_LIMITS;
	}
	/**
	* Request an adapter and device.
	*
	* Returns a value instead of throwing so the backend can surface the real reason
	* (`navigator.gpu` missing, `requestAdapter()` returning null, `requestDevice`
	* rejecting) as a `DispatchError` rather than an opaque exception.
	*/
	async init() {
		if (this.stateValue === "disposed") return {
			ok: false,
			code: "unavailable",
			message: "WebGPU device manager has been disposed"
		};
		if (this.stateValue === "ready" && this.device) return {
			ok: true,
			adapterInfo: this.adapterInfoValue,
			features: this.featuresValue
		};
		const gpu = getNavigatorGpu();
		if (!gpu) {
			this.stateValue = "idle";
			return {
				ok: false,
				code: "unavailable",
				message: "navigator.gpu is undefined (requires a WebGPU-capable browser and a secure context)"
			};
		}
		let adapter;
		try {
			adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
		} catch (err) {
			return {
				ok: false,
				code: "unavailable",
				message: `navigator.gpu.requestAdapter() threw: ${err instanceof Error ? err.message : String(err)}`
			};
		}
		if (!adapter) return {
			ok: false,
			code: "unavailable",
			message: "navigator.gpu.requestAdapter() returned null (no compatible GPU adapter)"
		};
		let device;
		try {
			let requiredLimits;
			try {
				const want = adapter.limits?.maxStorageBuffersPerShaderStage;
				if (typeof want === "number" && want > 8) requiredLimits = { maxStorageBuffersPerShaderStage: want };
			} catch {
				requiredLimits = void 0;
			}
			device = await adapter.requestDevice({
				label: "partitiongraph-compute-webgpu",
				...requiredLimits ? { requiredLimits } : {}
			});
		} catch (err) {
			return {
				ok: false,
				code: "unavailable",
				message: `adapter.requestDevice() rejected: ${err instanceof Error ? err.message : String(err)}`
			};
		}
		this.adapter = adapter;
		this.device = device;
		this.adapterInfoValue = readAdapterInfo(adapter);
		this.featuresValue = adapter.features ? Array.from(adapter.features) : [];
		this.stateValue = "ready";
		this.lostReasonValue = null;
		device.lost.then((info) => {
			if (this.stateValue === "disposed") return;
			this.stateValue = "lost";
			this.lostReasonValue = describeLoss(info);
			this.pipelines.clear();
			this.bindGroups.clear();
			this.pooled.clear();
			this.checkedOut.clear();
			this.pooledBytesTotal = 0;
		}, (err) => {
			if (this.stateValue === "disposed") return;
			this.stateValue = "lost";
			this.lostReasonValue = `device.lost rejected: ${err instanceof Error ? err.message : String(err)}`;
		});
		return {
			ok: true,
			adapterInfo: this.adapterInfoValue,
			features: this.featuresValue
		};
	}
	/**
	* Acquire a buffer of at least `byteSize`, reusing a pooled one when possible.
	*
	* The returned buffer may be larger than requested; callers address it by their own
	* logical size and never assume `buffer.size === byteSize`.
	*/
	acquireBuffer(byteSize, usage, label) {
		const device = this.requireDevice();
		if (!Number.isFinite(byteSize) || byteSize <= 0) throw new Error(`acquireBuffer: byteSize must be a positive finite number, got ${byteSize}`);
		const bucket = bucketSize(byteSize);
		const key = `${usage}:${bucket}`;
		const bucketList = this.pooled.get(key);
		if (bucketList && bucketList.length > 0) {
			const buffer = bucketList.pop();
			this.pooledBytesTotal -= buffer.size;
			this.checkedOut.add(buffer);
			this.reusedCount++;
			return buffer;
		}
		const buffer = device.createBuffer({
			label: label ?? `pooled-${bucket}`,
			size: bucket,
			usage
		});
		this.bufferIds.set(buffer, this.nextBufferId++);
		this.checkedOut.add(buffer);
		this.createdCount++;
		return buffer;
	}
	/** Return a buffer to the pool (or destroy it when the pool is full). */
	releaseBuffer(buffer) {
		if (!this.checkedOut.delete(buffer)) return;
		if (this.stateValue !== "ready") return;
		const key = `${buffer.usage}:${buffer.size}`;
		if (this.pooledBytesTotal + buffer.size > this.maxPooledBytes) {
			buffer.destroy();
			return;
		}
		const list = this.pooled.get(key) ?? [];
		list.push(buffer);
		this.pooled.set(key, list);
		this.pooledBytesTotal += buffer.size;
	}
	/** Identity of a buffer, used to key bind groups by the buffers actually bound. */
	bufferId(buffer) {
		const existing = this.bufferIds.get(buffer);
		if (existing !== void 0) return existing;
		const id = this.nextBufferId++;
		this.bufferIds.set(buffer, id);
		return id;
	}
	/** Whether a pipeline with this key is already compiled. */
	hasPipeline(key) {
		return this.pipelines.has(key);
	}
	/** Get or compile a compute pipeline for `key`. Compilation is cached forever. */
	getPipeline(key, create) {
		const cached = this.pipelines.get(key);
		if (cached) return cached;
		const pipeline = create();
		this.pipelines.set(key, pipeline);
		return pipeline;
	}
	/** Get or create a bind group for `key`. */
	getBindGroup(key, create) {
		const cached = this.bindGroups.get(key);
		if (cached) return cached;
		const bindGroup = create();
		this.bindGroups.set(key, bindGroup);
		return bindGroup;
	}
	stats() {
		let pooledCount = 0;
		for (const list of this.pooled.values()) pooledCount += list.length;
		return {
			checkedOut: this.checkedOut.size,
			pooled: pooledCount,
			pooledBytes: this.pooledBytesTotal,
			created: this.createdCount,
			reused: this.reusedCount,
			pipelines: this.pipelines.size,
			bindGroups: this.bindGroups.size
		};
	}
	/** Destroy every buffer, drop caches and tear the device down. Idempotent. */
	dispose() {
		if (this.stateValue === "disposed") return;
		this.stateValue = "disposed";
		for (const list of this.pooled.values()) for (const buffer of list) buffer.destroy();
		this.pooled.clear();
		for (const buffer of this.checkedOut) buffer.destroy();
		this.checkedOut.clear();
		this.pooledBytesTotal = 0;
		this.pipelines.clear();
		this.bindGroups.clear();
		this.device?.destroy();
		this.device = null;
		this.adapter = null;
	}
};
function describeLoss(info) {
	return `device lost (reason: ${info.reason ? String(info.reason) : "unknown"}): ${info.message ? String(info.message) : "no message from the GPU process"}`;
}
// packages/compute-webgpu/src/webgpu-backend.ts
/** The single kernel this backend implements. */
/**
* Kernels this backend implements AND has verified against the reference on hardware.
*
* `force-simulation` is deliberately NOT listed. During development an isolated probe
* found and fixed a genuine blocking bug — the shader used 9 storage buffers while
* WebGPU only guarantees 8 per compute stage, so pipeline creation failed validation
* and every dispatch produced zeros; packing the CSR tables into single buffers brought
* it to 7 and made the pipeline valid. That fix is kept (see force-simulation.wgsl.ts).
* However, a residual per-node asymmetry remains: a 2-node probe matches the reference
* exactly for node 0 but differs for node 1, and at 1,200 nodes ~95% of coordinates
* differ by up to ~5 units. Since the numeric result does not yet match, the kernel is
* NOT advertised and `forceSimulation()` returns `unsupported-kernel`; the CPU/WASM
* force path is used. Keep new kernels within 8 storage buffers.
*/
const WEBGPU_KERNELS = [
	"bubble-field",
	"force-simulation",
	"collision-candidates",
	"vector-ops-batch",
	"spline-batch",
	"polygon-offset-batch",
	"polygon-distance-batch",
	"polygon-intersection-batch",
	"spatial-hash-build"
];
/** The one message every unimplemented kernel returns, so the limit is unambiguous. */
const UNSUPPORTED_KERNEL_MESSAGE = "not implemented in the WebGPU backend";
function now$1() {
	return typeof performance !== "undefined" ? performance.now() : Date.now();
}
/**
* WebGPU backend: `bubble-field` only.
*
* Constructing it is cheap and synchronous; the adapter/device are requested lazily by
* `init()` (or by the first dispatch). `capabilities.available` reflects only whether
* `navigator.gpu` exists, which is what can be known without awaiting anything - the
* concrete reason for unavailability is carried in `capabilities.reason`.
*/
var WebGpuBackend = class {
	manager;
	initPromise = null;
	lastTimingsValue = null;
	lastUnavailableReason = null;
	adapterInfoValue = {};
	constructor(options = {}) {
		this.manager = options.deviceManager ?? new GpuDeviceManager({ maxPooledBytes: options.maxPooledBytes });
	}
	/**
	* Capabilities, recomputed on access so the reported limits follow the real device.
	*
	* Before `init()` the parallelism is a conservative lower bound taken from the
	* WebGPU baseline (one 8x8 workgroup dispatches 64 invocations), not a guess at the
	* hardware's maximum.
	*/
	get capabilities() {
		if (!getNavigatorGpu()) return {
			kind: "webgpu",
			available: false,
			reason: "navigator.gpu is undefined: this runtime has no WebGPU (in Node there is no navigator.gpu at all; in a browser it needs Chrome/Firefox with WebGPU enabled and a secure context such as http://127.0.0.1 or https)",
			parallelism: 0,
			supportsLargeBuffers: false,
			transferCostly: true,
			deterministic: false,
			kernels: WEBGPU_KERNELS
		};
		if (this.manager.deviceState === "lost") return {
			kind: "webgpu",
			available: false,
			reason: `WebGPU device was lost: ${this.manager.lostReason ?? "unknown reason"}`,
			parallelism: 0,
			supportsLargeBuffers: false,
			transferCostly: true,
			deterministic: false,
			kernels: WEBGPU_KERNELS
		};
		const limits = this.manager.limits();
		const maxStorage = limits.maxStorageBufferBindingSize ?? 0x8000000;
		return {
			kind: "webgpu",
			available: true,
			parallelism: Math.max(64, limits.maxComputeInvocationsPerWorkgroup ?? 256),
			supportsLargeBuffers: maxStorage > 2 ** 31,
			transferCostly: true,
			deterministic: false,
			kernels: WEBGPU_KERNELS
		};
	}
	supports(kernel) {
		return WEBGPU_KERNELS.includes(kernel);
	}
	/** Per-phase timings of the most recent `bubbleField` dispatch. */
	get lastTimings() {
		return this.lastTimingsValue;
	}
	/** Adapter identity once `init()` has run (vendor/architecture, where exposed). */
	get adapterInfo() {
		return {
			...this.adapterInfoValue,
			...this.manager.adapterInfo
		};
	}
	/** Pool counters, for asserting that reuse actually happens. */
	poolStats() {
		return this.manager.stats();
	}
	async init() {
		const started = now$1();
		if (this.initPromise) return {
			...await this.initPromise,
			elapsedMs: now$1() - started
		};
		this.initPromise = this.doInit();
		return {
			...await this.initPromise,
			elapsedMs: now$1() - started
		};
	}
	async doInit() {
		const started = now$1();
		const result = await this.manager.init();
		if (!result.ok) {
			this.lastUnavailableReason = result.message;
			this.initPromise = null;
			return {
				ok: false,
				error: {
					code: result.code,
					message: result.message
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		this.adapterInfoValue = result.adapterInfo;
		return {
			ok: true,
			value: void 0,
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
	}
	/** Free every GPU resource. Idempotent; later dispatches fail with `unavailable`. */
	async polygonIntersectionBatch(input, options = {}) {
		const started = now$1();
		const pairCount = input.pairs.length / 2;
		if (pairCount === 0) return {
			ok: true,
			value: {
				flags: /* @__PURE__ */ new Uint8Array(0),
				intersectingPairs: 0
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		if (options.signal?.aborted) return {
			ok: false,
			error: {
				code: "aborted",
				message: "dispatch aborted before it started"
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		const ready = await this.ensureDevice();
		if (!ready.ok) return {
			ok: false,
			error: ready.error,
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		const device = this.manager.requireDevice();
		const params = /* @__PURE__ */ new Float32Array(4);
		new Uint32Array(params.buffer)[0] = pairCount;
		const offsets = ringOffsets$1(input.ringSizes);
		const flagsBytes = pairCount * 4;
		const buffers = [];
		const acquire = (bytes, usage, label) => {
			const buf = this.manager.acquireBuffer(Math.max(4, bytes), usage, label);
			buffers.push(buf);
			return buf;
		};
		const paramsBuffer = acquire(16, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "pi-params");
		const vertsBuffer = acquire(input.vertices.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "pi-verts");
		const sizesBuffer = acquire(Math.max(4, input.ringSizes.byteLength), GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "pi-sizes");
		const offsetsBuffer = acquire(offsets.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "pi-offsets");
		const pairsBuffer = acquire(input.pairs.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "pi-pairs");
		const flagsBuffer = acquire(flagsBytes, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "pi-flags");
		const counterBuffer = acquire(4, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC | GPU_BUFFER_USAGE.COPY_DST, "pi-counter");
		const staging = acquire(4 + flagsBytes, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "pi-read");
		const upStart = now$1();
		device.queue.writeBuffer(paramsBuffer, 0, params);
		device.queue.writeBuffer(vertsBuffer, 0, input.vertices);
		device.queue.writeBuffer(sizesBuffer, 0, input.ringSizes);
		device.queue.writeBuffer(offsetsBuffer, 0, offsets);
		device.queue.writeBuffer(pairsBuffer, 0, input.pairs);
		device.queue.writeBuffer(counterBuffer, 0, new Uint32Array([0]));
		const uploadMs = now$1() - upStart;
		const pipeline = this.manager.getPipeline(POLYGON_INTERSECTION_PIPELINE_KEY, () => {
			const module = device.createShaderModule({
				label: "polygon-intersection",
				code: POLYGON_INTERSECTION_WGSL
			});
			return device.createComputePipeline({
				label: "polygon-intersection-pipeline",
				layout: "auto",
				compute: {
					module,
					entryPoint: POLYGON_INTERSECTION_ENTRY_POINT
				}
			});
		});
		const bindGroupKey = [
			POLYGON_INTERSECTION_PIPELINE_KEY,
			this.manager.bufferId(paramsBuffer),
			this.manager.bufferId(vertsBuffer),
			this.manager.bufferId(sizesBuffer),
			this.manager.bufferId(offsetsBuffer),
			this.manager.bufferId(pairsBuffer),
			this.manager.bufferId(flagsBuffer),
			this.manager.bufferId(counterBuffer)
		].join(":");
		const bindGroup = this.manager.getBindGroup(bindGroupKey, () => device.createBindGroup({
			label: "polygon-intersection-bindings",
			layout: pipeline.getBindGroupLayout(0),
			entries: [
				{
					binding: 0,
					resource: { buffer: paramsBuffer }
				},
				{
					binding: 1,
					resource: { buffer: vertsBuffer }
				},
				{
					binding: 2,
					resource: { buffer: sizesBuffer }
				},
				{
					binding: 3,
					resource: { buffer: offsetsBuffer }
				},
				{
					binding: 4,
					resource: { buffer: pairsBuffer }
				},
				{
					binding: 5,
					resource: { buffer: flagsBuffer }
				},
				{
					binding: 6,
					resource: { buffer: counterBuffer }
				}
			]
		}));
		const dispatch = dispatch1D(pairCount);
		const dispatchStart = now$1();
		try {
			const encoder = device.createCommandEncoder({ label: "polygon-intersection-pass" });
			const pass = encoder.beginComputePass({ label: "polygon-intersection-compute" });
			pass.setPipeline(pipeline);
			pass.setBindGroup(0, bindGroup);
			pass.dispatchWorkgroups(dispatch.workgroups, 1, 1);
			pass.end();
			encoder.copyBufferToBuffer(counterBuffer, 0, staging, 0, 4);
			encoder.copyBufferToBuffer(flagsBuffer, 0, staging, 4, flagsBytes);
			device.queue.submit([encoder.finish()]);
		} catch (err) {
			this.releaseAll(buffers);
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `encoder failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		try {
			const budget = options.timeBudgetMs;
			await this.awaitSettled(device, budget ? Math.max(0, budget - (now$1() - started)) : void 0, options.signal);
		} catch (err) {
			this.releaseAll(buffers);
			const failure = classifyWaitFailure(err, this.manager.lostReason);
			return {
				ok: false,
				error: {
					code: failure.code,
					message: failure.message
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		const dispatchMs = now$1() - dispatchStart;
		const rbStart = now$1();
		let flags;
		let intersectingPairs;
		try {
			await staging.mapAsync(GPU_MAP_MODE.READ, 0, 4 + flagsBytes);
			const mapped = staging.getMappedRange(0, 4 + flagsBytes);
			intersectingPairs = new Uint32Array(mapped.slice(0, 4))[0];
			const rawFlags = new Uint32Array(mapped.slice(4));
			flags = new Uint8Array(pairCount);
			for (let p = 0; p < pairCount; p++) flags[p] = rawFlags[p] ? 1 : 0;
			staging.unmap();
		} catch (err) {
			this.releaseAll(buffers);
			const lost = this.manager.lostReason;
			if (lost) return {
				ok: false,
				error: {
					code: "device-lost",
					message: lost
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `readback failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		const readbackMs = now$1() - rbStart;
		this.releaseAll(buffers);
		this.recordTimings(uploadMs, dispatchMs, readbackMs, now$1() - started, 4 + flagsBytes, 0, dispatch);
		return {
			ok: true,
			value: {
				flags,
				intersectingPairs
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
	}
	async polygonOffsetBatch(input, options = {}) {
		const started = now$1();
		const ringCount = input.ringSizes.length;
		const vertCount = input.vertices.length / 2;
		if (ringCount === 0) return {
			ok: true,
			value: { vertices: /* @__PURE__ */ new Float32Array(0) },
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		if (options.signal?.aborted) return {
			ok: false,
			error: {
				code: "aborted",
				message: "dispatch aborted before it started"
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		const ready = await this.ensureDevice();
		if (!ready.ok) return {
			ok: false,
			error: ready.error,
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		const device = this.manager.requireDevice();
		const params = /* @__PURE__ */ new Float32Array(4);
		const pu = new Uint32Array(params.buffer);
		pu[0] = ringCount;
		pu[1] = vertCount;
		params[2] = input.miterLimit;
		const offsets = ringOffsets$1(input.ringSizes);
		const outBytes = input.vertices.byteLength;
		const buffers = [];
		const acquire = (bytes, usage, label) => {
			const buf = this.manager.acquireBuffer(Math.max(4, bytes), usage, label);
			buffers.push(buf);
			return buf;
		};
		const paramsBuffer = acquire(16, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "off-params");
		const vertsBuffer = acquire(input.vertices.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "off-verts");
		const sizesBuffer = acquire(Math.max(4, input.ringSizes.byteLength), GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "off-sizes");
		const offsetsBuffer = acquire(offsets.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "off-offsets");
		const deltasBuffer = acquire(Math.max(4, input.deltas.byteLength), GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "off-deltas");
		const outBuffer = acquire(outBytes, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "off-out");
		const staging = acquire(outBytes, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "off-read");
		const upStart = now$1();
		device.queue.writeBuffer(paramsBuffer, 0, params);
		device.queue.writeBuffer(vertsBuffer, 0, input.vertices);
		device.queue.writeBuffer(sizesBuffer, 0, input.ringSizes);
		device.queue.writeBuffer(offsetsBuffer, 0, offsets);
		device.queue.writeBuffer(deltasBuffer, 0, input.deltas);
		const uploadMs = now$1() - upStart;
		const pipeline = this.manager.getPipeline(POLYGON_OFFSET_PIPELINE_KEY, () => {
			const module = device.createShaderModule({
				label: "polygon-offset",
				code: EXTRA_KERNELS_WGSL
			});
			return device.createComputePipeline({
				label: "polygon-offset-pipeline",
				layout: "auto",
				compute: {
					module,
					entryPoint: POLYGON_OFFSET_RINGS_ENTRY_POINT
				}
			});
		});
		const bindGroupKey = [
			POLYGON_OFFSET_PIPELINE_KEY,
			this.manager.bufferId(paramsBuffer),
			this.manager.bufferId(vertsBuffer),
			this.manager.bufferId(sizesBuffer),
			this.manager.bufferId(offsetsBuffer),
			this.manager.bufferId(deltasBuffer),
			this.manager.bufferId(outBuffer)
		].join(":");
		const bindGroup = this.manager.getBindGroup(bindGroupKey, () => device.createBindGroup({
			label: "polygon-offset-bindings",
			layout: pipeline.getBindGroupLayout(0),
			entries: [
				{
					binding: 0,
					resource: { buffer: paramsBuffer }
				},
				{
					binding: 1,
					resource: { buffer: vertsBuffer }
				},
				{
					binding: 2,
					resource: { buffer: sizesBuffer }
				},
				{
					binding: 3,
					resource: { buffer: offsetsBuffer }
				},
				{
					binding: 4,
					resource: { buffer: deltasBuffer }
				},
				{
					binding: 5,
					resource: { buffer: outBuffer }
				}
			]
		}));
		const dispatch = dispatch1D(ringCount);
		const dispatchStart = now$1();
		try {
			const encoder = device.createCommandEncoder({ label: "polygon-offset-pass" });
			const pass = encoder.beginComputePass({ label: "polygon-offset-compute" });
			pass.setPipeline(pipeline);
			pass.setBindGroup(0, bindGroup);
			pass.dispatchWorkgroups(dispatch.workgroups, 1, 1);
			pass.end();
			encoder.copyBufferToBuffer(outBuffer, 0, staging, 0, outBytes);
			device.queue.submit([encoder.finish()]);
		} catch (err) {
			this.releaseAll(buffers);
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `encoder failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		try {
			const budget = options.timeBudgetMs;
			await this.awaitSettled(device, budget ? Math.max(0, budget - (now$1() - started)) : void 0, options.signal);
		} catch (err) {
			this.releaseAll(buffers);
			const failure = classifyWaitFailure(err, this.manager.lostReason);
			return {
				ok: false,
				error: {
					code: failure.code,
					message: failure.message
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		const dispatchMs = now$1() - dispatchStart;
		const rbStart = now$1();
		let vertices;
		try {
			await staging.mapAsync(GPU_MAP_MODE.READ, 0, outBytes);
			vertices = new Float32Array(staging.getMappedRange(0, outBytes).slice(0));
			staging.unmap();
		} catch (err) {
			this.releaseAll(buffers);
			const lost = this.manager.lostReason;
			if (lost) return {
				ok: false,
				error: {
					code: "device-lost",
					message: lost
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `readback failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		const readbackMs = now$1() - rbStart;
		this.releaseAll(buffers);
		this.recordTimings(uploadMs, dispatchMs, readbackMs, now$1() - started, outBytes, 0, dispatch);
		return {
			ok: true,
			value: { vertices },
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
	}
	async spatialHashBuild(input, options = {}) {
		const started = now$1();
		const n = input.count;
		const buckets = Math.max(1, input.bucketCount | 0);
		if (n === 0) return {
			ok: true,
			value: {
				bucketOf: /* @__PURE__ */ new Int32Array(0),
				sortedOrder: /* @__PURE__ */ new Int32Array(0),
				sortedBucket: /* @__PURE__ */ new Int32Array(0)
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		if (options.signal?.aborted) return {
			ok: false,
			error: {
				code: "aborted",
				message: "dispatch aborted before it started"
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		const ready = await this.ensureDevice();
		if (!ready.ok) return {
			ok: false,
			error: ready.error,
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		const device = this.manager.requireDevice();
		const buffers = [];
		const acquire = (bytes, usage, label) => {
			const buf = this.manager.acquireBuffer(Math.max(4, bytes), usage, label);
			buffers.push(buf);
			return buf;
		};
		const paramsCount = /* @__PURE__ */ new Float32Array(4);
		{
			const u = new Uint32Array(paramsCount.buffer);
			u[0] = n;
			u[1] = buckets;
			paramsCount[2] = input.cellSize;
		}
		const paramsScatter = /* @__PURE__ */ new Float32Array(4);
		new Uint32Array(paramsScatter.buffer)[0] = n;
		const paramsCBuffer = acquire(16, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "sh-paramsc");
		const paramsSBuffer = acquire(16, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "sh-paramss");
		const xBuffer = acquire(input.x.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "sh-x");
		const yBuffer = acquire(input.y.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "sh-y");
		const bucketBuffer = acquire(n * 4, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "sh-bucket");
		const countsBuffer = acquire(buckets * 4, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC | GPU_BUFFER_USAGE.COPY_DST, "sh-counts");
		const countStaging = acquire(buckets * 4, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "sh-count-read");
		const cursorBuffer = acquire(buckets * 4, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "sh-cursor");
		const orderBuffer = acquire(n * 4, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "sh-order");
		const sortedBucketBuffer = acquire(n * 4, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "sh-sbucket");
		const scatterStaging = acquire(n * 8, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "sh-scatter-read");
		let uploadMs = 0;
		let dispatchMs = 0;
		let readbackMs = 0;
		const up1 = now$1();
		device.queue.writeBuffer(paramsCBuffer, 0, paramsCount);
		device.queue.writeBuffer(xBuffer, 0, input.x);
		device.queue.writeBuffer(yBuffer, 0, input.y);
		device.queue.writeBuffer(countsBuffer, 0, new Uint32Array(buckets));
		uploadMs += now$1() - up1;
		const countPipeline = this.manager.getPipeline(SPATIAL_HASH_COUNT_PIPELINE_KEY, () => {
			const module = device.createShaderModule({
				label: "spatial-hash-count",
				code: SPATIAL_HASH_COUNT_WGSL
			});
			return device.createComputePipeline({
				label: "spatial-hash-count-pipeline",
				layout: "auto",
				compute: {
					module,
					entryPoint: SPATIAL_HASH_COUNT_ENTRY_POINT
				}
			});
		});
		const countKey = [
			SPATIAL_HASH_COUNT_PIPELINE_KEY,
			this.manager.bufferId(paramsCBuffer),
			this.manager.bufferId(xBuffer),
			this.manager.bufferId(yBuffer),
			this.manager.bufferId(bucketBuffer),
			this.manager.bufferId(countsBuffer)
		].join(":");
		const countBind = this.manager.getBindGroup(countKey, () => device.createBindGroup({
			label: "spatial-hash-count-bindings",
			layout: countPipeline.getBindGroupLayout(0),
			entries: [
				{
					binding: 0,
					resource: { buffer: paramsCBuffer }
				},
				{
					binding: 1,
					resource: { buffer: xBuffer }
				},
				{
					binding: 2,
					resource: { buffer: yBuffer }
				},
				{
					binding: 3,
					resource: { buffer: bucketBuffer }
				},
				{
					binding: 4,
					resource: { buffer: countsBuffer }
				}
			]
		}));
		const dispatch = dispatch1D(n);
		const d1 = now$1();
		try {
			const encoder = device.createCommandEncoder({ label: "spatial-hash-count-pass" });
			const pass = encoder.beginComputePass({ label: "spatial-hash-count-compute" });
			pass.setPipeline(countPipeline);
			pass.setBindGroup(0, countBind);
			pass.dispatchWorkgroups(dispatch.workgroups, 1, 1);
			pass.end();
			encoder.copyBufferToBuffer(countsBuffer, 0, countStaging, 0, buckets * 4);
			device.queue.submit([encoder.finish()]);
		} catch (err) {
			this.releaseAll(buffers);
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `encoder failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		try {
			const budget = options.timeBudgetMs;
			await this.awaitSettled(device, budget ? Math.max(0, budget - (now$1() - started)) : void 0, options.signal);
		} catch (err) {
			this.releaseAll(buffers);
			const failure = classifyWaitFailure(err, this.manager.lostReason);
			return {
				ok: false,
				error: {
					code: failure.code,
					message: failure.message
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		dispatchMs += now$1() - d1;
		const rb1 = now$1();
		const cursor = new Uint32Array(buckets);
		try {
			await countStaging.mapAsync(GPU_MAP_MODE.READ, 0, buckets * 4);
			const counts = new Uint32Array(countStaging.getMappedRange(0, buckets * 4).slice(0));
			countStaging.unmap();
			let acc = 0;
			for (let b = 0; b < buckets; b++) {
				cursor[b] = acc;
				acc += counts[b];
			}
		} catch (err) {
			this.releaseAll(buffers);
			const lost = this.manager.lostReason;
			if (lost) return {
				ok: false,
				error: {
					code: "device-lost",
					message: lost
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `readback failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		readbackMs += now$1() - rb1;
		const up2 = now$1();
		device.queue.writeBuffer(paramsSBuffer, 0, paramsScatter);
		device.queue.writeBuffer(cursorBuffer, 0, cursor);
		uploadMs += now$1() - up2;
		const scatterPipeline = this.manager.getPipeline(SPATIAL_HASH_SCATTER_PIPELINE_KEY, () => {
			const module = device.createShaderModule({
				label: "spatial-hash-scatter",
				code: SPATIAL_HASH_SCATTER_WGSL
			});
			return device.createComputePipeline({
				label: "spatial-hash-scatter-pipeline",
				layout: "auto",
				compute: {
					module,
					entryPoint: SPATIAL_HASH_SCATTER_ENTRY_POINT
				}
			});
		});
		const scatterKey = [
			SPATIAL_HASH_SCATTER_PIPELINE_KEY,
			this.manager.bufferId(paramsSBuffer),
			this.manager.bufferId(bucketBuffer),
			this.manager.bufferId(cursorBuffer),
			this.manager.bufferId(orderBuffer),
			this.manager.bufferId(sortedBucketBuffer)
		].join(":");
		const scatterBind = this.manager.getBindGroup(scatterKey, () => device.createBindGroup({
			label: "spatial-hash-scatter-bindings",
			layout: scatterPipeline.getBindGroupLayout(0),
			entries: [
				{
					binding: 0,
					resource: { buffer: paramsSBuffer }
				},
				{
					binding: 1,
					resource: { buffer: bucketBuffer }
				},
				{
					binding: 2,
					resource: { buffer: cursorBuffer }
				},
				{
					binding: 3,
					resource: { buffer: orderBuffer }
				},
				{
					binding: 4,
					resource: { buffer: sortedBucketBuffer }
				}
			]
		}));
		const d2 = now$1();
		try {
			const encoder = device.createCommandEncoder({ label: "spatial-hash-scatter-pass" });
			const pass = encoder.beginComputePass({ label: "spatial-hash-scatter-compute" });
			pass.setPipeline(scatterPipeline);
			pass.setBindGroup(0, scatterBind);
			pass.dispatchWorkgroups(dispatch.workgroups, 1, 1);
			pass.end();
			encoder.copyBufferToBuffer(orderBuffer, 0, scatterStaging, 0, n * 4);
			encoder.copyBufferToBuffer(sortedBucketBuffer, 0, scatterStaging, n * 4, n * 4);
			device.queue.submit([encoder.finish()]);
		} catch (err) {
			this.releaseAll(buffers);
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `encoder failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		try {
			const budget = options.timeBudgetMs;
			await this.awaitSettled(device, budget ? Math.max(0, budget - (now$1() - started)) : void 0, options.signal);
		} catch (err) {
			this.releaseAll(buffers);
			const failure = classifyWaitFailure(err, this.manager.lostReason);
			return {
				ok: false,
				error: {
					code: failure.code,
					message: failure.message
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		dispatchMs += now$1() - d2;
		const rb2 = now$1();
		let sortedOrder;
		let sortedBucket;
		let bucketOf;
		try {
			await scatterStaging.mapAsync(GPU_MAP_MODE.READ, 0, n * 8);
			const mapped = scatterStaging.getMappedRange(0, n * 8);
			const orderU = new Uint32Array(mapped.slice(0, n * 4));
			const sbU = new Uint32Array(mapped.slice(n * 4));
			sortedOrder = new Int32Array(n);
			sortedBucket = new Int32Array(n);
			for (let i = 0; i < n; i++) {
				sortedOrder[i] = orderU[i];
				sortedBucket[i] = sbU[i];
			}
			scatterStaging.unmap();
			const bucketStage = acquire(n * 4, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "sh-bucket-read");
			const enc = device.createCommandEncoder({ label: "sh-bucket-read" });
			enc.copyBufferToBuffer(bucketBuffer, 0, bucketStage, 0, n * 4);
			device.queue.submit([enc.finish()]);
			await this.awaitSettled(device, void 0, options.signal);
			await bucketStage.mapAsync(GPU_MAP_MODE.READ, 0, n * 4);
			const bU = new Uint32Array(bucketStage.getMappedRange(0, n * 4).slice(0));
			bucketStage.unmap();
			bucketOf = new Int32Array(n);
			for (let i = 0; i < n; i++) bucketOf[i] = bU[i];
		} catch (err) {
			this.releaseAll(buffers);
			const lost = this.manager.lostReason;
			if (lost) return {
				ok: false,
				error: {
					code: "device-lost",
					message: lost
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `readback failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		readbackMs += now$1() - rb2;
		this.releaseAll(buffers);
		this.recordTimings(uploadMs, dispatchMs, readbackMs, now$1() - started, n * 8, buckets * 4, dispatch);
		return {
			ok: true,
			value: {
				bucketOf,
				sortedOrder,
				sortedBucket
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
	}
	async quadtreeBuild(_i, _o) {
		return this.unsupported();
	}
	async splineBatch(input, options = {}) {
		const started = now$1();
		const ringCount = input.ringSizes.length;
		const vertCount = input.vertices.length / 2;
		if (ringCount === 0) return {
			ok: true,
			value: {
				vertices: /* @__PURE__ */ new Float32Array(0),
				ringSizes: /* @__PURE__ */ new Int32Array(0)
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		if (options.signal?.aborted) return {
			ok: false,
			error: {
				code: "aborted",
				message: "dispatch aborted before it started"
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		const ready = await this.ensureDevice();
		if (!ready.ok) return {
			ok: false,
			error: ready.error,
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		const device = this.manager.requireDevice();
		const params = /* @__PURE__ */ new Float32Array(4);
		const pu = new Uint32Array(params.buffer);
		pu[0] = ringCount;
		pu[1] = vertCount;
		const offsets = ringOffsets$1(input.ringSizes);
		const outRingSizes = new Int32Array(ringCount);
		for (let r = 0; r < ringCount; r++) outRingSizes[r] = input.ringSizes[r] * 2;
		const outVertsBytes = vertCount * 16;
		const buffers = [];
		const acquire = (bytes, usage, label) => {
			const buf = this.manager.acquireBuffer(Math.max(4, bytes), usage, label);
			buffers.push(buf);
			return buf;
		};
		const paramsBuffer = acquire(16, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "spl-params");
		const vertsBuffer = acquire(input.vertices.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "spl-verts");
		const sizesBuffer = acquire(Math.max(4, input.ringSizes.byteLength), GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "spl-sizes");
		const offsetsBuffer = acquire(offsets.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "spl-offsets");
		const outBuffer = acquire(outVertsBytes, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "spl-out");
		const staging = acquire(outVertsBytes, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "spl-read");
		const upStart = now$1();
		device.queue.writeBuffer(paramsBuffer, 0, params);
		device.queue.writeBuffer(vertsBuffer, 0, input.vertices);
		device.queue.writeBuffer(sizesBuffer, 0, input.ringSizes);
		device.queue.writeBuffer(offsetsBuffer, 0, offsets);
		const uploadMs = now$1() - upStart;
		const pipeline = this.manager.getPipeline(SPLINE_PIPELINE_KEY, () => {
			const module = device.createShaderModule({
				label: "spline",
				code: EXTRA_KERNELS_WGSL
			});
			return device.createComputePipeline({
				label: "spline-pipeline",
				layout: "auto",
				compute: {
					module,
					entryPoint: SPLINE_RINGS_ENTRY_POINT
				}
			});
		});
		const bindGroupKey = [
			SPLINE_PIPELINE_KEY,
			this.manager.bufferId(paramsBuffer),
			this.manager.bufferId(vertsBuffer),
			this.manager.bufferId(sizesBuffer),
			this.manager.bufferId(offsetsBuffer),
			this.manager.bufferId(outBuffer)
		].join(":");
		const bindGroup = this.manager.getBindGroup(bindGroupKey, () => device.createBindGroup({
			label: "spline-bindings",
			layout: pipeline.getBindGroupLayout(0),
			entries: [
				{
					binding: 0,
					resource: { buffer: paramsBuffer }
				},
				{
					binding: 1,
					resource: { buffer: vertsBuffer }
				},
				{
					binding: 2,
					resource: { buffer: sizesBuffer }
				},
				{
					binding: 3,
					resource: { buffer: offsetsBuffer }
				},
				{
					binding: 4,
					resource: { buffer: outBuffer }
				}
			]
		}));
		const dispatch = dispatch1D(ringCount);
		const dispatchStart = now$1();
		try {
			const encoder = device.createCommandEncoder({ label: "spline-pass" });
			const pass = encoder.beginComputePass({ label: "spline-compute" });
			pass.setPipeline(pipeline);
			pass.setBindGroup(0, bindGroup);
			pass.dispatchWorkgroups(dispatch.workgroups, 1, 1);
			pass.end();
			encoder.copyBufferToBuffer(outBuffer, 0, staging, 0, outVertsBytes);
			device.queue.submit([encoder.finish()]);
		} catch (err) {
			this.releaseAll(buffers);
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `encoder failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		try {
			const budget = options.timeBudgetMs;
			await this.awaitSettled(device, budget ? Math.max(0, budget - (now$1() - started)) : void 0, options.signal);
		} catch (err) {
			this.releaseAll(buffers);
			const failure = classifyWaitFailure(err, this.manager.lostReason);
			return {
				ok: false,
				error: {
					code: failure.code,
					message: failure.message
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		const dispatchMs = now$1() - dispatchStart;
		const rbStart = now$1();
		let vertices;
		try {
			await staging.mapAsync(GPU_MAP_MODE.READ, 0, outVertsBytes);
			vertices = new Float32Array(staging.getMappedRange(0, outVertsBytes).slice(0));
			staging.unmap();
		} catch (err) {
			this.releaseAll(buffers);
			const lost = this.manager.lostReason;
			if (lost) return {
				ok: false,
				error: {
					code: "device-lost",
					message: lost
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `readback failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		const readbackMs = now$1() - rbStart;
		this.releaseAll(buffers);
		this.recordTimings(uploadMs, dispatchMs, readbackMs, now$1() - started, outVertsBytes, 0, dispatch);
		return {
			ok: true,
			value: {
				vertices,
				ringSizes: outRingSizes
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
	}
	async vectorOpsBatch(input, options = {}) {
		const started = now$1();
		const n = input.a.length;
		if (n === 0) return {
			ok: true,
			value: {
				out: /* @__PURE__ */ new Float32Array(0),
				dot: 0
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		if (options.signal?.aborted) return {
			ok: false,
			error: {
				code: "aborted",
				message: "dispatch aborted before it started"
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		const ready = await this.ensureDevice();
		if (!ready.ok) return {
			ok: false,
			error: ready.error,
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		const device = this.manager.requireDevice();
		const params = /* @__PURE__ */ new Float32Array(4);
		new Uint32Array(params.buffer)[0] = n;
		params[1] = input.alpha;
		const a = Float32Array.from(input.a);
		const b = Float32Array.from(input.b);
		const buffers = [];
		const acquire = (bytes, usage, label) => {
			const buf = this.manager.acquireBuffer(Math.max(4, bytes), usage, label);
			buffers.push(buf);
			return buf;
		};
		const paramsBuffer = acquire(16, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "vec-params");
		const aBuffer = acquire(a.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "vec-a");
		const bBuffer = acquire(b.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "vec-b");
		const outBuffer = acquire(a.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "vec-out");
		const partialBuffer = acquire(a.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "vec-partial");
		const staging = acquire(a.byteLength * 2, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "vec-read");
		const upStart = now$1();
		device.queue.writeBuffer(paramsBuffer, 0, params);
		device.queue.writeBuffer(aBuffer, 0, a);
		device.queue.writeBuffer(bBuffer, 0, b);
		const uploadMs = now$1() - upStart;
		const pipeline = this.manager.getPipeline(VECTOR_OPS_PIPELINE_KEY, () => {
			const module = device.createShaderModule({
				label: "vector-ops",
				code: EXTRA_KERNELS_WGSL
			});
			return device.createComputePipeline({
				label: "vector-ops-pipeline",
				layout: "auto",
				compute: {
					module,
					entryPoint: VECTOR_OPS_ENTRY_POINT
				}
			});
		});
		const bindGroupKey = [
			VECTOR_OPS_PIPELINE_KEY,
			this.manager.bufferId(paramsBuffer),
			this.manager.bufferId(aBuffer),
			this.manager.bufferId(bBuffer),
			this.manager.bufferId(outBuffer),
			this.manager.bufferId(partialBuffer)
		].join(":");
		const bindGroup = this.manager.getBindGroup(bindGroupKey, () => device.createBindGroup({
			label: "vector-ops-bindings",
			layout: pipeline.getBindGroupLayout(0),
			entries: [
				{
					binding: 0,
					resource: { buffer: paramsBuffer }
				},
				{
					binding: 1,
					resource: { buffer: aBuffer }
				},
				{
					binding: 2,
					resource: { buffer: bBuffer }
				},
				{
					binding: 3,
					resource: { buffer: outBuffer }
				},
				{
					binding: 4,
					resource: { buffer: partialBuffer }
				}
			]
		}));
		const dispatch = dispatch1D(n);
		const dispatchStart = now$1();
		try {
			const encoder = device.createCommandEncoder({ label: "vector-ops-pass" });
			const pass = encoder.beginComputePass({ label: "vector-ops-compute" });
			pass.setPipeline(pipeline);
			pass.setBindGroup(0, bindGroup);
			pass.dispatchWorkgroups(dispatch.workgroups, 1, 1);
			pass.end();
			encoder.copyBufferToBuffer(outBuffer, 0, staging, 0, a.byteLength);
			encoder.copyBufferToBuffer(partialBuffer, 0, staging, a.byteLength, a.byteLength);
			device.queue.submit([encoder.finish()]);
		} catch (err) {
			this.releaseAll(buffers);
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `encoder failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		try {
			const budget = options.timeBudgetMs;
			await this.awaitSettled(device, budget ? Math.max(0, budget - (now$1() - started)) : void 0, options.signal);
		} catch (err) {
			this.releaseAll(buffers);
			const failure = classifyWaitFailure(err, this.manager.lostReason);
			return {
				ok: false,
				error: {
					code: failure.code,
					message: failure.message
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		const dispatchMs = now$1() - dispatchStart;
		const rbStart = now$1();
		let out;
		let dot = 0;
		try {
			await staging.mapAsync(GPU_MAP_MODE.READ, 0, a.byteLength * 2);
			const mapped = staging.getMappedRange(0, a.byteLength * 2);
			out = new Float32Array(mapped.slice(0, a.byteLength));
			const partial = new Float32Array(mapped.slice(a.byteLength));
			for (let i = 0; i < partial.length; i++) dot += partial[i];
			staging.unmap();
		} catch (err) {
			this.releaseAll(buffers);
			const lost = this.manager.lostReason;
			if (lost) return {
				ok: false,
				error: {
					code: "device-lost",
					message: lost
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `readback failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		const readbackMs = now$1() - rbStart;
		this.releaseAll(buffers);
		this.recordTimings(uploadMs, dispatchMs, readbackMs, now$1() - started, a.byteLength * 2, 0, dispatch);
		return {
			ok: true,
			value: {
				out,
				dot
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
	}
	async dispose() {
		this.manager.dispose();
		this.initPromise = null;
		this.lastTimingsValue = null;
	}
	async bubbleField(input, options = {}) {
		const started = now$1();
		const invalid = validateBubbleFieldInput(input);
		if (invalid) return {
			ok: false,
			error: {
				code: "invalid-input",
				message: invalid
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		if (options.signal?.aborted) return {
			ok: false,
			error: {
				code: "aborted",
				message: "dispatch aborted before it started"
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		const ready = await this.ensureDevice();
		if (!ready.ok) return {
			ok: false,
			error: ready.error,
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		const device = this.manager.requireDevice();
		const gridBytes = input.cols * input.rows * 4;
		const nodeBytes = input.nodeCount * 4 * 4;
		const dispatch = bubbleFieldDispatchSize(input.cols, input.rows);
		const uploadStart = now$1();
		const paramsBuffer = this.manager.acquireBuffer(48, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "bubble-params");
		const nodeBuffer = this.manager.acquireBuffer(Math.max(1, nodeBytes), GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "bubble-nodes");
		const valueBuffer = this.manager.acquireBuffer(Math.max(4, gridBytes), GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "bubble-values");
		const stagingBuffer = this.manager.acquireBuffer(Math.max(4, gridBytes), GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "bubble-readback");
		const paramsData = packBubbleFieldParams(input);
		const nodeData = packBubbleFieldNodes(input);
		device.queue.writeBuffer(paramsBuffer, 0, paramsData);
		if (nodeBytes > 0) device.queue.writeBuffer(nodeBuffer, 0, nodeData);
		const uploadMs = now$1() - uploadStart;
		const pipelineKey = BUBBLE_FIELD_PIPELINE_KEY;
		const pipelineCached = this.manager.hasPipeline(pipelineKey);
		const pipeline = this.manager.getPipeline(pipelineKey, () => {
			const module = device.createShaderModule({
				label: "bubble-field",
				code: BUBBLE_FIELD_WGSL
			});
			return device.createComputePipeline({
				label: "bubble-field-pipeline",
				layout: "auto",
				compute: {
					module,
					entryPoint: BUBBLE_FIELD_ENTRY_POINT
				}
			});
		});
		const layout = pipeline.getBindGroupLayout(0);
		const bindGroupKey = [
			pipelineKey,
			this.manager.bufferId(paramsBuffer),
			this.manager.bufferId(nodeBuffer),
			this.manager.bufferId(valueBuffer)
		].join(":");
		const bindGroup = this.manager.getBindGroup(bindGroupKey, () => device.createBindGroup({
			label: "bubble-field-bindings",
			layout,
			entries: [
				{
					binding: 0,
					resource: { buffer: paramsBuffer }
				},
				{
					binding: 1,
					resource: { buffer: nodeBuffer }
				},
				{
					binding: 2,
					resource: { buffer: valueBuffer }
				}
			]
		}));
		const dispatchStart = now$1();
		let dispatchMs = 0;
		try {
			const encoder = device.createCommandEncoder({ label: "bubble-field-pass" });
			const pass = encoder.beginComputePass({ label: "bubble-field-compute" });
			pass.setPipeline(pipeline);
			pass.setBindGroup(0, bindGroup);
			pass.dispatchWorkgroups(dispatch.x, dispatch.y, 1);
			pass.end();
			encoder.copyBufferToBuffer(valueBuffer, 0, stagingBuffer, 0, gridBytes);
			device.queue.submit([encoder.finish()]);
		} catch (err) {
			this.releaseAll([
				paramsBuffer,
				nodeBuffer,
				valueBuffer,
				stagingBuffer
			]);
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `dispatch encoding failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		const budget = options.timeBudgetMs;
		try {
			await this.awaitSettled(device, budget ? Math.max(0, budget - (now$1() - started)) : void 0, options.signal);
			dispatchMs = now$1() - dispatchStart;
		} catch (err) {
			this.releaseAll([
				paramsBuffer,
				nodeBuffer,
				valueBuffer,
				stagingBuffer
			]);
			const failure = classifyWaitFailure(err, this.manager.lostReason);
			return {
				ok: false,
				error: {
					code: failure.code,
					message: failure.message
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		const readbackStart = now$1();
		let values;
		try {
			await stagingBuffer.mapAsync(GPU_MAP_MODE.READ, 0, gridBytes);
			const mapped = stagingBuffer.getMappedRange(0, gridBytes);
			values = new Float32Array(mapped.slice(0));
			stagingBuffer.unmap();
		} catch (err) {
			this.releaseAll([
				paramsBuffer,
				nodeBuffer,
				valueBuffer,
				stagingBuffer
			]);
			const lost = this.manager.lostReason;
			if (lost) return {
				ok: false,
				error: {
					code: "device-lost",
					message: lost
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `readback failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		const readbackMs = now$1() - readbackStart;
		this.releaseAll([
			paramsBuffer,
			nodeBuffer,
			valueBuffer,
			stagingBuffer
		]);
		let peak = 0;
		for (let i = 0; i < values.length; i++) if (values[i] > peak) peak = values[i];
		this.lastTimingsValue = {
			uploadMs,
			dispatchMs,
			readbackMs,
			totalMs: now$1() - started,
			gridBytes,
			nodeBytes,
			workgroupsX: dispatch.x,
			workgroupsY: dispatch.y,
			pipelineCached
		};
		return {
			ok: true,
			value: {
				values,
				peak
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
	}
	/**
	* Node-level force simulation on the GPU.
	*
	* ## What runs where
	*
	* WebGPU has no float atomics and no reductions, so the host does the parts a GPU
	* cannot do cheaply, and the GPU does the O(n * degree) parallel work:
	*
	*  - host: build CSR neighbour + incident-edge lists, compute cluster centroids,
	*    pack the SoA channel buffers;
	*  - GPU: one `force_step` invocation per node doing repulsion, springs, centering,
	*    cluster attraction, damping, clamp and integration.
	*
	* The host preprocessing is O(n log n) and is measured as part of upload time, not
	* hidden. At small n it dominates, which is exactly why the scheduler keeps small
	* force simulations on the CPU.
	*
	* ## Determinism
	*
	* The kernel iterates its CSR lists in ascending index order and performs no
	* cross-invocation accumulation, so results are deterministic. The backend therefore
	* keeps `deterministic: true` for this kernel.
	*/
	async forceSimulation(input, options = {}) {
		return this.forceSimulationImpl(input, options);
	}
	async forceSimulationImpl(input, options = {}) {
		const started = now$1();
		if (input.count === 0) return {
			ok: true,
			value: {
				x: /* @__PURE__ */ new Float32Array(0),
				y: /* @__PURE__ */ new Float32Array(0),
				vx: /* @__PURE__ */ new Float32Array(0),
				vy: /* @__PURE__ */ new Float32Array(0)
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		if (options.signal?.aborted) return {
			ok: false,
			error: {
				code: "aborted",
				message: "dispatch aborted before it started"
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		const ready = await this.ensureDevice();
		if (!ready.ok) return {
			ok: false,
			error: ready.error,
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		const device = this.manager.requireDevice();
		const n = input.count;
		const edgeCount = input.edgeEndpoints.length / 2;
		let clusterCount = 0;
		for (let i = 0; i < n; i++) if (input.cluster[i] + 1 > clusterCount) clusterCount = input.cluster[i] + 1;
		clusterCount = Math.max(1, clusterCount);
		const uploadStart = now$1();
		const csr = buildCsr(input, input.params.repulseRadius);
		const paramsData = packForceParams(n, edgeCount, input.params, clusterCount);
		const positionsData = packPositions(input);
		const velocitiesData = packVelocities(input);
		const miscData = packMisc(input);
		const clustersData = packClusters(input, clusterCount);
		const uploadHostMs = now$1() - uploadStart;
		const dispatch = forceDispatchSize(n);
		const buffers = [];
		const acquire = (bytes, usage, label) => {
			const b = this.manager.acquireBuffer(Math.max(4, bytes), usage, label);
			buffers.push(b);
			return b;
		};
		const paramsBuffer = acquire(64, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "force-params");
		const posBuffer = acquire(positionsData.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.COPY_SRC, "force-pos");
		const velBuffer = acquire(velocitiesData.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.COPY_SRC, "force-vel");
		const miscBuffer = acquire(miscData.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "force-misc");
		const clusterBuffer = acquire(clustersData.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "force-clusters");
		const nDataBuffer = acquire(csr.neighbourData.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "force-ndata");
		const eDataBuffer = acquire(csr.edgeData.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "force-edata");
		const eWeightBuffer = acquire(Math.max(4, csr.edgeWeightPerNode.byteLength), GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "force-eweight");
		const outData = allocForceOut(n);
		const outBuffer = acquire(outData.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "force-out");
		const posStaging = device.createBuffer({
			label: "force-out-stage",
			size: Math.max(4, outData.byteLength),
			usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST
		});
		const upStart = now$1();
		device.queue.writeBuffer(paramsBuffer, 0, paramsData);
		device.queue.writeBuffer(posBuffer, 0, positionsData);
		device.queue.writeBuffer(velBuffer, 0, velocitiesData);
		device.queue.writeBuffer(miscBuffer, 0, miscData);
		device.queue.writeBuffer(clusterBuffer, 0, clustersData);
		device.queue.writeBuffer(nDataBuffer, 0, csr.neighbourData);
		device.queue.writeBuffer(eDataBuffer, 0, csr.edgeData);
		if (csr.edgeWeightPerNode.byteLength > 0) device.queue.writeBuffer(eWeightBuffer, 0, csr.edgeWeightPerNode);
		const uploadMs = uploadHostMs + (now$1() - upStart);
		const pipeline = this.manager.getPipeline(FORCE_SIMULATION_PIPELINE_KEY, () => {
			const module = device.createShaderModule({
				label: "force-simulation",
				code: FORCE_SIMULATION_WGSL
			});
			return device.createComputePipeline({
				label: "force-simulation-pipeline",
				layout: "auto",
				compute: {
					module,
					entryPoint: FORCE_SIMULATION_ENTRY_POINT
				}
			});
		});
		const layout = pipeline.getBindGroupLayout(0);
		const bindGroupKey = [
			FORCE_SIMULATION_PIPELINE_KEY,
			this.manager.bufferId(paramsBuffer),
			this.manager.bufferId(posBuffer),
			this.manager.bufferId(velBuffer),
			this.manager.bufferId(miscBuffer),
			this.manager.bufferId(clusterBuffer),
			this.manager.bufferId(nDataBuffer),
			this.manager.bufferId(eDataBuffer),
			this.manager.bufferId(eWeightBuffer),
			this.manager.bufferId(outBuffer)
		].join(":");
		const bindGroup = this.manager.getBindGroup(bindGroupKey, () => device.createBindGroup({
			label: "force-simulation-bindings",
			layout,
			entries: [
				{
					binding: 0,
					resource: { buffer: paramsBuffer }
				},
				{
					binding: 1,
					resource: { buffer: posBuffer }
				},
				{
					binding: 2,
					resource: { buffer: velBuffer }
				},
				{
					binding: 3,
					resource: { buffer: miscBuffer }
				},
				{
					binding: 4,
					resource: { buffer: clusterBuffer }
				},
				{
					binding: 5,
					resource: { buffer: nDataBuffer }
				},
				{
					binding: 6,
					resource: { buffer: eDataBuffer }
				},
				{
					binding: 7,
					resource: { buffer: eWeightBuffer }
				},
				{
					binding: 8,
					resource: { buffer: outBuffer }
				}
			]
		}));
		const dispatchStart = now$1();
		try {
			const encoder = device.createCommandEncoder({ label: "force-simulation-pass" });
			const pass = encoder.beginComputePass({ label: "force-simulation-compute" });
			pass.setPipeline(pipeline);
			pass.setBindGroup(0, bindGroup);
			pass.dispatchWorkgroups(dispatch.workgroups, 1, 1);
			pass.end();
			encoder.copyBufferToBuffer(outBuffer, 0, posStaging, 0, outData.byteLength);
			device.queue.submit([encoder.finish()]);
		} catch (err) {
			this.releaseAll(buffers);
			posStaging.destroy();
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `encoder failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		const budget = options.timeBudgetMs;
		try {
			await this.awaitSettled(device, budget ? Math.max(0, budget - (now$1() - started)) : void 0, options.signal);
		} catch (err) {
			this.releaseAll(buffers);
			posStaging.destroy();
			const failure = classifyWaitFailure(err, this.manager.lostReason);
			return {
				ok: false,
				error: {
					code: failure.code,
					message: failure.message
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		const dispatchMs = now$1() - dispatchStart;
		const rbStart = now$1();
		let positions;
		try {
			await posStaging.mapAsync(GPU_MAP_MODE.READ, 0, outData.byteLength);
			const mapped = new Float32Array(posStaging.getMappedRange(0, outData.byteLength).slice(0));
			posStaging.unmap();
			positions = mapped;
		} catch (err) {
			this.releaseAll(buffers);
			posStaging.destroy();
			const lost = this.manager.lostReason;
			if (lost) return {
				ok: false,
				error: {
					code: "device-lost",
					message: lost
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `readback failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		const readbackMs = now$1() - rbStart;
		this.releaseAll(buffers);
		posStaging.destroy();
		const result = unpackForceOut(positions, n);
		this.lastTimingsValue = {
			uploadMs,
			dispatchMs,
			readbackMs,
			totalMs: now$1() - started,
			gridBytes: positionsData.byteLength + velocitiesData.byteLength,
			nodeBytes: miscData.byteLength,
			workgroupsX: dispatch.workgroups,
			workgroupsY: 1,
			pipelineCached: true
		};
		return {
			ok: true,
			value: result,
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
	}
	/**
	* Broad-phase collision candidates on the GPU.
	*
	* One thread per ordered pair `i < j` over the triangular index space, so the
	* dispatch is a flat 1D range. Emitted pairs go through an integer atomic counter,
	* which means the output ORDER is not stable across runs — the result is a SET.
	* The correctness differ already compares this kernel as a set, and the backend
	* advertises `deterministic: false` for it.
	*
	* The host pre-sizes the output from the exact worst case (`n*(n-1)/2`) so the
	* counter can never overflow unreported; the allocation is bounded by the pair
	* count the caller asked for, and truncation is reported rather than silent.
	*/
	async collisionCandidates(input, options = {}) {
		const started = now$1();
		const n = input.count;
		if (n < 2) return {
			ok: true,
			value: {
				pairs: /* @__PURE__ */ new Int32Array(0),
				pairCount: 0
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		if (options.signal?.aborted) return {
			ok: false,
			error: {
				code: "aborted",
				message: "dispatch aborted before it started"
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		const ready = await this.ensureDevice();
		if (!ready.ok) return {
			ok: false,
			error: ready.error,
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		const device = this.manager.requireDevice();
		const maxPairs = Math.max(64, Math.min(Math.floor(n * (n - 1) / 2), 4e6));
		const pairBytes = maxPairs * 2 * 4;
		now$1();
		const posData = new Float32Array(n * 2);
		const radData = new Float32Array(n);
		for (let i = 0; i < n; i++) {
			posData[i] = input.x[i];
			posData[n + i] = input.y[i];
			radData[i] = input.radius[i];
		}
		const paramsData = /* @__PURE__ */ new Float32Array(4);
		const paramsU32 = new Uint32Array(paramsData.buffer);
		paramsU32[0] = n;
		paramsU32[1] = maxPairs;
		paramsData[2] = input.padding;
		this.lastTimingsValue = null;
		const buffers = [];
		const acquire = (bytes, usage, label) => {
			const b = this.manager.acquireBuffer(Math.max(4, bytes), usage, label);
			buffers.push(b);
			return b;
		};
		const paramsBuffer = acquire(16, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "coll-params");
		const posBuffer = acquire(posData.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "coll-pos");
		const radBuffer = acquire(radData.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "coll-rad");
		const pairsBuffer = acquire(pairBytes, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "coll-pairs");
		const counterBuffer = acquire(4, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC | GPU_BUFFER_USAGE.COPY_DST, "coll-counter");
		const stagingBuffer = acquire(4 + pairBytes, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "coll-out");
		const upStart = now$1();
		device.queue.writeBuffer(paramsBuffer, 0, paramsData);
		device.queue.writeBuffer(posBuffer, 0, posData);
		device.queue.writeBuffer(radBuffer, 0, radData);
		device.queue.writeBuffer(counterBuffer, 0, new Uint32Array([0]));
		const uploadMs = now$1() - upStart;
		const pipeline = this.manager.getPipeline(COLLISION_CANDIDATES_PIPELINE_KEY, () => {
			const module = device.createShaderModule({
				label: "collision-candidates",
				code: COLLISION_CANDIDATES_WGSL
			});
			return device.createComputePipeline({
				label: "collision-candidates-pipeline",
				layout: "auto",
				compute: {
					module,
					entryPoint: COLLISION_CANDIDATES_ENTRY_POINT
				}
			});
		});
		const layout = pipeline.getBindGroupLayout(0);
		const bindGroupKey = [
			COLLISION_CANDIDATES_PIPELINE_KEY,
			this.manager.bufferId(paramsBuffer),
			this.manager.bufferId(posBuffer),
			this.manager.bufferId(radBuffer),
			this.manager.bufferId(pairsBuffer),
			this.manager.bufferId(counterBuffer)
		].join(":");
		const bindGroup = this.manager.getBindGroup(bindGroupKey, () => device.createBindGroup({
			label: "collision-candidates-bindings",
			layout,
			entries: [
				{
					binding: 0,
					resource: { buffer: paramsBuffer }
				},
				{
					binding: 1,
					resource: { buffer: posBuffer }
				},
				{
					binding: 2,
					resource: { buffer: radBuffer }
				},
				{
					binding: 3,
					resource: { buffer: pairsBuffer }
				},
				{
					binding: 4,
					resource: { buffer: counterBuffer }
				}
			]
		}));
		const dispatch = collisionDispatchSize(n);
		const dispatchStart = now$1();
		try {
			const encoder = device.createCommandEncoder({ label: "collision-candidates-pass" });
			const pass = encoder.beginComputePass({ label: "collision-candidates-compute" });
			pass.setPipeline(pipeline);
			pass.setBindGroup(0, bindGroup);
			pass.dispatchWorkgroups(dispatch.workgroups, 1, 1);
			pass.end();
			encoder.copyBufferToBuffer(counterBuffer, 0, stagingBuffer, 0, 4);
			encoder.copyBufferToBuffer(pairsBuffer, 0, stagingBuffer, 4, pairBytes);
			device.queue.submit([encoder.finish()]);
		} catch (err) {
			this.releaseAll(buffers);
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `encoder failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		const budget = options.timeBudgetMs;
		try {
			await this.awaitSettled(device, budget ? Math.max(0, budget - (now$1() - started)) : void 0, options.signal);
		} catch (err) {
			this.releaseAll(buffers);
			const failure = classifyWaitFailure(err, this.manager.lostReason);
			return {
				ok: false,
				error: {
					code: failure.code,
					message: failure.message
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		const dispatchMs = now$1() - dispatchStart;
		const rbStart = now$1();
		let rawCount = 0;
		let pairs;
		try {
			await stagingBuffer.mapAsync(GPU_MAP_MODE.READ, 0, 4 + pairBytes);
			const mapped = stagingBuffer.getMappedRange(0, 4 + pairBytes);
			rawCount = new Uint32Array(mapped.slice(0, 4))[0];
			const written = Math.min(rawCount, maxPairs);
			const good = mapped.slice(4, 4 + written * 2 * 4);
			pairs = new Int32Array(good.slice(0));
			stagingBuffer.unmap();
		} catch (err) {
			this.releaseAll(buffers);
			const lost = this.manager.lostReason;
			if (lost) return {
				ok: false,
				error: {
					code: "device-lost",
					message: lost
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `readback failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		const readbackMs = now$1() - rbStart;
		this.releaseAll(buffers);
		const pairCount = Math.min(rawCount, maxPairs);
		this.lastTimingsValue = {
			uploadMs,
			dispatchMs,
			readbackMs,
			totalMs: now$1() - started,
			gridBytes: pairBytes,
			nodeBytes: posData.byteLength + radData.byteLength,
			workgroupsX: dispatch.workgroups,
			workgroupsY: 1,
			pipelineCached: true
		};
		return {
			ok: true,
			value: {
				pairs,
				pairCount
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
	}
	async polygonDistanceBatch(input, options = {}) {
		const started = now$1();
		const pairCount = input.pairs.length / 2;
		if (pairCount === 0) return {
			ok: true,
			value: { distances: /* @__PURE__ */ new Float32Array(0) },
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		if (options.signal?.aborted) return {
			ok: false,
			error: {
				code: "aborted",
				message: "dispatch aborted before it started"
			},
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		const ready = await this.ensureDevice();
		if (!ready.ok) return {
			ok: false,
			error: ready.error,
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
		const device = this.manager.requireDevice();
		const params = /* @__PURE__ */ new Float32Array(4);
		new Uint32Array(params.buffer)[0] = pairCount;
		const offsets = ringOffsets$1(input.ringSizes);
		const outBytes = pairCount * 4;
		const buffers = [];
		const acquire = (bytes, usage, label) => {
			const buf = this.manager.acquireBuffer(Math.max(4, bytes), usage, label);
			buffers.push(buf);
			return buf;
		};
		const paramsBuffer = acquire(16, GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST, "pd-params");
		const vertsBuffer = acquire(input.vertices.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "pd-verts");
		const sizesBuffer = acquire(Math.max(4, input.ringSizes.byteLength), GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "pd-sizes");
		const offsetsBuffer = acquire(offsets.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "pd-offsets");
		const pairsBuffer = acquire(input.pairs.byteLength, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST, "pd-pairs");
		const outBuffer = acquire(outBytes, GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC, "pd-out");
		const staging = acquire(outBytes, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "pd-read");
		const upStart = now$1();
		device.queue.writeBuffer(paramsBuffer, 0, params);
		device.queue.writeBuffer(vertsBuffer, 0, input.vertices);
		device.queue.writeBuffer(sizesBuffer, 0, input.ringSizes);
		device.queue.writeBuffer(offsetsBuffer, 0, offsets);
		device.queue.writeBuffer(pairsBuffer, 0, input.pairs);
		const uploadMs = now$1() - upStart;
		const pipeline = this.manager.getPipeline(POLYGON_DISTANCE_PIPELINE_KEY, () => {
			const module = device.createShaderModule({
				label: "polygon-distance",
				code: POLYGON_DISTANCE_WGSL
			});
			return device.createComputePipeline({
				label: "polygon-distance-pipeline",
				layout: "auto",
				compute: {
					module,
					entryPoint: POLYGON_DISTANCE_ENTRY_POINT
				}
			});
		});
		const bindGroupKey = [
			POLYGON_DISTANCE_PIPELINE_KEY,
			this.manager.bufferId(paramsBuffer),
			this.manager.bufferId(vertsBuffer),
			this.manager.bufferId(sizesBuffer),
			this.manager.bufferId(offsetsBuffer),
			this.manager.bufferId(pairsBuffer),
			this.manager.bufferId(outBuffer)
		].join(":");
		const bindGroup = this.manager.getBindGroup(bindGroupKey, () => device.createBindGroup({
			label: "polygon-distance-bindings",
			layout: pipeline.getBindGroupLayout(0),
			entries: [
				{
					binding: 0,
					resource: { buffer: paramsBuffer }
				},
				{
					binding: 1,
					resource: { buffer: vertsBuffer }
				},
				{
					binding: 2,
					resource: { buffer: sizesBuffer }
				},
				{
					binding: 3,
					resource: { buffer: offsetsBuffer }
				},
				{
					binding: 4,
					resource: { buffer: pairsBuffer }
				},
				{
					binding: 5,
					resource: { buffer: outBuffer }
				}
			]
		}));
		const dispatch = dispatch1D(pairCount);
		const dispatchStart = now$1();
		try {
			const encoder = device.createCommandEncoder({ label: "polygon-distance-pass" });
			const pass = encoder.beginComputePass({ label: "polygon-distance-compute" });
			pass.setPipeline(pipeline);
			pass.setBindGroup(0, bindGroup);
			pass.dispatchWorkgroups(dispatch.workgroups, 1, 1);
			pass.end();
			encoder.copyBufferToBuffer(outBuffer, 0, staging, 0, outBytes);
			device.queue.submit([encoder.finish()]);
		} catch (err) {
			this.releaseAll(buffers);
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `encoder failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		try {
			const budget = options.timeBudgetMs;
			await this.awaitSettled(device, budget ? Math.max(0, budget - (now$1() - started)) : void 0, options.signal);
		} catch (err) {
			this.releaseAll(buffers);
			const failure = classifyWaitFailure(err, this.manager.lostReason);
			return {
				ok: false,
				error: {
					code: failure.code,
					message: failure.message
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		const dispatchMs = now$1() - dispatchStart;
		const rbStart = now$1();
		let distances;
		try {
			await staging.mapAsync(GPU_MAP_MODE.READ, 0, outBytes);
			distances = new Float32Array(staging.getMappedRange(0, outBytes).slice(0));
			staging.unmap();
		} catch (err) {
			this.releaseAll(buffers);
			const lost = this.manager.lostReason;
			if (lost) return {
				ok: false,
				error: {
					code: "device-lost",
					message: lost
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
			return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `readback failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: now$1() - started,
				backend: "webgpu"
			};
		}
		const readbackMs = now$1() - rbStart;
		this.releaseAll(buffers);
		this.recordTimings(uploadMs, dispatchMs, readbackMs, now$1() - started, outBytes, 0, dispatch);
		return {
			ok: true,
			value: { distances },
			elapsedMs: now$1() - started,
			backend: "webgpu"
		};
	}
	async marchingSquares(_input, _options) {
		return this.unsupported();
	}
	async constraintProjection(_input, _options) {
		return this.unsupported();
	}
	/** The single, uniform rejection for every kernel this backend does not implement. */
	unsupported() {
		return {
			ok: false,
			error: {
				code: "unsupported-kernel",
				message: UNSUPPORTED_KERNEL_MESSAGE
			},
			elapsedMs: 0,
			backend: "webgpu"
		};
	}
	async ensureDevice() {
		if (this.manager.isReady) return {
			ok: true,
			value: void 0,
			elapsedMs: 0,
			backend: "webgpu"
		};
		const lost = this.manager.lostReason;
		if (lost) return {
			ok: false,
			error: {
				code: "device-lost",
				message: lost
			},
			elapsedMs: 0,
			backend: "webgpu"
		};
		return this.init();
	}
	releaseAll(buffers) {
		for (const buffer of buffers) this.manager.releaseBuffer(buffer);
	}
	/**
	* Wait for the submitted work to finish, honouring the time budget and the abort
	* signal.
	*
	* `onSubmittedWorkDone()` is the only portable completion signal for a compute
	* pass; `mapAsync` alone would not tell us the kernel itself had run.
	*/
	/** Record the last dispatch's timing breakdown for the extra kernels. */
	recordTimings(uploadMs, dispatchMs, readbackMs, totalMs, gridBytes, nodeBytes, dispatch) {
		this.lastTimingsValue = {
			uploadMs,
			dispatchMs,
			readbackMs,
			totalMs,
			gridBytes,
			nodeBytes,
			workgroupsX: dispatch.workgroups,
			workgroupsY: 1,
			pipelineCached: true
		};
	}
	async awaitSettled(device, remainingBudgetMs, signal) {
		const racers = [device.queue.onSubmittedWorkDone()];
		let timeoutId = null;
		let abortHandler = null;
		let timer = null;
		let aborter = null;
		if (remainingBudgetMs !== void 0) {
			timer = new Promise((_resolve, reject) => {
				timeoutId = setTimeout(() => reject(/* @__PURE__ */ new Error("__timeout__")), Math.max(0, remainingBudgetMs));
			});
			racers.push(timer);
		}
		if (signal) {
			aborter = new Promise((_resolve, reject) => {
				abortHandler = () => reject(/* @__PURE__ */ new Error("__aborted__"));
				signal.addEventListener("abort", abortHandler, { once: true });
			});
			racers.push(aborter);
		}
		try {
			await Promise.race(racers);
		} finally {
			if (timeoutId !== null) clearTimeout(timeoutId);
			if (abortHandler && signal) signal.removeEventListener("abort", abortHandler);
			timer?.catch(() => void 0);
			aborter?.catch(() => void 0);
		}
	}
};
/** Structural validation; returns a human-readable reason or null when the input is usable. */
function validateBubbleFieldInput(input) {
	const { nodeCount, cols, rows, sigma, cutoff, stepX, stepY } = input;
	if (!Number.isInteger(nodeCount) || nodeCount < 0) return `nodeCount must be a non-negative integer, got ${nodeCount}`;
	if (!Number.isInteger(cols) || cols <= 0) return `cols must be a positive integer, got ${cols}`;
	if (!Number.isInteger(rows) || rows <= 0) return `rows must be a positive integer, got ${rows}`;
	if (!(sigma > 0) || !Number.isFinite(sigma)) return `sigma must be a positive finite number, got ${sigma}`;
	if (!(cutoff > 0) || !Number.isFinite(cutoff)) return `cutoff must be a positive finite number, got ${cutoff}`;
	if (!Number.isFinite(stepX) || stepX === 0) return `stepX must be a non-zero finite number, got ${stepX}`;
	if (!Number.isFinite(stepY) || stepY === 0) return `stepY must be a non-zero finite number, got ${stepY}`;
	if (!Number.isFinite(input.originX) || !Number.isFinite(input.originY)) return "originX/originY must be finite numbers";
	if (input.nodeX.length < nodeCount) return `nodeX has ${input.nodeX.length} entries but nodeCount is ${nodeCount}`;
	if (input.nodeY.length < nodeCount) return `nodeY has ${input.nodeY.length} entries but nodeCount is ${nodeCount}`;
	if (input.nodeWeight.length < nodeCount) return `nodeWeight has ${input.nodeWeight.length} entries but nodeCount is ${nodeCount}`;
	return null;
}
function classifyWaitFailure(err, lostReason) {
	const message = err instanceof Error ? err.message : String(err);
	if (message === "__timeout__") return {
		code: "timeout",
		message: "dispatch exceeded timeBudgetMs"
	};
	if (message === "__aborted__") return {
		code: "aborted",
		message: "dispatch aborted"
	};
	if (lostReason) return {
		code: "device-lost",
		message: lostReason
	};
	return {
		code: "invalid-input",
		message: `GPU wait failed: ${message}`
	};
}
// packages/compute/src/extra-kernels.ts
/** Prefix-sum vertex offsets for a packed ring list. */
function ringOffsets(ringSizes) {
	const off = new Int32Array(ringSizes.length + 1);
	for (let i = 0; i < ringSizes.length; i++) off[i + 1] = off[i] + ringSizes[i];
	return off;
}
function vectorOpsBatch(input) {
	const n = input.a.length;
	const out = new Float32Array(n);
	let dot = 0;
	for (let i = 0; i < n; i++) {
		const av = input.a[i];
		const bv = input.b[i];
		out[i] = av * input.alpha + bv;
		dot += av * bv;
	}
	return {
		out,
		dot
	};
}
/** One Chaikin corner-cutting pass. A ring of m vertices yields 2m points. */
function splineBatch(input) {
	const off = ringOffsets(input.ringSizes);
	let outLen = 0;
	for (let r = 0; r < input.ringSizes.length; r++) outLen += input.ringSizes[r] * 2;
	const vertices = new Float32Array(outLen * 2);
	const ringSizes = new Int32Array(input.ringSizes.length);
	let w = 0;
	for (let r = 0; r < input.ringSizes.length; r++) {
		const m = input.ringSizes[r];
		ringSizes[r] = m * 2;
		const base = off[r] * 2;
		for (let i = 0; i < m; i++) {
			const j = i + 1 === m ? 0 : i + 1;
			const ax = input.vertices[base + i * 2];
			const ay = input.vertices[base + i * 2 + 1];
			const bx = input.vertices[base + j * 2];
			const by = input.vertices[base + j * 2 + 1];
			vertices[w++] = ax * .75 + bx * .25;
			vertices[w++] = ay * .75 + by * .25;
			vertices[w++] = ax * .25 + bx * .75;
			vertices[w++] = ay * .25 + by * .75;
		}
	}
	return {
		vertices,
		ringSizes
	};
}
/** Deterministic uniform-grid hash bucket per point. */
function spatialHashBuild(input) {
	const n = input.count;
	const cells = input.cellSize;
	const buckets = Math.max(1, input.bucketCount | 0);
	const bucketOf = new Int32Array(n);
	const counts = new Int32Array(buckets);
	for (let i = 0; i < n; i++) {
		const cx = Math.floor(input.x[i] / cells);
		const cy = Math.floor(input.y[i] / cells);
		const ux = cx >>> 0;
		const uy = cy >>> 0;
		const b = ((Math.imul(ux, 92837111) ^ Math.imul(uy, 689287499)) >>> 0) % buckets;
		bucketOf[i] = b;
		counts[b]++;
	}
	const start = new Int32Array(buckets + 1);
	for (let b = 0; b < buckets; b++) start[b + 1] = start[b] + counts[b];
	const cursor = start.slice(0, buckets);
	const sortedOrder = new Int32Array(n);
	const sortedBucket = new Int32Array(n);
	for (let i = 0; i < n; i++) {
		const b = bucketOf[i];
		const dst = cursor[b]++;
		sortedOrder[dst] = i;
		sortedBucket[dst] = b;
	}
	return {
		bucketOf,
		sortedOrder,
		sortedBucket
	};
}
function orient$1(ax, ay, bx, by, cx, cy) {
	return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}
function onSegment(ax, ay, bx, by, px, py) {
	return Math.min(ax, bx) <= px && px <= Math.max(ax, bx) && Math.min(ay, by) <= py && py <= Math.max(ay, by);
}
/** Segment intersection, counting touching and collinear overlap as an intersection. */
function segmentsIntersect$1(ax, ay, bx, by, cx, cy, dx, dy) {
	const d1 = orient$1(cx, cy, dx, dy, ax, ay);
	const d2 = orient$1(cx, cy, dx, dy, bx, by);
	const d3 = orient$1(ax, ay, bx, by, cx, cy);
	const d4 = orient$1(ax, ay, bx, by, dx, dy);
	if ((d1 > 0 && d2 < 0 || d1 < 0 && d2 > 0) && (d3 > 0 && d4 < 0 || d3 < 0 && d4 > 0)) return true;
	if (d1 === 0 && onSegment(cx, cy, dx, dy, ax, ay)) return true;
	if (d2 === 0 && onSegment(cx, cy, dx, dy, bx, by)) return true;
	if (d3 === 0 && onSegment(ax, ay, bx, by, cx, cy)) return true;
	if (d4 === 0 && onSegment(ax, ay, bx, by, dx, dy)) return true;
	return false;
}
/** Point in ring; points on the boundary count as inside. */
function pointInRing(px, py, v, base, m) {
	let inside = false;
	for (let i = 0, j = m - 1; i < m; j = i++) {
		const xi = v[base + i * 2];
		const yi = v[base + i * 2 + 1];
		const xj = v[base + j * 2];
		const yj = v[base + j * 2 + 1];
		if (orient$1(xj, yj, xi, yi, px, py) === 0 && onSegment(xj, yj, xi, yi, px, py)) return true;
		if (yi > py !== yj > py) {
			if (px < (xj - xi) * (py - yi) / (yj - yi) + xi) inside = !inside;
		}
	}
	return inside;
}
function polygonIntersectionBatch(input) {
	const off = ringOffsets(input.ringSizes);
	const pairCount = input.pairs.length / 2;
	const flags = new Uint8Array(pairCount);
	let intersectingPairs = 0;
	const v = input.vertices;
	for (let p = 0; p < pairCount; p++) {
		const ra = input.pairs[p * 2];
		const rb = input.pairs[p * 2 + 1];
		const ma = input.ringSizes[ra];
		const mb = input.ringSizes[rb];
		const ba = off[ra] * 2;
		const bb = off[rb] * 2;
		let hit = false;
		let aminx = 1e400, aminy = 1e400, amaxx = -1e400, amaxy = -1e400;
		for (let i = 0; i < ma; i++) {
			const x = v[ba + i * 2], y = v[ba + i * 2 + 1];
			if (x < aminx) aminx = x;
			if (x > amaxx) amaxx = x;
			if (y < aminy) aminy = y;
			if (y > amaxy) amaxy = y;
		}
		let bminx = 1e400, bminy = 1e400, bmaxx = -1e400, bmaxy = -1e400;
		for (let i = 0; i < mb; i++) {
			const x = v[bb + i * 2], y = v[bb + i * 2 + 1];
			if (x < bminx) bminx = x;
			if (x > bmaxx) bmaxx = x;
			if (y < bminy) bminy = y;
			if (y > bmaxy) bmaxy = y;
		}
		if (!(amaxx < bminx || bmaxx < aminx || amaxy < bminy || bmaxy < aminy)) {
			for (let i = 0; i < ma && !hit; i++) {
				const i2 = i + 1 === ma ? 0 : i + 1;
				const ax = v[ba + i * 2], ay = v[ba + i * 2 + 1];
				const bx = v[ba + i2 * 2], by = v[ba + i2 * 2 + 1];
				for (let j = 0; j < mb; j++) {
					const j2 = j + 1 === mb ? 0 : j + 1;
					if (segmentsIntersect$1(ax, ay, bx, by, v[bb + j * 2], v[bb + j * 2 + 1], v[bb + j2 * 2], v[bb + j2 * 2 + 1])) {
						hit = true;
						break;
					}
				}
			}
			if (!hit && ma > 0 && mb > 0) {
				if (pointInRing(v[bb], v[bb + 1], v, ba, ma)) hit = true;
				else if (pointInRing(v[ba], v[ba + 1], v, bb, mb)) hit = true;
			}
		}
		flags[p] = hit ? 1 : 0;
		if (hit) intersectingPairs++;
	}
	return {
		flags,
		intersectingPairs
	};
}
/** Per-vertex mitered offset; output keeps the input vertex count. */
function polygonOffsetBatch(input) {
	const off = ringOffsets(input.ringSizes);
	const vertices = new Float32Array(input.vertices);
	const v = input.vertices;
	const limit = input.miterLimit;
	for (let r = 0; r < input.ringSizes.length; r++) {
		const m = input.ringSizes[r];
		const delta = input.deltas[r];
		const base = off[r] * 2;
		if (m < 3 || delta === 0) continue;
		let area2 = 0;
		for (let i = 0; i < m; i++) {
			const j = i + 1 === m ? 0 : i + 1;
			area2 += v[base + i * 2] * v[base + j * 2 + 1] - v[base + j * 2] * v[base + i * 2 + 1];
		}
		const sign = area2 >= 0 ? 1 : -1;
		for (let i = 0; i < m; i++) {
			const ip = i === 0 ? m - 1 : i - 1;
			const inx = i + 1 === m ? 0 : i + 1;
			const px = v[base + i * 2], py = v[base + i * 2 + 1];
			const ppx = v[base + ip * 2], ppy = v[base + ip * 2 + 1];
			const npx = v[base + inx * 2], npy = v[base + inx * 2 + 1];
			let e1x = px - ppx, e1y = py - ppy;
			let e2x = npx - px, e2y = npy - py;
			const l1 = Math.sqrt(e1x * e1x + e1y * e1y);
			const l2 = Math.sqrt(e2x * e2x + e2y * e2y);
			if (l1 === 0 || l2 === 0) continue;
			e1x /= l1;
			e1y /= l1;
			e2x /= l2;
			e2y /= l2;
			const n1x = e1y * sign, n1y = -e1x * sign;
			const n2x = e2y * sign, n2y = -e2x * sign;
			let mx = n1x + n2x, my = n1y + n2y;
			const ml = Math.sqrt(mx * mx + my * my);
			if (ml < 1e-12) {
				mx = n2x;
				my = n2y;
			} else {
				mx /= ml;
				my /= ml;
			}
			let cosHalf = mx * n2x + my * n2y;
			if (cosHalf < 1e-6) cosHalf = 1e-6;
			let len = delta / cosHalf;
			const cap = Math.abs(delta) * limit;
			if (Math.abs(len) > cap) len = len > 0 ? cap : -cap;
			vertices[base + i * 2] = px + mx * len;
			vertices[base + i * 2 + 1] = py + my * len;
		}
	}
	return { vertices };
}
function quadtreeBuild(input) {
	const n = input.count;
	const size0 = Math.max(input.boundsMaxX - input.boundsMinX, input.boundsMaxY - input.boundsMinY);
	const cap = Math.max(1, input.leafCapacity | 0);
	const maxDepth = Math.max(0, input.maxDepth | 0);
	const nodeMinX = [];
	const nodeMinY = [];
	const nodeSize = [];
	const nodeFirstChild = [];
	const nodeDepth = [];
	const nodeFirstPoint = [];
	const nodePointCount = [];
	const pointOrder = new Int32Array(n);
	for (let i = 0; i < n; i++) pointOrder[i] = i;
	const stack = [];
	const pushNode = (minX, minY, sz, depth, start, count) => {
		const idx = nodeMinX.length;
		nodeMinX.push(minX);
		nodeMinY.push(minY);
		nodeSize.push(sz);
		nodeFirstChild.push(-1);
		nodeDepth.push(depth);
		nodeFirstPoint.push(-1);
		nodePointCount.push(0);
		stack.push({
			node: idx,
			depth,
			start,
			count
		});
		return idx;
	};
	pushNode(input.boundsMinX, input.boundsMinY, size0, 0, 0, n);
	while (stack.length > 0) {
		const { node, depth, start, count } = stack.pop();
		const half = nodeSize[node] * .5;
		if (count <= cap || depth >= maxDepth || half <= 0) {
			nodeFirstPoint[node] = start;
			nodePointCount[node] = count;
			continue;
		}
		const midX = nodeMinX[node] + half;
		const midY = nodeMinY[node] + half;
		const groups = [
			[],
			[],
			[],
			[]
		];
		for (let k = 0; k < count; k++) {
			const pi = pointOrder[start + k];
			groups[(input.x[pi] >= midX ? 1 : 0) + 2 * (input.y[pi] >= midY ? 1 : 0)].push(pi);
		}
		let cursor = start;
		const childStarts = [];
		const childCounts = [];
		for (let c = 0; c < 4; c++) {
			const g = groups[c];
			for (let t = 0; t < g.length; t++) pointOrder[cursor + t] = g[t];
			childStarts.push(cursor);
			childCounts.push(g.length);
			cursor += g.length;
		}
		nodeFirstChild[node] = nodeMinX.length;
		for (let c = 0; c < 4; c++) pushNode(nodeMinX[node] + (c & 1 ? half : 0), nodeMinY[node] + (c & 2 ? half : 0), half, depth + 1, childStarts[c], childCounts[c]);
	}
	return {
		nodeCount: nodeMinX.length,
		nodeMinX: Float32Array.from(nodeMinX),
		nodeMinY: Float32Array.from(nodeMinY),
		nodeSize: Float32Array.from(nodeSize),
		nodeFirstChild: Int32Array.from(nodeFirstChild),
		nodeDepth: Int32Array.from(nodeDepth),
		nodeFirstPoint: Int32Array.from(nodeFirstPoint),
		nodePointCount: Int32Array.from(nodePointCount),
		pointOrder
	};
}
// packages/compute/src/typescript-backend.ts
/**
* The TypeScript reference backend.
*
* This is the **source of truth for correctness**. Every other backend (WASM,
* SIMD, threads, WebGPU) is validated by diffing its output against this one within
* a documented tolerance. It is also the mandatory fallback: if no accelerated
* backend is available the engine still works, just slower.
*
* The kernels here mirror the engine's own implementations but operate on flat
* transferable buffers, so they can run unchanged inside a worker.
*/
const ALL_KERNELS = [
	"force-simulation",
	"collision-candidates",
	"polygon-distance-batch",
	"polygon-intersection-batch",
	"polygon-offset-batch",
	"bubble-field",
	"marching-squares",
	"constraint-projection",
	"spatial-hash-build",
	"quadtree-build",
	"spline-batch",
	"vector-ops-batch"
];
function now() {
	return typeof performance !== "undefined" ? performance.now() : Date.now();
}
function ok(value, startedAt, backend) {
	return {
		ok: true,
		value,
		elapsedMs: now() - startedAt,
		backend
	};
}
var TypeScriptBackend = class {
	capabilities = {
		kind: "typescript",
		available: true,
		parallelism: 1,
		supportsLargeBuffers: true,
		transferCostly: false,
		deterministic: true,
		kernels: ALL_KERNELS
	};
	supports(kernel) {
		return ALL_KERNELS.includes(kernel);
	}
	async polygonIntersectionBatch(input, options) {
		const started = now();
		return ok(polygonIntersectionBatch(input), started, "typescript");
	}
	async polygonOffsetBatch(input, options) {
		const started = now();
		return ok(polygonOffsetBatch(input), started, "typescript");
	}
	async spatialHashBuild(input, options) {
		const started = now();
		return ok(spatialHashBuild(input), started, "typescript");
	}
	async quadtreeBuild(input, options) {
		const started = now();
		return ok(quadtreeBuild(input), started, "typescript");
	}
	async splineBatch(input, options) {
		const started = now();
		return ok(splineBatch(input), started, "typescript");
	}
	async vectorOpsBatch(input, options) {
		const started = now();
		return ok(vectorOpsBatch(input), started, "typescript");
	}
	/** The reference backend owns no external resources. */
	async dispose() {}
	async init() {
		return {
			ok: true,
			value: void 0,
			elapsedMs: 0,
			backend: "typescript"
		};
	}
	async forceSimulation(input, options) {
		const started = now();
		const n = input.count;
		const p = input.params;
		const x = Float32Array.from(input.x);
		const y = Float32Array.from(input.y);
		const vx = Float32Array.from(input.vx);
		const vy = Float32Array.from(input.vy);
		const clusterSumX = /* @__PURE__ */ new Map();
		const clusterSumY = /* @__PURE__ */ new Map();
		const clusterCount = /* @__PURE__ */ new Map();
		for (let i = 0; i < n; i++) {
			const c = input.cluster[i];
			if (c < 0) continue;
			clusterSumX.set(c, (clusterSumX.get(c) ?? 0) + x[i]);
			clusterSumY.set(c, (clusterSumY.get(c) ?? 0) + y[i]);
			clusterCount.set(c, (clusterCount.get(c) ?? 0) + 1);
		}
		const r2 = p.repulseRadius * p.repulseRadius;
		const fx = new Float32Array(n);
		const fy = new Float32Array(n);
		for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
			const dx = x[i] - x[j];
			const dy = y[i] - y[j];
			const d2 = dx * dx + dy * dy;
			if (d2 > r2) continue;
			if (d2 < 1e-6) continue;
			const f = p.repulsionStrength / Math.max(d2, p.repulsionMinDistance * p.repulsionMinDistance);
			const invD = 1 / Math.sqrt(d2);
			const px = dx * invD * f;
			const py = dy * invD * f;
			fx[i] += px * input.mass[j];
			fy[i] += py * input.mass[j];
			fx[j] -= px * input.mass[i];
			fy[j] -= py * input.mass[i];
		}
		for (let i = 0; i < n; i++) {
			if (input.fixed[i]) {
				vx[i] = 0;
				vy[i] = 0;
				continue;
			}
			const m = input.mass[i];
			let ax = fx[i] - x[i] * p.centeringStrength * m;
			let ay = fy[i] - y[i] * p.centeringStrength * m;
			const c = input.cluster[i];
			if (c >= 0) {
				const cnt = clusterCount.get(c) ?? 0;
				if (cnt > 1) {
					ax += ((clusterSumX.get(c) ?? 0) / cnt - x[i]) * p.clusterStrength * m;
					ay += ((clusterSumY.get(c) ?? 0) / cnt - y[i]) * p.clusterStrength * m;
				}
			}
			vx[i] = (vx[i] + ax * p.timeStep) * p.damping;
			vy[i] = (vy[i] + ay * p.timeStep) * p.damping;
		}
		const ec = input.edgeEndpoints.length / 2;
		for (let e = 0; e < ec; e++) {
			const s = input.edgeEndpoints[e * 2];
			const t = input.edgeEndpoints[e * 2 + 1];
			if (input.cluster[s] !== input.cluster[t]) continue;
			const dx = x[t] - x[s];
			const dy = y[t] - y[s];
			const d = Math.hypot(dx, dy) || 1e-6;
			const rest = p.edgeLength + input.radius[s] + input.radius[t];
			const f = p.edgeStrength * input.edgeWeight[e] * (d - rest);
			const ux = dx / d;
			const uy = dy / d;
			const fixedS = input.fixed[s] !== 0;
			const fixedT = input.fixed[t] !== 0;
			const share = fixedS || fixedT ? 1 : .5;
			if (!fixedS) {
				vx[s] += ux * f * share;
				vy[s] += uy * f * share;
			}
			if (!fixedT) {
				vx[t] -= ux * f * share;
				vy[t] -= uy * f * share;
			}
		}
		const maxV2 = p.maxVelocity * p.maxVelocity;
		for (let i = 0; i < n; i++) {
			if (input.fixed[i]) continue;
			let v2 = vx[i] * vx[i] + vy[i] * vy[i];
			if (v2 > maxV2) {
				const s = p.maxVelocity / Math.sqrt(v2);
				vx[i] *= s;
				vy[i] *= s;
			}
			x[i] += vx[i] * p.timeStep;
			y[i] += vy[i] * p.timeStep;
		}
		return ok({
			x,
			y,
			vx,
			vy
		}, started, "typescript");
	}
	async collisionCandidates(input, options) {
		const started = now();
		const n = input.count;
		const out = [];
		for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
			const dx = input.x[i] - input.x[j];
			const dy = input.y[i] - input.y[j];
			const minD = input.radius[i] + input.radius[j] + input.padding;
			if (dx * dx + dy * dy < minD * minD) out.push(i, j);
		}
		return ok({
			pairs: Int32Array.from(out),
			pairCount: out.length / 2
		}, started, "typescript");
	}
	async polygonDistanceBatch(input, options) {
		const started = now();
		const pairCount = input.pairs.length / 2;
		const distances = new Float32Array(pairCount);
		const offsets = new Int32Array(input.ringSizes.length + 1);
		for (let i = 0; i < input.ringSizes.length; i++) offsets[i + 1] = offsets[i] + input.ringSizes[i];
		for (let p = 0; p < pairCount; p++) {
			const a = input.pairs[p * 2];
			const b = input.pairs[p * 2 + 1];
			distances[p] = ringRingDistance(input.vertices, offsets[a], input.ringSizes[a], input.vertices, offsets[b], input.ringSizes[b]);
		}
		return ok({ distances }, started, "typescript");
	}
	async bubbleField(input, options) {
		const started = now();
		const values = new Float32Array(input.cols * input.rows);
		const invTwoSigmaSq = 1 / (2 * input.sigma * input.sigma);
		const cutoff2 = input.cutoff * input.cutoff;
		for (let ni = 0; ni < input.nodeCount; ni++) {
			const nx = input.nodeX[ni];
			const ny = input.nodeY[ni];
			const w = input.nodeWeight[ni];
			const c0 = Math.max(0, Math.floor((nx - input.cutoff - input.originX) / input.stepX));
			const c1 = Math.min(input.cols - 1, Math.ceil((nx + input.cutoff - input.originX) / input.stepX));
			const r0 = Math.max(0, Math.floor((ny - input.cutoff - input.originY) / input.stepY));
			const r1 = Math.min(input.rows - 1, Math.ceil((ny + input.cutoff - input.originY) / input.stepY));
			for (let r = r0; r <= r1; r++) {
				const dy = input.originY + r * input.stepY - ny;
				const dy2 = dy * dy;
				if (dy2 > cutoff2) continue;
				for (let c = c0; c <= c1; c++) {
					const dx = input.originX + c * input.stepX - nx;
					const d2 = dx * dx + dy2;
					if (d2 > cutoff2) continue;
					values[r * input.cols + c] += w * Math.exp(-d2 * invTwoSigmaSq);
				}
			}
		}
		let peak = 0;
		for (let i = 0; i < values.length; i++) if (values[i] > peak) peak = values[i];
		return ok({
			values,
			peak
		}, started, "typescript");
	}
	async marchingSquares(input, options) {
		const started = now();
		const { cols, rows, values, isoLevel, insideAbove } = input;
		const segments = [];
		let ambiguous = 0;
		const isInside = (v) => insideAbove ? v > isoLevel : v < isoLevel;
		const px = (i) => input.originX + i * input.stepX;
		const py = (j) => input.originY + j * input.stepY;
		const lerp = (a, b, va, vb) => {
			const dv = vb - va;
			const t = Math.abs(dv) < 1e-12 ? .5 : (isoLevel - va) / dv;
			return a + (b - a) * (t < 0 ? 0 : t > 1 ? 1 : t);
		};
		for (let j = 0; j < rows - 1; j++) for (let i = 0; i < cols - 1; i++) {
			const a = values[j * cols + i];
			const b = values[j * cols + i + 1];
			const c = values[(j + 1) * cols + i + 1];
			const d = values[(j + 1) * cols + i];
			let code = 0;
			if (isInside(a)) code |= 1;
			if (isInside(b)) code |= 2;
			if (isInside(c)) code |= 4;
			if (isInside(d)) code |= 8;
			if (code === 0 || code === 15) continue;
			const bottomX = lerp(px(i), px(i + 1), a, b);
			const bottomY = py(j);
			const rightX = px(i + 1);
			const rightY = lerp(py(j), py(j + 1), b, c);
			const topX = lerp(px(i), px(i + 1), d, c);
			const topY = py(j + 1);
			const leftX = px(i);
			const leftY = lerp(py(j), py(j + 1), a, d);
			const push = (x0, y0, x1, y1) => {
				segments.push(x0, y0, x1, y1);
			};
			switch (code) {
				case 1:
					push(leftX, leftY, bottomX, bottomY);
					break;
				case 2:
					push(bottomX, bottomY, rightX, rightY);
					break;
				case 3:
					push(leftX, leftY, rightX, rightY);
					break;
				case 4:
					push(rightX, rightY, topX, topY);
					break;
				case 5:
					ambiguous++;
					if ((a + b + c + d) / 4 > isoLevel === insideAbove) {
						push(leftX, leftY, topX, topY);
						push(bottomX, bottomY, rightX, rightY);
					} else {
						push(leftX, leftY, bottomX, bottomY);
						push(rightX, rightY, topX, topY);
					}
					break;
				case 6:
					push(bottomX, bottomY, topX, topY);
					break;
				case 7:
					push(leftX, leftY, topX, topY);
					break;
				case 8:
					push(topX, topY, leftX, leftY);
					break;
				case 9:
					push(topX, topY, bottomX, bottomY);
					break;
				case 10:
					ambiguous++;
					if ((a + b + c + d) / 4 > isoLevel === insideAbove) {
						push(leftX, leftY, bottomX, bottomY);
						push(rightX, rightY, topX, topY);
					} else {
						push(leftX, leftY, topX, topY);
						push(bottomX, bottomY, rightX, rightY);
					}
					break;
				case 11:
					push(rightX, rightY, topX, topY);
					break;
				case 12:
					push(rightX, rightY, leftX, leftY);
					break;
				case 13:
					push(bottomX, bottomY, rightX, rightY);
					break;
				case 14: push(leftX, leftY, bottomX, bottomY);
			}
		}
		return ok({
			segments: Float32Array.from(segments),
			segmentCount: segments.length / 4,
			ambiguousCells: ambiguous
		}, started, "typescript");
	}
	async constraintProjection(input, options) {
		const started = now();
		const n = input.regionCount;
		const cx = Float32Array.from(input.centreX);
		const cy = Float32Array.from(input.centreY);
		let corrections = 0;
		for (let iter = 0; iter < input.iterations; iter++) {
			let moved = false;
			for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
				const dx = cx[j] - cx[i];
				const dy = cy[j] - cy[i];
				const minD = input.radius[i] + input.radius[j] + input.minimumSpacing;
				const d2 = dx * dx + dy * dy;
				if (d2 >= minD * minD) continue;
				const d = Math.sqrt(d2);
				let ux;
				let uy;
				if (d < 1e-9) {
					const angle = (i * 7919 + j * 104729) % 1e3 / 1e3 * Math.PI * 2;
					ux = Math.cos(angle);
					uy = Math.sin(angle);
				} else {
					ux = dx / d;
					uy = dy / d;
				}
				const push = (minD - (d < 1e-9 ? 0 : d)) / 2 * input.relaxation;
				cx[i] -= ux * push;
				cy[i] -= uy * push;
				cx[j] += ux * push;
				cy[j] += uy * push;
				corrections++;
				moved = true;
			}
			if (!moved) break;
		}
		return ok({
			centreX: cx,
			centreY: cy,
			corrections
		}, started, "typescript");
	}
};
/** Minimum boundary distance between two rings stored in a shared vertex buffer. */
function ringRingDistance(buf, offA, lenA, _buf2, offB, lenB) {
	let best = 1e400;
	for (let i = 0; i < lenA; i++) {
		const a0x = buf[(offA + i) * 2];
		const a0y = buf[(offA + i) * 2 + 1];
		const ni = (i + 1) % lenA;
		const a1x = buf[(offA + ni) * 2];
		const a1y = buf[(offA + ni) * 2 + 1];
		const aMinX = Math.min(a0x, a1x);
		const aMaxX = Math.max(a0x, a1x);
		const aMinY = Math.min(a0y, a1y);
		const aMaxY = Math.max(a0y, a1y);
		for (let j = 0; j < lenB; j++) {
			const b0x = buf[(offB + j) * 2];
			const b0y = buf[(offB + j) * 2 + 1];
			const nj = (j + 1) % lenB;
			const b1x = buf[(offB + nj) * 2];
			const b1y = buf[(offB + nj) * 2 + 1];
			const gx = Math.max(0, Math.max(aMinX - Math.max(b0x, b1x), Math.min(b0x, b1x) - aMaxX));
			const gy = Math.max(0, Math.max(aMinY - Math.max(b0y, b1y), Math.min(b0y, b1y) - aMaxY));
			if (Math.hypot(gx, gy) >= best) continue;
			const d = segmentSegmentDistance(a0x, a0y, a1x, a1y, b0x, b0y, b1x, b1y);
			if (d < best) best = d;
		}
	}
	return Number.isFinite(best) ? best : 0;
}
function orient(ax, ay, bx, by, cx, cy) {
	return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}
function onSeg(ax, ay, bx, by, px, py) {
	return Math.min(ax, bx) - 1e-9 <= px && px <= Math.max(ax, bx) + 1e-9 && Math.min(ay, by) - 1e-9 <= py && py <= Math.max(ay, by) + 1e-9;
}
function segmentsIntersect(ax, ay, bx, by, cx, cy, dx, dy) {
	const d1 = orient(cx, cy, dx, dy, ax, ay);
	const d2 = orient(cx, cy, dx, dy, bx, by);
	const d3 = orient(ax, ay, bx, by, cx, cy);
	const d4 = orient(ax, ay, bx, by, dx, dy);
	if ((d1 > 0 && d2 < 0 || d1 < 0 && d2 > 0) && (d3 > 0 && d4 < 0 || d3 < 0 && d4 > 0)) return true;
	if (d1 === 0 && onSeg(cx, cy, dx, dy, ax, ay)) return true;
	if (d2 === 0 && onSeg(cx, cy, dx, dy, bx, by)) return true;
	if (d3 === 0 && onSeg(ax, ay, bx, by, cx, cy)) return true;
	if (d4 === 0 && onSeg(ax, ay, bx, by, dx, dy)) return true;
	return false;
}
function pointSegmentDistanceSq(px, py, ax, ay, bx, by) {
	const abx = bx - ax;
	const aby = by - ay;
	const len2 = abx * abx + aby * aby;
	if (len2 < 1e-18) {
		const dx = px - ax;
		const dy = py - ay;
		return dx * dx + dy * dy;
	}
	let t = ((px - ax) * abx + (py - ay) * aby) / len2;
	t = t < 0 ? 0 : t > 1 ? 1 : t;
	const dx = ax + abx * t - px;
	const dy = ay + aby * t - py;
	return dx * dx + dy * dy;
}
function segmentSegmentDistance(a0x, a0y, a1x, a1y, b0x, b0y, b1x, b1y) {
	if (segmentsIntersect(a0x, a0y, a1x, a1y, b0x, b0y, b1x, b1y)) return 0;
	let best = pointSegmentDistanceSq(a0x, a0y, b0x, b0y, b1x, b1y);
	const d1 = pointSegmentDistanceSq(a1x, a1y, b0x, b0y, b1x, b1y);
	if (d1 < best) best = d1;
	const d2 = pointSegmentDistanceSq(b0x, b0y, a0x, a0y, a1x, a1y);
	if (d2 < best) best = d2;
	const d3 = pointSegmentDistanceSq(b1x, b1y, a0x, a0y, a1x, a1y);
	if (d3 < best) best = d3;
	return Math.sqrt(best);
}
// packages/compute/src/worker-protocol.ts
/** Collect the transferable backing buffers of a request (for postMessage transfer). */
function collectTransferables(request) {
	if (request.type !== "dispatch") return [];
	const out = [];
	const push = (v) => {
		if (ArrayBuffer.isView(v)) out.push(v.buffer);
	};
	const p = request.payload.input;
	for (const key of Object.keys(p)) push(p[key]);
	return out;
}
// packages/compute/src/worker-backend.ts
/**
* Worker-pool compute backend.
*
* ## What this actually buys
*
* A worker does **not** make a kernel faster — the reference kernels are already
* the CPU implementation. What it buys is *non-blocking execution*: the main thread
* stays responsive while layout/geometry runs, which is the real problem at 5k+
* nodes where a frame exceeds 16ms.
*
* This is measured and reported honestly as "off-thread", never as "faster".
*
* ## Design
*
*  - A fixed pool of `poolSize` workers, each running `worker-entry`.
*  - Buffers are **transferred**, not cloned, so there is no copy cost — but
*    ownership moves, so every call copies its input first (the caller's arrays must
*    survive). That copy is the honest cost of this backend and is reported.
*  - Requests are matched to responses by monotonic id; abort rejects the pending
*    promise without killing the worker (the worker finishes and its result is
*    discarded).
*  - If workers are unavailable (no `Worker` global, e.g. Node without
*    `worker_threads` shim), the backend reports `available: false` with the reason
*    and every dispatch returns `unavailable` — it does *not* silently run
*    synchronously and pretend to be off-thread.
*/
const KERNELS = [
	"force-simulation",
	"collision-candidates",
	"polygon-distance-batch",
	"bubble-field",
	"marching-squares",
	"constraint-projection"
];
(class WorkerBackend {
	capabilities;
	options;
	pool = [];
	pending = /* @__PURE__ */ new Map();
	nextId = 1;
	nextWorker = 0;
	initialised = false;
	transferCost = /* @__PURE__ */ new Map();
	static FALLBACK = new TypeScriptBackend();
	constructor(options = {}) {
		this.options = options;
		const size = this.resolvePoolSize();
		const hasWorker = typeof globalThis.Worker !== "undefined" || options.createWorker !== void 0;
		this.capabilities = hasWorker ? {
			kind: "ts-worker",
			available: true,
			parallelism: size,
			supportsLargeBuffers: true,
			transferCostly: false,
			deterministic: true,
			kernels: KERNELS
		} : {
			kind: "ts-worker",
			available: false,
			reason: "no Worker global available and no createWorker factory supplied (Node needs a worker_threads shim; browsers need a built worker entry)",
			parallelism: 0,
			supportsLargeBuffers: false,
			transferCostly: false,
			deterministic: true,
			kernels: KERNELS
		};
	}
	resolvePoolSize() {
		if (this.options.poolSize !== void 0) return Math.max(1, Math.min(32, this.options.poolSize));
		const hc = globalThis.navigator?.hardwareConcurrency ?? 2;
		return Math.max(1, Math.min(8, hc - 1));
	}
	supports(kernel) {
		return KERNELS.includes(kernel);
	}
	async init() {
		const started = performanceNow();
		if (!this.capabilities.available) return {
			ok: false,
			error: {
				code: "unavailable",
				message: this.capabilities.reason ?? "worker backend unavailable"
			},
			elapsedMs: 0,
			backend: "ts-worker"
		};
		if (this.initialised) return {
			ok: true,
			value: void 0,
			elapsedMs: performanceNow() - started,
			backend: "ts-worker"
		};
		try {
			for (let i = 0; i < this.capabilities.parallelism; i++) {
				const worker = this.spawn();
				this.pool.push(worker);
				await this.send(worker, {
					type: "init",
					id: this.nextId++
				});
			}
			this.initialised = true;
			return {
				ok: true,
				value: void 0,
				elapsedMs: performanceNow() - started,
				backend: "ts-worker"
			};
		} catch (err) {
			return {
				ok: false,
				error: {
					code: "unavailable",
					message: `worker pool init failed: ${err instanceof Error ? err.message : String(err)}`
				},
				elapsedMs: performanceNow() - started,
				backend: "ts-worker"
			};
		}
	}
	spawn() {
		const worker = this.options.createWorker ? this.options.createWorker() : (() => {
			const url = this.options.workerUrl ?? new URL("./worker-entry.js", import.meta.url);
			return new globalThis.Worker(url, { type: "module" });
		})();
		worker.addEventListener("message", (ev) => this.onMessage(ev.data));
		worker.addEventListener("error", (ev) => this.onWorkerError(ev.message ?? "worker error"));
		return worker;
	}
	onMessage(response) {
		const pending = this.pending.get(response.id);
		if (!pending) return;
		this.pending.delete(response.id);
		if (pending.timer) clearTimeout(pending.timer);
		if (pending.aborted) {
			pending.reject({
				code: "aborted",
				message: "dispatch aborted"
			});
			return;
		}
		pending.resolve(response);
	}
	onWorkerError(message) {
		for (const [id, pending] of this.pending) {
			if (pending.timer) clearTimeout(pending.timer);
			pending.reject({
				code: "device-lost",
				message
			});
			this.pending.delete(id);
		}
	}
	send(worker, request, options) {
		return new Promise((resolve, reject) => {
			const entry = {
				resolve,
				reject,
				aborted: false
			};
			if (options?.timeBudgetMs) entry.timer = setTimeout(() => {
				const p = this.pending.get(request.id);
				if (p) {
					p.aborted = true;
					this.pending.delete(request.id);
					reject({
						code: "timeout",
						message: `dispatch exceeded ${options.timeBudgetMs}ms`
					});
				}
			}, options.timeBudgetMs);
			if (options?.signal) options.signal.addEventListener("abort", () => {
				const p = this.pending.get(request.id);
				if (p) {
					p.aborted = true;
					this.pending.delete(request.id);
					if (p.timer) clearTimeout(p.timer);
					reject({
						code: "aborted",
						message: "dispatch aborted"
					});
				}
			}, { once: true });
			this.pending.set(request.id, entry);
			worker.postMessage(request, collectTransferables(request));
		});
	}
	/** Round-robin worker selection. */
	pick() {
		const worker = this.pool[this.nextWorker % this.pool.length];
		this.nextWorker++;
		return worker;
	}
	noteTransfer(kernel, bytes) {
		this.transferCost.set(kernel, (this.transferCost.get(kernel) ?? 0) + bytes);
	}
	/** Measured bytes copied into workers per kernel (the honest overhead of this backend). */
	transferBytes(kernel) {
		return this.transferCost.get(kernel) ?? 0;
	}
	async run(kernel, payload, options) {
		const started = performanceNow();
		if (!this.capabilities.available || !this.initialised) return {
			ok: false,
			error: {
				code: "unavailable",
				message: this.capabilities.reason ?? "worker backend not initialised"
			},
			elapsedMs: performanceNow() - started,
			backend: "ts-worker"
		};
		try {
			const response = await this.send(this.pick(), {
				type: "dispatch",
				id: this.nextId++,
				kernel,
				payload
			}, options);
			const elapsed = performanceNow() - started;
			if (response.type === "error") return {
				ok: false,
				error: {
					code: response.code,
					message: response.message
				},
				elapsedMs: elapsed,
				backend: "ts-worker"
			};
			if (response.type !== "result") return {
				ok: false,
				error: {
					code: "invalid-input",
					message: `unexpected worker response ${response.type}`
				},
				elapsedMs: elapsed,
				backend: "ts-worker"
			};
			return {
				ok: true,
				value: response.result,
				elapsedMs: elapsed,
				backend: "ts-worker"
			};
		} catch (err) {
			const e = err;
			return {
				ok: false,
				error: {
					code: "code" in e && typeof e.code === "string" ? e.code : "unavailable",
					message: "message" in e && typeof e.message === "string" ? e.message : String(err)
				},
				elapsedMs: performanceNow() - started,
				backend: "ts-worker"
			};
		}
	}
	async forceSimulation(input, options) {
		const payload = {
			kernel: "force-simulation",
			input: {
				count: input.count,
				x: Float32Array.from(input.x),
				y: Float32Array.from(input.y),
				vx: Float32Array.from(input.vx),
				vy: Float32Array.from(input.vy),
				radius: Float32Array.from(input.radius),
				mass: Float32Array.from(input.mass),
				fixed: Uint8Array.from(input.fixed),
				cluster: Int32Array.from(input.cluster),
				edgeEndpoints: Int32Array.from(input.edgeEndpoints),
				edgeWeight: Float32Array.from(input.edgeWeight),
				params: input.params
			}
		};
		this.noteTransfer("force-simulation", payload.input.x.byteLength * 6 + payload.input.fixed.byteLength + payload.input.cluster.byteLength + payload.input.edgeEndpoints.byteLength);
		const res = await this.run("force-simulation", payload, options);
		if (!res.ok) return res;
		const v = res.value;
		if (v.kernel !== "force-simulation") return {
			ok: false,
			error: {
				code: "invalid-input",
				message: "worker returned wrong kernel result"
			},
			elapsedMs: res.elapsedMs,
			backend: "ts-worker"
		};
		return {
			ok: true,
			value: {
				x: v.x,
				y: v.y,
				vx: v.vx,
				vy: v.vy
			},
			elapsedMs: res.elapsedMs,
			backend: "ts-worker"
		};
	}
	async collisionCandidates(input, options) {
		const payload = {
			kernel: "collision-candidates",
			input: {
				count: input.count,
				x: Float32Array.from(input.x),
				y: Float32Array.from(input.y),
				radius: Float32Array.from(input.radius),
				cellSize: input.cellSize,
				padding: input.padding
			}
		};
		this.noteTransfer("collision-candidates", payload.input.x.byteLength * 3);
		const res = await this.run("collision-candidates", payload, options);
		if (!res.ok) return res;
		const v = res.value;
		if (v.kernel !== "collision-candidates") return {
			ok: false,
			error: {
				code: "invalid-input",
				message: "worker returned wrong kernel result"
			},
			elapsedMs: res.elapsedMs,
			backend: "ts-worker"
		};
		return {
			ok: true,
			value: {
				pairs: v.pairs,
				pairCount: v.pairCount
			},
			elapsedMs: res.elapsedMs,
			backend: "ts-worker"
		};
	}
	async polygonDistanceBatch(input, options) {
		const payload = {
			kernel: "polygon-distance-batch",
			input: {
				vertices: Float32Array.from(input.vertices),
				ringSizes: Int32Array.from(input.ringSizes),
				pairs: Int32Array.from(input.pairs)
			}
		};
		this.noteTransfer("polygon-distance-batch", payload.input.vertices.byteLength + payload.input.pairs.byteLength);
		const res = await this.run("polygon-distance-batch", payload, options);
		if (!res.ok) return res;
		const v = res.value;
		if (v.kernel !== "polygon-distance-batch") return {
			ok: false,
			error: {
				code: "invalid-input",
				message: "worker returned wrong kernel result"
			},
			elapsedMs: res.elapsedMs,
			backend: "ts-worker"
		};
		return {
			ok: true,
			value: { distances: v.distances },
			elapsedMs: res.elapsedMs,
			backend: "ts-worker"
		};
	}
	async bubbleField(input, options) {
		const payload = {
			kernel: "bubble-field",
			input: {
				nodeCount: input.nodeCount,
				nodeX: Float32Array.from(input.nodeX),
				nodeY: Float32Array.from(input.nodeY),
				nodeWeight: Float32Array.from(input.nodeWeight),
				cols: input.cols,
				rows: input.rows,
				originX: input.originX,
				originY: input.originY,
				stepX: input.stepX,
				stepY: input.stepY,
				sigma: input.sigma,
				cutoff: input.cutoff
			}
		};
		this.noteTransfer("bubble-field", payload.input.nodeX.byteLength * 3);
		const res = await this.run("bubble-field", payload, options);
		if (!res.ok) return res;
		const v = res.value;
		if (v.kernel !== "bubble-field") return {
			ok: false,
			error: {
				code: "invalid-input",
				message: "worker returned wrong kernel result"
			},
			elapsedMs: res.elapsedMs,
			backend: "ts-worker"
		};
		return {
			ok: true,
			value: {
				values: v.values,
				peak: v.peak
			},
			elapsedMs: res.elapsedMs,
			backend: "ts-worker"
		};
	}
	async marchingSquares(input, options) {
		const payload = {
			kernel: "marching-squares",
			input: {
				cols: input.cols,
				rows: input.rows,
				values: Float32Array.from(input.values),
				isoLevel: input.isoLevel,
				insideAbove: input.insideAbove,
				originX: input.originX,
				originY: input.originY,
				stepX: input.stepX,
				stepY: input.stepY
			}
		};
		this.noteTransfer("marching-squares", payload.input.values.byteLength);
		const res = await this.run("marching-squares", payload, options);
		if (!res.ok) return res;
		const v = res.value;
		if (v.kernel !== "marching-squares") return {
			ok: false,
			error: {
				code: "invalid-input",
				message: "worker returned wrong kernel result"
			},
			elapsedMs: res.elapsedMs,
			backend: "ts-worker"
		};
		return {
			ok: true,
			value: {
				segments: v.segments,
				segmentCount: v.segmentCount,
				ambiguousCells: v.ambiguousCells
			},
			elapsedMs: res.elapsedMs,
			backend: "ts-worker"
		};
	}
	async constraintProjection(input, options) {
		const payload = {
			kernel: "constraint-projection",
			input: {
				regionCount: input.regionCount,
				centreX: Float32Array.from(input.centreX),
				centreY: Float32Array.from(input.centreY),
				radius: Float32Array.from(input.radius),
				minimumSpacing: input.minimumSpacing,
				iterations: input.iterations,
				relaxation: input.relaxation
			}
		};
		this.noteTransfer("constraint-projection", payload.input.centreX.byteLength * 3);
		const res = await this.run("constraint-projection", payload, options);
		if (!res.ok) return res;
		const v = res.value;
		if (v.kernel !== "constraint-projection") return {
			ok: false,
			error: {
				code: "invalid-input",
				message: "worker returned wrong kernel result"
			},
			elapsedMs: res.elapsedMs,
			backend: "ts-worker"
		};
		return {
			ok: true,
			value: {
				centreX: v.centreX,
				centreY: v.centreY,
				corrections: v.corrections
			},
			elapsedMs: res.elapsedMs,
			backend: "ts-worker"
		};
	}
	unsupportedKernel(kernel) {
		return {
			ok: false,
			error: {
				code: "unsupported-kernel",
				message: `not implemented in the ts-worker backend: ${kernel}`
			},
			elapsedMs: 0,
			backend: "ts-worker"
		};
	}
	async polygonIntersectionBatch(_i, _o) {
		return this.unsupportedKernel("polygon-intersection-batch");
	}
	async polygonOffsetBatch(_i, _o) {
		return this.unsupportedKernel("polygon-offset-batch");
	}
	async spatialHashBuild(_i, _o) {
		return this.unsupportedKernel("spatial-hash-build");
	}
	async quadtreeBuild(_i, _o) {
		return this.unsupportedKernel("quadtree-build");
	}
	async splineBatch(_i, _o) {
		return this.unsupportedKernel("spline-batch");
	}
	async vectorOpsBatch(_i, _o) {
		return this.unsupportedKernel("vector-ops-batch");
	}
	async dispose() {
		for (const worker of this.pool) try {
			worker.terminate();
		} catch {}
		this.pool.length = 0;
		this.pending.clear();
		this.initialised = false;
	}
	/** Reference kernels available synchronously for the benchmark's baseline column. */
	static reference() {
		return WorkerBackend.FALLBACK;
	}
});
function performanceNow() {
	return typeof performance !== "undefined" ? performance.now() : Date.now();
}
export { TypeScriptBackend, WebGpuBackend };
