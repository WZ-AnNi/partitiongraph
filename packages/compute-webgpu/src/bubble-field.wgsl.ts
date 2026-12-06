import type { BubbleFieldInput } from "@partitiongraph/compute";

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
export const BUBBLE_FIELD_ENTRY_POINT = "bubble_field";

/** Workgroup shape: 8x8 = 64 invocations, one invocation per grid cell. */
export const BUBBLE_FIELD_WORKGROUP_X = 8;
export const BUBBLE_FIELD_WORKGROUP_Y = 8;

/** Size of the `BubbleParams` uniform block in bytes (must stay a multiple of 16). */
export const BUBBLE_FIELD_PARAMS_BYTES = 48;

/** Size of one `BubbleNode` in the node storage buffer, in bytes. */
export const BUBBLE_FIELD_NODE_STRIDE_BYTES = 16;

/** Stable cache key for the compiled pipeline (shader revision + entry point). */
export const BUBBLE_FIELD_PIPELINE_KEY = "bubble-field/v1/" + BUBBLE_FIELD_ENTRY_POINT;

/** The shader source handed to `device.createShaderModule({ code })`. */
export const BUBBLE_FIELD_WGSL: string = `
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
export function packBubbleFieldParams(input: BubbleFieldInput): ArrayBuffer {
  const buffer = new ArrayBuffer(BUBBLE_FIELD_PARAMS_BYTES);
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
  // Precomputed on the host so the inner loop keeps a single multiply.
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
export function packBubbleFieldNodes(input: BubbleFieldInput): Float32Array {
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
export function bubbleFieldDispatchSize(cols: number, rows: number): { x: number; y: number } {
  return {
    x: Math.ceil(cols / BUBBLE_FIELD_WORKGROUP_X),
    y: Math.ceil(rows / BUBBLE_FIELD_WORKGROUP_Y),
  };
}
