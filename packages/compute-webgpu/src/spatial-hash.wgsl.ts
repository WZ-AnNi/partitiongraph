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

export const SPATIAL_HASH_COUNT_WGSL = /* wgsl */ `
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

export const SPATIAL_HASH_SCATTER_WGSL = /* wgsl */ `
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

export const SPATIAL_HASH_COUNT_ENTRY_POINT = "spatial_hash_count";
export const SPATIAL_HASH_SCATTER_ENTRY_POINT = "spatial_hash_scatter";
export const SPATIAL_HASH_COUNT_PIPELINE_KEY = "webgpu:spatial-hash-count";
export const SPATIAL_HASH_SCATTER_PIPELINE_KEY = "webgpu:spatial-hash-scatter";
