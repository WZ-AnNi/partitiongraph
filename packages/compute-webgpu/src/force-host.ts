/**
 * Host-side preparation for the WebGPU force kernel.
 *
 * WebGPU has no float atomics, so the parallel accumulation problem is solved by
 * building **CSR adjacency on the host** and giving each node a fixed, ordered list
 * of the neighbours and edges it must process. This module owns that transformation
 * plus the uniform packing; it imports nothing from WebGPU, so it is unit-testable in
 * plain Node.
 *
 * The cost of building these lists is itself measured and reported: for a moving graph
 * it is the honest price of the GPU path, and at small n it is why the CPU wins.
 */

import type { ForceSimulationInput, ForceSimulationOutput, ForceParams } from "@partitiongraph/compute";

export interface CsrGraph {
  /** Packed as [offsets(n+1) | neighbour indices] to keep the storage-buffer count
   *  within the guaranteed per-stage limit of 8. */
  readonly neighbourData: Uint32Array;
  /** Number of neighbour entries (excluding the offset table). */
  readonly neighbourCount: number;
  /** Packed as [offsets(n+1) | opposite endpoint per incident edge]. */
  readonly edgeData: Uint32Array;
  /** Weight for each incident-edge entry. */
  readonly edgeWeightPerNode: Float32Array;
}

/**
 * Build CSR neighbour and incident-edge lists.
 *
 * Neighbours are found with a uniform grid whose cell size equals the repulsion
 * radius, so a node only compares against nearby candidates rather than all n. The
 * emitted lists are then **sorted ascending**, which is what makes the GPU kernel's
 * summation order deterministic.
 */
export function buildCsr(
  input: ForceSimulationInput,
  repulseRadius: number
): CsrGraph {
  const n = input.count;
  const xs = input.x;
  const ys = input.y;

  // ---- grid bucketing ----
  const cell = Math.max(1e-3, repulseRadius);
  const cols = new Map<number, number[]>();
  // Collision-free 2D key. A multiplicative hash collides, and a collision makes the
  // 3x3 neighbourhood search visit the SAME bucket twice, duplicating neighbours (and
  // therefore double-counting their repulsion). Biasing into a non-negative range and
  // packing col into the high word removes collisions for any realistic grid.
  const KEY_BIAS = 1 << 20;
  const keyOf = (cx: number, cy: number) => (cx + KEY_BIAS) * (2 * KEY_BIAS) + (cy + KEY_BIAS);
  const cellOf = (v: number) => Math.floor(v / cell);

  for (let i = 0; i < n; i++) {
    const k = keyOf(cellOf(xs[i]), cellOf(ys[i]));
    const bucket = cols.get(k);
    if (bucket) bucket.push(i);
    else cols.set(k, [i]);
  }

  // ---- neighbour lists (3x3 cell search) ----
  const neighbourLists: number[][] = new Array(n);
  let neighbourCount = 0;
  const r2 = repulseRadius * repulseRadius;
  for (let i = 0; i < n; i++) {
    const cx = cellOf(xs[i]);
    const cy = cellOf(ys[i]);
    const list: number[] = [];
    for (let oy = -1; oy <= 1; oy++) {
      for (let ox = -1; ox <= 1; ox++) {
        const bucket = cols.get(keyOf(cx + ox, cy + oy));
        if (!bucket) continue;
        for (const j of bucket) {
          if (j === i) continue;
          const dx = xs[i] - xs[j];
          const dy = ys[i] - ys[j];
          if (dx * dx + dy * dy <= r2) list.push(j);
        }
      }
    }
    // Defensive dedupe: a bucket can only be visited once with a collision-free key,
    // but deduping guarantees each neighbour appears exactly once regardless.
    const unique = list.filter((v, idx) => idx === 0 || v !== list[idx - 1]);
    // Ascending order is what makes the GPU reduction deterministic.
    unique.sort((a, b) => a - b);
    list.length = 0;
    neighbourLists[i] = unique;
    neighbourCount += unique.length;
  }

  // Pack [offsets(n+1) | indices] into one buffer.
  const offsets = new Uint32Array(n + 1);
  for (let i = 0; i < n; i++) offsets[i + 1] = offsets[i] + neighbourLists[i].length;
  const neighbourData = new Uint32Array(n + 1 + neighbourCount);
  neighbourData.set(offsets, 0);
  {
    let w = n + 1;
    for (let i = 0; i < n; i++) for (const j of neighbourLists[i]) neighbourData[w++] = j;
  }

  // ---- incident-edge lists ----
  const edgeCount = input.edgeEndpoints.length / 2;
  const perNodeEdges: Array<Array<{ other: number; weight: number }>> = new Array(n);
  for (let i = 0; i < n; i++) perNodeEdges[i] = [];
  for (let e = 0; e < edgeCount; e++) {
    const s = input.edgeEndpoints[e * 2];
    const t = input.edgeEndpoints[e * 2 + 1];
    const w = input.edgeWeight[e];
    if (s === t) {
      // A self-loop contributes a zero-length spring; the reference skips it because
      // d collapses to the epsilon. Emitting it twice would double-count, so skip.
      continue;
    }
    perNodeEdges[s].push({ other: t, weight: w });
    perNodeEdges[t].push({ other: s, weight: w });
  }

  // Pack [offsets(n+1) | opposite endpoints] into one buffer.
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
    for (let i = 0; i < n; i++) {
      for (const entry of perNodeEdges[i]) {
        edgeData[w++] = entry.other;
        edgeWeightPerNode[wi++] = entry.weight;
      }
    }
  }

  return {
    neighbourData,
    neighbourCount,
    edgeData,
    edgeWeightPerNode,
  };
}

/** Pack the force uniform block. Layout must match ForceParams in force-simulation.wgsl.ts. */
export function packForceParams(
  count: number,
  edgeCount: number,
  params: ForceParams,
  clusterCount: number,
  out: Float32Array = new Float32Array(16)
): Float32Array {
  // A separate u32 view over the SAME 16 slots lets integer fields be written without
  // float rounding. This is only valid because both views start at out.byteOffset,
  // which the assertion below pins.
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
  u[12] = count; // posStride
  u[13] = count; // velStride
  u[14] = Math.max(1, clusterCount); // clusterStride
  u[15] = count; // outStride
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
export function packClusters(
  input: ForceSimulationInput,
  clusterCount: number
): Float32Array {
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
export function packMisc(input: ForceSimulationInput, out?: Float32Array): Float32Array {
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
export function packPositions(input: ForceSimulationInput): Float32Array {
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
export function packVelocities(input: ForceSimulationInput): Float32Array {
  const n = input.count;
  const out = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) {
    out[i] = input.vx[i];
    out[n + i] = input.vy[i];
  }
  return out;
}

/** Unpack integrated positions and velocities back into the reference layout. */
export function unpackForceResult(
  positions: Float32Array,
  velocities: Float32Array,
  n: number
): { x: Float32Array; y: Float32Array; vx: Float32Array; vy: Float32Array } {
  const x = new Float32Array(n);
  const y = new Float32Array(n);
  const vx = new Float32Array(n);
  const vy = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    x[i] = positions[i];
    y[i] = positions[n + i];
    vx[i] = velocities[i];
    vy[i] = velocities[n + i];
  }
  return { x, y, vx, vy };
}

/** Dispatch geometry for `force_step`: one thread per node, 64 per workgroup. */
export function forceDispatchSize(count: number): { x: number; workgroups: number } {
  const workgroups = Math.max(1, Math.ceil(count / 64));
  return { x: workgroups * 64, workgroups };
}

/** Dispatch geometry for `collision_candidates`: one thread per ordered pair. */
export function collisionDispatchSize(count: number): { threads: number; workgroups: number } {
  const total = (count * (count - 1)) / 2;
  const workgroups = Math.max(1, Math.ceil(total / 64));
  return { threads: workgroups * 64, workgroups };
}

/**
 * Allocate the double-buffered output for the force kernel: [x'|y'|vx'|vy'], 4 blocks
 * of `count` floats. The kernel never writes its inputs, which is what makes multi-
 * workgroup dispatch race-free.
 */
export function allocForceOut(count: number): Float32Array {
  return new Float32Array(count * 4);
}

/** Decode the [x'|y'|vx'|vy'] output buffer into the public result shape. */
export function unpackForceOut(out: Float32Array, count: number): ForceSimulationOutput {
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
  return { x, y, vx, vy };
}
