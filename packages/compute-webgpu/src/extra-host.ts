/**
 * Host-side helpers for the WebGPU extra kernels. Pure functions, unit-testable in
 * Node with no GPU present.
 */

/** Prefix-sum vertex offsets for a packed ring list (matches the TypeScript kernel). */
export function ringOffsets(sizes: Int32Array): Int32Array {
  const off = new Int32Array(sizes.length + 1);
  for (let i = 0; i < sizes.length; i++) off[i + 1] = off[i] + sizes[i];
  return off;
}

export interface Dispatch1D {
  readonly workgroups: number;
  readonly threads: number;
}

/** 1D dispatch size for `count` invocations at the given workgroup size. */
export function dispatch1D(count: number, workgroupSize = 64): Dispatch1D {
  const wg = Math.max(1, workgroupSize);
  const workgroups = Math.max(1, Math.ceil(count / wg));
  return { workgroups, threads: workgroups * wg };
}
