/**
 * WebGPU compute backend — public API.
 *
 * The supported surface is {@link WebGpuBackend} plus the option/timing types its
 * methods reference. Kernel details (device manager, WGSL source, packing helpers) live
 * on the `./internal` entry so they cannot be mistaken for supported API.
 */

export { WebGpuBackend } from "./webgpu-backend.js";
export type { WebGpuBackendOptions, BubbleFieldTimings } from "./webgpu-backend.js";
