/**
 * WebGPU compute backend - package entry point.
 *
 * The package deliberately exports its internals (device manager, shader source,
 * packing helpers) because the GPU test drives the kernel directly and needs to
 * reason about buffer layout. The supported surface remains {@link WebGpuBackend}.
 */

export {
  WebGpuBackend,
  WEBGPU_KERNELS,
  UNSUPPORTED_KERNEL_MESSAGE,
  validateBubbleFieldInput,
} from "./webgpu-backend.js";
export type { BubbleFieldTimings, WebGpuBackendOptions } from "./webgpu-backend.js";

export {
  GpuDeviceManager,
  GPU_BUFFER_USAGE,
  GPU_MAP_MODE,
  getNavigatorGpu,
  measureMs,
  readAdapterInfo,
} from "./device.js";
export type {
  GpuAdapterInfoLike,
  GpuAdapterLike,
  GpuBindGroupLike,
  GpuBindGroupLayoutLike,
  GpuBufferLike,
  GpuCommandBufferLike,
  GpuCommandEncoderLike,
  GpuComputePassLike,
  GpuComputePipelineLike,
  GpuDeviceLike,
  GpuDeviceState,
  GpuInitResult,
  GpuLike,
  GpuLimitsLike,
  GpuPoolStats,
  GpuQueueLike,
  GpuShaderModuleLike,
} from "./device.js";

export {
  BUBBLE_FIELD_ENTRY_POINT,
  BUBBLE_FIELD_NODE_STRIDE_BYTES,
  BUBBLE_FIELD_PARAMS_BYTES,
  BUBBLE_FIELD_PIPELINE_KEY,
  BUBBLE_FIELD_WGSL,
  BUBBLE_FIELD_WORKGROUP_X,
  BUBBLE_FIELD_WORKGROUP_Y,
  bubbleFieldDispatchSize,
  packBubbleFieldNodes,
  packBubbleFieldParams,
} from "./bubble-field.wgsl.js";

export {
  FORCE_SIMULATION_ENTRY_POINT,
  FORCE_SIMULATION_PIPELINE_KEY,
  FORCE_SIMULATION_WGSL,
  COLLISION_CANDIDATES_ENTRY_POINT,
  COLLISION_CANDIDATES_WGSL,
} from "./force-simulation.wgsl.js";
export {
  buildCsr,
  packForceParams,
  packPositions,
  packVelocities,
  packMisc,
  packClusters,
  unpackForceResult,
  allocForceOut,
  unpackForceOut,
} from "./force-host.js";
