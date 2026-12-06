# Heterogeneous Compute Benchmark

- WebGPU available: false
- WASM SIMD: false
- WASM threads: true
- hardwareConcurrency: 28

## force-simulation

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 2000 | 6.226 | n/a | n/a | 6.242 | 7.974 |
| wasm | 2000 | 3.178 | 0.004 | 0.020 | 3.179 | 3.248 |
| wasm-simd | 2000 | 3.213 | 0.002 | 0.007 | 3.215 | 3.314 |
| ts-worker | 2000 | 11.949 | n/a | n/a | 11.997 | 14.244 |

## collision-candidates

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 600 | 0.488 | n/a | n/a | 0.490 | 0.706 |
| wasm | 600 | 0.122 | 0.001 | 0.003 | 0.123 | 0.132 |
| wasm-simd | 600 | 0.130 | 0.000 | 0.003 | 0.132 | 0.147 |
| ts-worker | 600 | 1.194 | n/a | n/a | 1.222 | 1.852 |

## polygon-distance-batch

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 120 | 0.977 | n/a | n/a | 0.979 | 1.558 |
| wasm | 120 | 0.427 | 0.001 | 0.002 | 0.428 | 0.489 |
| wasm-simd | 120 | 0.752 | 0.000 | 0.076 | 0.756 | 0.930 |
| ts-worker | 120 | 2.361 | n/a | n/a | 2.384 | 2.988 |

## polygon-intersection-batch

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 64 | 0.024 | n/a | n/a | 0.025 | 0.029 |
| wasm | 64 | 0.007 | 0.000 | 0.000 | 0.008 | 0.009 |
| wasm-simd | 64 | 0.009 | 0.000 | 0.000 | 0.010 | 0.016 |

## polygon-offset-batch

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 64 | 0.081 | n/a | n/a | 0.082 | 0.089 |
| wasm | 64 | 0.009 | 0.001 | 0.002 | 0.010 | 0.011 |
| wasm-simd | 64 | 0.015 | 0.000 | 0.000 | 0.016 | 0.029 |

## bubble-field

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 4096 | 2.893 | n/a | n/a | 2.894 | 2.955 |
| wasm | 4096 | 5.717 | 0.001 | 0.002 | 5.719 | 5.782 |
| wasm-simd | 4096 | 4.601 | 0.001 | 0.005 | 4.607 | 4.739 |
| ts-worker | 4096 | 5.397 | n/a | n/a | 5.425 | 7.024 |

## marching-squares

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 4096 | 0.343 | n/a | n/a | 0.348 | 0.504 |
| wasm | 4096 | 0.023 | 0.000 | 0.002 | 0.024 | 0.030 |
| wasm-simd | 4096 | 0.030 | 0.001 | 0.001 | 0.033 | 0.046 |
| ts-worker | 4096 | 0.933 | n/a | n/a | 0.958 | 1.127 |

## constraint-projection

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 8 | 0.037 | n/a | n/a | 0.039 | 0.097 |
| wasm | 8 | 0.004 | 0.001 | 0.000 | 0.005 | 0.006 |
| wasm-simd | 8 | 0.006 | 0.000 | 0.000 | 0.008 | 0.013 |
| ts-worker | 8 | 0.205 | n/a | n/a | 0.215 | 0.366 |

## spatial-hash-build

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 2000 | 0.079 | n/a | n/a | 0.080 | 0.204 |
| wasm | 2000 | 0.023 | 0.001 | 0.009 | 0.024 | 0.027 |
| wasm-simd | 2000 | 0.041 | 0.001 | 0.041 | 0.045 | 0.058 |

## quadtree-build

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 2000 | 0.505 | n/a | n/a | 0.507 | 0.991 |

## spline-batch

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 64 | 0.055 | n/a | n/a | 0.056 | 0.113 |
| wasm | 64 | 0.005 | 0.000 | 0.001 | 0.006 | 0.007 |
| wasm-simd | 64 | 0.008 | 0.000 | 0.002 | 0.009 | 0.015 |

## vector-ops-batch

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 2000 | 0.032 | n/a | n/a | 0.033 | 0.067 |
| wasm | 2000 | 0.008 | 0.001 | 0.002 | 0.008 | 0.010 |
| wasm-simd | 2000 | 0.010 | 0.000 | 0.002 | 0.012 | 0.019 |

## Winners vs TypeScript reference

| Kernel | Fastest backend | Total ms | Speedup vs TypeScript |
|---|---|---:|---:|
| force-simulation | wasm | 3.179 | 1.96x |
| collision-candidates | wasm | 0.123 | 3.99x |
| polygon-distance-batch | wasm | 0.428 | 2.29x |
| polygon-intersection-batch | wasm | 0.008 | 3.15x |
| polygon-offset-batch | wasm | 0.010 | 8.34x |
| bubble-field | typescript | 2.894 | 1.00x |
| marching-squares | wasm | 0.024 | 14.36x |
| constraint-projection | wasm | 0.005 | 8.07x |
| spatial-hash-build | wasm | 0.024 | 3.36x |
| quadtree-build | typescript | 0.507 | 1.00x |
| spline-batch | wasm | 0.006 | 9.70x |
| vector-ops-batch | wasm | 0.008 | 3.95x |

## Notes

- WebGPU unavailable in this environment; GPU kernels were not measured.
- WASM SIMD unavailable; the SIMD backend was not measured.