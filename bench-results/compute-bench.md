# Heterogeneous Compute Benchmark

- WebGPU available: false
- WASM SIMD: true
- WASM threads: true
- hardwareConcurrency: 16

## force-simulation

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 2000 | 10.149 | n/a | n/a | 10.179 | 14.972 |
| wasm | 2000 | 5.962 | 0.033 | 0.063 | 5.980 | 6.561 |
| wasm-simd | 2000 | 5.831 | 0.015 | 0.046 | 5.840 | 7.076 |
| ts-worker | 2000 | 22.250 | n/a | n/a | 22.371 | 29.230 |

## collision-candidates

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 600 | 0.738 | n/a | n/a | 0.748 | 1.491 |
| wasm | 600 | 0.233 | 0.003 | 0.014 | 0.238 | 0.347 |
| wasm-simd | 600 | 0.212 | 0.001 | 0.009 | 0.214 | 0.239 |
| ts-worker | 600 | 1.992 | n/a | n/a | 2.048 | 3.738 |

## polygon-distance-batch

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 120 | 1.273 | n/a | n/a | 1.279 | 2.424 |
| wasm | 120 | 0.564 | 0.003 | 0.005 | 0.572 | 0.945 |
| wasm-simd | 120 | 1.002 | 0.001 | 0.003 | 1.007 | 1.715 |
| ts-worker | 120 | 3.801 | n/a | n/a | 3.889 | 5.519 |

## polygon-intersection-batch

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 64 | 0.045 | n/a | n/a | 0.046 | 0.062 |
| wasm | 64 | 0.016 | 0.002 | 0.001 | 0.019 | 0.046 |
| wasm-simd | 64 | 0.013 | 0.001 | 0.001 | 0.014 | 0.020 |

## polygon-offset-batch

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 64 | 0.141 | n/a | n/a | 0.143 | 0.259 |
| wasm | 64 | 0.035 | 0.001 | 0.001 | 0.036 | 0.114 |
| wasm-simd | 64 | 0.028 | 0.001 | 0.002 | 0.029 | 0.048 |

## bubble-field

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 4096 | 7.283 | n/a | n/a | 7.312 | 9.149 |
| wasm | 4096 | 6.106 | 0.002 | 0.048 | 6.119 | 7.255 |
| wasm-simd | 4096 | 9.173 | 0.006 | 0.042 | 9.187 | 10.844 |
| ts-worker | 4096 | 7.895 | n/a | n/a | 7.984 | 10.517 |

## marching-squares

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 4096 | 0.606 | n/a | n/a | 0.613 | 0.844 |
| wasm | 4096 | 0.052 | 0.001 | 0.001 | 0.056 | 0.109 |
| wasm-simd | 4096 | 0.069 | 0.001 | 0.002 | 0.071 | 0.090 |
| ts-worker | 4096 | 1.420 | n/a | n/a | 1.482 | 2.050 |

## constraint-projection

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 8 | 0.155 | n/a | n/a | 0.165 | 0.578 |
| wasm | 8 | 0.007 | 0.001 | 0.001 | 0.010 | 0.015 |
| wasm-simd | 8 | 0.009 | 0.001 | 0.001 | 0.011 | 0.017 |
| ts-worker | 8 | 0.310 | n/a | n/a | 0.334 | 0.595 |

## spatial-hash-build

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 2000 | 0.124 | n/a | n/a | 0.126 | 0.284 |
| wasm | 2000 | 0.051 | 0.001 | 0.007 | 0.054 | 0.067 |
| wasm-simd | 2000 | 0.065 | 0.001 | 0.016 | 0.067 | 0.086 |

## quadtree-build

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 2000 | 0.835 | n/a | n/a | 0.842 | 1.965 |

## spline-batch

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 64 | 0.045 | n/a | n/a | 0.047 | 0.064 |
| wasm | 64 | 0.020 | 0.002 | 0.004 | 0.024 | 0.050 |
| wasm-simd | 64 | 0.012 | 0.001 | 0.003 | 0.013 | 0.017 |

## vector-ops-batch

| Backend | Size | Compute ms (mean) | Upload ms | Readback ms | Total ms (mean) | P95 total |
|---|---:|---:|---:|---:|---:|---:|
| typescript | 2000 | 0.043 | n/a | n/a | 0.045 | 0.110 |
| wasm | 2000 | 0.017 | 0.002 | 0.004 | 0.020 | 0.022 |
| wasm-simd | 2000 | 0.016 | 0.001 | 0.003 | 0.018 | 0.024 |

## Winners vs TypeScript reference

| Kernel | Fastest backend | Total ms | Speedup vs TypeScript |
|---|---|---:|---:|
| force-simulation | wasm-simd | 5.840 | 1.74x |
| collision-candidates | wasm-simd | 0.214 | 3.50x |
| polygon-distance-batch | wasm | 0.572 | 2.24x |
| polygon-intersection-batch | wasm-simd | 0.014 | 3.26x |
| polygon-offset-batch | wasm-simd | 0.029 | 4.90x |
| bubble-field | wasm | 6.119 | 1.20x |
| marching-squares | wasm | 0.056 | 11.03x |
| constraint-projection | wasm | 0.010 | 16.92x |
| spatial-hash-build | wasm | 0.054 | 2.35x |
| quadtree-build | typescript | 0.842 | 1.00x |
| spline-batch | wasm-simd | 0.013 | 3.54x |
| vector-ops-batch | wasm-simd | 0.018 | 2.50x |

## Notes

- WebGPU unavailable in this environment; GPU kernels were not measured.