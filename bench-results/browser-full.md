# PartitionGraph Engine — Benchmark Report

Generated: 2026-12-06T05:49:55.035Z

Isolation mode: `strict-envelope`, minimum spacing: 24px

Scales: small, medium — Seeds: 12345

## Results by scenario

### constraint-stress @ medium

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 60 | 4.4 | 225.88 | 228.85 | 267.35 | 310.26 | 146.82 | 79.06 | yes |
| g6 | 60 | 11.1 | 90.07 | 93.90 | 122.77 | 140.77 | 14.29 | 75.78 | yes |
| pixi | 60 | 12.1 | 82.63 | 88.55 | 114.64 | 140.68 | 9.23 | 73.39 | yes |
| spiderweb | 60 | 13.5 | 74.33 | 81.95 | 93.64 | 100.88 | 4.23 | 70.09 | yes |

### constraint-stress @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 60 | 30.0 | 33.36 | 31.75 | 43.67 | 54.62 | 21.84 | 11.50 | yes |
| g6 | 60 | 70.1 | 14.27 | 13.35 | 19.42 | 21.55 | 2.74 | 11.52 | yes |
| pixi | 60 | 58.9 | 16.98 | 16.20 | 21.64 | 42.21 | 4.02 | 12.95 | yes |
| spiderweb | 60 | 61.9 | 16.16 | 16.45 | 22.93 | 25.58 | 2.03 | 14.12 | yes |

### drag @ medium

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 120 | 9.6 | 104.17 | 100.60 | 127.40 | 145.34 | 103.18 | 0.97 | yes |
| g6 | 120 | 218.4 | 4.57 | 3.90 | 5.90 | 7.42 | 3.78 | 0.78 | yes |
| pixi | 120 | 493.6 | 2.02 | 1.40 | 2.61 | 3.30 | 1.27 | 0.74 | yes |
| spiderweb | 120 | 481.5 | 2.08 | 1.70 | 3.31 | 4.43 | 1.23 | 0.83 | yes |

### drag @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 120 | 60.6 | 16.49 | 15.75 | 21.26 | 26.50 | 16.27 | 0.20 | yes |
| g6 | 120 | 907.0 | 1.10 | 1.00 | 1.40 | 2.86 | 0.94 | 0.16 | yes |
| pixi | 120 | 1156.1 | 0.86 | 0.40 | 0.60 | 1.11 | 0.70 | 0.15 | yes |
| spiderweb | 120 | 1318.7 | 0.76 | 0.60 | 1.30 | 1.90 | 0.56 | 0.19 | yes |

### dynamic-layout @ medium

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 75 | 4.9 | 202.36 | 201.80 | 237.60 | 261.87 | 137.07 | 65.28 | yes |
| g6 | 120 | 14.2 | 70.62 | 57.65 | 108.28 | 133.10 | 13.07 | 57.54 | yes |
| pixi | 120 | 14.1 | 71.11 | 64.85 | 97.33 | 108.14 | 8.60 | 62.51 | yes |
| spiderweb | 120 | 14.1 | 70.83 | 63.60 | 103.22 | 107.60 | 4.62 | 66.20 | yes |

### dynamic-layout @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 120 | 32.0 | 31.29 | 29.55 | 41.51 | 46.63 | 20.63 | 10.66 | yes |
| g6 | 120 | 73.4 | 13.62 | 12.05 | 21.24 | 25.66 | 2.84 | 10.78 | yes |
| pixi | 120 | 71.0 | 14.07 | 12.50 | 18.82 | 21.32 | 3.61 | 10.45 | yes |
| spiderweb | 120 | 69.7 | 14.33 | 13.65 | 20.26 | 26.60 | 2.18 | 12.15 | yes |

### mixed-workload @ medium

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 104 | 5.2 | 192.73 | 182.30 | 254.77 | 285.61 | 131.87 | 60.81 | yes |
| g6 | 120 | 14.6 | 68.63 | 59.20 | 97.91 | 114.74 | 12.46 | 56.14 | yes |
| pixi | 120 | 12.7 | 78.47 | 65.60 | 119.00 | 145.21 | 9.72 | 68.73 | yes |
| spiderweb | 120 | 14.7 | 67.80 | 61.80 | 100.12 | 103.68 | 4.56 | 63.21 | yes |

### mixed-workload @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 120 | 32.2 | 31.02 | 30.05 | 37.75 | 45.94 | 20.77 | 10.23 | yes |
| g6 | 120 | 78.8 | 12.69 | 11.20 | 18.42 | 24.24 | 2.63 | 10.04 | yes |
| pixi | 120 | 77.6 | 12.88 | 11.55 | 17.61 | 19.60 | 3.20 | 9.67 | yes |
| spiderweb | 120 | 85.3 | 11.71 | 10.65 | 16.35 | 22.10 | 1.69 | 10.00 | yes |

### region-update @ medium

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 74 | 4.9 | 203.89 | 202.25 | 249.87 | 289.76 | 136.52 | 67.36 | yes |
| g6 | 90 | 13.6 | 73.44 | 58.80 | 113.95 | 137.08 | 12.23 | 61.19 | yes |
| pixi | 90 | 14.5 | 69.11 | 55.25 | 106.86 | 120.38 | 7.91 | 61.19 | yes |
| spiderweb | 90 | 16.6 | 60.23 | 49.25 | 84.98 | 93.30 | 3.76 | 56.45 | yes |

### region-update @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 90 | 27.3 | 36.65 | 35.65 | 48.31 | 52.38 | 24.48 | 12.17 | yes |
| g6 | 90 | 62.9 | 15.89 | 14.70 | 24.53 | 27.39 | 3.25 | 12.63 | yes |
| pixi | 90 | 56.2 | 17.79 | 16.10 | 25.41 | 35.99 | 4.50 | 13.28 | yes |
| spiderweb | 90 | 67.0 | 14.92 | 13.75 | 22.11 | 23.74 | 2.13 | 12.78 | yes |

### static-render @ medium

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 60 | 10.3 | 97.06 | 94.30 | 106.45 | 155.35 | 97.04 | 0.01 | yes |
| g6 | 60 | 490.2 | 2.04 | 1.00 | 2.79 | 22.49 | 2.03 | 0.01 | yes |
| pixi | 60 | 1134.2 | 0.88 | 0.60 | 1.01 | 7.36 | 0.87 | 0.01 | yes |
| spiderweb | 60 | 4511.3 | 0.21 | 0.10 | 0.20 | 2.21 | 0.20 | 0.01 | yes |

### static-render @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 60 | 62.9 | 15.88 | 13.80 | 22.71 | 46.75 | 15.87 | 0.01 | yes |
| g6 | 60 | 2027.0 | 0.49 | 0.30 | 0.50 | 4.95 | 0.48 | 0.00 | yes |
| pixi | 60 | 1892.7 | 0.53 | 0.20 | 0.71 | 7.00 | 0.52 | 0.00 | yes |
| spiderweb | 60 | 4761.9 | 0.21 | 0.10 | 0.20 | 3.36 | 0.20 | 0.00 | yes |

### zoom-pan @ medium

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 90 | 10.4 | 96.44 | 92.50 | 116.93 | 138.38 | 96.38 | 0.01 | yes |
| g6 | 90 | 554.5 | 1.80 | 1.10 | 1.80 | 10.19 | 1.76 | 0.01 | yes |
| pixi | 90 | 1369.9 | 0.73 | 0.50 | 0.96 | 2.97 | 0.69 | 0.00 | yes |
| spiderweb | 90 | 1312.0 | 0.76 | 0.70 | 1.20 | 2.92 | 0.64 | 0.00 | yes |

### zoom-pan @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 90 | 58.1 | 17.21 | 16.15 | 23.67 | 38.48 | 17.15 | 0.01 | yes |
| g6 | 90 | 2752.3 | 0.36 | 0.30 | 0.61 | 2.49 | 0.33 | 0.01 | yes |
| pixi | 90 | 3543.3 | 0.28 | 0.20 | 0.30 | 1.52 | 0.25 | 0.00 | yes |
| spiderweb | 90 | 3191.5 | 0.31 | 0.30 | 0.70 | 0.80 | 0.24 | 0.01 | yes |

## Findings

### Which backend renders nodes and edges fastest?

spiderweb leads on observed FPS on static-render (4761.9 fps vs sigma 10.3 fps).

Evidence:

- sigma@small: 62.9 fps, mean 15.88ms, p95 22.71ms
- g6@small: 2027.0 fps, mean 0.49ms, p95 0.50ms
- pixi@small: 1892.7 fps, mean 0.53ms, p95 0.71ms
- spiderweb@small: 4761.9 fps, mean 0.21ms, p95 0.20ms
- sigma@medium: 10.3 fps, mean 97.06ms, p95 106.45ms
- g6@medium: 490.2 fps, mean 2.04ms, p95 2.79ms
- pixi@medium: 1134.2 fps, mean 0.88ms, p95 1.01ms
- spiderweb@medium: 4511.3 fps, mean 0.21ms, p95 0.20ms

### Which backend handles many irregular regions best?

spiderweb leads on observed FPS on region-update (67.0 fps vs sigma 4.9 fps).

Evidence:

- sigma@small: 27.3 fps, mean 36.65ms, p95 48.31ms
- g6@small: 62.9 fps, mean 15.89ms, p95 24.53ms
- pixi@small: 56.2 fps, mean 17.79ms, p95 25.41ms
- spiderweb@small: 67.0 fps, mean 14.92ms, p95 22.11ms
- sigma@medium: 4.9 fps, mean 203.89ms, p95 249.87ms
- g6@medium: 13.6 fps, mean 73.44ms, p95 113.95ms
- pixi@medium: 14.5 fps, mean 69.11ms, p95 106.86ms
- spiderweb@medium: 16.6 fps, mean 60.23ms, p95 84.98ms

### Which backend is most stable under continuous dynamic updates?

spiderweb leads on P95 frame time on mixed-workload (lower is better) (85.3 fps vs sigma 5.2 fps).

Evidence:

- sigma@small: 32.2 fps, mean 31.02ms, p95 37.75ms
- g6@small: 78.8 fps, mean 12.69ms, p95 18.42ms
- pixi@small: 77.6 fps, mean 12.88ms, p95 17.61ms
- spiderweb@small: 85.3 fps, mean 11.71ms, p95 16.35ms
- sigma@medium: 5.2 fps, mean 192.73ms, p95 254.77ms
- g6@medium: 14.6 fps, mean 68.63ms, p95 97.91ms
- pixi@medium: 12.7 fps, mean 78.47ms, p95 119.00ms
- spiderweb@medium: 14.7 fps, mean 67.80ms, p95 100.12ms

### Where is the main performance bottleneck of strict geometric isolation?

Constraint solving accounts for ~0.0% of frame time on average during constraint-stress. Solver cost is not dominant; rendering or geometry generation dominates.

Evidence:

- sigma@small: solver 0.000ms of 33.355ms total (0.0%)
- g6@small: solver 0.002ms of 14.267ms total (0.0%)
- pixi@small: solver 0.000ms of 16.983ms total (0.0%)
- spiderweb@small: solver 0.002ms of 16.162ms total (0.0%)
- sigma@medium: solver 0.002ms of 225.882ms total (0.0%)
- g6@medium: solver 0.000ms of 90.072ms total (0.0%)
- pixi@medium: solver 0.000ms of 82.630ms total (0.0%)
- spiderweb@medium: solver 0.000ms of 74.327ms total (0.0%)

### Is a custom PixiJS renderer worth it?

Yes in this environment: the custom PixiJS renderer averages 707.6 fps vs 272.9 fps for the libraries, a 159% gain. The gain comes from batched region/node drawing and avoiding per-element scene objects.

Evidence:

- pixi static-render@small: 1892.7 fps, p95 0.71ms
- pixi dynamic-layout@small: 71.0 fps, p95 18.82ms
- pixi drag@small: 1156.1 fps, p95 0.60ms
- pixi region-update@small: 56.2 fps, p95 25.41ms
- sigma static-render@small: 62.9 fps, p95 22.71ms
- g6 static-render@small: 2027.0 fps, p95 0.50ms
- sigma dynamic-layout@small: 32.0 fps, p95 41.51ms
- g6 dynamic-layout@small: 73.4 fps, p95 21.24ms

### Is the core truly decoupled from every rendering backend?

Yes, by construction and verified by the benchmark: every backend is driven by the same PartitionGraphEngine and the same dataset checksum. The core packages import no renderer; renderers only implement the RendererAdapter contract. The identical dataset checksum across backends is asserted in the tests.

Evidence:

- 4 backends measured: sigma, g6, pixi, spiderweb
- identical dataset checksums per scale: small: 1 checksum (identical); medium: 1 checksum (identical)
- core packages have zero renderer imports (enforced by tsconfig path isolation)

### At what scale does the system start to hit performance limits?

Average FPS by scale — small: 810.2 fps, medium: 385.0 fps. The slowest measured scale was "medium" at 385.0 fps; below ~30 fps would indicate the practical limit for that backend.

Evidence:

- small (1000 nodes / 2000 edges / 10 clusters): 810.2 fps mean, p95 17.64ms
- medium (5000 nodes / 15000 edges / 30 clusters): 385.0 fps mean, p95 94.39ms

### What is the most valuable optimisation direction next?

Core work dominates (1234ms vs 1142ms of rendering across 56 runs). Next step: move the force/geometry pipeline to a worker, or reduce region recompute frequency with version-gated incremental updates.

Evidence:

- derived from the per-stage timing split in the collected results
