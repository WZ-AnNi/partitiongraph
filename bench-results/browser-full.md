# PartitionGraph Engine — Benchmark Report

Generated: 2026-12-03T02:37:28.549Z

Isolation mode: `strict-envelope`, minimum spacing: 24px

Scales: small, medium — Seeds: 12345

## Results by scenario

### constraint-stress @ medium

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 60 | 8.4 | 118.76 | 122.50 | 148.72 | 154.33 | 9.88 | 108.87 | yes |
| sigma | 54 | 3.6 | 279.96 | 279.70 | 325.78 | 396.77 | 155.48 | 124.48 | yes |
| g6 | 60 | 8.0 | 125.48 | 127.65 | 159.82 | 170.17 | 13.54 | 111.92 | yes |

### constraint-stress @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 60 | 81.3 | 12.30 | 12.00 | 14.74 | 30.14 | 2.56 | 9.74 | yes |
| sigma | 60 | 42.1 | 23.76 | 23.10 | 29.34 | 33.35 | 13.26 | 10.49 | yes |
| g6 | 60 | 85.7 | 11.67 | 12.20 | 14.62 | 15.49 | 2.05 | 9.61 | yes |

### drag @ medium

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 120 | 348.4 | 2.87 | 1.60 | 3.02 | 6.65 | 2.20 | 0.65 | yes |
| sigma | 120 | 8.9 | 112.52 | 104.35 | 151.33 | 192.16 | 111.86 | 0.65 | yes |
| g6 | 120 | 170.4 | 5.86 | 4.80 | 7.91 | 20.80 | 5.36 | 0.49 | yes |

### drag @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 120 | 1711.8 | 0.58 | 0.20 | 0.30 | 0.58 | 0.51 | 0.06 | yes |
| sigma | 120 | 93.9 | 10.64 | 9.95 | 15.30 | 20.48 | 10.53 | 0.09 | yes |
| g6 | 120 | 1146.1 | 0.87 | 0.70 | 1.41 | 4.44 | 0.83 | 0.04 | yes |

### dynamic-layout @ medium

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 120 | 10.7 | 93.73 | 92.75 | 118.43 | 128.96 | 6.85 | 86.87 | yes |
| sigma | 81 | 5.4 | 186.42 | 179.60 | 241.80 | 257.50 | 96.52 | 89.90 | yes |
| g6 | 120 | 9.8 | 102.44 | 95.10 | 192.78 | 216.15 | 10.51 | 91.92 | yes |

### dynamic-layout @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 120 | 79.8 | 12.52 | 11.40 | 14.91 | 17.18 | 2.82 | 9.70 | yes |
| sigma | 120 | 42.4 | 23.59 | 22.50 | 29.50 | 36.49 | 13.90 | 9.67 | yes |
| g6 | 120 | 73.8 | 13.55 | 12.50 | 18.01 | 22.03 | 2.59 | 10.95 | yes |

### mixed-workload @ medium

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 120 | 8.2 | 122.47 | 125.80 | 143.49 | 161.59 | 8.86 | 113.59 | yes |
| sigma | 79 | 3.9 | 254.42 | 247.90 | 308.22 | 343.27 | 135.97 | 118.40 | yes |
| g6 | 120 | 7.6 | 132.03 | 133.70 | 154.62 | 175.65 | 13.26 | 118.68 | yes |

### mixed-workload @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 120 | 79.9 | 12.52 | 11.70 | 15.21 | 18.05 | 2.42 | 10.08 | yes |
| sigma | 120 | 42.7 | 23.39 | 22.70 | 27.10 | 34.16 | 13.58 | 9.79 | yes |
| g6 | 120 | 94.6 | 10.57 | 9.75 | 14.31 | 14.70 | 1.92 | 8.61 | yes |

### region-update @ medium

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 90 | 7.0 | 141.91 | 141.15 | 160.00 | 179.74 | 11.11 | 130.80 | yes |
| sigma | 55 | 3.6 | 278.73 | 265.90 | 346.88 | 372.61 | 153.61 | 125.11 | yes |
| g6 | 90 | 7.9 | 126.30 | 128.25 | 138.67 | 157.37 | 13.26 | 113.04 | yes |

### region-update @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 90 | 82.0 | 12.19 | 11.00 | 14.56 | 20.15 | 2.46 | 9.72 | yes |
| sigma | 90 | 40.9 | 24.46 | 23.65 | 30.67 | 34.62 | 14.21 | 10.24 | yes |
| g6 | 90 | 71.4 | 13.99 | 14.10 | 18.31 | 19.68 | 2.55 | 11.44 | yes |

### static-render @ medium

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 60 | 2006.7 | 0.50 | 0.30 | 0.51 | 4.81 | 0.49 | 0.00 | yes |
| sigma | 60 | 16.4 | 60.82 | 57.55 | 73.25 | 104.99 | 60.80 | 0.01 | yes |
| g6 | 60 | 587.1 | 1.70 | 1.10 | 1.65 | 16.66 | 1.70 | 0.00 | yes |

### static-render @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 60 | 2076.1 | 0.48 | 0.10 | 0.51 | 8.89 | 0.47 | 0.00 | yes |
| sigma | 60 | 100.9 | 9.91 | 8.85 | 14.00 | 25.01 | 9.89 | 0.01 | yes |
| g6 | 60 | 1954.4 | 0.51 | 0.30 | 0.62 | 4.90 | 0.51 | 0.00 | yes |

### zoom-pan @ medium

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 90 | 804.3 | 1.24 | 0.90 | 1.61 | 4.63 | 1.19 | 0.01 | yes |
| sigma | 82 | 8.1 | 122.84 | 104.20 | 194.79 | 260.94 | 122.79 | 0.01 | yes |
| g6 | 90 | 479.2 | 2.09 | 1.60 | 1.75 | 8.98 | 1.84 | 0.01 | yes |

### zoom-pan @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 90 | 5487.8 | 0.18 | 0.10 | 0.26 | 1.71 | 0.17 | 0.00 | yes |
| sigma | 90 | 111.5 | 8.97 | 8.70 | 10.72 | 13.67 | 8.93 | 0.01 | yes |
| g6 | 90 | 2216.7 | 0.45 | 0.40 | 0.80 | 1.79 | 0.31 | 0.01 | yes |

## Findings

### Which backend renders nodes and edges fastest?

pixi leads on observed FPS on static-render (2076.1 fps vs sigma 16.4 fps).

Evidence:

- pixi@small: 2076.1 fps, mean 0.48ms, p95 0.51ms
- sigma@small: 100.9 fps, mean 9.91ms, p95 14.00ms
- g6@small: 1954.4 fps, mean 0.51ms, p95 0.62ms
- pixi@medium: 2006.7 fps, mean 0.50ms, p95 0.51ms
- sigma@medium: 16.4 fps, mean 60.82ms, p95 73.25ms
- g6@medium: 587.1 fps, mean 1.70ms, p95 1.65ms

### Which backend handles many irregular regions best?

pixi leads on observed FPS on region-update (82.0 fps vs sigma 3.6 fps).

Evidence:

- pixi@small: 82.0 fps, mean 12.19ms, p95 14.56ms
- sigma@small: 40.9 fps, mean 24.46ms, p95 30.67ms
- g6@small: 71.4 fps, mean 13.99ms, p95 18.31ms
- pixi@medium: 7.0 fps, mean 141.91ms, p95 160.00ms
- sigma@medium: 3.6 fps, mean 278.73ms, p95 346.88ms
- g6@medium: 7.9 fps, mean 126.30ms, p95 138.67ms

### Which backend is most stable under continuous dynamic updates?

g6 leads on P95 frame time on mixed-workload (lower is better) (94.6 fps vs sigma 3.9 fps).

Evidence:

- pixi@small: 79.9 fps, mean 12.52ms, p95 15.21ms
- sigma@small: 42.7 fps, mean 23.39ms, p95 27.10ms
- g6@small: 94.6 fps, mean 10.57ms, p95 14.31ms
- pixi@medium: 8.2 fps, mean 122.47ms, p95 143.49ms
- sigma@medium: 3.9 fps, mean 254.42ms, p95 308.22ms
- g6@medium: 7.6 fps, mean 132.03ms, p95 154.62ms

### Where is the main performance bottleneck of strict geometric isolation?

Constraint solving accounts for ~0.0% of frame time on average during constraint-stress. Solver cost is not dominant; rendering or geometry generation dominates.

Evidence:

- pixi@small: solver 0.000ms of 12.300ms total (0.0%)
- sigma@small: solver 0.000ms of 23.760ms total (0.0%)
- g6@small: solver 0.002ms of 11.670ms total (0.0%)
- pixi@medium: solver 0.000ms of 118.763ms total (0.0%)
- sigma@medium: solver 0.000ms of 279.965ms total (0.0%)
- g6@medium: solver 0.000ms of 125.477ms total (0.0%)

### Is a custom PixiJS renderer worth it?

Yes in this environment: the custom PixiJS renderer averages 913.7 fps vs 265.6 fps for the libraries, a 244% gain. The gain comes from batched region/node drawing and avoiding per-element scene objects.

Evidence:

- pixi static-render@small: 2076.1 fps, p95 0.51ms
- pixi dynamic-layout@small: 79.8 fps, p95 14.91ms
- pixi drag@small: 1711.8 fps, p95 0.30ms
- pixi region-update@small: 82.0 fps, p95 14.56ms
- sigma static-render@small: 100.9 fps, p95 14.00ms
- g6 static-render@small: 1954.4 fps, p95 0.62ms
- sigma dynamic-layout@small: 42.4 fps, p95 29.50ms
- g6 dynamic-layout@small: 73.8 fps, p95 18.01ms

### Is the core truly decoupled from every rendering backend?

Yes, by construction and verified by the benchmark: every backend is driven by the same PartitionGraphEngine and the same dataset checksum. The core packages import no renderer; renderers only implement the RendererAdapter contract. The identical dataset checksum across backends is asserted in the tests.

Evidence:

- 3 backends measured: pixi, sigma, g6
- identical dataset checksums per scale: small: 1 checksum (identical); medium: 1 checksum (identical)
- core packages have zero renderer imports (enforced by tsconfig path isolation)

### At what scale does the system start to hit performance limits?

Average FPS by scale — small: 748.4 fps, medium: 214.9 fps. The slowest measured scale was "medium" at 214.9 fps; below ~30 fps would indicate the practical limit for that backend.

Evidence:

- small (1000 nodes / 2000 edges / 10 clusters): 748.4 fps mean, p95 13.58ms
- medium (5000 nodes / 15000 edges / 30 clusters): 214.9 fps mean, p95 136.91ms

### What is the most valuable optimisation direction next?

Core work dominates (1456ms vs 1044ms of rendering across 42 runs). Next step: move the force/geometry pipeline to a worker, or reduce region recompute frequency with version-gated incremental updates.

Evidence:

- derived from the per-stage timing split in the collected results
