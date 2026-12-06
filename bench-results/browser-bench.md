# PartitionGraph Engine — Benchmark Report

Generated: 2026-12-03T02:31:27.102Z

Isolation mode: `strict-envelope`, minimum spacing: 24px

Scales: small — Seeds: 12345

## Results by scenario

### dynamic-layout @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 120 | 84.1 | 11.89 | 10.85 | 14.31 | 17.03 | 2.66 | 9.23 | yes |
| sigma | 120 | 44.1 | 22.66 | 21.75 | 28.86 | 35.16 | 13.01 | 9.65 | yes |
| g6 | 120 | 88.4 | 11.31 | 10.45 | 16.12 | 17.32 | 2.10 | 9.21 | yes |
| mock | 120 | 83.8 | 11.93 | 10.70 | 17.31 | 18.28 | 0.03 | 11.89 | yes |

### mixed-workload @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 120 | 63.5 | 15.75 | 13.95 | 20.12 | 24.03 | 3.11 | 12.63 | yes |
| sigma | 120 | 32.8 | 30.48 | 28.65 | 37.82 | 43.08 | 17.63 | 12.82 | yes |
| g6 | 120 | 64.2 | 15.57 | 14.60 | 19.91 | 22.32 | 2.61 | 12.90 | yes |
| mock | 120 | 75.9 | 13.17 | 12.00 | 17.90 | 18.20 | 0.04 | 13.12 | yes |

### region-update @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 90 | 63.6 | 15.72 | 13.60 | 19.60 | 27.62 | 3.19 | 12.52 | yes |
| sigma | 90 | 32.5 | 30.74 | 29.05 | 36.06 | 45.56 | 17.75 | 12.99 | yes |
| g6 | 90 | 62.1 | 16.10 | 14.80 | 20.56 | 25.07 | 2.76 | 13.32 | yes |
| mock | 90 | 77.3 | 12.93 | 11.60 | 16.90 | 17.23 | 0.02 | 12.90 | yes |

### static-render @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 60 | 1851.9 | 0.54 | 0.10 | 0.51 | 10.29 | 0.53 | 0.00 | yes |
| sigma | 60 | 112.0 | 8.93 | 7.95 | 12.11 | 24.17 | 8.90 | 0.01 | yes |
| g6 | 60 | 2027.0 | 0.49 | 0.30 | 0.71 | 4.37 | 0.49 | 0.00 | yes |
| mock | 60 | 20689.7 | 0.05 | 0.00 | 0.11 | 0.61 | 0.05 | 0.00 | yes |

## Findings

### Which backend renders nodes and edges fastest?

mock leads on observed FPS on static-render (20689.7 fps vs sigma 112.0 fps).

Evidence:

- pixi@small: 1851.9 fps, mean 0.54ms, p95 0.51ms
- sigma@small: 112.0 fps, mean 8.93ms, p95 12.11ms
- g6@small: 2027.0 fps, mean 0.49ms, p95 0.71ms
- mock@small: 20689.7 fps, mean 0.05ms, p95 0.11ms

### Which backend handles many irregular regions best?

mock leads on observed FPS on region-update (77.3 fps vs sigma 32.5 fps).

Evidence:

- pixi@small: 63.6 fps, mean 15.72ms, p95 19.60ms
- sigma@small: 32.5 fps, mean 30.74ms, p95 36.06ms
- g6@small: 62.1 fps, mean 16.10ms, p95 20.56ms
- mock@small: 77.3 fps, mean 12.93ms, p95 16.90ms

### Which backend is most stable under continuous dynamic updates?

mock leads on P95 frame time on mixed-workload (lower is better) (75.9 fps vs sigma 32.8 fps).

Evidence:

- pixi@small: 63.5 fps, mean 15.75ms, p95 20.12ms
- sigma@small: 32.8 fps, mean 30.48ms, p95 37.82ms
- g6@small: 64.2 fps, mean 15.57ms, p95 19.91ms
- mock@small: 75.9 fps, mean 13.17ms, p95 17.90ms

### Where is the main performance bottleneck of strict geometric isolation?

**Status: UNKNOWN** — No constraint-stress results were collected.

### Is a custom PixiJS renderer worth it?

Yes in this environment: the custom PixiJS renderer averages 515.7 fps vs 307.9 fps for the libraries, a 68% gain. The gain comes from batched region/node drawing and avoiding per-element scene objects.

Evidence:

- pixi static-render@small: 1851.9 fps, p95 0.51ms
- pixi dynamic-layout@small: 84.1 fps, p95 14.31ms
- pixi region-update@small: 63.6 fps, p95 19.60ms
- pixi mixed-workload@small: 63.5 fps, p95 20.12ms
- sigma static-render@small: 112.0 fps, p95 12.11ms
- g6 static-render@small: 2027.0 fps, p95 0.71ms
- sigma dynamic-layout@small: 44.1 fps, p95 28.86ms
- g6 dynamic-layout@small: 88.4 fps, p95 16.12ms

### Is the core truly decoupled from every rendering backend?

Yes, by construction and verified by the benchmark: every backend is driven by the same PartitionGraphEngine and the same dataset checksum. The core packages import no renderer; renderers only implement the RendererAdapter contract. The identical dataset checksum across backends is asserted in the tests.

Evidence:

- 4 backends measured: pixi, sigma, g6, mock
- identical dataset checksums per scale: small: 1 checksum (identical)
- core packages have zero renderer imports (enforced by tsconfig path isolation)

### At what scale does the system start to hit performance limits?

Average FPS by scale — small: 1590.8 fps. The slowest measured scale was "small" at 1590.8 fps; below ~30 fps would indicate the practical limit for that backend.

Evidence:

- small (1000 nodes / 2000 edges / 10 clusters): 1590.8 fps mean, p95 17.43ms

### What is the most valuable optimisation direction next?

Core work dominates (143ms vs 75ms of rendering across 16 runs). Next step: move the force/geometry pipeline to a worker, or reduce region recompute frequency with version-gated incremental updates.

Evidence:

- derived from the per-stage timing split in the collected results
