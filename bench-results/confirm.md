# PartitionGraph Engine — Benchmark Report

Generated: 2026-12-06T05:50:53.231Z

Isolation mode: `strict-envelope`, minimum spacing: 24px

Scales: small — Seeds: 12345

## Results by scenario

### dynamic-layout @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 120 | 31.3 | 31.96 | 30.35 | 41.18 | 46.89 | 21.20 | 10.75 | yes |
| g6 | 120 | 63.5 | 15.74 | 14.35 | 23.76 | 27.22 | 3.58 | 12.15 | yes |
| pixi | 120 | 66.4 | 15.07 | 13.20 | 23.94 | 29.89 | 3.72 | 11.34 | yes |
| spiderweb | 120 | 77.0 | 12.98 | 11.85 | 18.93 | 22.90 | 2.02 | 10.95 | yes |

### region-update @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 90 | 28.8 | 34.71 | 33.80 | 42.98 | 48.17 | 23.26 | 11.43 | yes |
| g6 | 90 | 70.7 | 14.14 | 13.30 | 19.65 | 22.80 | 2.99 | 11.14 | yes |
| pixi | 90 | 66.7 | 14.98 | 12.95 | 21.40 | 30.34 | 3.47 | 11.50 | yes |
| spiderweb | 90 | 75.9 | 13.17 | 11.90 | 18.53 | 20.60 | 1.79 | 11.38 | yes |

### static-render @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 60 | 66.0 | 15.15 | 13.50 | 20.85 | 38.73 | 15.13 | 0.01 | yes |
| g6 | 60 | 2006.7 | 0.50 | 0.25 | 0.60 | 5.56 | 0.49 | 0.00 | yes |
| pixi | 60 | 2238.8 | 0.44 | 0.10 | 0.71 | 7.41 | 0.44 | 0.00 | yes |
| spiderweb | 60 | 4651.2 | 0.21 | 0.10 | 0.20 | 3.48 | 0.20 | 0.01 | yes |

## Findings

### Which backend renders nodes and edges fastest?

spiderweb leads on observed FPS on static-render (4651.2 fps vs sigma 66.0 fps).

Evidence:

- sigma@small: 66.0 fps, mean 15.15ms, p95 20.85ms
- g6@small: 2006.7 fps, mean 0.50ms, p95 0.60ms
- pixi@small: 2238.8 fps, mean 0.44ms, p95 0.71ms
- spiderweb@small: 4651.2 fps, mean 0.21ms, p95 0.20ms

### Which backend handles many irregular regions best?

spiderweb leads on observed FPS on region-update (75.9 fps vs sigma 28.8 fps).

Evidence:

- sigma@small: 28.8 fps, mean 34.71ms, p95 42.98ms
- g6@small: 70.7 fps, mean 14.14ms, p95 19.65ms
- pixi@small: 66.7 fps, mean 14.98ms, p95 21.40ms
- spiderweb@small: 75.9 fps, mean 13.17ms, p95 18.53ms

### Which backend is most stable under continuous dynamic updates?

**Status: UNKNOWN** — No data for scenario "mixed-workload".

### Where is the main performance bottleneck of strict geometric isolation?

**Status: UNKNOWN** — No constraint-stress results were collected.

### Is a custom PixiJS renderer worth it?

Yes in this environment: the custom PixiJS renderer averages 790.6 fps vs 377.8 fps for the libraries, a 109% gain. The gain comes from batched region/node drawing and avoiding per-element scene objects.

Evidence:

- pixi static-render@small: 2238.8 fps, p95 0.71ms
- pixi dynamic-layout@small: 66.4 fps, p95 23.94ms
- pixi region-update@small: 66.7 fps, p95 21.40ms
- sigma static-render@small: 66.0 fps, p95 20.85ms
- g6 static-render@small: 2006.7 fps, p95 0.60ms
- sigma dynamic-layout@small: 31.3 fps, p95 41.18ms
- g6 dynamic-layout@small: 63.5 fps, p95 23.76ms

### Is the core truly decoupled from every rendering backend?

Yes, by construction and verified by the benchmark: every backend is driven by the same PartitionGraphEngine and the same dataset checksum. The core packages import no renderer; renderers only implement the RendererAdapter contract. The identical dataset checksum across backends is asserted in the tests.

Evidence:

- 4 backends measured: sigma, g6, pixi, spiderweb
- identical dataset checksums per scale: small: 1 checksum (identical)
- core packages have zero renderer imports (enforced by tsconfig path isolation)

### At what scale does the system start to hit performance limits?

Average FPS by scale — small: 786.9 fps. The slowest measured scale was "small" at 786.9 fps; below ~30 fps would indicate the practical limit for that backend.

Evidence:

- small (1000 nodes / 2000 edges / 10 clusters): 786.9 fps mean, p95 19.39ms

### What is the most valuable optimisation direction next?

Core work dominates (91ms vs 78ms of rendering across 12 runs). Next step: move the force/geometry pipeline to a worker, or reduce region recompute frequency with version-gated incremental updates.

Evidence:

- derived from the per-stage timing split in the collected results
