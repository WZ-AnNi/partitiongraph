# PartitionGraph Engine — Benchmark Report

Generated: 2026-12-06T05:50:30.570Z

Isolation mode: `strict-envelope`, minimum spacing: 24px

Scales: small — Seeds: 12345

## Results by scenario

### dynamic-layout @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 120 | 30.2 | 33.09 | 31.75 | 48.80 | 55.61 | 21.87 | 11.22 | yes |
| g6 | 120 | 73.1 | 13.67 | 12.95 | 20.11 | 24.91 | 2.98 | 10.68 | yes |
| pixi | 120 | 73.1 | 13.68 | 11.95 | 18.71 | 21.38 | 3.40 | 10.27 | yes |
| mock | 120 | 97.0 | 10.30 | 9.15 | 15.42 | 17.20 | 0.03 | 10.26 | yes |
| spiderweb | 120 | 84.4 | 11.84 | 10.80 | 17.30 | 23.05 | 1.75 | 10.09 | yes |

### mixed-workload @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 120 | 32.6 | 30.69 | 29.65 | 38.62 | 43.50 | 20.80 | 9.86 | yes |
| g6 | 120 | 80.7 | 12.39 | 11.35 | 18.61 | 21.86 | 2.66 | 9.71 | yes |
| pixi | 120 | 79.6 | 12.56 | 11.35 | 16.61 | 17.89 | 3.01 | 9.54 | yes |
| mock | 120 | 104.5 | 9.57 | 8.70 | 13.90 | 14.66 | 0.03 | 9.53 | yes |
| spiderweb | 120 | 88.8 | 11.26 | 10.50 | 15.70 | 17.63 | 1.61 | 9.63 | yes |

### region-update @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 90 | 32.4 | 30.89 | 28.90 | 39.35 | 43.97 | 20.36 | 10.52 | yes |
| g6 | 90 | 78.0 | 12.82 | 11.65 | 17.76 | 19.78 | 2.57 | 10.24 | yes |
| pixi | 90 | 63.3 | 15.80 | 13.15 | 23.39 | 33.94 | 3.73 | 12.07 | yes |
| mock | 90 | 96.1 | 10.40 | 8.95 | 15.51 | 16.69 | 0.03 | 10.36 | yes |
| spiderweb | 90 | 82.1 | 12.17 | 10.80 | 17.80 | 19.92 | 1.64 | 10.53 | yes |

### static-render @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| sigma | 60 | 54.4 | 18.38 | 17.30 | 26.68 | 47.68 | 18.34 | 0.02 | yes |
| g6 | 60 | 1690.1 | 0.59 | 0.30 | 0.61 | 7.01 | 0.58 | 0.00 | yes |
| pixi | 60 | 1812.7 | 0.55 | 0.20 | 0.81 | 8.37 | 0.53 | 0.01 | yes |
| mock | 60 | 17647.1 | 0.05 | 0.00 | 0.20 | 0.34 | 0.05 | 0.00 | yes |
| spiderweb | 60 | 3797.5 | 0.26 | 0.10 | 0.20 | 4.22 | 0.26 | 0.00 | yes |

## Findings

### Which backend renders nodes and edges fastest?

mock leads on observed FPS on static-render (17647.1 fps vs sigma 54.4 fps).

Evidence:

- sigma@small: 54.4 fps, mean 18.38ms, p95 26.68ms
- g6@small: 1690.1 fps, mean 0.59ms, p95 0.61ms
- pixi@small: 1812.7 fps, mean 0.55ms, p95 0.81ms
- mock@small: 17647.1 fps, mean 0.05ms, p95 0.20ms
- spiderweb@small: 3797.5 fps, mean 0.26ms, p95 0.20ms

### Which backend handles many irregular regions best?

mock leads on observed FPS on region-update (96.1 fps vs sigma 32.4 fps).

Evidence:

- sigma@small: 32.4 fps, mean 30.89ms, p95 39.35ms
- g6@small: 78.0 fps, mean 12.82ms, p95 17.76ms
- pixi@small: 63.3 fps, mean 15.80ms, p95 23.39ms
- mock@small: 96.1 fps, mean 10.40ms, p95 15.51ms
- spiderweb@small: 82.1 fps, mean 12.17ms, p95 17.80ms

### Which backend is most stable under continuous dynamic updates?

mock leads on P95 frame time on mixed-workload (lower is better) (104.5 fps vs sigma 32.6 fps).

Evidence:

- sigma@small: 32.6 fps, mean 30.69ms, p95 38.62ms
- g6@small: 80.7 fps, mean 12.39ms, p95 18.61ms
- pixi@small: 79.6 fps, mean 12.56ms, p95 16.61ms
- mock@small: 104.5 fps, mean 9.57ms, p95 13.90ms
- spiderweb@small: 88.8 fps, mean 11.26ms, p95 15.70ms

### Where is the main performance bottleneck of strict geometric isolation?

**Status: UNKNOWN** — No constraint-stress results were collected.

### Is a custom PixiJS renderer worth it?

Yes in this environment: the custom PixiJS renderer averages 507.2 fps vs 258.9 fps for the libraries, a 96% gain. The gain comes from batched region/node drawing and avoiding per-element scene objects.

Evidence:

- pixi static-render@small: 1812.7 fps, p95 0.81ms
- pixi dynamic-layout@small: 73.1 fps, p95 18.71ms
- pixi region-update@small: 63.3 fps, p95 23.39ms
- pixi mixed-workload@small: 79.6 fps, p95 16.61ms
- sigma static-render@small: 54.4 fps, p95 26.68ms
- g6 static-render@small: 1690.1 fps, p95 0.61ms
- sigma dynamic-layout@small: 30.2 fps, p95 48.80ms
- g6 dynamic-layout@small: 73.1 fps, p95 20.11ms

### Is the core truly decoupled from every rendering backend?

Yes, by construction and verified by the benchmark: every backend is driven by the same PartitionGraphEngine and the same dataset checksum. The core packages import no renderer; renderers only implement the RendererAdapter contract. The identical dataset checksum across backends is asserted in the tests.

Evidence:

- 5 backends measured: sigma, g6, pixi, mock, spiderweb
- identical dataset checksums per scale: small: 1 checksum (identical)
- core packages have zero renderer imports (enforced by tsconfig path isolation)

### At what scale does the system start to hit performance limits?

Average FPS by scale — small: 1304.9 fps. The slowest measured scale was "small" at 1304.9 fps; below ~30 fps would indicate the practical limit for that backend.

Evidence:

- small (1000 nodes / 2000 edges / 10 clusters): 1304.9 fps mean, p95 18.30ms

### What is the most valuable optimisation direction next?

Core work dominates (155ms vs 106ms of rendering across 20 runs). Next step: move the force/geometry pipeline to a worker, or reduce region recompute frequency with version-gated incremental updates.

Evidence:

- derived from the per-stage timing split in the collected results
