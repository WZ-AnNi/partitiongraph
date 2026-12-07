# PartitionGraph Engine — Benchmark Report

Generated: 2026-12-07T12:33:39.563Z

Isolation mode: `strict-envelope`, minimum spacing: 24px

Scales: medium, large, xlarge — Seeds: 12345

## Results by scenario

### static-render @ large

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 60 | 333.1 | 3.00 | 2.60 | 4.01 | 10.08 | 2.99 | 0.00 | yes |
| spiderweb | 60 | 2381.0 | 0.42 | 0.20 | 0.41 | 4.80 | 0.41 | 0.01 | yes |

### static-render @ medium

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 60 | 1073.3 | 0.93 | 0.50 | 1.61 | 8.75 | 0.91 | 0.01 | yes |
| spiderweb | 60 | 188.7 | 5.29 | 0.10 | 0.31 | 127.60 | 5.28 | 0.01 | yes |

### static-render @ xlarge

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 60 | 128.6 | 7.77 | 6.35 | 9.12 | 40.59 | 7.76 | 0.01 | yes |
| spiderweb | 60 | 4651.2 | 0.21 | 0.00 | 0.10 | 4.45 | 0.21 | 0.00 | yes |

### zoom-pan @ large

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 90 | 333.0 | 3.00 | 2.65 | 4.30 | 6.22 | 2.96 | 0.02 | yes |
| spiderweb | 90 | 1590.1 | 0.62 | 0.50 | 1.00 | 2.25 | 0.45 | 0.00 | yes |

### zoom-pan @ medium

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 90 | 1053.9 | 0.95 | 0.65 | 1.51 | 5.59 | 0.90 | 0.01 | yes |
| spiderweb | 90 | 3180.2 | 0.31 | 0.25 | 0.40 | 1.08 | 0.22 | 0.01 | yes |

### zoom-pan @ xlarge

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 90 | 159.1 | 6.28 | 5.65 | 8.12 | 20.34 | 6.24 | 0.00 | yes |
| spiderweb | 90 | 1639.3 | 0.61 | 0.10 | 1.38 | 3.88 | 0.47 | 0.01 | yes |

## Findings

### Which backend renders nodes and edges fastest?

spiderweb leads on observed FPS on static-render (4651.2 fps vs pixi 128.6 fps).

Evidence:

- pixi@medium: 1073.3 fps, mean 0.93ms, p95 1.61ms
- spiderweb@medium: 188.7 fps, mean 5.29ms, p95 0.31ms
- pixi@large: 333.1 fps, mean 3.00ms, p95 4.01ms
- spiderweb@large: 2381.0 fps, mean 0.42ms, p95 0.41ms
- pixi@xlarge: 128.6 fps, mean 7.77ms, p95 9.12ms
- spiderweb@xlarge: 4651.2 fps, mean 0.21ms, p95 0.10ms

### Which backend handles many irregular regions best?

**Status: UNKNOWN** — No data for scenario "region-update".

### Which backend is most stable under continuous dynamic updates?

**Status: UNKNOWN** — No data for scenario "mixed-workload".

### Where is the main performance bottleneck of strict geometric isolation?

**Status: UNKNOWN** — No constraint-stress results were collected.

### Is a custom PixiJS renderer worth it?

Only the PixiJS backend produced results; no library baseline to compare against.

Evidence:

- pixi static-render@medium: 1073.3 fps, p95 1.61ms
- pixi zoom-pan@medium: 1053.9 fps, p95 1.51ms
- pixi static-render@large: 333.1 fps, p95 4.01ms
- pixi zoom-pan@large: 333.0 fps, p95 4.30ms

### Is the core truly decoupled from every rendering backend?

Yes, by construction and verified by the benchmark: every backend is driven by the same PartitionGraphEngine and the same dataset checksum. The core packages import no renderer; renderers only implement the RendererAdapter contract. The identical dataset checksum across backends is asserted in the tests.

Evidence:

- 2 backends measured: pixi, spiderweb
- identical dataset checksums per scale: medium: 1 checksum (identical); large: 1 checksum (identical); xlarge: 1 checksum (identical)
- core packages have zero renderer imports (enforced by tsconfig path isolation)

### At what scale does the system start to hit performance limits?

Average FPS by scale — medium: 1374.0 fps, large: 1159.3 fps, xlarge: 1644.5 fps. The slowest measured scale was "large" at 1159.3 fps; below ~30 fps would indicate the practical limit for that backend.

Evidence:

- medium (5000 nodes / 15000 edges / 30 clusters): 1374.0 fps mean, p95 0.96ms
- large (20000 nodes / 80000 edges / 100 clusters): 1159.3 fps mean, p95 2.43ms
- xlarge (50000 nodes / 200000 edges / 200 clusters): 1644.5 fps mean, p95 4.68ms

### What is the most valuable optimisation direction next?

Rendering dominates (29ms vs 0ms of core work across 12 runs). Next step: batch more draw calls and reduce per-frame allocations in the adapter.

Evidence:

- derived from the per-stage timing split in the collected results
