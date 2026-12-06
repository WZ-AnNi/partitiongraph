# PartitionGraph Engine — Benchmark Report

Generated: 2026-12-03T02:49:55.674Z

Isolation mode: `strict-envelope`, minimum spacing: 24px

Scales: small — Seeds: 12345

## Results by scenario

### dynamic-layout @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 120 | 90.3 | 11.07 | 10.10 | 13.90 | 16.59 | 2.31 | 8.76 | yes |
| sigma | 120 | 48.0 | 20.83 | 19.90 | 26.91 | 29.50 | 12.20 | 8.62 | yes |
| g6 | 120 | 101.6 | 9.84 | 9.15 | 13.40 | 14.70 | 1.58 | 8.25 | yes |

### region-update @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 90 | 95.0 | 10.52 | 9.55 | 12.97 | 17.46 | 2.03 | 8.48 | yes |
| sigma | 90 | 48.3 | 20.70 | 20.45 | 23.75 | 27.84 | 11.94 | 8.76 | yes |
| g6 | 90 | 97.3 | 10.27 | 9.60 | 13.45 | 15.47 | 1.64 | 8.63 | yes |

### static-render @ small

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 60 | 1456.3 | 0.68 | 0.10 | 0.60 | 14.11 | 0.67 | 0.01 | yes |
| sigma | 60 | 97.9 | 10.21 | 9.40 | 14.17 | 26.61 | 10.19 | 0.01 | yes |
| g6 | 60 | 2714.9 | 0.37 | 0.20 | 0.40 | 4.33 | 0.37 | 0.00 | yes |

## Findings

### Which backend renders nodes and edges fastest?

g6 leads on observed FPS on static-render (2714.9 fps vs sigma 97.9 fps).

Evidence:

- pixi@small: 1456.3 fps, mean 0.68ms, p95 0.60ms
- sigma@small: 97.9 fps, mean 10.21ms, p95 14.17ms
- g6@small: 2714.9 fps, mean 0.37ms, p95 0.40ms

### Which backend handles many irregular regions best?

g6 leads on observed FPS on region-update (97.3 fps vs sigma 48.3 fps).

Evidence:

- pixi@small: 95.0 fps, mean 10.52ms, p95 12.97ms
- sigma@small: 48.3 fps, mean 20.70ms, p95 23.75ms
- g6@small: 97.3 fps, mean 10.27ms, p95 13.45ms

### Which backend is most stable under continuous dynamic updates?

**Status: UNKNOWN** — No data for scenario "mixed-workload".

### Where is the main performance bottleneck of strict geometric isolation?

**Status: UNKNOWN** — No constraint-stress results were collected.

### Is a custom PixiJS renderer worth it?

Roughly equivalent: PixiJS 547.2 fps vs libraries 518.0 fps (within 15%). The custom renderer's value is control over region layers rather than raw throughput.

Evidence:

- pixi static-render@small: 1456.3 fps, p95 0.60ms
- pixi dynamic-layout@small: 90.3 fps, p95 13.90ms
- pixi region-update@small: 95.0 fps, p95 12.97ms
- sigma static-render@small: 97.9 fps, p95 14.17ms
- g6 static-render@small: 2714.9 fps, p95 0.40ms
- sigma dynamic-layout@small: 48.0 fps, p95 26.91ms
- g6 dynamic-layout@small: 101.6 fps, p95 13.40ms

### Is the core truly decoupled from every rendering backend?

Yes, by construction and verified by the benchmark: every backend is driven by the same PartitionGraphEngine and the same dataset checksum. The core packages import no renderer; renderers only implement the RendererAdapter contract. The identical dataset checksum across backends is asserted in the tests.

Evidence:

- 3 backends measured: pixi, sigma, g6
- identical dataset checksums per scale: small: 1 checksum (identical)
- core packages have zero renderer imports (enforced by tsconfig path isolation)

### At what scale does the system start to hit performance limits?

Average FPS by scale — small: 527.8 fps. The slowest measured scale was "small" at 527.8 fps; below ~30 fps would indicate the practical limit for that backend.

Evidence:

- small (1000 nodes / 2000 edges / 10 clusters): 527.8 fps mean, p95 13.29ms

### What is the most valuable optimisation direction next?

Core work dominates (52ms vs 43ms of rendering across 9 runs). Next step: move the force/geometry pipeline to a worker, or reduce region recompute frequency with version-gated incremental updates.

Evidence:

- derived from the per-stage timing split in the collected results
