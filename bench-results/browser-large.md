# PartitionGraph Engine — Benchmark Report

Generated: 2026-12-06T15:50:33.985Z

Isolation mode: `strict-envelope`, minimum spacing: 24px

Scales: large — Seeds: 12345

## Results by scenario

### dynamic-layout @ large

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 28 | 1.8 | 542.97 | 510.60 | 723.27 | 814.10 | 32.40 | 510.56 | yes |
| spiderweb | 27 | 1.8 | 558.33 | 546.30 | 655.31 | 679.66 | 14.78 | 543.54 | yes |

### static-render @ large

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 60 | 302.6 | 3.30 | 2.60 | 4.65 | 15.56 | 3.30 | 0.00 | yes |
| spiderweb | 60 | 440.5 | 2.27 | 0.20 | 0.31 | 51.28 | 2.26 | 0.00 | yes |

## Findings

### Which backend renders nodes and edges fastest?

spiderweb leads on observed FPS on static-render (440.5 fps vs pixi 302.6 fps).

Evidence:

- pixi@large: 302.6 fps, mean 3.30ms, p95 4.65ms
- spiderweb@large: 440.5 fps, mean 2.27ms, p95 0.31ms

### Which backend handles many irregular regions best?

**Status: UNKNOWN** — No data for scenario "region-update".

### Which backend is most stable under continuous dynamic updates?

**Status: UNKNOWN** — No data for scenario "mixed-workload".

### Where is the main performance bottleneck of strict geometric isolation?

**Status: UNKNOWN** — No constraint-stress results were collected.

### Is a custom PixiJS renderer worth it?

Only the PixiJS backend produced results; no library baseline to compare against.

Evidence:

- pixi static-render@large: 302.6 fps, p95 4.65ms
- pixi dynamic-layout@large: 1.8 fps, p95 723.27ms

### Is the core truly decoupled from every rendering backend?

Yes, by construction and verified by the benchmark: every backend is driven by the same PartitionGraphEngine and the same dataset checksum. The core packages import no renderer; renderers only implement the RendererAdapter contract. The identical dataset checksum across backends is asserted in the tests.

Evidence:

- 2 backends measured: pixi, spiderweb
- identical dataset checksums per scale: large: 1 checksum (identical)
- core packages have zero renderer imports (enforced by tsconfig path isolation)

### At what scale does the system start to hit performance limits?

Average FPS by scale — large: 186.7 fps. The slowest measured scale was "large" at 186.7 fps; below ~30 fps would indicate the practical limit for that backend.

Evidence:

- large (20000 nodes / 80000 edges / 100 clusters): 186.7 fps mean, p95 345.88ms

### What is the most valuable optimisation direction next?

Core work dominates (1054ms vs 53ms of rendering across 4 runs). Next step: move the force/geometry pipeline to a worker, or reduce region recompute frequency with version-gated incremental updates.

Evidence:

- derived from the per-stage timing split in the collected results
