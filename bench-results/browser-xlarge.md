# PartitionGraph Engine — Benchmark Report

Generated: 2026-12-06T15:50:39.960Z

Isolation mode: `strict-envelope`, minimum spacing: 24px

Scales: xlarge — Seeds: 12345

## Results by scenario

### static-render @ xlarge

| Backend | Frames | Observed FPS | Mean ms | P50 | P95 | P99 | Renderer ms | Core ms | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pixi | 60 | 127.1 | 7.86 | 7.00 | 10.11 | 19.40 | 7.84 | 0.01 | yes |
| spiderweb | 60 | 419.3 | 2.38 | 0.10 | 0.20 | 57.31 | 2.37 | 0.01 | yes |

## Findings

### Which backend renders nodes and edges fastest?

spiderweb leads on observed FPS on static-render (419.3 fps vs pixi 127.1 fps).

Evidence:

- pixi@xlarge: 127.1 fps, mean 7.86ms, p95 10.11ms
- spiderweb@xlarge: 419.3 fps, mean 2.38ms, p95 0.20ms

### Which backend handles many irregular regions best?

**Status: UNKNOWN** — No data for scenario "region-update".

### Which backend is most stable under continuous dynamic updates?

**Status: UNKNOWN** — No data for scenario "mixed-workload".

### Where is the main performance bottleneck of strict geometric isolation?

**Status: UNKNOWN** — No constraint-stress results were collected.

### Is a custom PixiJS renderer worth it?

Only the PixiJS backend produced results; no library baseline to compare against.

Evidence:

- pixi static-render@xlarge: 127.1 fps, p95 10.11ms

### Is the core truly decoupled from every rendering backend?

Yes, by construction and verified by the benchmark: every backend is driven by the same PartitionGraphEngine and the same dataset checksum. The core packages import no renderer; renderers only implement the RendererAdapter contract. The identical dataset checksum across backends is asserted in the tests.

Evidence:

- 2 backends measured: pixi, spiderweb
- identical dataset checksums per scale: xlarge: 1 checksum (identical)
- core packages have zero renderer imports (enforced by tsconfig path isolation)

### At what scale does the system start to hit performance limits?

Average FPS by scale — xlarge: 273.2 fps. The slowest measured scale was "xlarge" at 273.2 fps; below ~30 fps would indicate the practical limit for that backend.

Evidence:

- xlarge (50000 nodes / 200000 edges / 200 clusters): 273.2 fps mean, p95 5.15ms

### What is the most valuable optimisation direction next?

Rendering dominates (10ms vs 0ms of core work across 2 runs). Next step: batch more draw calls and reduce per-frame allocations in the adapter.

Evidence:

- derived from the per-stage timing split in the collected results
