# Public API surface

Each package exposes two entry points:

- **`@partitiongraph/<pkg>`** — the supported, public API. Small by design.
- **`@partitiongraph/<pkg>/internal`** — in-repo implementation surface. Used by other
  packages, tests and benchmarks. **Not** part of the supported API and may change at any
  time.

The rule: `index.ts` answers "what does an application author need?" and nothing else.
If a symbol is only consumed by another package or by a test, it belongs on `/internal`.

## Current public surface

| package | public symbols | notes |
|---|---:|---|
| core | 44 | data model + dataset generator |
| engine | 34 | engine, worker clients, frame adapter |
| compute | 77 | scheduler, backends, kernel I/O types |
| renderer | 21 | adapter contract, theme, frame types |
| layout | 2 | force params only |
| geometry | 41 | vector/polygon primitives other packages share |
| constraint | 7 | envelope + separation contract for the pipeline |
| shape | 2 | contour construction only |
| spatial | 2 | spatial hash |
| renderer-g6 | 7 | `createAdapter` + adapter |
| renderer-sigma | 3 | `createAdapter` + adapter |
| renderer-pixi | 2 | `createAdapter` + adapter |
| spiderweb | 6 | `createAdapter`, adapter, options, theme |
| compute-webgpu | 3 | `WebGpuBackend` + option/timing types |

## What changed

Four packages had their public surface narrowed to what applications and cross-package
consumers actually use. Everything else moved to `/internal`:

| package | before | after | removed |
|---|---:|---:|---:|
| compute-webgpu | 83 | 3 | 80 |
| geometry | 135 | 41 | 94 |
| shape | 23 | 2 | 21 |
| constraint | 17 | 7 | 10 |
| layout | 12 | 2 | 10 |
| spatial | 6 | 2 | 4 |

Total: **296 → 77 public symbols** after the first two passes. Still using `export *`
(and therefore still to be narrowed): core (44), engine (34), compute (77).

## Consuming the internal surface

```ts
// ✅ supported
import { PartitionGraphEngine } from "@partitiongraph/engine";

// ⚠️ in-repo only — may change without notice
import { packPipelineInput } from "@partitiongraph/engine/internal";
```

## Adding a symbol

Start internal. Promote to `index.ts` only when an application needs it, and record the
reason in the package's index docblock.
