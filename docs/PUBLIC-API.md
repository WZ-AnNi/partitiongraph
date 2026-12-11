# Public API surface

## Declarative entry point

Most applications should not touch the per-package API at all. One call describes the
graph you want and returns a running one:

```ts
import { createPartitionGraph } from "@partitiongraph/partitiongraph";

const pg = await createPartitionGraph({
  container: "#host",   // element or selector
  dataset: "large",     // a preset scale, or an explicit DatasetSpec
  renderer: "spiderweb",// spiderweb | pixi | sigma | g6
  decoupled: true,      // physics in a worker, rendering at display rate
  theme: { background: "#0b0d12" },
  onFrame: (stats) => console.log(stats.fps),
});

pg.setMinimumSpacing(40);
pg.loadDataset("medium");
await pg.useRenderer("pixi");
pg.destroy();
```

That is the whole setup: dataset generation, engine construction, adapter loading, the
worker (when `decoupled`), the frame loop and teardown are all owned by the library.
The `png`-style per-package API below remains available for applications that need
lower-level control.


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
| partitiongraph | 5 | **declarative entry: `createPartitionGraph` + app/option types** |
| compute | 46 | backend contract, scheduler, kernel I/O types |
| geometry | 41 | vector/polygon primitives other packages share |
| core | 33 | data model + dataset generator |
| renderer | 21 | adapter contract, theme, frame types |
| engine | 15 | engine, worker clients, frame adapter |
| constraint | 7 | envelope + separation contract |
| renderer-g6 | 7 | `createAdapter` + adapter |
| spiderweb | 6 | `createAdapter`, adapter, options, theme |
| compute-webgpu | 3 | `WebGpuBackend` + option/timing types |
| renderer-sigma | 3 | `createAdapter` + adapter |
| shape | 3 | contour construction only |
| spatial | 3 | spatial hash |
| layout | 2 | force params only |
| renderer-pixi | 2 | `createAdapter` + adapter |

**Total: 197 public symbols across 15 packages**, down from 470 before the split (−58%).
Of those, an application normally needs **5** (`createPartitionGraph` and its types).

## What changed

| package | before | after | removed |
|---|---:|---:|---:|
| geometry | 135 | 41 | 94 |
| compute-webgpu | 83 | 3 | 80 |
| compute | 77 | 46 | 31 |
| shape | 23 | 3 | 20 |
| engine | 34 | 15 | 19 |
| core | 44 | 33 | 11 |
| constraint | 17 | 7 | 10 |
| layout | 12 | 2 | 10 |
| spatial | 6 | 3 | 3 |

Every package now lists its exports explicitly; no package uses `export *` on `index.ts`.

## Consuming the internal surface

```ts
// ✅ supported
import { PartitionGraphEngine } from "@partitiongraph/engine";

// ⚠️ in-repo only — may change without notice
import { runRegionPipeline } from "@partitiongraph/engine/internal";
```

## Adding a symbol

Start internal. Promote to `index.ts` only when an application needs it, and record the
reason in the package's index docblock.

## Build notes (learned the hard way)

1. **`external: [/^@partitiongraph\//]` is required in every `tsdown.config.ts`.** Without
   it the dts bundler inlines dependency types, producing duplicate class declarations
   (e.g. `ComputeScheduler` with a private field) that are structurally identical but
   mutually unassignable.

2. **`/internal` aliases must precede the package root** in both `vitest.config.ts` and
   `playground/vite.config.ts`. Vite aliases are prefix replacements, so the root entry
   otherwise swallows the subpath.

3. **Rebuild after changing exports.** `worker-transport.test.ts` imports the engine `dist`
   inside a real worker thread; a stale `dist` hangs the worker instead of failing loudly.
   Run `node scripts/build-all.mjs` before the suite.
