/**
 * Build self-contained browser bundles for each renderer adapter.
 *
 * The benchmark harness runs inside a real browser, where bare module specifiers
 * like `pixi.js` or `@partitiongraph/renderer` cannot be resolved unless a bundler
 * rewrote them. Rather than fight Vite's dev-time resolution for out-of-root
 * packages, each adapter is bundled here with ALL dependencies inlined, producing a
 * single ES module per backend that the harness imports directly.
 */
import { build } from "tsdown";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { existsSync, mkdirSync } from "node:fs";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
// NOT public/: Vite refuses to serve modules from public/ through its transform
// pipeline, and a dynamic import needs that pipeline. A plain sibling directory is
// served normally.
const outDir = resolve(root, "benchmark/backends");
mkdirSync(outDir, { recursive: true });

const BACKENDS = [
  { name: "renderer-pixi", entry: "packages/renderer-pixi/src/index.ts" },
  { name: "renderer-sigma", entry: "packages/renderer-sigma/src/index.ts" },
  { name: "renderer-g6", entry: "packages/renderer-g6/src/index.ts" },
  { name: "renderer-spiderweb", entry: "packages/renderer-spiderweb/src/index.ts" },
];

const aliases = {
  "@partitiongraph/core": "packages/core/src/index.ts",
  "@partitiongraph/geometry": "packages/geometry/src/index.ts",
  "@partitiongraph/spatial": "packages/spatial/src/index.ts",
  "@partitiongraph/shape": "packages/shape/src/index.ts",
  "@partitiongraph/constraint": "packages/constraint/src/index.ts",
  "@partitiongraph/layout": "packages/layout/src/index.ts",
  "@partitiongraph/engine": "packages/engine/src/index.ts",
  "@partitiongraph/renderer": "packages/renderer/src/index.ts",
};

let failed = false;
for (const b of BACKENDS) {
  const entry = resolve(root, b.entry);
  if (!existsSync(entry)) {
    console.warn(`[backends] ${b.name}: entry missing (${b.entry}); skipped`);
    continue;
  }
  process.stdout.write(`${b.name.padEnd(16)} `);
  try {
    await build({
      entry: [entry],
      outDir,
      // Inline every dependency so the output is loadable straight from a URL.
      deps: { alwaysBundle: () => true, neverBundle: [] },
      format: ["esm"],
      target: "es2022",
      platform: "browser",
      dts: false,
      sourcemap: false,
      clean: false,
      alias: Object.fromEntries(
        Object.entries(aliases).map(([k, v]) => [k, resolve(root, v)])
      ),
      outputOptions: {
        entryFileNames: `${b.name}.mjs`,
        // All internal chunks go into the same directory so relative imports resolve.
        chunkFileNames: `${b.name}-chunk-[hash].mjs`,
      },
    });
    console.log("OK");
  } catch (err) {
    console.log("FAIL");
    console.error(String(err && err.message ? err.message : err).slice(0, 600));
    failed = true;
  }
}
process.exitCode = failed ? 1 : 0;
