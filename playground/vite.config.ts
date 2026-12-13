import { defineConfig } from "vite";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

// ESM-safe: the config is loaded natively by `vite --configLoader runner`, where
// `here` does not exist.
const here = dirname(fileURLToPath(import.meta.url));

/**
 * The playground consumes workspace packages from source so hot reload works and
 * no pre-build step is needed during development.
 */
export default defineConfig({
  root: here,
  resolve: {
    alias: {
      // /internal aliases MUST come before the package root: Vite aliases are
      // prefix replacements, so the root entry would otherwise swallow them.
      "@partitiongraph/spatial/internal": resolve(here, "../packages/spatial/src/internal.ts"),
      "@partitiongraph/shape/internal": resolve(here, "../packages/shape/src/internal.ts"),
      "@partitiongraph/constraint/internal": resolve(here, "../packages/constraint/src/internal.ts"),
      "@partitiongraph/layout/internal": resolve(here, "../packages/layout/src/internal.ts"),
      "@partitiongraph/compute-webgpu/internal": resolve(here, "../packages/compute-webgpu/src/internal.ts"),
      "@partitiongraph/core/internal": resolve(here, "../packages/core/src/internal.ts"),
      "@partitiongraph/core": resolve(here, "../packages/core/src/index.ts"),
      "@partitiongraph/geometry": resolve(here, "../packages/geometry/src/index.ts"),
      "@partitiongraph/spatial": resolve(here, "../packages/spatial/src/index.ts"),
      "@partitiongraph/shape": resolve(here, "../packages/shape/src/index.ts"),
      "@partitiongraph/constraint": resolve(here, "../packages/constraint/src/index.ts"),
      "@partitiongraph/layout": resolve(here, "../packages/layout/src/index.ts"),
      "@partitiongraph/engine/internal": resolve(here, "../packages/engine/src/internal.ts"),
      "@partitiongraph/engine": resolve(here, "../packages/engine/src/index.ts"),
      "@partitiongraph/renderer": resolve(here, "../packages/renderer/src/index.ts"),
      "@partitiongraph/partitiongraph": resolve(here, "../packages/partitiongraph/src/index.ts"),
      "@partitiongraph/benchmark": resolve(here, "../benchmark/src/index.ts"),
      "@partitiongraph/renderer-sigma": resolve(here, "../packages/renderer-sigma/src/index.ts"),
      "@partitiongraph/renderer-pixi": resolve(here, "../packages/renderer-pixi/src/index.ts"),
      "@partitiongraph/spiderweb": resolve(here, "../packages/renderer-spiderweb/src/index.ts"),
      "@partitiongraph/compute/internal": resolve(here, "../packages/compute/src/internal.ts"),
      "@partitiongraph/compute": resolve(here, "../packages/compute/src/index.ts"),
      "@partitiongraph/compute-wasm": resolve(here, "../packages/compute-wasm/src/index.ts"),
      "@partitiongraph/compute-webgpu": resolve(here, "../packages/compute-webgpu/src/index.ts"),
    },
  },
  // The WASM runtime fetches its .wasm artifact from ../pkg/ relative to the module,
  // which Vite serves through /@fs — allow the whole monorepo so that resolves.
  server: { port: 5173, open: false, fs: { allow: [resolve(here, "..")] } },
  // Loading the compute packages from source keeps their import.meta.url-based wasm
  // path intact; pre-bundling would rewrite it and break artifact lookup.
  optimizeDeps: { exclude: ["@partitiongraph/compute-wasm", "@partitiongraph/compute-webgpu"] },
  build: { outDir: "dist", sourcemap: true, target: "es2022" },
});
