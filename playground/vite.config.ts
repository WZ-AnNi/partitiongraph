import { defineConfig } from "vite";
import { resolve } from "node:path";

/**
 * The playground consumes workspace packages from source so hot reload works and
 * no pre-build step is needed during development.
 */
export default defineConfig({
  root: __dirname,
  resolve: {
    alias: {
      // /internal aliases MUST come before the package root: Vite aliases are
      // prefix replacements, so the root entry would otherwise swallow them.
      "@partitiongraph/geometry/internal": resolve(__dirname, "../packages/geometry/src/internal.ts"),
      "@partitiongraph/spatial/internal": resolve(__dirname, "../packages/spatial/src/internal.ts"),
      "@partitiongraph/shape/internal": resolve(__dirname, "../packages/shape/src/internal.ts"),
      "@partitiongraph/constraint/internal": resolve(__dirname, "../packages/constraint/src/internal.ts"),
      "@partitiongraph/layout/internal": resolve(__dirname, "../packages/layout/src/internal.ts"),
      "@partitiongraph/compute-webgpu/internal": resolve(__dirname, "../packages/compute-webgpu/src/internal.ts"),
      "@partitiongraph/core/internal": resolve(__dirname, "../packages/core/src/internal.ts"),
      "@partitiongraph/core": resolve(__dirname, "../packages/core/src/index.ts"),
      "@partitiongraph/geometry": resolve(__dirname, "../packages/geometry/src/index.ts"),
      "@partitiongraph/spatial": resolve(__dirname, "../packages/spatial/src/index.ts"),
      "@partitiongraph/shape": resolve(__dirname, "../packages/shape/src/index.ts"),
      "@partitiongraph/constraint": resolve(__dirname, "../packages/constraint/src/index.ts"),
      "@partitiongraph/layout": resolve(__dirname, "../packages/layout/src/index.ts"),
      "@partitiongraph/engine/internal": resolve(__dirname, "../packages/engine/src/internal.ts"),
      "@partitiongraph/engine": resolve(__dirname, "../packages/engine/src/index.ts"),
      "@partitiongraph/renderer": resolve(__dirname, "../packages/renderer/src/index.ts"),
      "@partitiongraph/partitiongraph": resolve(__dirname, "../packages/partitiongraph/src/index.ts"),
      "@partitiongraph/benchmark": resolve(__dirname, "../benchmark/src/index.ts"),
      "@partitiongraph/renderer-sigma": resolve(__dirname, "../packages/renderer-sigma/src/index.ts"),
      "@partitiongraph/renderer-g6": resolve(__dirname, "../packages/renderer-g6/src/index.ts"),
      "@partitiongraph/renderer-pixi": resolve(__dirname, "../packages/renderer-pixi/src/index.ts"),
      "@partitiongraph/spiderweb": resolve(__dirname, "../packages/renderer-spiderweb/src/index.ts"),
      "@partitiongraph/compute/internal": resolve(__dirname, "../packages/compute/src/internal.ts"),
      "@partitiongraph/compute": resolve(__dirname, "../packages/compute/src/index.ts"),
      "@partitiongraph/compute-wasm": resolve(__dirname, "../crate/compute-wasm/src/index.ts"),
      "@partitiongraph/compute-webgpu": resolve(__dirname, "../packages/compute-webgpu/src/index.ts"),
    },
  },
  // The WASM runtime fetches its .wasm artifact from ../pkg/ relative to the module,
  // which Vite serves through /@fs — allow the whole monorepo so that resolves.
  server: { port: 5173, open: false, fs: { allow: [resolve(__dirname, "..")] } },
  // Loading the compute packages from source keeps their import.meta.url-based wasm
  // path intact; pre-bundling would rewrite it and break artifact lookup.
  optimizeDeps: { exclude: ["@partitiongraph/compute-wasm", "@partitiongraph/compute-webgpu"] },
  build: { outDir: "dist", sourcemap: true, target: "es2022" },
});
