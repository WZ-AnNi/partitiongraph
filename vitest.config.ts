import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    include: ["tests/**/*.test.ts"],
    environment: "node",
    testTimeout: 30_000,
    hookTimeout: 30_000,
    pool: "forks",
    reporters: ["default"],
  },
  resolve: {
    alias: {
      "@partitiongraph/core/internal": new URL("./packages/core/src/internal.ts", import.meta.url).pathname,
      "@partitiongraph/core": new URL("./packages/core/src/index.ts", import.meta.url).pathname,
      "@partitiongraph/geometry": new URL("./packages/geometry/src/index.ts", import.meta.url).pathname,
      "@partitiongraph/spatial/internal": new URL("./packages/spatial/src/internal.ts", import.meta.url).pathname,
      "@partitiongraph/spatial": new URL("./packages/spatial/src/index.ts", import.meta.url).pathname,
      "@partitiongraph/shape/internal": new URL("./packages/shape/src/internal.ts", import.meta.url).pathname,
      "@partitiongraph/shape": new URL("./packages/shape/src/index.ts", import.meta.url).pathname,
      "@partitiongraph/constraint/internal": new URL("./packages/constraint/src/internal.ts", import.meta.url).pathname,
      "@partitiongraph/constraint": new URL("./packages/constraint/src/index.ts", import.meta.url).pathname,
      "@partitiongraph/layout/internal": new URL("./packages/layout/src/internal.ts", import.meta.url).pathname,
      "@partitiongraph/layout": new URL("./packages/layout/src/index.ts", import.meta.url).pathname,
      "@partitiongraph/engine/internal": new URL("./packages/engine/src/internal.ts", import.meta.url).pathname,
      "@partitiongraph/engine": new URL("./packages/engine/src/index.ts", import.meta.url).pathname,
      "@partitiongraph/renderer": new URL("./packages/renderer/src/index.ts", import.meta.url).pathname,
      "@partitiongraph/partitiongraph": new URL("./packages/partitiongraph/src/index.ts", import.meta.url).pathname,
      "@partitiongraph/benchmark": new URL("./benchmark/src/index.ts", import.meta.url).pathname,
      "@partitiongraph/compute/internal": new URL("./packages/compute/src/internal.ts", import.meta.url).pathname,
      "@partitiongraph/compute": new URL("./packages/compute/src/index.ts", import.meta.url).pathname,
      // The internal subpath must come BEFORE the package root: Vite aliases are
      // prefix replacements, so the root alias would otherwise swallow "/internal".
      "@partitiongraph/compute-webgpu/internal": new URL("./packages/compute-webgpu/src/internal.ts", import.meta.url).pathname,
      "@partitiongraph/compute-webgpu": new URL("./packages/compute-webgpu/src/index.ts", import.meta.url).pathname,
      "@partitiongraph/compute-wasm": new URL("./packages/compute-wasm/src/index.ts", import.meta.url).pathname,
      "@partitiongraph/spiderweb": new URL("./packages/renderer-spiderweb/src/index.ts", import.meta.url).pathname,
    },
  },
});
