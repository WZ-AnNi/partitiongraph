import { defineConfig } from "tsdown";

export default defineConfig({
  entry: ["src/index.ts", "src/internal.ts"],
  format: ["esm"],
  // Keep workspace packages external: their .d.mts must stay REFERENCES, not be inlined.
  // Inlining duplicated class declarations (e.g. ComputeScheduler with a private field)
  // and made structurally identical types mutually unassignable.
  external: [/^@partitiongraph\//],
  target: "es2022",
  dts: true,
  clean: true,
  sourcemap: true,
});
