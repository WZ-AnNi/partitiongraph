import { defineConfig } from "tsdown";

export default defineConfig({
  entry: ["src/index.ts", "src/internal.ts"],
  format: ["esm"],
  target: "es2022",
  // Keep workspace packages external so their .d.mts stay references, not inlined copies.
  external: [/^@partitiongraph\//],
  dts: true,
  clean: true,
  sourcemap: true,
});
