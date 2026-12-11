import { defineConfig } from "tsdown";

export default defineConfig({
  entry: ["src/index.ts"],
  format: ["esm"],
  target: "es2022",
  external: [/^@partitiongraph\//],
  dts: true,
  clean: true,
  sourcemap: true,
});
