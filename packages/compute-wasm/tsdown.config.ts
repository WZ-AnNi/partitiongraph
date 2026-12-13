import { defineConfig } from "tsdown";

export default defineConfig({
  entry: ["src/index.ts"],
  format: ["esm"],
  target: "es2022",
  dts: true,
  clean: true,
  sourcemap: true,
  // The .wasm artifact is a runtime asset loaded by URL, never bundled.
  external: [/compute_wasm/],
});
