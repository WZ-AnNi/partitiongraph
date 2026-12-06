import { defineConfig } from "tsdown";

export default defineConfig({
  // `browser-entry` is the harness the Playwright driver loads; it must be a real
  // build artifact so the harness page can import a stable module.
  entry: [
    "src/index.ts",
    "src/run-node.ts",
    "src/browser-entry.ts",
    "src/run-compute-bench.ts",
    "src/compute-worker-adapter.ts",
  ],
  format: ["esm"],
  target: "es2022",
  dts: false,
  clean: true,
  sourcemap: true,
  external: [/^pixi\.js/, /^sigma$/, /^graphology$/, /^@antv\//],
});
