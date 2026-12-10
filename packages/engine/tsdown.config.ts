import { defineConfig } from "tsdown";

export default defineConfig({
  // Only the library entry. The worker entry (src/worker-entry.ts) is exported as
  // SOURCE so the consuming bundler inlines the engine into the worker chunk -- a
  // pre-built worker that imports "@partitiongraph/engine" cannot run in a browser
  // (bare module specifiers do not resolve there).
  entry: ["src/index.ts"],
  format: ["esm"],
  target: "es2022",
  dts: true,
  clean: true,
  sourcemap: true,
});
