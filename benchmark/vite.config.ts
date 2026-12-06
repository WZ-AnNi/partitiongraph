import { defineConfig } from "vite";
import { resolve } from "node:path";

/**
 * Vite config for the browser benchmark harness (real GPU backends).
 *
 * The harness resolves packages to their BUILT output, not to source, for two
 * reasons:
 *  - a benchmark run must be stable and reproducible; hot-reloading source would
 *    let an unrelated file edit invalidate a measurement mid-run,
 *  - it measures what users actually ship.
 */
import { existsSync, readFileSync } from "node:fs";

const here = import.meta.dirname;
const dist = (name: string) => resolve(here, "../packages", name, "dist/index.mjs");

/** Resolve an optional renderer package, falling back to a throwing stub. */
const optionalDist = (name: string) => {
  const built = dist(name);
  return existsSync(built) ? built : resolve(here, "src/missing-backend.ts");
};

/**
 * Serve ./backends/* at /backends/* without Vite's dependency pre-bundling, so the
 * browser loads the pre-bundled self-contained adapter modules verbatim.
 */
const serveBackends = {
  name: "partitiongraph-serve-backends",
  configureServer(server: { middlewares: { use: (fn: unknown) => void } }) {
    server.middlewares.use((req: { url?: string }, res: unknown, next: () => void) => {
      const url = req.url ?? "";
      if (!url.startsWith("/backends/")) return next();
      const rel = url.split("?")[0].replace(/^\/backends\//, "");
      const file = resolve(here, "backends", rel);
      if (!existsSync(file)) return next();
      const r = res as { setHeader: (k: string, v: string) => void; end: (b: unknown) => void };
      r.setHeader("Content-Type", "text/javascript; charset=utf-8");
      r.setHeader("Cache-Control", "no-store");
      r.end(readFileSync(file));
    });
  },
};

export default defineConfig({
  root: here,
  plugins: [serveBackends],
  resolve: {
    alias: {
      "@partitiongraph/core": dist("core"),
      "@partitiongraph/geometry": dist("geometry"),
      "@partitiongraph/spatial": dist("spatial"),
      "@partitiongraph/shape": dist("shape"),
      "@partitiongraph/constraint": dist("constraint"),
      "@partitiongraph/layout": dist("layout"),
      "@partitiongraph/engine": dist("engine"),
      "@partitiongraph/renderer": dist("renderer"),
      // Optional backends point at their build when present, otherwise at a stub
      // module that throws a precise "not built" error at use time.
      "@partitiongraph/renderer-sigma": optionalDist("renderer-sigma"),
      "@partitiongraph/renderer-g6": optionalDist("renderer-g6"),
      "@partitiongraph/renderer-pixi": optionalDist("renderer-pixi"),
    },
  },
  // The benchmark backend bundles live in ./backends (NOT public/: Vite refuses to
  // transform modules from public/, and a dynamic import needs the transform).
  publicDir: false,
  server: {
    host: "127.0.0.1",
    port: 5174,
    strictPort: true,
    // No HMR in benchmark mode: a reload mid-run would destroy the measurement.
    hmr: false,
    watch: null,
  },
  // The built harness imports the renderer packages through these aliases; tell
  // Vite to pre-bundle the third-party dependencies so first-frame cost is excluded
  // from the measured runs.
  optimizeDeps: {
    include: ["pixi.js"],
    exclude: ["@antv/g6", "sigma", "graphology"],
  },
  build: {
    outDir: "dist-browser",
    target: "es2022",
    sourcemap: true,
    rollupOptions: { input: { bench: resolve(here, "benchmark.html") } },
  },
});
