import { defineConfig } from "tsdown";

/**
 * G6 adapter build.
 *
 * G6 v5's transitive type declarations contain a default-export mismatch in
 * `@antv/util` that rolldown's DTS bundler cannot resolve. The runtime bundle is
 * unaffected, so JS is built here and the public declaration is copied from
 * `src/public-types.d.mts` afterwards (see the `build` script in package.json).
 */
export default defineConfig({
  entry: ["src/index.ts"],
  format: ["esm"],
  target: "es2022",
  dts: false,
  clean: true,
  sourcemap: true,
});
