/**
 * Publish the hand-authored public declaration as the package's dist entry.
 *
 * Needed because G6 v5's transitive declarations cannot be bundled (see
 * tsdown.config.ts). Failing loudly is correct: a silently missing .d.mts would
 * make downstream packages resolve G6 adapter types as `any`.
 */
import { copyFileSync, existsSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const src = resolve(here, "src/public-types.d.mts");
const dest = resolve(here, "dist/index.d.mts");

if (!existsSync(src)) {
  console.error("[renderer-g6] src/public-types.d.mts is missing; cannot emit types");
  process.exit(1);
}
if (!existsSync(resolve(here, "dist"))) {
  console.error("[renderer-g6] dist/ is missing; run tsdown first");
  process.exit(1);
}
copyFileSync(src, dest);
console.log("[renderer-g6] emitted dist/index.d.mts");
