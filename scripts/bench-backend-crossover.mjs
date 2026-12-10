#!/usr/bin/env node
/**
 * Engine-level compute backend crossover benchmark.
 *
 * Answers one question with numbers: does offloading force-simulation to a compute
 * backend actually help THIS engine?
 *
 * It matters because the two implementations use different algorithms:
 *   - the engine's inline step uses the spatial neighbour index (O(n * neighbours))
 *   - the compute kernels evaluate all n(n-1)/2 pairs (O(n^2))
 * At 20k nodes that is 1.17M pairs vs 200M -- a 171x difference in work, which no
 * amount of native-code speed can recover.
 *
 * Usage: node --experimental-strip-types scripts/bench-backend-crossover.mjs
 */
import { spawnSync } from "node:child_process";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
console.log("Engine compute-backend crossover (inline spatial index vs all-pairs kernels)");
console.log("Run from the repo root; uses vitest to supply the workspace aliases.\n");
const res = spawnSync(
  process.execPath,
  [
    resolve(root, "node_modules/vitest/vitest.mjs"),
    "run",
    "tests/regression/backend-crossover.test.ts",
    "--reporter=basic",
  ],
  { cwd: root, stdio: "inherit", encoding: "utf8" }
);
process.exitCode = res.status ?? 1;
