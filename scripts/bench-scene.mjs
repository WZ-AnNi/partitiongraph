#!/usr/bin/env node
/**
 * Isolated SceneBuilder measurement.
 *
 * The unit test suite also checks this, but under parallel vitest workers the CPU is
 * shared and the number becomes noise. Run this for a trustworthy figure:
 *
 *   node scripts/bench-scene.mjs
 *
 * Exits non-zero if the 20k/80k build exceeds the regression budget.
 */
import { spawnSync } from "node:child_process";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const res = spawnSync(
  process.execPath,
  [
    resolve(root, "node_modules/vitest/vitest.mjs"),
    "run",
    "tests/renderer-spiderweb/scene-cost.test.ts",
    "--reporter=basic",
  ],
  { cwd: root, stdio: "inherit", encoding: "utf8" }
);
process.exitCode = res.status ?? 1;
