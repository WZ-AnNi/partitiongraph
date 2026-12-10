#!/usr/bin/env node
/**
 * Reliable engine benchmark.
 *
 * Why this exists: every performance mistake in this project came from measurement, not
 * from code. Three concrete failures so far --
 *   1. comparing a whole frame against pure force work (made WASM look 4x slower),
 *   2. reading stats.nodeForceMs off tickAsync, whose totalMs excluded the pre-tick force
 *      work (frames reported total < force, which is impossible),
 *   3. a bare A/B where the winner was decided by process warm-up order (two runs picked
 *      opposite winners; swapping order flipped the result).
 *
 * This script enforces the rules that would have caught all three:
 *   - one process, one JIT state, ALL arms measured interleaved
 *   - discard warm-up rounds
 *   - report median AND the spread, so a noisy result is visible rather than quoted
 *   - report the ratio between arms measured in the SAME round
 */
import { spawnSync } from "node:child_process";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
console.log("Engine benchmark (interleaved arms, warm-up discarded, median + spread)");
const res = spawnSync(
  process.execPath,
  [resolve(root, "node_modules/vitest/vitest.mjs"), "run", "tests/bench/engine-bench.test.ts"],
  { cwd: root, stdio: "inherit", encoding: "utf8" }
);
process.exitCode = res.status ?? 1;