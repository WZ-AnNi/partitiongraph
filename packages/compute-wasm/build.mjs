#!/usr/bin/env node
/**
 * Build the wasm SIMD artifact for this TypeScript package.
 *
 * Layout contract: the Rust crate lives in `crate/compute-wasm` (Cargo.toml +
 * `src/*.rs`), the TypeScript package lives here in `packages/compute-wasm`. This
 * script runs cargo in the crate and copies the raw artifact into `pkg-simd`, where
 * the loader resolves it next to `src/`. Only one artifact is shipped: the SIMD
 * build. The scalar build was removed, so there is no ambiguous fallback path.
 *
 * ## Why `cargo build` and not `wasm-pack build --target web` (measured, not assumed)
 *
 * The kernels export plain `extern "C"` symbols and the crate has NO wasm-bindgen
 * dependency, so there is nothing for wasm-bindgen-cli to generate. `wasm-pack build
 * --target web --release` was tried first and on this toolchain (`wasm-pack 0.13.1`,
 * `wasm-bindgen 0.2.130`, Windows) it hangs in the `wasm-opt` post-processing step.
 * That is a toolchain problem, not a code problem, so the build uses
 * `cargo build --target wasm32-unknown-unknown --release`, which completes in ~25s
 * cold and ~1s warm and produces exactly the artifact the loader wants. `wasm-opt`
 * is also disabled in `Cargo.toml`'s wasm-pack profile metadata.
 *
 * Copying the raw `.wasm` into `pkg-simd/` also keeps the loader honest: it must
 * instantiate the module itself (it does, and the module needs zero imports), rather
 * than depending on generated JS glue that would differ per tool version.
 *
 * Usage (from this package):
 *   node build.mjs
 */
import { spawnSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, statSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
/** The Rust crate, which owns Cargo.toml and every .rs file. */
const crateDir = resolve(here, "../../crate/compute-wasm");
const TARGET = "wasm32-unknown-unknown";
// Honour CARGO_TARGET_DIR exactly like cargo does (relative to the crate cwd), so a
// CI with a shared target cache finds the artifact where cargo actually wrote it.
const targetRoot = process.env.CARGO_TARGET_DIR
  ? resolve(crateDir, process.env.CARGO_TARGET_DIR)
  : resolve(crateDir, "target");
const CRATE_WASM = resolve(targetRoot, TARGET, "release/compute_wasm.wasm");

if (!existsSync(resolve(crateDir, "Cargo.toml"))) {
  console.error(`[compute-wasm] Rust crate not found at ${crateDir}`);
  process.exit(1);
}

/** Fail with an actionable message instead of a stack trace. */
function requireToolchain() {
  const cargo = spawnSync("cargo", ["--version"], { encoding: "utf8" });
  if (cargo.status !== 0) {
    console.error(
      "[compute-wasm] cargo not found on PATH.\n" +
      "  Install Rust (https://rustup.rs), then:\n" +
      "    rustup target add wasm32-unknown-unknown"
    );
    return false;
  }
  const targets = spawnSync("rustup", ["target", "list", "--installed"], { encoding: "utf8" });
  if (targets.status === 0 && !targets.stdout.includes(TARGET)) {
    console.error(
      `[compute-wasm] the ${TARGET} target is not installed.\n` +
      `  Run: rustup target add ${TARGET}`
    );
    return false;
  }
  return true;
}

if (!requireToolchain()) process.exit(1);

console.log(`[compute-wasm] cargo build --target ${TARGET} --release (cwd ${crateDir})`);
const result = spawnSync("cargo", ["build", "--target", TARGET, "--release"], {
  cwd: crateDir,
  stdio: "inherit",
});
if (result.status !== 0) {
  console.error(`[compute-wasm] build FAILED (exit ${result.status})`);
  process.exit(1);
}
if (!existsSync(CRATE_WASM)) {
  console.error(`[compute-wasm] expected artifact missing at ${CRATE_WASM}`);
  process.exit(1);
}

// Artifacts live with the TypeScript package so the loader's "../pkg-simd" URL and
// the published "files" list both find them.
const outDir = resolve(here, "pkg-simd");
mkdirSync(outDir, { recursive: true });
const dest = resolve(outDir, "compute_wasm_bg.wasm");
copyFileSync(CRATE_WASM, dest);
const bytes = statSync(dest).size;
console.log(`[compute-wasm] pkg-simd/compute_wasm_bg.wasm (${bytes} bytes)`);
console.log("[compute-wasm] build OK");
