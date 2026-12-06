#!/usr/bin/env node
/**
 * Build the Rust/WASM compute artifacts.
 *
 *   pkg/        scalar build (no `simd` cargo feature)  -> capabilities.kind "wasm"
 *   pkg-simd/   SIMD build   (`simd` cargo feature)     -> capabilities.kind "wasm-simd"
 *
 * ## Why `cargo build` and not `wasm-pack build --target web` (measured, not assumed)
 *
 * The kernels export plain `extern "C"` symbols and the crate has NO
 * wasm-bindgen dependency, so there is nothing for wasm-bindgen-cli to generate.
 * `wasm-pack build --target web --release` was tried first and on this toolchain
 * (`wasm-pack 0.13.1`, `wasm-bindgen 0.2.130`, Windows) it hangs in the
 * `wasm-opt` post-processing step: the scalar build completed once in ~90s, then
 * the SIMD build sat in the wasm-opt install/run phase past a 4-minute wall clock
 * with no output. That is a toolchain problem, not a code problem, so the build
 * was moved to `cargo build --target wasm32-unknown-unknown --release`, which
 * completes in ~25s cold and ~1s warm and produces exactly the artifact the
 * loader wants. `wasm-opt` is also disabled in `Cargo.toml`'s wasm-pack profile
 * metadata, so if someone does run wasm-pack it will not re-enter that hang.
 *
 * Copying the raw `.wasm` into `pkg/` also keeps the loader honest: it must
 * instantiate the module itself (it does, and the module needs zero imports),
 * rather than depending on generated JS glue that would differ per tool version.
 *
 * Usage:
 *   node build.mjs            # build both artifacts
 *   node build.mjs --scalar   # scalar only
 *   node build.mjs --simd     # SIMD only
 */
import { spawnSync } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync, rmSync, statSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const args = new Set(process.argv.slice(2));
const wantAll = !args.has("--scalar") && !args.has("--simd");
const wantScalar = wantAll || args.has("--scalar");
const wantSimd = wantAll || args.has("--simd");

const TARGET = "wasm32-unknown-unknown";
const CRATE_WASM = resolve(here, `target/${TARGET}/release/compute_wasm.wasm`);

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
  // The target check is separate because it is the single most common setup gap.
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

function build(label, features, outDir) {
  const argv = ["build", "--target", TARGET, "--release"];
  if (features) argv.push("--features", features);
  console.log(`[compute-wasm] ${label}: cargo ${argv.join(" ")}`);
  const r = spawnSync("cargo", argv, { cwd: here, stdio: "inherit" });
  if (r.status !== 0) {
    console.error(`[compute-wasm] ${label} build FAILED (exit ${r.status})`);
    return null;
  }
  if (!existsSync(CRATE_WASM)) {
    console.error(`[compute-wasm] ${label}: expected artifact missing at ${CRATE_WASM}`);
    return null;
  }
  const dir = resolve(here, outDir);
  mkdirSync(dir, { recursive: true });
  const dest = resolve(dir, "compute_wasm_bg.wasm");
  copyFileSync(CRATE_WASM, dest);
  const bytes = statSync(dest).size;
  console.log(`[compute-wasm] ${label}: ${outDir}/compute_wasm_bg.wasm (${bytes} bytes)`);
  return dest;
}

if (!requireToolchain()) process.exit(1);

const built = [];
if (wantScalar) built.push(build("scalar", null, "pkg"));
if (wantSimd) built.push(build("simd", "simd", "pkg-simd"));

if (built.some((b) => b === null)) {
  console.error(
    "\n[compute-wasm] At least one artifact failed to build.\n" +
      "The TypeScript loader reports a missing artifact as a genuine unavailability\n" +
      "reason (capabilities.available === false) instead of throwing, so the test\n" +
      "suite will show the real error rather than silently passing."
  );
  process.exit(1);
}

console.log("\n[compute-wasm] build OK");
for (const p of built) console.log(`  ${p}`);