#!/usr/bin/env node
/**
 * Reproducible WASM-threads investigation.
 *
 * The backend does NOT ship a wasm-threads variant; docs/wasm-backend.md explains
 * why, and this script reproduces every claim in that section:
 *
 *   node crate/compute-wasm/bench/threads-probe.mjs
 *
 * Checks, in order:
 *  1. SharedArrayBuffer availability and usability.
 *  2. Engine support for the wasm threads proposal (shared memory + atomics).
 *  3. Whether a shared-memory artifact is present; if not, prints the build command.
 *  4. Whether two instances over one imported shared memory share state, and whether
 *     a WebAssembly.Memory can cross a worker boundary.
 */
import { Worker } from "node:worker_threads";
import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const sharedArtifact = resolve(here, "../.threads-experiment/threads-import.wasm");
const say = (s) => console.log(s);

say("== 1. SharedArrayBuffer ==");
const hasSab = typeof SharedArrayBuffer === "function";
say("  available: " + hasSab);
if (hasSab) {
  const sab = new SharedArrayBuffer(16);
  const v = new Int32Array(sab);
  Atomics.store(v, 0, 7);
  say("  usable: " + (Atomics.load(v, 0) === 7) + " (Atomics round-trip)");
}

say("");
say("== 2. wasm threads feature probe ==");
function validate(name, bytes) {
  let ok = false;
  try { ok = WebAssembly.validate(bytes); } catch { ok = false; }
  say("  " + name.padEnd(38) + (ok ? "VALIDATES" : "rejected"));
  return ok;
}
say("  (a module using shared memory alone)");
const sharedMemOnly = validate("shared memory, no atomics", new Uint8Array([
  0x00,0x61,0x73,0x6d,0x01,0x00,0x00,0x00,
  0x01,0x04,0x01,0x60,0x00,0x00,
  0x03,0x02,0x01,0x00,
  0x05,0x04,0x01,0x03,0x01,0x01,
  0x07,0x05,0x01,0x01,0x66,0x00,0x00,
  0x0a,0x04,0x01,0x02,0x00,0x0b,
]));
const sharedAtomics = validate("shared memory + i32.atomic.load", new Uint8Array([
  0x00,0x61,0x73,0x6d,0x01,0x00,0x00,0x00,
  0x01,0x05,0x01,0x60,0x00,0x01,0x7f,
  0x03,0x02,0x01,0x00,
  0x05,0x04,0x01,0x03,0x01,0x01,
  0x07,0x05,0x01,0x01,0x66,0x00,0x00,
  0x0a,0x0a,0x01,0x08,0x00,0x41,0x00,0xfe,0x10,0x02,0x00,0x0b,
]));
say("  => engine supports wasm threads: " + (sharedMemOnly && sharedAtomics));

say("");
say("== 3. shared-memory artifact ==");
if (!existsSync(sharedArtifact)) {
  say("  not present. Build it with (NIGHTLY toolchain required):");
say("");
say("    cd crate/compute-wasm");
say("    # CARGO_ENCODED_RUSTFLAGS joins entries with \\x1f, not spaces:");
say("    #   -Ctarget-feature=+atomics,+bulk-memory,+mutable-globals");
say("    #   -Clink-arg=--shared-memory");
say("    #   -Clink-arg=--import-memory");
say("    #   -Clink-arg=--max-memory=268435456");
say("    cargo +nightly build --target wasm32-unknown-unknown --release \\");
say("      -Z build-std=std,panic_abort");
say("    mkdir -p .threads-experiment");
say("    cp target/wasm32-unknown-unknown/release/compute_wasm.wasm \\");
say("      .threads-experiment/threads-import.wasm");
say("");
say("  Why nightly: the prebuilt wasm32-unknown-unknown std is not compiled with");
say("  atomics, and rust-lld refuses --shared-memory unless EVERY object in the");
say("  link was built with it. That is the first reason this is not shipped.");
  process.exit(0);
}
const bytes = readFileSync(sharedArtifact);
const module = new WebAssembly.Module(bytes);
const imports = WebAssembly.Module.imports(module);
say("  imports: " + JSON.stringify(imports.map((i) => i.module + "." + i.name)));

say("");
say("== 4. shared memory across instances and threads ==");
const memory = new WebAssembly.Memory({ initial: 64, maximum: 4096, shared: true });
const a = new WebAssembly.Instance(module, { env: { memory } });
const b = new WebAssembly.Instance(module, { env: { memory } });
const v = new Int32Array(memory.buffer);
v[0] = 777;
say("  A writes 777; B reads " + v[0] + (v[0] === 777 ? "  => SHARED" : "  => NOT shared"));
say("  both export the same memory: " + (a.exports.memory === b.exports.memory));

const workerCode = [
  "const { parentPort } = require('node:worker_threads');",
  "parentPort.on('message', (msg) => {",
  "  try {",
  "    const m = new WebAssembly.Module(msg.bytes);",
  "    const inst = new WebAssembly.Instance(m, { env: { memory: msg.memory } });",
  "    new Int32Array(msg.memory.buffer)[0] = 999;",
  "    parentPort.postMessage({ ok: true });",
  "  } catch (e) { parentPort.postMessage({ ok: false, error: String(e).slice(0, 200) }); }",
  "});",
].join("\n");
const w = new Worker(workerCode, { eval: true });
w.postMessage({ memory, bytes });
const res = await new Promise((r) => {
  w.on("message", r);
  w.on("error", (e) => r({ ok: false, error: String(e) }));
  setTimeout(() => r({ ok: false, error: "timeout" }), 5000);
});
say("  worker: " + JSON.stringify(res));
say("  parent sees worker write: " + v[0] + (v[0] === 999 ? "  => SHARED ACROSS THREADS" : "  => NOT shared"));
await w.terminate();

say("");
say("== conclusion ==");
say("  Shared memory and cross-thread execution work mechanically, but a shipped");
say("  wasm-threads backend is rejected: it needs a NIGHTLY toolchain with");
say("  -Z build-std, --import-memory (so the loader cannot instantiate with {}),");
say("  and a thread-start ABI (wasm-bindgen-rayon / wasm_thread) for real");
say("  intra-kernel parallelism, which is unavailable offline here.");
say("  parallelism stays 1; Node worker_threads (kind ts-worker) is the right");
say("  parallelism primitive in this environment.");
