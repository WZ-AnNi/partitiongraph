#!/usr/bin/env node
/**
 * Dead-code detector.
 *
 * Two independent checks, both conservative:
 *
 *  1. ORPHAN SOURCE FILES — a file under packages/<pkg>/src that no other file
 *     imports (module path or bare basename), excluding package entry points that
 *     are resolved by name or URL rather than imported:
 *       index.ts, internal.ts, worker-entry.ts, sim-worker-entry.ts
 *
 *  2. DECLARATION-ONLY EXPORTS — an exported function/class/const/type/interface
 *     whose identifier appears exactly once in the repository (its declaration).
 *     Public-barrel re-exports count as references, so index.ts symbols are kept.
 *     A small allowlist documents symbols that are public API despite having no
 *     in-repo caller (consumers live outside this repository).
 *
 * Usage:
 *   node scripts/dead-code-scan.mjs           # report, exit 0
 *   node scripts/dead-code-scan.mjs --check   # exit 1 when anything is found
 *
 * Known limitation (documented in docs/api.md §14): runtime-loaded modules
 * are referenced through URLs, not imports, so they are excluded explicitly; a
 * symbol re-exported only through a dynamic string cannot be seen by a text scan.
 */
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, basename } from "node:path";

const ROOT = new URL("..", import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1");
const SCAN_DIRS = ["packages", "tests", "benchmark", "playground", "scripts", "crate"];
const SKIP_DIRS = new Set(["node_modules", "dist", ".browser-test", ".browser-profile", ".gpu-test-bundle-extra"]);
const ENTRY_FILES = new Set(["index.ts", "internal.ts", "worker-entry.ts", "sim-worker-entry.ts"]);

/** Public API with no in-repo caller by design. Keep this list short and justify each entry. */
const DEAD_EXPORT_ALLOWLIST = new Map([]);

function walk(dir, out) {
  let entries;
  try {
    entries = readdirSync(dir, { withFileTypes: true });
  } catch {
    return;
  }
  for (const e of entries) {
    if (e.isDirectory()) {
      if (SKIP_DIRS.has(e.name) || e.name.startsWith(".")) continue;
      walk(join(dir, e.name), out);
    } else if (e.name.endsWith(".ts") && !e.name.endsWith(".d.ts")) {
      out.push(join(dir, e.name).split("\\").join("/"));
    }
  }
}

const allFiles = [];
for (const d of SCAN_DIRS) walk(join(ROOT, d), allFiles);
const text = new Map();
for (const f of allFiles) text.set(f, readFileSync(f, "utf8"));

// --- 1. orphan source files -------------------------------------------------
const srcFiles = [];
for (const pkg of readdirSync(join(ROOT, "packages"))) {
  const dir = join(ROOT, "packages", pkg, "src");
  try {
    if (!statSync(dir).isDirectory()) continue;
  } catch {
    continue;
  }
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    if (e.isFile() && e.name.endsWith(".ts")) srcFiles.push(join(dir, e.name).split("\\").join("/"));
  }
}
const orphans = [];
for (const f of srcFiles) {
  const base = basename(f).replace(/\.ts$/, "");
  if (ENTRY_FILES.has(basename(f))) continue;
  const re = new RegExp("[\"'/]" + base + "\\.(?:js|ts)[\"']");
  let refs = 0;
  for (const [g, s] of text) {
    if (g === f) continue;
    if (re.test(s) || s.includes("/" + base + ".js")) refs++;
  }
  if (refs === 0) orphans.push(f);
}

// --- 2. declaration-only exports -------------------------------------------
const exportRe = /export\s+(?:async\s+)?(?:function|class|const|let|type|interface|enum)\s+([A-Za-z_$][\w$]*)/g;
const deadExports = [];
for (const [f, src] of text) {
  if (!f.startsWith("packages/")) continue;
  let m;
  const re = new RegExp(exportRe.source, "g");
  while ((m = re.exec(src))) {
    const name = m[1];
    if (DEAD_EXPORT_ALLOWLIST.has(name)) continue;
    const word = new RegExp("\\b" + name + "\\b", "g");
    let count = 0;
    for (const [, s] of text) {
      const mm = s.match(word);
      if (mm) count += mm.length;
    }
    if (count <= 1) deadExports.push(f + " :: " + name);
  }
}

const report = { orphanSourceFiles: orphans, declarationOnlyExports: deadExports };
console.log(JSON.stringify(report, null, 2));
if (orphans.length + deadExports.length === 0) {
  console.log("dead-code scan: clean (" + allFiles.length + " files scanned)");
}
if (process.argv.includes("--check") && orphans.length + deadExports.length > 0) process.exitCode = 1;
