/**
 * Build every package in dependency order.
 *
 * tsdown treats workspace packages as external for runtime but needs their
 * emitted .d.mts for type resolution, so the order below is load-bearing.
 */
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
// Library packages live under packages/; benchmark is now a root-level app.
const ORDER = [
  ["core", "packages"],
  ["geometry", "packages"],
  ["spatial", "packages"],
  ["shape", "packages"],
  ["constraint", "packages"],
  ["layout", "packages"],
  ["engine", "packages"],
  ["renderer", "packages"],
  ["renderer-sigma", "packages"],
  ["renderer-g6", "packages"],
  ["renderer-pixi", "packages"],
  ["renderer-spiderweb", "packages"],
  ["compute", "packages"],
  ["compute-webgpu", "packages"],
  ["partitiongraph", "packages"],
  ["benchmark", "."],
];

let failed = false;
for (const [pkg, base] of ORDER) {
  const dir = resolve(root, base, pkg);
  if (!existsSync(dir)) {
    console.error(`missing package dir: ${dir}`);
    failed = true;
    continue;
  }
  process.stdout.write(`${pkg.padEnd(12)} `);
  const res = spawnSync("npx", ["tsdown"], { cwd: dir, stdio: "pipe", shell: true, encoding: "utf8" });
  if (res.status === 0) {
    // Some packages emit declarations by hand (e.g. renderer-g6 pins a
    // hand-authored public-types.d.mts because G6 v5's transitive .d.ts has a
    // default-export mismatch). tsdown `clean` wipes dist, so re-run the package's
    // copy step when it has one, or its `types` entry would point at a missing file.
    if (existsSync(resolve(dir, "copy-types.mjs"))) {
      // No shell: process.execPath is often "C:\Program Files\nodejs\node.exe",
      // and an unquoted shell command line splits on that space ('C:\Program' is
      // not recognized). Passing argv directly avoids the shell entirely.
      const cp = spawnSync(process.execPath, ["copy-types.mjs"], { cwd: dir, stdio: "pipe", encoding: "utf8" });
      if (cp.status !== 0) {
        console.log("FAIL (copy-types)");
        console.error((cp.stdout || "") + (cp.stderr || ""));
        failed = true;
        continue;
      }
    }
    console.log("OK");
  } else {
    console.log("FAIL");
    console.error((res.stdout || "") + (res.stderr || ""));
    failed = true;
  }
}
process.exitCode = failed ? 1 : 0;
