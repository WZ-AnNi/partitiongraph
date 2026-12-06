/**
 * Browser benchmark driver.
 *
 * Boots the Vite dev server for the benchmark harness, launches the system Chrome
 * through Playwright, runs the real adapters, and writes the measured report.
 *
 * Honest reporting rules enforced here:
 *  - A backend that fails to initialize is recorded as a failure with its real
 *    error message; it is never silently dropped or replaced with a fake number.
 *  - If NO backend produces data, the script exits non-zero and writes a report
 *    that says so explicitly.
 */
import { createServer } from "vite";
import { chromium } from "playwright";
import { spawn } from "node:child_process";
import { writeFileSync, mkdirSync, existsSync, copyFileSync, rmSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = resolve(__dirname, "..");

function parseArgs(argv) {
  const args = {
    backends: ["pixi", "sigma", "g6", "spiderweb", "mock"],
    scales: ["small", "medium"],
    scenarios: ["static-render", "dynamic-layout", "drag", "region-update", "constraint-stress", "zoom-pan", "mixed-workload"],
    seed: 12345,
    mode: "strict-envelope",
    spacing: 24,
    out: "bench-results/browser-bench.json",
    md: "bench-results/browser-bench.md",
    headful: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = argv[i + 1];
    if (a === "--backends" && next) { args.backends = next.split(","); i++; }
    else if (a === "--scales" && next) { args.scales = next.split(","); i++; }
    else if (a === "--scenarios" && next) { args.scenarios = next.split(","); i++; }
    else if (a === "--seed" && next) { args.seed = Number(next); i++; }
    else if (a === "--mode" && next) { args.mode = next; i++; }
    else if (a === "--spacing" && next) { args.spacing = Number(next); i++; }
    else if (a === "--out" && next) { args.out = next; i++; }
    else if (a === "--md" && next) { args.md = next; i++; }
    else if (a === "--headful") args.headful = true;
  }
  return args;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  console.log("PartitionGraph Engine — browser benchmark");
  console.log(`backends=${args.backends.join(",")} scales=${args.scales.join(",")}`);

  // Build self-contained browser bundles for the adapters. The browser cannot
  // resolve bare specifiers like `pixi.js`, so each backend must be fully inlined.
  console.log("building browser backend bundles...");
  await new Promise((resolvePromise, reject) => {
    const child = spawn(process.execPath, [resolve(root, "scripts/build-browser-backends.mjs")], {
      cwd: root,
      stdio: "inherit",
    });
    child.on("exit", (code) => (code === 0 ? resolvePromise() : reject(new Error(`backend build exited ${code}`))));
  }).catch((err) => {
    console.warn(`[bench] backend bundling failed: ${err.message}`);
  });

  // Start the Vite dev server for the harness page.
  const server = await createServer({
    configFile: resolve(root, "benchmark/vite.config.ts"),
  });
  await server.listen();
  // Resolve the actual listening address rather than trusting the configured port.
  const resolved = server.resolvedUrls?.local?.[0];
  const addr = server.httpServer?.address();
  const port = addr && typeof addr === "object" ? addr.port : 5174;
  const url = `http://127.0.0.1:${port}/benchmark.html`;
  void resolved;
  console.log(`harness at ${url}`);

  const browser = await chromium.launch({
    headless: !args.headful,
    channel: "chrome",
    args: ["--enable-unsafe-swiftshader", "--use-gl=angle", "--ignore-gpu-blocklist"],
  });
  const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
  const consoleErrors = [];
  page.on("console", (msg) => {
    if (msg.type() === "error") consoleErrors.push(msg.text());
  });
  page.on("pageerror", (err) => consoleErrors.push(String(err)));

  let payload = null;
  try {
    await page.goto(url, { waitUntil: "networkidle", timeout: 60000 });
    await page.waitForFunction(() => Boolean(window.__PARTITIONGRAPH_BENCH__), { timeout: 60000 });
    const caps = await page.evaluate(() => window.__PARTITIONGRAPH_BENCH__.capabilities());
    console.log("capabilities:", JSON.stringify(caps));

    payload = await page.evaluate(
      async (opts) => window.__PARTITIONGRAPH_BENCH__.run(opts),
      {
        backends: args.backends,
        scales: args.scales,
        scenarios: args.scenarios,
        seeds: [args.seed],
        isolationMode: args.mode,
        minimumSpacing: args.spacing,
      }
    );
  } catch (err) {
    console.error("benchmark run failed:", err);
  } finally {
    await browser.close();
    await server.close();
  }

  const outPath = resolve(root, args.out);
  const mdPath = resolve(root, args.md);
  for (const p of [outPath, mdPath]) {
    const d = dirname(p);
    if (!existsSync(d)) mkdirSync(d, { recursive: true });
  }

  if (!payload) {
    const failure = {
      generatedAt: new Date().toISOString(),
      error: "browser benchmark did not produce a report",
      consoleErrors,
    };
    writeFileSync(outPath, JSON.stringify(failure, null, 2));
    writeFileSync(
      mdPath,
      "# Browser benchmark\n\n**No data was produced.** The harness failed before results were collected.\n"
    );
    console.error("No benchmark data produced. See", outPath);
    process.exitCode = 1;
    return;
  }

  payload.report.consoleErrors = consoleErrors;
  writeFileSync(outPath, JSON.stringify(payload.report, null, 2));
  writeFileSync(mdPath, payload.markdown);
  console.log("");
  console.log(`results: ${payload.report.results.length} runs, ${(payload.report.failures ?? []).length} failures`);
  for (const f of payload.report.results) {
    console.log(`  ${f.backend.padEnd(6)} ${f.scenario.padEnd(18)} ${f.scale.padEnd(7)} fps=${f.observedFps.toFixed(1).padStart(8)} mean=${f.frameTime.mean.toFixed(2).padStart(8)}ms p95=${f.frameTime.p95.toFixed(2).padStart(8)}ms valid=${f.allFramesValid}`);
  }
  for (const f of payload.report.failures ?? []) {
    console.log(`  [FAIL] ${f.backend} ${f.scenario}@${f.scale}: ${f.error}`);
  }
  console.log("");
  console.log(`JSON: ${outPath}`);
  console.log(`Markdown: ${mdPath}`);
  if (payload.report.results.length === 0) {
    console.error("No backend produced usable data.");
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
