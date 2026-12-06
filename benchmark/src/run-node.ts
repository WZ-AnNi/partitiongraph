import { generateDataset, type DatasetScale } from "@partitiongraph/core";
import { runBenchmark, nodeBackends } from "./index.js";
import { generateReport, toMarkdown, type BenchmarkReport } from "./report.js";
import type { ScenarioResult } from "./metrics.js";
import { ALL_SCENARIOS, type ScenarioName } from "./scenarios.js";
import { writeFileSync, mkdirSync, existsSync } from "node:fs";
import { resolve, dirname } from "node:path";

/**
 * Node benchmark entry point.
 *
 * Runs the full scenario matrix over the headless reference backend and writes
 * machine-readable JSON plus a Markdown report. This measures **core cost**
 * (layout, geometry, solver, validation); it deliberately does not pretend to
 * measure GPU rendering, which needs a browser and is run by the browser harness.
 *
 * Usage:
 *   node --expose-gc packages/benchmark/dist/run-node.js [--scales small,medium] [--scenarios static-render] [--json out.json] [--md out.md]
 */

interface RunArgs {
  scales: DatasetScale[];
  scenarios: ScenarioName[];
  seeds: number[];
  jsonPath: string;
  mdPath: string;
  isolationMode: "strict-envelope" | "strict-geometry";
  minimumSpacing: number;
}

function parseArgs(argv: readonly string[]): RunArgs {
  const args: RunArgs = {
    scales: ["small", "medium"],
    scenarios: ALL_SCENARIOS.slice(),
    seeds: [12345],
    jsonPath: "bench-results/node-bench.json",
    mdPath: "bench-results/node-bench.md",
    isolationMode: "strict-envelope",
    minimumSpacing: 24,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = argv[i + 1];
    switch (a) {
      case "--scales":
        if (next) {
          args.scales = next.split(",").filter(Boolean) as DatasetScale[];
          i++;
        }
        break;
      case "--scenarios":
        if (next) {
          args.scenarios = next.split(",").filter(Boolean) as ScenarioName[];
          i++;
        }
        break;
      case "--seeds":
        if (next) {
          args.seeds = next.split(",").map(Number).filter((n) => Number.isFinite(n));
          i++;
        }
        break;
      case "--json":
        if (next) {
          args.jsonPath = next;
          i++;
        }
        break;
      case "--md":
        if (next) {
          args.mdPath = next;
          i++;
        }
        break;
      case "--mode":
        if (next === "strict-envelope" || next === "strict-geometry") {
          args.isolationMode = next;
          i++;
        }
        break;
      case "--spacing":
        if (next) {
          args.minimumSpacing = Number(next);
          i++;
        }
        break;
      default:
        break;
    }
  }
  return args;
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const backends = nodeBackends();
  const results: ScenarioResult[] = [];

  console.log("PartitionGraph Engine — Node benchmark (core cost)");
  console.log(`mode=${args.isolationMode} spacing=${args.minimumSpacing} scales=${args.scales.join(",")}`);
  console.log("");

  for (const scale of args.scales) {
    for (const seed of args.seeds) {
      // Build the spec once so every scenario/backend sees identical data.
      const probe = generateDataset({ nodes: 0, edges: 0, clusters: 1, seed });
      void probe;
      const spec = specFor(scale, seed);
      for (const scenario of args.scenarios) {
        for (const backend of backends) {
          const t0 = performance.now();
          const out = await runBenchmark(backend, {
            scale,
            seed,
            spec,
            scenario,
            isolationMode: args.isolationMode,
            minimumSpacing: args.minimumSpacing,
          });
          const wall = performance.now() - t0;
          if (out.error) {
            console.log(`  [FAIL] ${backend.name} ${scenario}@${scale}: ${out.error}`);
            continue;
          }
          results.push(out.result);
          const r = out.result;
          console.log(
            `  ${pad(backend.name, 8)} ${pad(scenario, 18)} ${pad(scale, 7)} frames=${pad(String(r.frames), 4)} fps=${pad(r.observedFps.toFixed(1), 7)} mean=${pad(r.frameTime.mean.toFixed(2), 7)}ms p95=${pad(r.frameTime.p95.toFixed(2), 7)}ms valid=${r.allFramesValid} (${wall.toFixed(0)}ms wall)`
          );
        }
      }
    }
  }

  const report: BenchmarkReport = generateReport(results, {
    scales: args.scales,
    seeds: args.seeds,
    scenarios: args.scenarios,
    isolationMode: args.isolationMode,
    minimumSpacing: args.minimumSpacing,
  });

  const jsonFull = resolve(args.jsonPath);
  const mdFull = resolve(args.mdPath);
  ensureDir(jsonFull);
  ensureDir(mdFull);
  writeFileSync(jsonFull, JSON.stringify(report, null, 2));
  writeFileSync(mdFull, toMarkdown(report));

  console.log("");
  console.log(`JSON written: ${jsonFull}`);
  console.log(`Markdown written: ${mdFull}`);
  console.log("");
  console.log("Findings:");
  for (const f of report.findings) {
    console.log(`  Q: ${f.question}`);
    console.log(`  A: ${f.unknown ? "[UNKNOWN] " : ""}${f.answer}`);
  }
  console.log("");
  console.log(`Total scenario runs: ${results.length}`);
}

function specFor(scale: DatasetScale, seed: number) {
  const table: Record<DatasetScale, { nodes: number; edges: number; clusters: number }> = {
    small: { nodes: 1_000, edges: 2_000, clusters: 10 },
    medium: { nodes: 5_000, edges: 15_000, clusters: 30 },
    large: { nodes: 20_000, edges: 80_000, clusters: 100 },
    xlarge: { nodes: 50_000, edges: 200_000, clusters: 200 },
    stress: { nodes: 100_000, edges: 500_000, clusters: 500 },
  };
  const s = table[scale];
  return { scale, nodes: s.nodes, edges: s.edges, clusters: s.clusters, seed };
}

function pad(s: string, n: number): string {
  return s.length >= n ? s : s + " ".repeat(n - s.length);
}

function ensureDir(file: string): void {
  const dir = dirname(file);
  if (!existsSync(dir)) mkdirSync(dir, { recursive: true });
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
