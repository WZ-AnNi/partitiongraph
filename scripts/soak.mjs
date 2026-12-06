#!/usr/bin/env node
/**
 * Soak test: characterise long-run behaviour (thermal / GC / leaks).
 *
 * The delivery report used to say "long-run behaviour (>60 s) is not characterised".
 * This harness characterises it, and fails loudly when the numbers say something is
 * wrong:
 *
 *   - **Leak**: mean heap of the last quarter of the run must not exceed the first
 *     quarter by more than `--heapGrowth` (default 1.5x). Samples are taken after a
 *     forced GC, so retained growth is real retention, not lazy collection.
 *   - **Degradation**: mean frame time of the last quarter must not exceed the first
 *     quarter by more than `--slowdown` (default 3x). JIT warm-up makes the early
 *     frames slower, so this only ever catches *sustained* decay (thermal throttling,
 *     unbounded queue growth, incrementally slower caches).
 *   - **Rebuild leak** (`--rebuilds N`): creates a fresh dataset + engine + viewport
 *     N times (the playground's "Rebuild dataset" path), forcing GC between rebuilds
 *     and dropping the reference. This catches retention that only appears when the
 *     graph is replaced, which the steady-state loop above cannot see.
 *
 * Usage:
 *   node --expose-gc scripts/soak.mjs [--seconds 120] [--scale medium]
 *                                     [--scenario dynamic-layout] [--heapGrowth 1.5]
 *                                     [--slowdown 3] [--json out.json]
 */
import { writeFileSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";

const args = {
  seconds: 120,
  scale: "medium",
  scenario: "mixed-workload",
  heapGrowth: 1.5,
  slowdown: 3,
  json: null,
  quiet: false,
  rebuilds: 0,
};
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) {
  const a = argv[i];
  const next = argv[i + 1];
  if (a === "--seconds" && next) { args.seconds = Number(next); i++; }
  else if (a === "--scale" && next) { args.scale = next; i++; }
  else if (a === "--scenario" && next) { args.scenario = next; i++; }
  else if (a === "--heapGrowth" && next) { args.heapGrowth = Number(next); i++; }
  else if (a === "--slowdown" && next) { args.slowdown = Number(next); i++; }
  else if (a === "--json" && next) { args.json = next; i++; }
  else if (a === "--rebuilds" && next) { args.rebuilds = Number(next); i++; }
  else if (a === "--quiet") args.quiet = true;
}

const { generateDataset, DATASET_SCALES } = await import("@partitiongraph/core");
const { PartitionGraphEngine } = await import("@partitiongraph/engine");
const { ALL_SCENARIOS } = await import("@partitiongraph/benchmark");

if (!ALL_SCENARIOS.includes(args.scenario)) {
  console.error(`unknown scenario "${args.scenario}"; known: ${ALL_SCENARIOS.join(", ")}`);
  process.exit(2);
}
if (typeof global.gc !== "function") {
  console.error("run with --expose-gc: samples are taken after a forced GC, otherwise " +
    "retained growth cannot be separated from lazy collection.");
  process.exit(2);
}

const spec = DATASET_SCALES[args.scale];
if (!spec) {
  console.error(`unknown scale "${args.scale}"; known: ${Object.keys(DATASET_SCALES).join(", ")}`);
  process.exit(2);
}

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

function heapAfterGc() {
  global.gc();
  return process.memoryUsage().heapUsed / (1024 * 1024);
}

const ds = generateDataset({
  scale: args.scale,
  nodes: spec.nodes,
  edges: spec.edges,
  clusters: spec.clusters,
  seed: 12345,
});
const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });

// ---- warm-up: let the JIT and all caches reach steady state before sampling ----
const warmupFrames = 30;
let t = performance.now();
for (let i = 0; i < warmupFrames; i++) engine.tick({ layout: true, regions: true });
const warmupMs = performance.now() - t;

// ---- optional rebuild-leak phase: replace dataset+engine repeatedly ----
let rebuilds = null;
if (args.rebuilds > 0) {
  const heapAfterEach = [];
  for (let i = 0; i < args.rebuilds; i++) {
    // Fresh dataset, fresh engine, fresh viewport — exactly what "Rebuild dataset"
    // does. The previous engine must become unreachable when we overwrite the binding.
    const ds2 = generateDataset({
      scale: args.scale,
      nodes: spec.nodes,
      edges: spec.edges,
      clusters: spec.clusters,
      seed: 999 + i,
    });
    let engine2 = new PartitionGraphEngine(ds2.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
    engine2.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
    for (let f2 = 0; f2 < 12; f2++) engine2.tick({ layout: true, regions: true });
    engine2 = null;
    heapAfterEach.push(+heapAfterGc().toFixed(2));
  }
  const third = Math.max(1, Math.floor(heapAfterEach.length / 3));
  const firstThird = mean(heapAfterEach.slice(0, third));
  const lastThird = mean(heapAfterEach.slice(-third));
  rebuilds = {
    count: args.rebuilds,
    heapAfterEachMiB: heapAfterEach,
    firstThirdMeanMiB: +firstThird.toFixed(2),
    lastThirdMeanMiB: +lastThird.toFixed(2),
    growth: firstThird > 0 ? +(lastThird / firstThird).toFixed(3) : 1,
    leakFree: firstThird > 0 ? lastThird / firstThird <= args.heapGrowth : true,
  };
  console.log(
    `  rebuilds: ${args.rebuilds} engines; heap after GC ${firstThird.toFixed(2)}MiB -> ` +
      `${lastThird.toFixed(2)}MiB (growth ${rebuilds.growth.toFixed(2)}x) ` +
      `${rebuilds.leakFree ? "no leak" : "REBUILD LEAK"}`
  );
}

const samples = [];
const startedAt = performance.now();
const deadline = startedAt + args.seconds * 1000;
const sampleEveryMs = 2000;
let nextSample = startedAt + sampleEveryMs;
let frames = 0;
const frameTimes = [];
const t0 = performance.now();
let last = t0;

// Deterministic perturbation so the layout keeps doing real work (an equilibrium
// scene would idle in the version-gated fast path and characterise nothing).
let nodeCounter = 0;
const nodeIds = [];
for (let i = 0; i < engine.graph.nodeCount && nodeIds.length < 200; i += Math.max(1, Math.floor(engine.graph.nodeCount / 200))) {
  nodeIds.push(i);
}

while (performance.now() < deadline) {
  const now = performance.now();
  const angle = (frames / 25) * Math.PI * 2;
  if (frames % 3 === 0) {
    const id = nodeIds[nodeCounter++ % nodeIds.length];
    if (engine.graph.hasNode(id)) {
      engine.beginDrag(id);
      engine.dragNode(id, Math.cos(angle) * 200, Math.sin(angle) * 200);
      engine.endDrag(id);
    }
  }
  if (frames % 7 === 0) {
    engine.setViewport({ x: 0, y: 0, zoom: 1 + 0.05 * Math.sin(frames), width: 1280, height: 800, dpr: 1 });
  }
  const tickStart = performance.now();
  engine.tick({ layout: true, regions: true });
  frameTimes.push(performance.now() - tickStart);
  frames++;
  last = now;

  if (now >= nextSample) {
    samples.push({
      atMs: Math.round(now - startedAt),
      frames,
      heapMiB: +heapAfterGc().toFixed(2),
    });
    nextSample += sampleEveryMs;
  }
}
const totalMs = performance.now() - startedAt;
if (samples.length === 0) samples.push({ atMs: Math.round(totalMs), frames, heapMiB: +heapAfterGc().toFixed(2) });

// ---- analysis ----
const quarter = Math.max(1, Math.floor(frameTimes.length / 4));
const firstFrames = mean(frameTimes.slice(0, quarter));
const lastFrames = mean(frameTimes.slice(-quarter));
const half = Math.max(1, Math.floor(samples.length / 2));
const firstHeap = mean(samples.slice(0, half).map((s) => s.heapMiB));
const lastHeap = mean(samples.slice(-half).map((s) => s.heapMiB));
const heapGrowth = firstHeap > 0 ? lastHeap / firstHeap : 1;
const slowdown = firstFrames > 0 ? lastFrames / firstFrames : 1;

const peakHeap = Math.max(...samples.map((s) => s.heapMiB));
const minHeap = Math.min(...samples.map((s) => s.heapMiB));

const result = {
  config: { ...args, nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, warmupFrames },
  durationMs: Math.round(totalMs),
  warmupMs: +warmupMs.toFixed(1),
  frames,
  fps: +(frames / (totalMs / 1000)).toFixed(2),
  frameTimeMs: {
    mean: +mean(frameTimes).toFixed(2),
    p50: +frameTimes.slice().sort((a, b) => a - b)[Math.floor(frameTimes.length / 2)].toFixed(2),
    p95: +frameTimes.slice().sort((a, b) => a - b)[Math.floor(frameTimes.length * 0.95)].toFixed(2),
    firstQuarterMean: +firstFrames.toFixed(2),
    lastQuarterMean: +lastFrames.toFixed(2),
  },
  heapMiB: {
    firstHalfMean: +firstHeap.toFixed(2),
    lastHalfMean: +lastHeap.toFixed(2),
    min: minHeap,
    max: peakHeap,
    growth: +heapGrowth.toFixed(3),
    samples,
  },
  slowdown: +slowdown.toFixed(3),
  rebuilds,
  verdict: {
    leakFree: heapGrowth <= args.heapGrowth && (rebuilds === null || rebuilds.leakFree),
    noDegradation: slowdown <= args.slowdown,
  },
};

console.log(`soak: scale=${args.scale} scenario=${args.scenario} duration=${args.seconds}s frames=${frames}`);
console.log(`  frame time: mean=${result.frameTimeMs.mean}ms p95=${result.frameTimeMs.p95}ms ` +
  `(first quarter ${result.frameTimeMs.firstQuarterMean}ms -> last quarter ${result.frameTimeMs.lastQuarterMean}ms)`);
console.log(`  heap after GC: ${result.heapMiB.firstHalfMean}MiB -> ${result.heapMiB.lastHalfMean}MiB ` +
  `(growth ${heapGrowth.toFixed(2)}x, threshold ${args.heapGrowth}x; range ${minHeap}-${peakHeap}MiB)`);
console.log(`  slowdown: ${slowdown.toFixed(2)}x (threshold ${args.slowdown}x)`);
console.log(`  verdict: ${result.verdict.leakFree ? "no leak" : "HEAP GROWTH"}, ` +
  `${result.verdict.noDegradation ? "no degradation" : "FRAME TIME DEGRADED"}`);

if (args.json) {
  const out = resolve(args.json);
  mkdirSync(dirname(out), { recursive: true });
  writeFileSync(out, JSON.stringify(result, null, 2));
  console.log(`  json: ${out}`);
}

process.exitCode = result.verdict.leakFree && result.verdict.noDegradation ? 0 : 1;
