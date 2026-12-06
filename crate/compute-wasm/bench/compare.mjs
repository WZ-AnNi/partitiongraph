#!/usr/bin/env node
/**
 * Cross-backend fidelity + timing comparison.
 *
 * Runs every kernel on the same seeded fixtures through the TypeScript reference,
 * the scalar WASM backend and the SIMD WASM backend, then prints:
 *
 *   - max absolute / relative divergence from the reference, and the percentage of
 *     exactly-equal elements (fidelity),
 *   - median and p95 wall-clock timings with the sample count (speed),
 *   - the SIMD speedup over scalar.
 *
 * Run with:  npx vite-node crate/compute-wasm/bench/compare.mjs
 *            npx vite-node crate/compute-wasm/bench/compare.mjs --nodes 5000 --repeat 21
 *
 * This is a measurement tool, not a test: it never fails on a slow result, because a
 * slow kernel honestly reported is a useful result. The assertions live in
 * tests/compute/.
 */
import { TypeScriptBackend, makeFixtures } from "@partitiongraph/compute";
import { createWasmBackend, createWasmSimdBackend } from "@partitiongraph/compute-wasm";

const argv = process.argv.slice(2);
function arg(name, fallback) {
  const i = argv.indexOf("--" + name);
  if (i >= 0 && argv[i + 1] !== undefined) return Number(argv[i + 1]);
  return fallback;
}
const NODE_COUNT = arg("nodes", 2000);
const REPEAT = arg("repeat", 15);
const CLUSTERS = arg("clusters", 8);

const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());

/** Divergence summary between two float arrays. */
function divergence(a, b) {
  const n = Math.min(a.length, b.length);
  let maxAbs = 0;
  let maxRel = 0;
  let exact = 0;
  for (let i = 0; i < n; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > maxAbs) maxAbs = d;
    const scale = Math.max(Math.abs(a[i]), Math.abs(b[i]), Number.MIN_VALUE);
    const rel = d / scale;
    if (rel > maxRel) maxRel = rel;
    if (a[i] === b[i]) exact++;
  }
  return { n, maxAbs, maxRel, exactPct: n === 0 ? 100 : (100 * exact) / n };
}

function median(xs) {
  const s = xs.slice().sort((p, q) => p - q);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
function p95(xs) {
  const s = xs.slice().sort((p, q) => p - q);
  return s[Math.min(s.length - 1, Math.floor(s.length * 0.95))];
}

/** Time `fn` REPEAT times after one warmup; returns ms stats. */
async function timeIt(fn) {
  await fn(); // warmup: JIT + first arena allocation
  const samples = [];
  for (let i = 0; i < REPEAT; i++) {
    const t0 = now();
    await fn();
    samples.push(now() - t0);
  }
  return { median: median(samples), p95: p95(samples), samples: samples.length };
}

const cases = [
  {
    name: "force-simulation",
    run: (b) => b.forceSimulation(F.force),
    ref: (b) => b.forceSimulation(F.force),
    series: (r) => ({ x: r.value.x, y: r.value.y }),
  },
  {
    name: "collision-candidates",
    // Structural kernel: the meaningful check is pair SET identity (order included,
    // since the engine feeds these into order-sensitive accumulation), not a float
    // diff of index values.
    run: (b) => b.collisionCandidates(F.collision),
    structural: (r) => {
      const out = [];
      for (let i = 0; i < r.value.pairs.length; i += 2) out.push(r.value.pairs[i] + ":" + r.value.pairs[i + 1]);
      return out;
    },
  },
  {
    name: "polygon-distance-batch",
    run: (b) => b.polygonDistanceBatch(F.distance),
    series: (r) => ({ d: r.value.distances }),
  },
  {
    name: "bubble-field",
    run: (b) => b.bubbleField(F.bubble),
    series: (r) => ({ v: r.value.values }),
  },
  {
    name: "marching-squares",
    // Structural: segment count + ambiguous-cell count + exact segment stream.
    run: (b) => b.marchingSquares(F.marching),
    structural: (r) => [r.value.segmentCount + "/" + r.value.ambiguousCells + "/" + r.value.segments.length],
    series: (r) => ({ s: r.value.segments }),
  },
  {
    name: "constraint-projection",
    run: (b) => b.constraintProjection(F.projection),
    series: (r) => ({ x: r.value.centreX, y: r.value.centreY }),
  },
];

const F = makeFixtures(4242, NODE_COUNT, CLUSTERS);

const reference = new TypeScriptBackend();
const scalar = createWasmBackend();
const simd = createWasmSimdBackend();

for (const [label, backend] of [
  ["scalar", scalar],
  ["simd", simd],
]) {
  const r = await backend.init();
  if (!r.ok) {
    console.log("[" + label + "] UNAVAILABLE: " + r.error.message);
  }
}
const simdOk = simd.capabilities.available;

console.log("fixtures: nodes=" + NODE_COUNT + " clusters=" + CLUSTERS + " repeat=" + REPEAT + "\n");
console.log(
  "kernel".padEnd(24) +
    "backend".padEnd(10) +
    "median ms".padStart(10) +
    "p95 ms".padStart(9) +
    "n".padStart(4) +
    "vs TS".padStart(9) +
    "maxAbs".padStart(12) +
    "maxRel".padStart(12) +
    "exact%".padStart(8)
);
console.log("-".repeat(105));

const rows = [];

for (const c of cases) {
  // Reference first: every candidate is measured against the same output.
  const refFn = c.ref ?? c.run;
  const refRes = await refFn(reference);
  if (!refRes.ok) {
    console.log(c.name.padEnd(24) + " reference FAILED: " + refRes.error.message);
    continue;
  }
  const refSeries = c.series ? c.series(refRes) : {};

  const candidates = [
    { label: "typescript", backend: reference, isRef: true },
    { label: "wasm", backend: scalar, isRef: false },
  ];
  if (simdOk) candidates.push({ label: "wasm-simd", backend: simd, isRef: false });

  let scalarMedian = 0;
  let tsMedian = 0;
  for (const cand of candidates) {
    const stats = await timeIt(async () => {
      const res = await c.run(cand.backend);
      if (!res.ok) throw new Error(cand.label + " failed: " + res.error.message);
      return res;
    });
    if (cand.isRef) tsMedian = stats.median;
    if (cand.label === "wasm") scalarMedian = stats.median;

    let div = { maxAbs: 0, maxRel: 0, exactPct: 100, structural: null };
    if (!cand.isRef) {
      const res = await c.run(cand.backend);
      if (res.ok) {
        if (c.structural) {
          const a = c.structural(refRes).join("|");
          const b = c.structural(res).join("|");
          div.structural = a === b ? "identical" : "DIFFERENT";
          div.exactPct = 100;
        }
        const candSeries = c.series ? c.series(res) : {};
        let maxAbs = 0;
        let maxRel = 0;
        let exactSum = 0;
        let count = 0;
        for (const key of Object.keys(refSeries)) {
          const d = divergence(refSeries[key], candSeries[key]);
          if (d.maxAbs > maxAbs) maxAbs = d.maxAbs;
          if (d.maxRel > maxRel) maxRel = d.maxRel;
          exactSum += d.exactPct * d.n;
          count += d.n;
        }
        div = { maxAbs, maxRel, exactPct: count ? exactSum / count : 100, structural: div.structural };
      }
    }
    rows.push({ kernel: c.name, backend: cand.label, median: stats.median, tsMedian, scalarMedian, ...div });

    const speed = cand.isRef
      ? "1.00x"
      : tsMedian > 0
        ? (tsMedian / stats.median).toFixed(2) + "x"
        : "n/a";
    console.log(
      c.name.padEnd(24) +
        cand.label.padEnd(10) +
        stats.median.toFixed(3).padStart(10) +
        stats.p95.toFixed(3).padStart(9) +
        String(stats.samples).padStart(4) +
        speed.padStart(9) +
        (cand.isRef ? "-" : div.structural ? "-" : div.maxAbs.toExponential(2)).padStart(12) +
        (cand.isRef ? "-" : div.structural ? "-" : div.maxRel.toExponential(2)).padStart(12) +
        (cand.isRef ? "-" : div.structural ? div.structural : div.exactPct.toFixed(1)).padStart(8)
    );
  }
  if (simdOk) {
    const simdRow = rows.find((r) => r.kernel === c.name && r.backend === "wasm-simd");
    if (simdRow && scalarMedian > 0) {
      console.log(
        "".padEnd(24) +
          ("simd/scalar " + (scalarMedian / simdRow.median).toFixed(2) + "x").padStart(24)
      );
    }
  }
}

console.log("\nnotes:");
console.log("  vs TS      = reference median / backend median; >1 means the backend is faster");
console.log("  maxAbs/maxRel/exact% are measured against TypeScriptBackend on identical input");
console.log("  exact% = share of elements that are BIT-IDENTICAL to the reference");
if (!simdOk) console.log("  SIMD backend unavailable: " + simd.capabilities.reason);