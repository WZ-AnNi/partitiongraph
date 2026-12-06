import { TypeScriptBackend, makeFixtures } from "@partitiongraph/compute";
import { createWasmBackend, createWasmSimdBackend } from "@partitiongraph/compute-wasm";
const ref = new TypeScriptBackend();
const scalar = createWasmBackend();
const simd = createWasmSimdBackend();
await scalar.init(); await simd.init();
function cmp(a, b) {
  let eq = 0, maxAbs = 0, maxRel = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) { const d = Math.abs(a[i]-b[i]); if (d===0) eq++; if(d>maxAbs) maxAbs=d; const s=Math.max(Math.abs(a[i]),Math.abs(b[i]),Number.MIN_VALUE); const r=d/s; if(r>maxRel) maxRel=r; }
  return { n, exactPct: (100*eq/n).toFixed(2), maxAbs, maxRel };
}
const f = makeFixtures(4242, 2000, 8);
for (const [label, b] of [['scalar', scalar], ['simd', simd]]) {
  console.log('---', label, '---');
  const cases = [
    ['force', 'forceSimulation', 'force', r=>r.value.x],
    ['polygon-distance', 'polygonDistanceBatch', 'distance', r=>r.value.distances],
    ['bubble', 'bubbleField', 'bubble', r=>r.value.values],
    ['projection', 'constraintProjection', 'projection', r=>r.value.centreX],
  ];
  for (const [name, method, key, get] of cases) {
    const a = await ref[method](f[key]); const c = await b[method](f[key]);
    const s = cmp(get(a), get(c));
    console.log(name.padEnd(18), 'exact', s.exactPct + '%', 'maxAbs', s.maxAbs.toExponential(2), 'maxRel', s.maxRel.toExponential(2));
  }
  const ra = await ref.collisionCandidates(f.collision); const ca = await b.collisionCandidates(f.collision);
  let same = ra.value.pairCount === ca.value.pairCount;
  for (let i = 0; same && i < ra.value.pairs.length; i++) if (ra.value.pairs[i] !== ca.value.pairs[i]) same = false;
  console.log('collision         exact ' + (same ? '100% (order+set)' : 'DIFFERENT') + ' count', ra.value.pairCount, ca.value.pairCount);
  const rm = await ref.marchingSquares(f.marching); const cm = await b.marchingSquares(f.marching);
  let msame = rm.value.segmentCount === cm.value.segmentCount && rm.value.ambiguousCells === cm.value.ambiguousCells;
  for (let i = 0; msame && i < rm.value.segments.length; i++) if (rm.value.segments[i] !== cm.value.segments[i]) msame = false;
  console.log('marching          exact ' + (msame ? '100% (segments+counts)' : 'DIFFERENT'));
}