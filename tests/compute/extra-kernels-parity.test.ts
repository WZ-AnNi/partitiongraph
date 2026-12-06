import { describe, expect, it, beforeAll, afterAll } from "vitest";
import { TypeScriptBackend } from "@partitiongraph/compute";
import { WasmBackend } from "@partitiongraph/compute-wasm";

/**
 * Cross-backend parity for the five extra kernels.
 *
 * The TypeScript backend is the correctness oracle (it is what every other backend
 * is diffed against). These tests assert the WASM artifacts are BIT-IDENTICAL — not
 * merely close — because both implement the same f64-intermediate / f32-store
 * contract. If this ever fails, the WASM kernel drifted from the reference and must
 * not be used for geometry.
 */

function square(x0: number, y0: number, w: number): number[] {
  return [x0, y0, x0 + w, y0, x0 + w, y0 + w, x0, y0 + w];
}

const ts = new TypeScriptBackend();
let wasm: WasmBackend | null = null;

beforeAll(async () => {
  wasm = new WasmBackend();
  const r = await wasm.init();
  if (!r.ok) wasm = null;
});
afterAll(async () => {
  await wasm?.dispose();
});

describe("WASM parity with the TypeScript reference", () => {
  it("vector-ops-batch is bit-identical", async () => {
    if (!wasm) return; // artifact unavailable in this environment
    const input = { a: Float32Array.from([0.1, -2.5, 3.25, 1e-3, 7]), b: Float32Array.from([1, 2, 3, 4, 5]), alpha: 1.7 };
    const t = await ts.vectorOpsBatch(input);
    const w = await wasm.vectorOpsBatch(input);
    expect(t.ok && w.ok).toBe(true);
    if (t.ok && w.ok) {
      expect(Array.from(w.value.out)).toEqual(Array.from(t.value.out));
      expect(w.value.dot).toBe(t.value.dot);
    }
  });

  it("spline-batch is bit-identical", async () => {
    if (!wasm) return;
    const input = {
      vertices: Float32Array.from([...square(0, 0, 10), ...square(20, 5, 3)]),
      ringSizes: Int32Array.from([4, 4]),
    };
    const t = await ts.splineBatch(input);
    const w = await wasm.splineBatch(input);
    expect(t.ok && w.ok).toBe(true);
    if (t.ok && w.ok) {
      expect(Array.from(w.value.ringSizes)).toEqual(Array.from(t.value.ringSizes));
      expect(Array.from(w.value.vertices)).toEqual(Array.from(t.value.vertices));
    }
  });

  it("spatial-hash-build is bit-identical", async () => {
    if (!wasm) return;
    const x = new Float32Array(200);
    const y = new Float32Array(200);
    for (let i = 0; i < 200; i++) {
      x[i] = ((i * 37) % 100) - 50 + 0.25;
      y[i] = ((i * 53) % 80) - 40 - 0.5;
    }
    const input = { count: 200, x, y, cellSize: 7, bucketCount: 64 };
    const t = await ts.spatialHashBuild(input);
    const w = await wasm.spatialHashBuild(input);
    expect(t.ok && w.ok).toBe(true);
    if (t.ok && w.ok) {
      expect(Array.from(w.value.bucketOf)).toEqual(Array.from(t.value.bucketOf));
      expect(Array.from(w.value.sortedOrder)).toEqual(Array.from(t.value.sortedOrder));
      expect(Array.from(w.value.sortedBucket)).toEqual(Array.from(t.value.sortedBucket));
    }
  });

  it("polygon-intersection-batch is bit-identical", async () => {
    if (!wasm) return;
    const a = square(0, 0, 10);
    const bOverlap = square(5, 5, 10);
    const bDisjoint = square(50, 50, 10);
    const bTouch = square(10, 0, 10);
    const bNested = square(3, 3, 2);
    const vertices = Float32Array.from([...a, ...bOverlap, ...bDisjoint, ...bTouch, ...bNested]);
    const sizes = Int32Array.from([4, 4, 4, 4, 4]);
    const pairs = Int32Array.from([0, 1, 0, 2, 0, 3, 0, 4]);
    const input = { vertices, ringSizes: sizes, pairs };
    const t = await ts.polygonIntersectionBatch(input);
    const w = await wasm.polygonIntersectionBatch(input);
    expect(t.ok && w.ok).toBe(true);
    if (t.ok && w.ok) {
      expect(Array.from(w.value.flags)).toEqual(Array.from(t.value.flags));
      expect(w.value.intersectingPairs).toBe(t.value.intersectingPairs);
      // Sanity on the expectations themselves.
      expect(Array.from(t.value.flags)).toEqual([1, 0, 1, 1]);
    }
  });

  it("polygon-offset-batch is bit-identical (including miter clamp)", async () => {
    if (!wasm) return;
    const vertices = Float32Array.from([...square(0, 0, 10), ...square(40, 0, 6), 0, 0, 10, 0, 5, 0.001]);
    const sizes = Int32Array.from([4, 4, 3]);
    const deltas = Float32Array.from([1.5, -0.75, 1]);
    const input = { vertices, ringSizes: sizes, deltas, miterLimit: 2 };
    const t = await ts.polygonOffsetBatch(input);
    const w = await wasm.polygonOffsetBatch(input);
    expect(t.ok && w.ok).toBe(true);
    if (t.ok && w.ok) {
      expect(Array.from(w.value.vertices)).toEqual(Array.from(t.value.vertices));
    }
  });
});
