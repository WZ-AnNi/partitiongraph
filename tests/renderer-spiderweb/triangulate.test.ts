import { describe, expect, it } from "vitest";
import { triangulateRing } from "../../packages/renderer-spiderweb/src/triangulate.js";

function ringArea(flat: readonly number[], count: number): number {
  let s = 0;
  for (let i = 0; i < count; i++) {
    const j = (i + 1) % count;
    s += flat[i * 2] * flat[j * 2 + 1] - flat[j * 2] * flat[i * 2 + 1];
  }
  return Math.abs(s) / 2;
}

function triAreaSum(flat: readonly number[], idx: Uint32Array): number {
  let sum = 0;
  for (let t = 0; t < idx.length; t += 3) {
    const a = idx[t], b = idx[t + 1], c = idx[t + 2];
    const ax = flat[a * 2], ay = flat[a * 2 + 1];
    const bx = flat[b * 2], by = flat[b * 2 + 1];
    const cx = flat[c * 2], cy = flat[c * 2 + 1];
    sum += Math.abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) / 2;
  }
  return sum;
}

describe("spiderweb triangulation", () => {
  it("triangulates a square into 2 triangles covering its area", () => {
    const sq = [0, 0, 10, 0, 10, 10, 0, 10];
    const idx = triangulateRing(sq, 4);
    expect(idx.length).toBe(6);
    expect(triAreaSum(sq, idx)).toBeCloseTo(100, 6);
  });

  it("triangulates a concave L-shape without losing area", () => {
    // L: (0,0) (6,0) (6,2) (2,2) (2,6) (0,6)
    const l = [0, 0, 6, 0, 6, 2, 2, 2, 2, 6, 0, 6];
    const idx = triangulateRing(l, 6);
    expect(idx.length).toBeGreaterThanOrEqual(12);
    expect(triAreaSum(l, idx)).toBeCloseTo(ringArea(l, 6), 6);
  });

  it("handles a clockwise ring", () => {
    const cw = [0, 0, 0, 10, 10, 10, 10, 0];
    const idx = triangulateRing(cw, 4);
    expect(idx.length).toBe(6);
    expect(triAreaSum(cw, idx)).toBeCloseTo(100, 6);
  });

  it("returns nothing for degenerate input", () => {
    expect(triangulateRing([0, 0, 1, 0], 2).length).toBe(0);
    expect(triangulateRing([0, 0, 1, 1, 2, 2], 3).length).toBe(0);
  });
});
