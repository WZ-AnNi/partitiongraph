import { describe, expect, it } from "vitest";
import { viewportRect, cullSegmentsInto, cullTrianglesInto } from "../../packages/renderer-spiderweb/src/frustum.js";

describe("2d frustum culling", () => {
  it("maps a clip transform back to world space", () => {
    // world->clip: sx=0.01, sy=-0.01, tx=0, ty=0, viewport 1280x800
    // clip [-1,1] => world [-100,100] x [-100,100] (y flips)
    const r = viewportRect([0.01, -0.01, 0, 0], 1280, 800);
    expect(r.minX).toBeCloseTo(-100, 5);
    expect(r.maxX).toBeCloseTo(100, 5);
    expect(r.minY).toBeCloseTo(-100, 5);
    expect(r.maxY).toBeCloseTo(100, 5);
  });

  it("keeps every segment that touches the rect, drops the rest", () => {
    const F = 8;
    // 6 segments: inside, crossing, touching corner, fully left, fully right, fully above
    const segs = [
      0, 0, 10, 10,
      -50, 0, 50, 0,
      -10, -10, -9, -9,
      -200, 0, -150, 0,
      200, 0, 250, 0,
      0, 200, 0, 250,
    ];
    const src = new Float32Array(segs.length * F);
    for (let i = 0; i < 6; i++) {
      const b = i * F;
      src[b] = segs[i * 4]; src[b + 1] = segs[i * 4 + 1];
      src[b + 2] = segs[i * 4 + 2]; src[b + 3] = segs[i * 4 + 3];
      src[b + 4] = 0.5; src[b + 5] = 0xff0000ff; src[b + 6] = 0; src[b + 7] = 0;
    }
    const out = new Float32Array(6 * F);
    const res = cullSegmentsInto(src, 6, { minX: -100, maxX: 100, minY: -100, maxY: 100 }, out);
    expect(res.count).toBe(3); // inside, crossing, touching corner
    // Verify payload preserved for visible ones.
    expect(res.out[0]).toBe(0);
    expect(res.out[1 * F]).toBe(-50);
    expect(res.out[2 * F]).toBe(-10);
  }, 60_000);

  it("is conservative: no visible segment is dropped at any zoom", () => {
    const F = 8;
    const src = new Float32Array(10 * F);
    for (let i = 0; i < 10; i++) {
      const b = i * F;
      src[b] = i * 30 - 100; src[b + 1] = i * 20 - 50;
      src[b + 2] = src[b] + 15; src[b + 3] = src[b + 1] + 15;
      src[b + 4] = 0.5; src[b + 5] = 1;
    }
    const rect = { minX: -20, maxX: 40, minY: -20, maxY: 40 };
    const res = cullSegmentsInto(src, 10, rect, new Float32Array(10 * F));
    let expected = 0;
    for (let i = 0; i < 10; i++) {
      const b = i * F;
      const loX = Math.min(src[b], src[b + 2]), hiX = Math.max(src[b], src[b + 2]);
      const loY = Math.min(src[b + 1], src[b + 3]), hiY = Math.max(src[b + 1], src[b + 3]);
      if (!(hiX < rect.minX || loX > rect.maxX || hiY < rect.minY || loY > rect.maxY)) expected++;
    }
    expect(res.count).toBe(expected);
  }, 60_000);

  it("keeps whole triangles and never drops a visible one", () => {
    const rect = { minX: -10, maxX: 10, minY: -10, maxY: 10 };
    // 3 triangles: inside, crossing, fully outside. 9 floats each (3 verts x xyz).
    const src = new Float32Array([
      -5, -5, 1,  -4, -4, 1,  -4, -5, 1,
      -20, 0, 1,  20, 0, 1,   0, 30, 1,
      100, 100, 1, 110, 100, 1, 100, 110, 1,
    ]);
    const out = new Float32Array(src.length);
    const res = cullTrianglesInto(src, 3, rect, out);
    expect(res.count).toBe(2);
    // A triangle that crosses the edge must keep ALL THREE vertices contiguous.
    expect(res.out[9]).toBe(-20);
    expect(res.out[12]).toBe(20);
    expect(res.out[15]).toBe(0);
    expect(res.out[17]).toBe(1);
  }, 60_000);
});