import { describe, expect, it } from "vitest";
import { TypeScriptBackend } from "@partitiongraph/compute"
import { vectorOpsBatch, splineBatch, spatialHashBuild, polygonIntersectionBatch, polygonOffsetBatch, quadtreeBuild } from "@partitiongraph/compute/internal";

/** Interleaved CCW square ring [x0,y0,...]. */
function square(x0: number, y0: number, w: number): number[] {
  return [x0, y0, x0 + w, y0, x0 + w, y0 + w, x0, y0 + w];
}
function ring(pts: number[]) {
  return { vertices: Float32Array.from(pts), ringSizes: Int32Array.from([pts.length / 2]) };
}

describe("vector-ops-batch", () => {
  it("computes out = a*alpha + b and the dot product exactly", () => {
    const r = vectorOpsBatch({ a: Float32Array.from([1, 2, 3]), b: Float32Array.from([10, 20, 30]), alpha: 2 });
    expect(Array.from(r.out)).toEqual([12, 24, 36]);
    expect(r.dot).toBe(1 * 10 + 2 * 20 + 3 * 30);
  });
  it("alpha = 0 yields b and dot still uses a", () => {
    const r = vectorOpsBatch({ a: Float32Array.from([5, 6]), b: Float32Array.from([7, 8]), alpha: 0 });
    expect(Array.from(r.out)).toEqual([7, 8]);
    expect(r.dot).toBe(5 * 7 + 6 * 8);
  });
});

describe("spline-batch (Chaikin)", () => {
  it("doubles the vertex count and cuts each corner", () => {
    const sq = square(0, 0, 10);
    const r = splineBatch(ring(sq));
    expect(r.ringSizes[0]).toBe(8);
    expect(r.vertices.length).toBe(16);
    // First edge (0,0)->(10,0): Q=(2.5,0), R=(7.5,0)
    expect(r.vertices[0]).toBeCloseTo(2.5, 6);
    expect(r.vertices[1]).toBeCloseTo(0, 6);
    expect(r.vertices[2]).toBeCloseTo(7.5, 6);
    expect(r.vertices[3]).toBeCloseTo(0, 6);
  });
  it("preserves ring count for multiple rings", () => {
    const a = square(0, 0, 10);
    const b = square(100, 100, 4);
    const r = splineBatch({ vertices: Float32Array.from([...a, ...b]), ringSizes: Int32Array.from([4, 4]) });
    expect(Array.from(r.ringSizes)).toEqual([8, 8]);
  });
});

describe("spatial-hash-build", () => {
  const pts = { x: Float32Array.from([0, 5, 15, 105, 205]), y: Float32Array.from([0, 5, 5, 5, 5]) };
  it("assigns every point a bucket in range and a complete permutation", () => {
    const r = spatialHashBuild({ count: 5, ...pts, cellSize: 10, bucketCount: 8 });
    for (const b of r.bucketOf) expect(b).toBeGreaterThanOrEqual(0), expect(b).toBeLessThan(8);
    const seen = new Set(Array.from(r.sortedOrder));
    expect(seen.size).toBe(5);
    for (let i = 0; i < 5; i++) expect(seen.has(i)).toBe(true);
    // sortedBucket must be non-decreasing along sortedOrder.
    for (let i = 1; i < 5; i++) expect(r.sortedBucket[i]).toBeGreaterThanOrEqual(r.sortedBucket[i - 1]);
  });
  it("is deterministic (same input, same output)", () => {
    const a = spatialHashBuild({ count: 5, ...pts, cellSize: 10, bucketCount: 8 });
    const b = spatialHashBuild({ count: 5, ...pts, cellSize: 10, bucketCount: 8 });
    expect(Array.from(a.sortedOrder)).toEqual(Array.from(b.sortedOrder));
    expect(Array.from(a.bucketOf)).toEqual(Array.from(b.bucketOf));
  });
});

describe("polygon-intersection-batch", () => {
  const pairsOf = (a: number[], b: number[], pa = 0) => ({
    vertices: Float32Array.from([...a, ...b]),
    ringSizes: Int32Array.from([a.length / 2, b.length / 2]),
    pairs: Int32Array.from([pa, 1]),
  });
  it("overlapping squares intersect", () => {
    const r = polygonIntersectionBatch(pairsOf(square(0, 0, 10), square(5, 5, 10)));
    expect(r.flags[0]).toBe(1);
    expect(r.intersectingPairs).toBe(1);
  });
  it("disjoint squares do not intersect", () => {
    const r = polygonIntersectionBatch(pairsOf(square(0, 0, 10), square(50, 50, 10)));
    expect(r.flags[0]).toBe(0);
  });
  it("edge-touching squares count as intersecting", () => {
    const r = polygonIntersectionBatch(pairsOf(square(0, 0, 10), square(10, 0, 10)));
    expect(r.flags[0]).toBe(1);
  });
  it("a fully nested ring counts as intersecting (no edge crossing)", () => {
    const r = polygonIntersectionBatch(pairsOf(square(0, 0, 100), square(40, 40, 20)));
    expect(r.flags[0]).toBe(1);
  });
  it("identical rings intersect", () => {
    const r = polygonIntersectionBatch(pairsOf(square(0, 0, 10), square(0, 0, 10)));
    expect(r.flags[0]).toBe(1);
  });
});

describe("polygon-offset-batch", () => {
  it("outward offset grows a CCW square and keeps the vertex count", () => {
    const r = polygonOffsetBatch({ ...ring(square(0, 0, 10)), deltas: Float32Array.from([1]), miterLimit: 4 });
    expect(r.vertices.length).toBe(8);
    // Corners miter to (-1,-1),(11,-1),(11,11),(-1,11).
    const xs = [], ys = [];
    for (let i = 0; i < 4; i++) { xs.push(r.vertices[i * 2]); ys.push(r.vertices[i * 2 + 1]); }
    expect(Math.min(...xs)).toBeCloseTo(-1, 5);
    expect(Math.max(...xs)).toBeCloseTo(11, 5);
    expect(Math.min(...ys)).toBeCloseTo(-1, 5);
    expect(Math.max(...ys)).toBeCloseTo(11, 5);
  });
  it("negative delta insets", () => {
    const r = polygonOffsetBatch({ ...ring(square(0, 0, 10)), deltas: Float32Array.from([-1]), miterLimit: 4 });
    const xs = [], ys = [];
    for (let i = 0; i < 4; i++) { xs.push(r.vertices[i * 2]); ys.push(r.vertices[i * 2 + 1]); }
    expect(Math.min(...xs)).toBeCloseTo(1, 5);
    expect(Math.max(...xs)).toBeCloseTo(9, 5);
  });
  it("delta 0 leaves the ring unchanged", () => {
    const sq = square(0, 0, 10);
    const r = polygonOffsetBatch({ ...ring(sq), deltas: Float32Array.from([0]), miterLimit: 4 });
    expect(Array.from(r.vertices)).toEqual(sq);
  });
  it("miterLimit clamps a sharp spike", () => {
    // Very sharp triangle apex; without a clamp the offset would be huge.
    const tri = [0, 0, 10, 0, 5, 0.001];
    const r = polygonOffsetBatch({ vertices: Float32Array.from(tri), ringSizes: Int32Array.from([3]), deltas: Float32Array.from([1]), miterLimit: 2 });
    const apexX = r.vertices[4], apexY = r.vertices[5];
    const dist = Math.sqrt((apexX - 5) ** 2 + (apexY - 0.001) ** 2);
    expect(dist).toBeLessThanOrEqual(2 + 1e-6); // <= miterLimit * |delta|
  });
});

describe("quadtree-build", () => {
  const pts = { x: Float32Array.from([1, 2, 8, 9, 1, 9]), y: Float32Array.from([1, 9, 2, 8, 2, 8]) };
  it("builds a node table whose leaves partition the points exactly", () => {
    const r = quadtreeBuild({ count: 6, ...pts, boundsMinX: 0, boundsMinY: 0, boundsMaxX: 10, boundsMaxY: 10, maxDepth: 4, leafCapacity: 1 });
    expect(r.nodeCount).toBeGreaterThan(1);
    // Root covers bounds.
    expect(r.nodeMinX[0]).toBe(0);
    expect(r.nodeSize[0]).toBe(10);
    // Every point appears exactly once across leaf slices.
    const seen: number[] = [];
    for (let i = 0; i < r.nodeCount; i++) {
      if (r.nodeFirstPoint[i] >= 0) {
        expect(r.nodeFirstChild[i]).toBe(-1);
        for (let k = 0; k < r.nodePointCount[i]; k++) seen.push(r.pointOrder[r.nodeFirstPoint[i] + k]);
      } else {
        expect(r.nodeFirstChild[i]).toBeGreaterThan(0);
      }
    }
    seen.sort((a, b) => a - b);
    expect(seen).toEqual([0, 1, 2, 3, 4, 5]);
  });
  it("keeps every leaf point inside its node square", () => {
    const r = quadtreeBuild({ count: 6, ...pts, boundsMinX: 0, boundsMinY: 0, boundsMaxX: 10, boundsMaxY: 10, maxDepth: 4, leafCapacity: 1 });
    for (let i = 0; i < r.nodeCount; i++) {
      if (r.nodeFirstPoint[i] < 0) continue;
      const x0 = r.nodeMinX[i], y0 = r.nodeMinY[i], sz = r.nodeSize[i];
      for (let k = 0; k < r.nodePointCount[i]; k++) {
        const p = r.pointOrder[r.nodeFirstPoint[i] + k];
        expect(pts.x[p]).toBeGreaterThanOrEqual(x0 - 1e-6);
        expect(pts.x[p]).toBeLessThanOrEqual(x0 + sz + 1e-6);
        expect(pts.y[p]).toBeGreaterThanOrEqual(y0 - 1e-6);
        expect(pts.y[p]).toBeLessThanOrEqual(y0 + sz + 1e-6);
      }
    }
  });
});

describe("TypeScriptBackend advertises and dispatches the new kernels", () => {
  const b = new TypeScriptBackend();
  const names = [
    "polygon-intersection-batch",
    "polygon-offset-batch",
    "spatial-hash-build",
    "quadtree-build",
    "spline-batch",
    "vector-ops-batch",
  ] as const;
  it.each(names)("supports %s", (k) => {
    expect(b.supports(k)).toBe(true);
    expect(b.capabilities.kernels).toContain(k);
  });
  it("dispatches vector-ops-batch through the backend", async () => {
    const r = await b.vectorOpsBatch({ a: Float32Array.from([1, 2]), b: Float32Array.from([3, 4]), alpha: 1 });
    expect(r.ok).toBe(true);
    if (r.ok) expect(Array.from(r.value.out)).toEqual([4, 6]);
  });
});
