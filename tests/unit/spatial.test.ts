import { describe, expect, it } from "vitest";
import { ScratchSet, SpatialHash } from "@partitiongraph/spatial"
import { BroadPhase, Quadtree } from "@partitiongraph/spatial/internal";

function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

describe("SpatialHash", () => {
  it("inserts, queries and removes", () => {
    const h = new SpatialHash({ cellSize: 100 });
    for (let i = 0; i < 10; i++) h.insert(i, { minX: i * 10, minY: 0, maxX: i * 10 + 5, maxY: 5 });
    h.reindex();
    expect(h.size).toBe(10);
    const out = h.query({ minX: 0, minY: 0, maxX: 25, maxY: 10 }, new ScratchSet());
    expect(out.items.sort((a, b) => a - b)).toEqual([0, 1, 2]);
    h.remove(1);
    h.reindex();
    expect(h.size).toBe(9);
    const out2 = h.query({ minX: 0, minY: 0, maxX: 25, maxY: 10 }, new ScratchSet());
    expect(out2.items.sort((a, b) => a - b)).toEqual([0, 2]);
  });

  it("updates geometry in O(1)", () => {
    const h = new SpatialHash({ cellSize: 50 });
    h.insert(7, { minX: 0, minY: 0, maxX: 1, maxY: 1 });
    h.reindex();
    expect(h.query({ minX: 0, minY: 0, maxX: 2, maxY: 2 }, new ScratchSet()).items).toEqual([7]);
    h.update(7, { minX: 1000, minY: 1000, maxX: 1001, maxY: 1001 });
    expect(h.query({ minX: 0, minY: 0, maxX: 2, maxY: 2 }, new ScratchSet()).items).toEqual([]);
    expect(h.getBox(7)).toMatchObject({ minX: 1000 });
  });

  it("never returns duplicates when an item spans cells", () => {
    const h = new SpatialHash({ cellSize: 10 });
    h.insert(1, { minX: 0, minY: 0, maxX: 100, maxY: 100 });
    h.reindex();
    const out = h.query({ minX: -1, minY: -1, maxX: 101, maxY: 101 }, new ScratchSet());
    expect(out.items).toEqual([1]);
  });

  it("matches a brute-force scan on random data", () => {
    const rand = rng(1234);
    const h = new SpatialHash({ cellSize: 64 });
    const boxes = new Map<number, { minX: number; minY: number; maxX: number; maxY: number }>();
    for (let i = 0; i < 500; i++) {
      const x = rand() * 1000;
      const y = rand() * 1000;
      const b = { minX: x, minY: y, maxX: x + rand() * 40, maxY: y + rand() * 40 };
      boxes.set(i, b);
      h.insert(i, b);
    }
    h.reindex();
    for (let q = 0; q < 50; q++) {
      const qx = rand() * 1000;
      const qy = rand() * 1000;
      const box = { minX: qx, minY: qy, maxX: qx + 50, maxY: qy + 50 };
      const brute: number[] = [];
      for (const [id, b] of boxes) {
        if (b.maxX < box.minX || b.minX > box.maxX || b.maxY < box.minY || b.minY > box.maxY) continue;
        brute.push(id);
      }
      const got = h.query(box, new ScratchSet()).items.sort((a, b) => a - b);
      expect(got).toEqual(brute.sort((a, b) => a - b));
    }
  });

  it("scales to 100k entries", () => {
    const h = new SpatialHash({ cellSize: 128 });
    const rand = rng(7);
    for (let i = 0; i < 100_000; i++) {
      const x = rand() * 20_000;
      const y = rand() * 20_000;
      h.insert(i, { minX: x, minY: y, maxX: x + 10, maxY: y + 10 });
    }
    const t0 = performance.now();
    h.reindex();
    const reindexMs = performance.now() - t0;
    const out = new ScratchSet();
    const t1 = performance.now();
    for (let q = 0; q < 1000; q++) h.query({ minX: q, minY: q, maxX: q + 200, maxY: q + 200 }, out);
    const queryMs = performance.now() - t1;
    expect(h.size).toBe(100_000);
    expect(reindexMs).toBeLessThan(5000);
    expect(queryMs).toBeLessThan(2000);
  });
});

describe("BroadPhase", () => {
  it("finds all overlapping pairs", () => {
    const bp = new BroadPhase(50);
    bp.insert(0, { minX: 0, minY: 0, maxX: 100, maxY: 100 });
    bp.insert(1, { minX: 50, minY: 50, maxX: 150, maxY: 150 });
    bp.insert(2, { minX: 400, minY: 400, maxX: 500, maxY: 500 });
    bp.reindex();
    const pairs = bp.collectPairs(0);
    const list: Array<[number, number]> = [];
    for (let i = 0; i < pairs.length; i += 2) list.push([pairs[i], pairs[i + 1]]);
    expect(list).toEqual([[0, 1]]);
  });

  it("respects padding for near-miss pairs", () => {
    const bp = new BroadPhase(50);
    bp.insert(0, { minX: 0, minY: 0, maxX: 10, maxY: 10 });
    bp.insert(1, { minX: 20, minY: 0, maxX: 30, maxY: 10 });
    bp.reindex();
    expect(bp.collectPairs(0).length).toBe(0);
    expect(bp.collectPairs(10).length).toBe(2);
  });

  it("emits each pair once", () => {
    const bp = new BroadPhase(20);
    for (let i = 0; i < 8; i++) bp.insert(i, { minX: 0, minY: 0, maxX: 100, maxY: 100 });
    bp.reindex();
    const pairs = bp.collectPairs(0);
    const set = new Set<string>();
    for (let i = 0; i < pairs.length; i += 2) set.add(`${pairs[i]}:${pairs[i + 1]}`);
    expect(set.size).toBe(pairs.length / 2);
    expect(pairs.length / 2).toBe((8 * 7) / 2);
  });
});

describe("Quadtree", () => {
  it("inserts and range-queries", () => {
    const q = new Quadtree({ bounds: { minX: 0, minY: 0, maxX: 100, maxY: 100 }, maxItems: 2 });
    q.insert(1, { minX: 5, minY: 5, maxX: 10, maxY: 10 });
    q.insert(2, { minX: 80, minY: 80, maxX: 90, maxY: 90 });
    q.insert(3, { minX: 50, minY: 50, maxX: 55, maxY: 55 });
    expect(q.query({ minX: 0, minY: 0, maxX: 20, maxY: 20 }).sort((a, b) => a - b)).toEqual([1]);
    expect(q.query({ minX: 0, minY: 0, maxX: 100, maxY: 100 }).sort((a, b) => a - b)).toEqual([1, 2, 3]);
  });

  it("splits when a leaf overflows", () => {
    const q = new Quadtree({ bounds: { minX: 0, minY: 0, maxX: 100, maxY: 100 }, maxItems: 2 });
    for (let i = 0; i < 20; i++) q.insert(i, { minX: i, minY: i, maxX: i + 1, maxY: i + 1 });
    const info = q.depthOfTree();
    expect(info.nodes).toBeGreaterThan(1);
    expect(q.query({ minX: 0, minY: 0, maxX: 100, maxY: 100 })).toHaveLength(20);
  });

  it("updates and removes", () => {
    const q = new Quadtree({ bounds: { minX: 0, minY: 0, maxX: 100, maxY: 100 }, maxItems: 2 });
    q.insert(1, { minX: 1, minY: 1, maxX: 2, maxY: 2 });
    q.update(1, { minX: 90, minY: 90, maxX: 91, maxY: 91 });
    expect(q.query({ minX: 0, minY: 0, maxX: 10, maxY: 10 })).toEqual([]);
    expect(q.query({ minX: 80, minY: 80, maxX: 100, maxY: 100 })).toEqual([1]);
    q.remove(1);
    expect(q.query({ minX: 80, minY: 80, maxX: 100, maxY: 100 })).toEqual([]);
  });

  it("reuses nodes after clear", () => {
    const q = new Quadtree({ bounds: { minX: 0, minY: 0, maxX: 100, maxY: 100 }, maxItems: 1 });
    for (let i = 0; i < 10; i++) q.insert(i, { minX: i, minY: i, maxX: i + 0.5, maxY: i + 0.5 });
    q.clear();
    expect(q.size).toBe(0);
    for (let i = 0; i < 10; i++) q.insert(i, { minX: i, minY: i, maxX: i + 0.5, maxY: i + 0.5 });
    expect(q.query({ minX: 0, minY: 0, maxX: 100, maxY: 100 })).toHaveLength(10);
  });
});
