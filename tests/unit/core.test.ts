import { describe, expect, it } from "vitest";
import { Graph, NodeFlag, fittingViewport, generateDataset, verifyDataset } from "@partitiongraph/core"
import { Rng, checksumFloats } from "@partitiongraph/core/internal";

describe("Rng", () => {
  it("is deterministic for a seed", () => {
    const a = new Rng(42);
    const b = new Rng(42);
    for (let i = 0; i < 100; i++) expect(a.next()).toBe(b.next());
  });
  it("differs across seeds", () => {
    const a = new Rng(1);
    const b = new Rng(2);
    let same = 0;
    for (let i = 0; i < 100; i++) if (a.next() === b.next()) same++;
    expect(same).toBe(0);
  });
  it("produces values in [0,1)", () => {
    const r = new Rng(7);
    for (let i = 0; i < 10000; i++) {
      const v = r.next();
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThan(1);
    }
  });
  it("has a roughly uniform mean", () => {
    const r = new Rng(99);
    let s = 0;
    const n = 200000;
    for (let i = 0; i < n; i++) s += r.next();
    expect(s / n).toBeCloseTo(0.5, 2);
  });
  it("normal() has the requested moments", () => {
    const r = new Rng(5);
    let s = 0;
    let s2 = 0;
    const n = 100000;
    for (let i = 0; i < n; i++) {
      const v = r.normal(10, 3);
      s += v;
      s2 += v * v;
    }
    const mean = s / n;
    const sd = Math.sqrt(s2 / n - mean * mean);
    expect(mean).toBeCloseTo(10, 1);
    expect(sd).toBeCloseTo(3, 1);
  });
});

describe("Graph", () => {
  it("adds and reads nodes", () => {
    const g = new Graph();
    const a = g.addNode({ x: 1, y: 2, radius: 5 });
    expect(g.nodeCount).toBe(1);
    expect(g.getNodeX(a)).toBe(1);
    expect(g.getNodeRadius(a)).toBe(5);
  });
  it("rejects duplicate ids", () => {
    const g = new Graph();
    g.addNode({ id: 10, x: 0, y: 0 });
    expect(() => g.addNode({ id: 10, x: 0, y: 0 })).toThrow(/duplicate/);
  });
  it("adds edges and tracks adjacency", () => {
    const g = new Graph();
    const a = g.addNode({ x: 0, y: 0 });
    const b = g.addNode({ x: 1, y: 0 });
    const c = g.addNode({ x: 2, y: 0 });
    g.addEdge({ source: a, target: b });
    g.addEdge({ source: b, target: c });
    const adj = g.getAdjacency();
    expect(adj.outgoing.get(a)).toEqual([b]);
    expect(adj.incoming.get(c)).toEqual([b]);
  });
  it("removes nodes and their incident edges", () => {
    const g = new Graph();
    const a = g.addNode({ x: 0, y: 0 });
    const b = g.addNode({ x: 1, y: 0 });
    g.addEdge({ source: a, target: b });
    expect(g.removeNode(a)).toBe(true);
    expect(g.nodeCount).toBe(1);
    expect(g.edgeCount).toBe(0);
  });
  it("tracks clusters and membership", () => {
    const g = new Graph();
    const c = g.addCluster({ label: "c0", targetX: 0, targetY: 0 });
    const a = g.addNode({ x: 0, y: 0, cluster: c });
    const b = g.addNode({ x: 10, y: 0, cluster: c });
    expect([...g.clusterMembersOf(c)].sort((p, q) => p - q)).toEqual([a, b]);
    g.refreshClusterGeometry();
    const state = g.getCluster(c);
    expect(state.centroidX).toBeCloseTo(5);
    expect(state.bounds.maxX).toBeCloseTo(10 + g.getNodeRadius(b));
  });
  it("supports cluster merge and split", () => {
    const g = new Graph();
    const c1 = g.addCluster({ label: "a" });
    const c2 = g.addCluster({ label: "b" });
    const n1 = g.addNode({ x: 0, y: 0, cluster: c1 });
    const n2 = g.addNode({ x: 5, y: 0, cluster: c1 });
    const n3 = g.addNode({ x: 10, y: 0, cluster: c2 });
    g.mergeClusters(c1, c2);
    expect([...g.clusterMembersOf(c1)].sort((a, b) => a - b)).toEqual([n1, n2, n3]);
    expect(g.getNodeCluster(n3)).toBe(c1);
    const c3 = g.splitCluster(c1, [n3], { label: "split" });
    expect(g.clusterMembersOf(c3)).toEqual([n3]);
    expect(g.getNodeCluster(n3)).toBe(c3);
  });
  it("versions bump on mutation", () => {
    const g = new Graph();
    const a = g.addNode({ x: 0, y: 0 });
    const v0 = g.version;
    g.setNodePosition(a, 5, 5);
    expect(g.version).toBeGreaterThan(v0);
  });
  it("records dirty and moved sets", () => {
    const g = new Graph();
    const a = g.addNode({ x: 0, y: 0 });
    g.clearDirty();
    expect(g.getDirtyNodes().size).toBe(0);
    g.setNodePosition(a, 1, 1);
    expect(g.getMovedNodes().has(a)).toBe(true);
    expect(g.getDirtyNodes().has(a)).toBe(true);
  });
  it("supports fixed flags", () => {
    const g = new Graph();
    const a = g.addNode({ x: 0, y: 0, flags: NodeFlag.Fixed });
    expect(g.isNodeFixed(a)).toBe(true);
    g.setNodeFixed(a, false);
    expect(g.isNodeFixed(a)).toBe(false);
  });
  it("scales to 100k nodes", () => {
    const g = new Graph(100_000);
    const t0 = performance.now();
    for (let i = 0; i < 100_000; i++) g.addNode({ x: i % 1000, y: Math.floor(i / 1000) });
    const buildMs = performance.now() - t0;
    expect(g.nodeCount).toBe(100_000);
    const snap = g.snapshot();
    expect(snap.nodes).toHaveLength(100_000);
    expect(buildMs).toBeLessThan(5000);
  });
});

describe("Dataset generator", () => {
  it("is deterministic for a fixed seed", () => {
    const a = generateDataset({ nodes: 500, edges: 800, clusters: 6, seed: 12345 });
    const b = generateDataset({ nodes: 500, edges: 800, clusters: 6, seed: 12345 });
    expect(a.metadata.checksum).toBe(b.metadata.checksum);
    expect(a.metadata.specDigest).toBe(b.metadata.specDigest);
    const ax = a.graph.xArray();
    const bx = b.graph.xArray();
    for (let i = 0; i < a.graph.nodeCount; i++) expect(ax[i]).toBe(bx[i]);
  });

  it("differs across seeds", () => {
    const a = generateDataset({ nodes: 500, edges: 800, clusters: 6, seed: 1 });
    const b = generateDataset({ nodes: 500, edges: 800, clusters: 6, seed: 2 });
    expect(a.metadata.checksum).not.toBe(b.metadata.checksum);
  });

  it("honours the requested counts", () => {
    const d = generateDataset({ nodes: 2000, edges: 5000, clusters: 12, seed: 7 });
    expect(d.graph.nodeCount).toBe(2000);
    expect(d.graph.edgeCount).toBe(5000);
    expect(d.graph.clusterCount).toBe(12);
  });

  it("produces a structurally valid dataset", () => {
    const d = generateDataset({ nodes: 1000, edges: 2000, clusters: 10, seed: 42 });
    const check = verifyDataset(d);
    expect(check.problems).toEqual([]);
    expect(check.ok).toBe(true);
  });

  it("keeps all nodes inside a finite extent", () => {
    const d = generateDataset({ nodes: 1000, edges: 2000, clusters: 10, seed: 3, extent: 900 });
    const b = d.graph.computeBounds();
    expect(b.minX).toBeGreaterThan(-5000);
    expect(b.maxX).toBeLessThan(5000);
  });

  it("computes a fitting viewport", () => {
    const vp = fittingViewport({ minX: -100, minY: -50, maxX: 100, maxY: 50 }, 800, 600);
    expect(vp.x).toBeCloseTo(0);
    expect(vp.y).toBeCloseTo(0);
    expect(vp.zoom).toBeGreaterThan(0);
  });

  it("checksums are sensitive to tiny changes", () => {
    const a = Float64Array.from([1, 2, 3, 4]);
    const b = Float64Array.from([1, 2, 3, 4.0000001]);
    expect(checksumFloats(a)).not.toBe(checksumFloats(b));
  });
});
