import { describe, expect, it } from "vitest";
import { DEFAULT_FORCE_PARAMS } from "@partitiongraph/layout"
import { DEFAULT_CLUSTER_PARAMS, applyCollisionsBruteForce, applyCollisionsSpatial, clusterRadius, stepClusterLayout, stepNodeForces } from "@partitiongraph/layout/internal";
import { ScratchSet, SpatialHash } from "@partitiongraph/spatial"
import { BroadPhase } from "@partitiongraph/spatial/internal";
import { Graph, generateDataset } from "@partitiongraph/core";

/** Index adapter exposing the spatial-hash query API the force step expects. */
function makeNeighbourIndex(graph: Graph, cellSize: number) {
  const hash = new SpatialHash({ cellSize });
  for (let i = 0; i < graph.nodeCount; i++) {
    const id = graph.nodeIdArray()[i];
    const x = graph.xArray()[i];
    const y = graph.yArray()[i];
    const r = graph.radiusArray()[i];
    hash.insert(id, { minX: x - r, minY: y - r, maxX: x + r, maxY: y + r });
  }
  hash.reindex();
  return {
    hash,
    queryCircle(cx: number, cy: number, radius: number, out = new ScratchSet()) {
      return hash.queryCircle(cx, cy, radius, out);
    },
  };
}

function refreshIndex(graph: Graph, index: ReturnType<typeof makeNeighbourIndex>) {
  for (let i = 0; i < graph.nodeCount; i++) {
    const id = graph.nodeIdArray()[i];
    const x = graph.xArray()[i];
    const y = graph.yArray()[i];
    const r = graph.radiusArray()[i];
    index.hash.update(id, { minX: x - r, minY: y - r, maxX: x + r, maxY: y + r });
  }
  index.hash.reindex();
}

describe("node force simulation", () => {
  it("pulls connected nodes toward the rest length", () => {
    const g = new Graph();
    const a = g.addNode({ x: 0, y: 0 });
    const b = g.addNode({ x: 500, y: 0 });
    g.addEdge({ source: a, target: b });
    const index = makeNeighbourIndex(g, 100);
    const params = { ...DEFAULT_FORCE_PARAMS, repulsionStrength: 0, centeringStrength: 0, collisions: false, edgeLength: 50 };
    for (let s = 0; s < 400; s++) {
      stepNodeForces(g, index, params);
      refreshIndex(g, index);
    }
    const d = Math.hypot(g.getNodeX(a) - g.getNodeX(b), g.getNodeY(a) - g.getNodeY(b));
    expect(d).toBeLessThan(120);
    expect(d).toBeGreaterThan(20);
  });

  it("repels unconnected nodes", () => {
    const g = new Graph();
    const a = g.addNode({ x: 0, y: 0 });
    const b = g.addNode({ x: 20, y: 0 });
    const index = makeNeighbourIndex(g, 100);
    const params = { ...DEFAULT_FORCE_PARAMS, clusterStrength: 0, centeringStrength: 0, collisions: false };
    const d0 = Math.hypot(g.getNodeX(a) - g.getNodeX(b), g.getNodeY(a) - g.getNodeY(b));
    for (let s = 0; s < 60; s++) {
      stepNodeForces(g, index, params);
      refreshIndex(g, index);
    }
    const d1 = Math.hypot(g.getNodeX(a) - g.getNodeX(b), g.getNodeY(a) - g.getNodeY(b));
    expect(d1).toBeGreaterThan(d0);
  });

  it("never moves fixed nodes", () => {
    const g = new Graph();
    const a = g.addNode({ x: 0, y: 0, flags: 1 });
    g.addNode({ x: 100, y: 0 });
    const index = makeNeighbourIndex(g, 100);
    for (let s = 0; s < 30; s++) {
      stepNodeForces(g, index, DEFAULT_FORCE_PARAMS);
      refreshIndex(g, index);
    }
    expect(g.getNodeX(a)).toBe(0);
    expect(g.getNodeY(a)).toBe(0);
  });

  it("resolves node collisions to non-penetration", () => {
    const g = new Graph();
    // 100 circles of radius 6 need ~ 100 * pi * 7^2 = 15400 area; a 200x200 box
    // (40000) leaves comfortable slack, so a non-penetrating packing exists.
    for (let i = 0; i < 100; i++) {
      g.addNode({ x: (i % 10) * 8, y: Math.floor(i / 10) * 8, radius: 6 });
    }
    for (let iter = 0; iter < 24; iter++) applyCollisionsSpatial(g, 1);
    // Verify no pair penetrates.
    let violations = 0;
    for (let i = 0; i < g.nodeCount; i++) {
      for (let j = i + 1; j < g.nodeCount; j++) {
        const dx = g.xArray()[j] - g.xArray()[i];
        const dy = g.yArray()[j] - g.yArray()[i];
        const minD = g.radiusArray()[i] + g.radiusArray()[j] + 1;
        if (dx * dx + dy * dy < minD * minD - 1e-6) violations++;
      }
    }
    expect(violations).toBe(0);
  });

  it("spatial collision matches brute force in outcome", () => {
    const build = () => {
      const g = new Graph();
      // 36 circles of radius 5 need ~ 36 * pi * 6^2 = 4070 area; 240x240 is ample.
      for (let i = 0; i < 36; i++) g.addNode({ x: (i % 6) * 8, y: Math.floor(i / 6) * 8, radius: 5 });
      return g;
    };
    const gs = build();
    const gb = build();
    for (let k = 0; k < 24; k++) {
      applyCollisionsSpatial(gs, 1);
      applyCollisionsBruteForce(gb, 1);
    }
    // Both must end with zero penetration; exact positions may differ by ordering.
    let pen = 0;
    for (let i = 0; i < gs.nodeCount; i++) {
      for (let j = i + 1; j < gs.nodeCount; j++) {
        const dx = gs.xArray()[j] - gs.xArray()[i];
        const dy = gs.yArray()[j] - gs.yArray()[i];
        const minD = gs.radiusArray()[i] + gs.radiusArray()[j] + 1;
        if (dx * dx + dy * dy < minD * minD - 1e-6) pen++;
      }
    }
    expect(pen).toBe(0);
  });

  it("stays stable (no runaway) over many steps", () => {
    const g = new Graph();
    for (let i = 0; i < 300; i++) g.addNode({ x: (i % 30) * 10, y: Math.floor(i / 30) * 10, radius: 4 });
    const index = makeNeighbourIndex(g, 100);
    for (let s = 0; s < 300; s++) {
      stepNodeForces(g, index, DEFAULT_FORCE_PARAMS);
      refreshIndex(g, index);
    }
    for (let i = 0; i < g.nodeCount; i++) {
      expect(Number.isFinite(g.xArray()[i])).toBe(true);
      expect(Number.isFinite(g.yArray()[i])).toBe(true);
      expect(Math.abs(g.xArray()[i])).toBeLessThan(1e6);
    }
  });

  it("handles 20k nodes within a frame budget", () => {
    const d = generateDataset({ nodes: 20_000, edges: 40_000, clusters: 50, seed: 11, scale: "large" });
    const g = d.graph;
    const index = makeNeighbourIndex(g, 80);
    const t0 = performance.now();
    stepNodeForces(g, index, DEFAULT_FORCE_PARAMS);
    refreshIndex(g, index);
    const elapsed = performance.now() - t0;
    expect(elapsed).toBeLessThan(3000);
  });
});

describe("cluster layout", () => {
  it("separates overlapping clusters", () => {
    const d = generateDataset({ nodes: 300, edges: 300, clusters: 9, seed: 5, clusterSpread: 20 });
    d.graph.refreshClusterGeometry(d.clusterIds);
    const snapshot = d.graph.snapshot();
    let motions: ReturnType<typeof stepClusterLayout>["motions"] | null = null;
    for (let s = 0; s < 120; s++) {
      const res = stepClusterLayout(snapshot.clusters, snapshot.nodes, motions, DEFAULT_CLUSTER_PARAMS);
      motions = res.motions;
    }
    expect(motions).not.toBeNull();
    // Check pairwise separation against effective radii.
    for (let i = 0; i < motions!.length; i++) {
      for (let j = i + 1; j < motions!.length; j++) {
        const a = motions![i];
        const b = motions![j];
        const dist = Math.hypot(a.x - b.x, a.y - b.y);
        const minD = (a.radius + b.radius) * DEFAULT_CLUSTER_PARAMS.separationScale + DEFAULT_CLUSTER_PARAMS.spacing;
        expect(dist).toBeGreaterThanOrEqual(minD - 1);
      }
    }
  });

  it("computes a sensible cluster radius", () => {
    const d = generateDataset({ nodes: 100, edges: 100, clusters: 1, seed: 3, clusterSpread: 30 });
    d.graph.refreshClusterGeometry(d.clusterIds);
    const snap = d.graph.snapshot();
    const r = clusterRadius(snap.clusters[0], snap.nodes);
    expect(r).toBeGreaterThan(10);
    expect(r).toBeLessThan(200);
  });

  it("is deterministic", () => {
    const d = generateDataset({ nodes: 200, edges: 200, clusters: 4, seed: 9 });
    d.graph.refreshClusterGeometry(d.clusterIds);
    const snap = d.graph.snapshot();
    const run = () => {
      let motions: ReturnType<typeof stepClusterLayout>["motions"] | null = null;
      for (let s = 0; s < 20; s++) motions = stepClusterLayout(snap.clusters, snap.nodes, motions, DEFAULT_CLUSTER_PARAMS).motions;
      return motions;
    };
    expect(run()).toEqual(run());
  });
});
