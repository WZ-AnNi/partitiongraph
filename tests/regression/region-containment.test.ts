import { describe, expect, it } from "vitest";
import { generateDataset } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";

/**
 * Regression: **a region must visibly enclose its own nodes.**
 *
 * This is the bug the user reported ("没有严格将点收拢在区域内啊" — the nodes are not
 * really gathered inside their regions). The hard boundaries were fine; the *drawn*
 * contour was not, because the bubble-field iso level was a fixed fraction of the
 * peak, so rim nodes of a sparse cluster fell outside their own silhouette:
 *
 *   small   visual 88.5%   (hard 100.0%)
 *   medium  visual 86.5%   (hard 100.0%)
 *   large   visual 86.1%   (hard  99.8%)
 *
 * The contour now chooses its iso level from the cluster's own node values, which
 * lifts visual containment to ~99.6-99.8% at every scale. This test pins that: a
 * silent regression to a fixed level would fail here, and no other test notices
 * because geometry still validates (the hard boundary is what the validator checks).
 */

function pointInRing(x: number, y: number, ring: readonly { x: number; y: number }[]): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i].x;
    const yi = ring[i].y;
    const xj = ring[j].x;
    const yj = ring[j].y;
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

function containment(scale: "small" | "medium"): {
  visual: number;
  hard: number;
  regions: number;
  valid: boolean;
} {
  const spec = { small: { nodes: 1_000, edges: 2_000, clusters: 10 }, medium: { nodes: 5_000, edges: 15_000, clusters: 30 } }[scale];
  const ds = generateDataset({ scale, nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
  const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
  engine.setViewport({ x: 0, y: 0, zoom: 1, width: 1280, height: 800, dpr: 1 });
  let frame = engine.tick();
  for (let i = 0; i < 30; i++) frame = engine.tick();
  const snap = engine.getSnapshot();
  const byRegion = new Map(frame.regions.map((r) => [r.regionId, r]));
  let vis = 0;
  let hard = 0;
  let total = 0;
  for (const nd of snap.nodes) {
    const region = byRegion.get(nd.cluster);
    if (!region) continue;
    total++;
    if (pointInRing(nd.x, nd.y, region.visualContour)) vis++;
    if (region.hardBoundary.length >= 3 && pointInRing(nd.x, nd.y, region.hardBoundary)) hard++;
  }
  return { visual: vis / total, hard: hard / total, regions: frame.regions.length, valid: frame.valid };
}

describe("regions enclose their own nodes (user-visible invariant)", () => {
  for (const scale of ["small", "medium"] as const) {
    it(`${scale}: nearly every node is inside its drawn contour`, () => {
      const r = containment(scale);
      // The old fixed-iso behaviour gave 0.885 / 0.865; the requirement is that the
      // silhouette stops excluding a visible slice of every cluster.
      expect(r.visual, JSON.stringify(r)).toBeGreaterThan(0.985);
      // The hard boundary was never the problem and must stay essentially perfect.
      expect(r.hard).toBeGreaterThan(0.995);
      expect(r.valid).toBe(true);
      expect(r.regions).toBeGreaterThan(0);
    }, 60_000);
  }

  it("does not break isolation: regions stay valid after the iso change", () => {
    const r = containment("small");
    expect(r.valid).toBe(true);
  }, 60_000);
});
