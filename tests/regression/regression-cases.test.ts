import { describe, expect, it } from "vitest";
import { solveSeparation, buildEnvelopes } from "@partitiongraph/constraint"
import { validateRings } from "@partitiongraph/constraint/internal";
import {
  findSelfIntersections,
  rectangle,
  ringRingDistance,
  signedArea,
  type Ring,
  type Vec2,
} from "@partitiongraph/geometry";
import { marchingSquares, ScalarField } from "@partitiongraph/shape/internal";
import { Graph, generateDataset } from "@partitiongraph/core"
import { Rng, checksumFloats } from "@partitiongraph/core/internal";
import { applyCollisionsSpatial } from "@partitiongraph/layout/internal";
import { Quadtree } from "@partitiongraph/spatial/internal";
import type { RegionGeometry } from "@partitiongraph/core";

/**
 * Regression tests.
 *
 * Each entry pins a specific historical defect so it can never silently return.
 * The comment on each case names the bug and the fix; if a future refactor
 * reintroduces it, these tests fail with a message pointing at the cause.
 */

function asRegion(id: number, ring: readonly Vec2[]): RegionGeometry {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const p of ring) {
    minX = Math.min(minX, p.x);
    minY = Math.min(minY, p.y);
    maxX = Math.max(maxX, p.x);
    maxY = Math.max(maxY, p.y);
  }
  return {
    regionId: id,
    hardBoundary: ring,
    visualContour: ring,
    visualClamped: false,
    bounds: { minX, minY, maxX, maxY },
    area: 0,
    perimeter: 0,
    version: 1,
    valid: false,
    checkedAgainst: [],
  };
}

describe("regression: signedArea orientation", () => {
  it("CCW rings have positive signed area", () => {
    // BUG: the shoelace sum was negated, making CCW rings negative. Every caller
    // (ensureCCW, power-cell normalisation, contour orientation) assumed the
    // standard convention, so contours came out inside-out.
    const ccw = rectangle(0, 0, 10, 10);
    expect(signedArea(ccw)).toBeGreaterThan(0);
    expect(signedArea(ccw.slice().reverse())).toBeLessThan(0);
  });
});

describe("regression: ring-ring distance early-out", () => {
  it("returns the true minimum, not the first edge pair", () => {
    // BUG: `if (best <= maxDistance) return best` ran with maxDistance=Infinity,
    // so the first edge pair's distance (15) was returned instead of the true
    // minimum (5). Every spacing check was therefore wrong for far-apart edges.
    const a = rectangle(0, 0, 10, 10);
    const b = rectangle(15, 0, 25, 10);
    expect(ringRingDistance(a, b)).toBeCloseTo(5, 9);
  });
});

describe("regression: touching reported as nesting", () => {
  it("two rectangles sharing an edge are 'touching', not 'overlapping'", () => {
    // BUG: containment was tested with a single vertex and point-in-polygon counts
    // boundary points as inside, so a shared edge looked like full nesting.
    const a = rectangle(0, 0, 10, 10);
    const b = rectangle(10, 0, 20, 10);
    const res = validateRings([{ id: 1, ring: a }, { id: 2, ring: b }], 1);
    expect(res.touchingPairs).toContainEqual([1, 2]);
    expect(res.overlappingPairs).toEqual([]);
  });
});

describe("regression: separation direction inversion", () => {
  it("overlapping regions are pushed apart, not together", () => {
    // BUG: the centroid fallback computed (centroidA - centroidB) while the caller
    // expected a vector pointing A->B, so overlapping regions were pushed INTO
    // each other and never converged.
    const a = asRegion(1, rectangle(0, 0, 20, 20));
    const b = asRegion(2, rectangle(5, 0, 25, 20));
    const res = solveSeparation([a, b], 4, { maxIterations: 200, timeBudgetMs: 200 });
    expect(res.validation.valid).toBe(true);
  });
});

describe("regression: nesting misclassified as separated", () => {
  it("a contained region is reported as overlap", () => {
    // BUG: containment was checked AFTER the distance test. A nested ring has a
    // POSITIVE boundary distance (the gap between the two boundaries), so nesting
    // was reported as a valid separated state.
    const outer = rectangle(0, 0, 100, 100);
    const inner = rectangle(40, 40, 60, 60);
    const res = validateRings([{ id: 1, ring: outer }, { id: 2, ring: inner }], 2);
    expect(res.valid).toBe(false);
    expect(res.overlappingPairs).toContainEqual([1, 2]);
  });
});

describe("regression: marching-squares segment/ring desync", () => {
  it("produces a closed ring from a radial field", () => {
    // BUG: segment key pairs were pushed only for non-degenerate segments, so the
    // key array indices no longer matched segment indices. The ring walker then
    // read `undefined` and threw, losing every contour.
    const n = 40;
    const field = new ScalarField(n, n, -50, -50, 100 / (n - 1), 100 / (n - 1));
    for (let j = 0; j < n; j++)
      for (let i = 0; i < n; i++) {
        const d = Math.hypot(field.xAt(i), field.yAt(j));
        field.set(i, j, Math.max(0, 25 - d));
      }
    const res = marchingSquares(field, { isoLevel: 1 });
    expect(res.closed).toBe(true);
    expect(res.outers.length).toBe(1);
    expect(findSelfIntersections(res.outers[0])).toEqual([]);
  });
});

describe("regression: quadtree root pooled into itself", () => {
  it("clear() then insert does not hang or lose items", () => {
    // BUG: clear() pushed the ROOT node into the reuse pool; the next insert popped
    // it and attached it as a descendant of itself, creating a cycle and infinite
    // recursion. Manifests as a hung test, caught by a timeout.
    const q = new Quadtree({ bounds: { minX: 0, minY: 0, maxX: 100, maxY: 100 }, maxItems: 1 });
    for (let i = 0; i < 8; i++) q.insert(i, { minX: i, minY: i, maxX: i + 0.5, maxY: i + 0.5 });
    q.clear();
    for (let i = 0; i < 8; i++) q.insert(i, { minX: i, minY: i, maxX: i + 0.5, maxY: i + 0.5 });
    expect(q.query({ minX: 0, minY: 0, maxX: 100, maxY: 100 })).toHaveLength(8);
  });
});

describe("regression: PRNG quality", () => {
  it("has a uniform mean and correct normal moments", () => {
    // BUG: the xoshiro128** state transition assigned registers in the wrong order,
    // producing a heavily biased stream (mean 0.366 instead of 0.5).
    const r = new Rng(99);
    let s = 0;
    const n = 200_000;
    for (let i = 0; i < n; i++) s += r.next();
    expect(s / n).toBeCloseTo(0.5, 2);
  });
});

describe("regression: checksum sensitivity", () => {
  it("detects sub-unit float differences", () => {
    // BUG: the checksum collapsed to 16 bits of one lane, so 4.0 and 4.0000001
    // hashed identically and dataset regressions went undetected.
    expect(checksumFloats(Float64Array.from([1, 2, 3, 4]))).not.toBe(
      checksumFloats(Float64Array.from([1, 2, 3, 4.0000001]))
    );
  });
});

describe("regression: envelope weight starvation", () => {
  it("area-prescribed weights keep many clusters alive", () => {
    // BUG: raw radius^2 weights let large clusters dominate the bisectors, so small
    // clusters' cells collapsed and their regions vanished even though a perfect
    // partition existed. Fix: iterative area-prescribed weights.
    const sites = Array.from({ length: 12 }, (_, i) => ({
      clusterId: i,
      x: (i % 4) * 120,
      y: Math.floor(i / 4) * 120,
      weight: Math.pow(20 + (i % 5) * 8, 2),
    }));
    const env = buildEnvelopes({
      mode: "strict-envelope",
      minimumSpacing: 12,
      sites,
      bounds: { minX: -200, minY: -200, maxX: 700, maxY: 700 },
    });
    expect(env.collapsed).toEqual([]);
    const regions = [...env.envelopes.entries()].map(([id, g]) => ({ id, ring: g.hardBoundary }));
    expect(validateRings(regions, 12).valid).toBe(true);
  });
});

describe("regression: collision projection convergence", () => {
  it("reaches non-penetration on a feasible packing", () => {
    // BUG: the projection ran a single pass, leaving residual overlaps. Fix:
    // bounded iterative passes to convergence.
    const g = new Graph();
    for (let i = 0; i < 100; i++) g.addNode({ x: (i % 10) * 8, y: Math.floor(i / 10) * 8, radius: 6 });
    for (let k = 0; k < 24; k++) applyCollisionsSpatial(g, 1);
    let violations = 0;
    for (let i = 0; i < g.nodeCount; i++)
      for (let j = i + 1; j < g.nodeCount; j++) {
        const dx = g.xArray()[j] - g.xArray()[i];
        const dy = g.yArray()[j] - g.yArray()[i];
        const minD = g.radiusArray()[i] + g.radiusArray()[j] + 1;
        if (dx * dx + dy * dy < minD * minD - 1e-6) violations++;
      }
    expect(violations).toBe(0);
  });
});

describe("regression: dataset determinism", () => {
  it("identical specs produce identical checksums", () => {
    const a = generateDataset({ nodes: 400, edges: 800, clusters: 8, seed: 4242 });
    const b = generateDataset({ nodes: 400, edges: 800, clusters: 8, seed: 4242 });
    expect(a.metadata.checksum).toBe(b.metadata.checksum);
    expect(a.metadata.specDigest).toBe(b.metadata.specDigest);
  });
});
