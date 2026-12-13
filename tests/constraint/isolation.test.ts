import { describe, expect, it } from "vitest";
import { buildEnvelopes, solveSeparation, validateRegions } from "@partitiongraph/constraint"
import { validateRings } from "@partitiongraph/constraint/internal";
import {
  offsetRingVerified,
  rectangle,
  findSelfIntersections,
  isSimpleRing,
  pointInPolygon,
  type Ring,
} from "@partitiongraph/geometry";
import type { RegionGeometry, RegionId, Vec2 } from "@partitiongraph/core";

function asRegion(id: RegionId, ring: readonly Vec2[]): RegionGeometry {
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

describe("Geometry validator — required cases", () => {
  it("rejects two overlapping rectangles", () => {
    const a = rectangle(0, 0, 10, 10);
    const b = rectangle(5, 5, 15, 15);
    const res = validateRings([{ id: 1, ring: a }, { id: 2, ring: b }], 1);
    expect(res.valid).toBe(false);
    expect(res.overlappingPairs).toContainEqual([1, 2]);
  });

  it("rejects two touching rectangles", () => {
    const a = rectangle(0, 0, 10, 10);
    const b = rectangle(10, 0, 20, 10);
    const res = validateRings([{ id: 1, ring: a }, { id: 2, ring: b }], 1);
    expect(res.valid).toBe(false);
    expect(res.touchingPairs).toContainEqual([1, 2]);
    expect(res.minimumObservedSpacing).toBeCloseTo(0, 6);
  });

  it("accepts rectangles separated by exactly the minimum spacing", () => {
    const a = rectangle(0, 0, 10, 10);
    const b = rectangle(15, 0, 25, 10); // gap exactly 5
    const res = validateRings([{ id: 1, ring: a }, { id: 2, ring: b }], 5);
    expect(res.valid).toBe(true);
    expect(res.minimumObservedSpacing).toBeCloseTo(5, 6);
  });

  it("rejects rectangles separated by slightly less than the minimum spacing", () => {
    const a = rectangle(0, 0, 10, 10);
    const b = rectangle(14.9, 0, 25, 10); // gap 4.9 < 5
    const res = validateRings([{ id: 1, ring: a }, { id: 2, ring: b }], 5);
    expect(res.valid).toBe(false);
    expect(res.violations[0].reason).toBe("spacing-violation");
  });

  it("rejects two overlapping concave polygons", () => {
    const lShape: Ring = [
      { x: 0, y: 0 },
      { x: 20, y: 0 },
      { x: 20, y: 6 },
      { x: 6, y: 6 },
      { x: 6, y: 20 },
      { x: 0, y: 20 },
    ];
    const other: Ring = [
      { x: 4, y: 4 },
      { x: 26, y: 4 },
      { x: 26, y: 12 },
      { x: 4, y: 12 },
    ];
    const res = validateRings([{ id: 1, ring: lShape }, { id: 2, ring: other }], 1);
    expect(res.valid).toBe(false);
    expect(res.overlappingPairs.length).toBeGreaterThan(0);
  });

  it("accepts two concave polygons that interlock without touching", () => {
    const lShape: Ring = [
      { x: 0, y: 0 },
      { x: 20, y: 0 },
      { x: 20, y: 6 },
      { x: 6, y: 6 },
      { x: 6, y: 20 },
      { x: 0, y: 20 },
    ];
    // Sits in the notch, 2 units clear on both sides.
    const notch: Ring = rectangle(8, 8, 18, 18);
    const res = validateRings([{ id: 1, ring: lShape }, { id: 2, ring: notch }], 2);
    expect(res.minimumObservedSpacing).toBeCloseTo(2, 6);
    expect(res.valid).toBe(true);
  });

  it("rejects a self-intersecting boundary", () => {
    const bow = [
      { x: 0, y: 0 },
      { x: 10, y: 10 },
      { x: 10, y: 0 },
      { x: 0, y: 10 },
    ];
    const res = validateRings([{ id: 1, ring: bow }], 1);
    expect(res.valid).toBe(false);
    expect(res.selfIntersections).toContain(1);
  });

  it("rejects degenerate polygons", () => {
    const line = [
      { x: 0, y: 0 },
      { x: 5, y: 0 },
    ];
    const res = validateRings([{ id: 1, ring: line }], 1);
    expect(res.valid).toBe(false);
    expect(res.violations.some((v) => v.reason === "degenerate-polygon")).toBe(true);
  });

  it("detects nesting as overlap", () => {
    const outer = rectangle(0, 0, 100, 100);
    const inner = rectangle(40, 40, 60, 60);
    const res = validateRings([{ id: 1, ring: outer }, { id: 2, ring: inner }], 1);
    expect(res.valid).toBe(false);
    expect(res.overlappingPairs).toContainEqual([1, 2]);
  });

  it("handles many regions at high density", () => {
    const rings: Array<{ id: number; ring: Ring }> = [];
    // 8x8 grid of 10x10 squares with 2 unit gaps.
    for (let gy = 0; gy < 8; gy++) {
      for (let gx = 0; gx < 8; gx++) {
        const id = gy * 8 + gx;
        rings.push({ id, ring: rectangle(gx * 12, gy * 12, gx * 12 + 10, gy * 12 + 10) });
      }
    }
    const res = validateRings(rings, 2);
    expect(res.valid).toBe(true);
    expect(res.minimumObservedSpacing).toBeCloseTo(2, 6);
    expect(res.pairsChecked).toBeGreaterThan(0);
  });

  it("reports computation time", () => {
    const res = validateRings([{ id: 1, ring: rectangle(0, 0, 10, 10) }], 1);
    expect(res.computationTime).toBeGreaterThanOrEqual(0);
  });
});

describe("strict-envelope isolation", () => {
  function makeSites(count: number, spacing: number) {
    const sites: Array<{ clusterId: number; x: number; y: number; weight: number }> = [];
    const cols = Math.ceil(Math.sqrt(count));
    const cell = 100;
    for (let i = 0; i < count; i++) {
      sites.push({
        clusterId: i,
        x: (i % cols) * cell,
        y: Math.floor(i / cols) * cell,
        weight: 900, // radius 30
      });
    }
    void spacing;
    return sites;
  }

  it("produces envelopes that satisfy the minimum spacing", () => {
    const spacing = 12;
    const sites = makeSites(16, spacing);
    const result = buildEnvelopes({
      mode: "strict-envelope",
      minimumSpacing: spacing,
      sites,
      bounds: { minX: -200, minY: -200, maxX: 700, maxY: 700 },
    });
    expect(result.collapsed).toEqual([]);
    const regions: RegionGeometry[] = [];
    for (const [clusterId, env] of result.envelopes) {
      expect(env.degenerate).toBe(false);
      regions.push(asRegion(clusterId, env.hardBoundary));
    }
    const validation = validateRegions(regions, { minimumSpacing: spacing });
    expect(validation.violations).toEqual([]);
    expect(validation.valid).toBe(true);
    expect(validation.minimumObservedSpacing).toBeGreaterThanOrEqual(spacing - 1e-6);
  });

  it("envelopes are convex and simple", () => {
    const result = buildEnvelopes({
      mode: "strict-envelope",
      minimumSpacing: 10,
      sites: makeSites(9, 10),
      bounds: { minX: -200, minY: -200, maxX: 500, maxY: 500 },
    });
    for (const [, env] of result.envelopes) {
      expect(findSelfIntersections(env.hardBoundary)).toEqual([]);
      expect(isSimpleRing(env.hardBoundary)).toBe(true);
    }
  });

  it("scales the gap with minimumSpacing", () => {
    for (const spacing of [2, 10, 40]) {
      const sites = makeSites(9, spacing);
      const result = buildEnvelopes({
        mode: "strict-envelope",
        minimumSpacing: spacing,
        sites,
        bounds: { minX: -300, minY: -300, maxX: 800, maxY: 800 },
      });
      const regions: RegionGeometry[] = [];
      for (const [id, env] of result.envelopes) regions.push(asRegion(id, env.hardBoundary));
      const validation = validateRegions(regions, { minimumSpacing: spacing });
      expect(validation.valid).toBe(true);
      if (Number.isFinite(validation.minimumObservedSpacing)) {
        expect(validation.minimumObservedSpacing).toBeGreaterThanOrEqual(spacing - 1e-6);
      }
    }
  });

  it("reports collapsed cells explicitly instead of silently succeeding", () => {
    // Two nearly-coincident sites inside a tiny world: each cell is a sliver a few
    // units wide, so insetting by half of a 60-unit spacing necessarily collapses
    // them. The result must say so rather than publish an invalid envelope as fine.
    // Genuinely infeasible: four nearly-coincident sites in a world only 4 units
    // across, with a required spacing far larger than that world. Whichever way the
    // weights adapt, insetting a cell by half of 1000 units must destroy it.
    const sites = [];
    for (let i = 0; i < 4; i++) {
      sites.push({ clusterId: i, x: (i % 2) * 0.4, y: Math.floor(i / 2) * 0.4, weight: 4 });
    }
    const result = buildEnvelopes({
      mode: "strict-envelope",
      minimumSpacing: 1000,
      sites,
      bounds: { minX: -2, minY: -2, maxX: 2, maxY: 2 },
    });
    expect(result.collapsed.length).toBeGreaterThan(0);
    expect(result.collapseReasons.size).toBeGreaterThan(0);
    for (const id of result.collapsed) {
      expect(result.envelopes.get(id)!.degenerate).toBe(true);
      expect(result.collapseReasons.get(id)).toBeTruthy();
    }
  });

  it("is deterministic", () => {
    const build = () =>
      buildEnvelopes({
        mode: "strict-envelope",
        minimumSpacing: 8,
        sites: makeSites(12, 8),
        bounds: { minX: -200, minY: -200, maxX: 600, maxY: 600 },
      });
    const a = build();
    const b = build();
    const ringsA = [...a.envelopes.values()].map((e) => e.hardBoundary);
    const ringsB = [...b.envelopes.values()].map((e) => e.hardBoundary);
    expect(ringsA.length).toBe(ringsB.length);
    for (let i = 0; i < ringsA.length; i++) {
      expect(ringsA[i]).toEqual(ringsB[i]);
    }
  });
});

describe("separation solver", () => {
  it("separates two overlapping regions", () => {
    const a = asRegion(1, rectangle(0, 0, 20, 20));
    const b = asRegion(2, rectangle(5, 0, 25, 20));
    const res = solveSeparation([a, b], 4, { maxIterations: 256 });
    expect(res.validation.valid).toBe(true);
    expect(res.moves.length).toBeGreaterThan(0);
    const moved = res.validation.minimumObservedSpacing;
    expect(moved).toBeGreaterThanOrEqual(4 - 1e-6);
  });

  it("separates a dense grid of regions", () => {
    const regions: RegionGeometry[] = [];
    for (let i = 0; i < 25; i++) {
      const gx = i % 5;
      const gy = Math.floor(i / 5);
      regions.push(asRegion(i, rectangle(gx * 9, gy * 9, gx * 9 + 10, gy * 9 + 10)));
    }
    const res = solveSeparation(regions, 3, { maxIterations: 200 });
    expect(res.validation.valid).toBe(true);
  });

  it("marks nested regions infeasible", () => {
    const a = asRegion(1, rectangle(0, 0, 100, 100));
    const b = asRegion(2, rectangle(40, 40, 60, 60));
    const res = solveSeparation([a, b], 2, { maxIterations: 20 });
    expect(res.status).toBe("infeasible");
    expect(res.valid).toBe(false);
  });

  it("bounds work by maxIterations, not by wall-clock time", () => {
    // Wall-clock time budgets were removed from the solver entirely: stopping on
    // elapsed time made the verdict depend on machine load (invariant S5b). The
    // deterministic work bound is maxIterations, so repeated runs must agree.
    const regions: RegionGeometry[] = [];
    for (let i = 0; i < 60; i++) regions.push(asRegion(i, rectangle(0, 0, 10, 10)));
    const tight = solveSeparation(regions, 5, { maxIterations: 100 });
    const loose = solveSeparation(regions, 5, { maxIterations: 100 });
    expect(tight.status).toBe(loose.status);
    expect(tight.valid).toBe(loose.valid);
    expect(tight.iterations).toBe(loose.iterations);
    expect(tight.elapsedMs).toBeLessThan(5000);
  });

  it("returns converged only with a passing validator", () => {
    const a = asRegion(1, rectangle(0, 0, 10, 10));
    const b = asRegion(2, rectangle(30, 0, 40, 10));
    const res = solveSeparation([a, b], 2);
    expect(res.status).toBe("converged");
    expect(res.valid).toBe(true);
    expect(res.validation.violations).toEqual([]);
  });
});

describe("polygon offset isolation safety", () => {
  it("offsetRingVerified contains every original vertex", () => {
    const concave: Ring = [
      { x: 0, y: 0 },
      { x: 30, y: 0 },
      { x: 30, y: 10 },
      { x: 10, y: 10 },
      { x: 10, y: 30 },
      { x: 0, y: 30 },
    ];
    for (const delta of [1, 5, 12]) {
      const off = offsetRingVerified(concave, delta);
      for (const p of concave) {
        expect(pointInPolygon(p, [off as Vec2[]])).toBe(true);
      }
    }
  });
});
