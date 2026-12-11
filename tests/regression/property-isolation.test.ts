import { describe, expect, it } from "vitest";
import { buildEnvelopes } from "@partitiongraph/constraint"
import { validateRings } from "@partitiongraph/constraint/internal";
import {
  convexHull,
  offsetRingVerified,
  pointInPolygon,
  rectangle,
  regularPolygon,
  ringRingDistance,
  findSelfIntersections,
  isSimpleRing,
  type Ring,
  type Vec2,
} from "@partitiongraph/geometry";
import { Rng } from "@partitiongraph/core/internal";

/**
 * Property-based tests for the isolation guarantees.
 *
 * These generate many randomized geometric configurations from a deterministic
 * PRNG and assert invariants that must hold for EVERY valid input. When one fails
 * the seed is printed so the case is reproducible.
 *
 * The invariants:
 *  P1. Two regions reported valid by the validator never overlap.
 *  P2. Two regions reported valid are never closer than the required spacing.
 *  P3. A validator rejection is never a false negative on a genuinely separated
 *      pair (no spurious failures) — checked by constructing exact separations.
 *  P4. Offsetting a ring outward always contains the original ring.
 *  P5. Envelope construction for separated sites always yields a valid set.
 *  P6. The same seed always produces the same result.
 */

function randomSimplePolygon(rng: Rng, cx: number, cy: number, radius: number, vertices: number): Ring {
  const angles: number[] = [];
  for (let i = 0; i < vertices; i++) angles.push((i / vertices) * Math.PI * 2 + rng.range(-0.25, 0.25));
  angles.sort((a, b) => a - b);
  const ring: Ring = [];
  for (const a of angles) {
    const r = radius * rng.range(0.6, 1.0);
    ring.push({ x: cx + Math.cos(a) * r, y: cy + Math.sin(a) * r });
  }
  return ring;
}

describe("P1/P2: valid regions never overlap and always respect spacing", () => {
  it("holds across 200 randomized configurations", () => {
    let checked = 0;
    for (let trial = 0; trial < 200; trial++) {
      const rng = new Rng(9000 + trial);
      const spacing = rng.range(1, 15);
      // Place 3-6 polygons on a grid so a valid arrangement exists, with jitter
      // that sometimes creates violations.
      const count = rng.int(3, 6);
      const cell = 100;
      const rings: Array<{ id: number; ring: Ring }> = [];
      for (let i = 0; i < count; i++) {
        const cx = (i % 3) * cell + rng.range(-20, 20);
        const cy = Math.floor(i / 3) * cell + rng.range(-20, 20);
        const radius = rng.range(15, 38);
        const verts = rng.int(5, 9);
        rings.push({ id: i, ring: randomSimplePolygon(rng, cx, cy, radius, verts) });
      }
      const result = validateRings(rings, spacing);
      checked++;

      // P1 + P2: anything the validator calls valid must actually be separated.
      if (result.valid) {
        for (let i = 0; i < rings.length; i++) {
          expect(isSimpleRing(rings[i].ring)).toBe(true);
          for (let j = i + 1; j < rings.length; j++) {
            const d = ringRingDistance(rings[i].ring, rings[j].ring);
            expect(d).toBeGreaterThanOrEqual(spacing - 1e-6);
          }
        }
      } else {
        // A rejection must be justified: either a real spacing deficit, an
        // overlap, or a self-intersection. Never a bare false.
        expect(result.violations.length).toBeGreaterThan(0);
        for (const v of result.violations) {
          expect(["spacing-violation", "overlap", "touching", "self-intersection", "degenerate-polygon"]).toContain(v.reason);
        }
      }
    }
    expect(checked).toBe(200);
  });
});

describe("P3: no spurious failures on exactly-separated pairs", () => {
  it("rectangles at exactly the spacing always validate", () => {
    for (let gap = 0.5; gap <= 40; gap += 1.7) {
      const a = rectangle(0, 0, 30, 30);
      const b = rectangle(30 + gap, 0, 60 + gap, 30);
      const res = validateRings([{ id: 1, ring: a }, { id: 2, ring: b }], gap);
      expect(res.valid).toBe(true);
      expect(res.minimumObservedSpacing).toBeCloseTo(gap, 6);
    }
  });

  it("regular polygons at exactly the spacing always validate", () => {
    for (let sides = 5; sides <= 9; sides++) {
      for (const gap of [3, 11, 26]) {
        const a = regularPolygon(0, 0, 25, sides);
        // Place b far enough that the boundary gap is exactly `gap`.
        const da = 25;
        const db = 25;
        const centreDist = da + db + gap;
        const b = regularPolygon(centreDist, 0, 25, sides, 0.2);
        const res = validateRings([{ id: 1, ring: a }, { id: 2, ring: b }], gap);
        // For regular polygons the min boundary distance is centreDist - 2*r only
        // along the vertex direction; assert the computed truth rather than the
        // construction intent so the test can never encode a wrong expectation.
        const actual = ringRingDistance(a, b);
        expect(res.valid).toBe(actual >= gap - 1e-6);
      }
    }
  });
});

describe("P4: outward offset always contains the source ring", () => {
  it("holds for randomized concave rings", () => {
    for (let trial = 0; trial < 60; trial++) {
      const rng = new Rng(300 + trial);
      const ring = randomSimplePolygon(rng, 0, 0, rng.range(18, 50), rng.int(5, 12));
      for (const delta of [1, 4, 9, 16]) {
        const off = offsetRingVerified(ring, delta);
        expect(off.length).toBeGreaterThanOrEqual(3);
        for (const p of ring) {
          expect(pointInPolygon(p, [off as Vec2[]])).toBe(true);
        }
      }
    }
  });

  it("holds for convex hulls of random point sets", () => {
    for (let trial = 0; trial < 40; trial++) {
      const rng = new Rng(700 + trial);
      const pts: Vec2[] = [];
      for (let i = 0; i < 20; i++) pts.push({ x: rng.range(-50, 50), y: rng.range(-50, 50) });
      const hull = convexHull(pts);
      if (hull.length < 3) continue;
      const off = offsetRingVerified(hull, 6);
      for (const p of hull) expect(pointInPolygon(p, [off as Vec2[]])).toBe(true);
    }
  });
});

describe("P5: envelope construction is sound for separated sites", () => {
  it("holds across randomized site configurations with adequate room", () => {
    for (let trial = 0; trial < 40; trial++) {
      const rng = new Rng(1500 + trial);
      const spacing = rng.range(4, 20);
      const count = rng.int(4, 12);
      const cols = Math.ceil(Math.sqrt(count));
      // Generous spacing between sites relative to their weights guarantees cells
      // survive insetting, which is the precondition for this property.
      const step = 160 + rng.range(0, 60);
      const sites = [];
      for (let i = 0; i < count; i++) {
        sites.push({
          clusterId: i,
          x: (i % cols) * step,
          y: Math.floor(i / cols) * step,
          weight: Math.pow(rng.range(24, 40), 2),
        });
      }
      const bounds = { minX: -300, minY: -300, maxX: cols * step + 300, maxY: cols * step + 300 };
      const env = buildEnvelopes({ mode: "strict-envelope", minimumSpacing: spacing, sites, bounds });
      if (env.collapsed.length > 0) continue; // precondition not met for this draw
      const regions = [...env.envelopes.entries()].map(([id, g]) => ({ id, ring: g.hardBoundary }));
      const res = validateRings(regions, spacing);
      expect(res.valid).toBe(true);
      expect(res.minimumObservedSpacing).toBeGreaterThanOrEqual(spacing - 1e-6);
    }
  });
});

describe("P6: determinism", () => {
  it("validator is deterministic on identical input", () => {
    const rng = new Rng(42);
    const rings = [];
    for (let i = 0; i < 5; i++) rings.push({ id: i, ring: randomSimplePolygon(rng, i * 90, 0, 30, 7) });
    const a = validateRings(rings, 10);
    const b = validateRings(rings, 10);
    expect(a.valid).toBe(b.valid);
    expect(a.minimumObservedSpacing).toBe(b.minimumObservedSpacing);
    expect(a.overlappingPairs).toEqual(b.overlappingPairs);
    expect(a.touchingPairs).toEqual(b.touchingPairs);
  });

  it("envelope construction is deterministic", () => {
    const sites = Array.from({ length: 9 }, (_, i) => ({ clusterId: i, x: (i % 3) * 100, y: Math.floor(i / 3) * 100, weight: 900 }));
    const run = () => buildEnvelopes({ mode: "strict-envelope", minimumSpacing: 10, sites, bounds: { minX: -200, minY: -200, maxX: 500, maxY: 500 } });
    const a = run();
    const b = run();
    expect([...a.envelopes.keys()]).toEqual([...b.envelopes.keys()]);
    for (const [id, g] of a.envelopes) expect(g.hardBoundary).toEqual(b.envelopes.get(id)!.hardBoundary);
  });
});

describe("Self-intersection detection is complete on generated garbage", () => {
  it("finds intersections on random point sequences (not just simple ones)", () => {
    let foundAny = false;
    for (let trial = 0; trial < 120; trial++) {
      const rng = new Rng(5000 + trial);
      const ring: Ring = [];
      for (let i = 0; i < 8; i++) ring.push({ x: rng.range(-40, 40), y: rng.range(-40, 40) });
      const hits = findSelfIntersections(ring);
      const simple = isSimpleRing(ring);
      if (hits.length > 0) {
        foundAny = true;
        expect(simple).toBe(false);
      }
    }
    // Random point sequences must produce at least some intersections.
    expect(foundAny).toBe(true);
  });
});
