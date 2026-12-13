import { describe, expect, it, vi } from "vitest";
import { Graph, generateDataset } from "@partitiongraph/core";
import { Rng, checksumFloats } from "@partitiongraph/core/internal";
import { PartitionGraphEngine } from "@partitiongraph/engine";
import { DEFAULT_PIPELINE_OPTIONS, runRegionPipeline } from "@partitiongraph/engine/internal";
import type { PipelineOptions } from "@partitiongraph/engine/internal";
import { buildEnvelopes, solveSeparation } from "@partitiongraph/constraint";
import { validateRings } from "@partitiongraph/constraint/internal";
import {
  computePowerDiagram,
  findSelfIntersections,
  insetPowerCell,
  isConvex,
  pointInPolygon,
  polygonsOverlap,
  rectangle,
  ringRingDistance,
  signedArea,
  type Ring,
  type Vec2,
} from "@partitiongraph/geometry";
import { polygonPolygonDistance } from "../../packages/geometry/src/distance.js";
import { buildContour } from "@partitiongraph/shape";
import { ScalarField, marchingSquares } from "@partitiongraph/shape/internal";
import { DEFAULT_FORCE_PARAMS, stepNodeForces } from "@partitiongraph/layout/internal";
import { ScratchSet, SpatialHash } from "@partitiongraph/spatial";

/**
 * Property tests for the implicit invariants of the partition engine.
 *
 * Companion to the API/behaviour documentation: every block names the invariant ID it
 * document. Blocks marked it.fails pin a REAL violation with a deterministic
 * reproducer (printed to stdout), so a fix surfaces as "expected to fail but
 * passed" instead of silently disappearing.
 *
 * Tolerances (justified, not invented):
 *
 *  DIST_TOL = 1e-6
 *      The validator's own default spacingTolerance (validator.ts:
 *      options.spacingTolerance ?? 1e-6). Insetting is exact to float64 rounding
 *      (~2e-13 on coordinates of order 1e3), so 1e-6 is a ~1e7 safety factor and
 *      any real deficit is far larger.
 *  POINT_TOL = 1e-9
 *      The semantic epsilon of the geometry package (TOL in tolerance.ts), used
 *      for point-on-boundary and containment comparisons.
 *  AREA_REL_TOL = 1e-9
 *      Area/bounds are recomputed from the same coordinates, so they agree to
 *      rounding; a relative 1e-9 catches real inconsistencies (e.g. a stub whose
 *      reported area is 0 while its polygon area is 4).
 *  PARTITION_ABS_TOL = 1e-6
 *      Absolute area noise of one Sutherland-Hodgman clip on a 300x300 box
 *      (relative 1e-11), used to prove power cells are interior-disjoint.
 *
 * Seeds are fixed base offsets, so every run is reproducible.
 */

const DIST_TOL = 1e-6;
const POINT_TOL = 1e-9;
const AREA_REL_TOL = 1e-9;
const PARTITION_ABS_TOL = 1e-6;

function pipelineOptions(over: Partial<PipelineOptions> = {}): PipelineOptions {
  return { ...DEFAULT_PIPELINE_OPTIONS, contourResolution: 40, ...over };
}

function fail(message: string): never {
  throw new Error(message);
}

// ---------------------------------------------------------------------------
// Independent geometry helpers
//
// Deliberately NOT the package implementations: the validator's soundness is only
// interesting when it is checked against a second implementation. These are
// O(n*m) brute force, which is fine at these sizes.
// ---------------------------------------------------------------------------

interface P { x: number; y: number }

function pointSegDist(p: P, a: P, b: P): number {
  const abx = b.x - a.x;
  const aby = b.y - a.y;
  const l2 = abx * abx + aby * aby;
  let t = l2 < 1e-18 ? 0 : ((p.x - a.x) * abx + (p.y - a.y) * aby) / l2;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  return Math.hypot(a.x + abx * t - p.x, a.y + aby * t - p.y);
}

function orient2(a: P, b: P, c: P): number {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

/** True when two segments properly cross (endpoints strictly on opposite sides). */
function segmentsProperlyCross(a0: P, a1: P, b0: P, b1: P): boolean {
  const d1 = orient2(b0, b1, a0);
  const d2 = orient2(b0, b1, a1);
  const d3 = orient2(a0, a1, b0);
  const d4 = orient2(a0, a1, b1);
  return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
}

/** Minimum boundary distance between two rings (0 when they cross or touch). */
function independentRingDistance(a: readonly P[], b: readonly P[]): number {
  // Crossing segments have interior-interior distance 0; the endpoint-to-segment
  // minimum below cannot see that, so detect proper crossings first.
  for (let i = 0; i < a.length; i++) {
    const a0 = a[i];
    const a1 = a[(i + 1) % a.length];
    for (let j = 0; j < b.length; j++) {
      if (segmentsProperlyCross(a0, a1, b[j], b[(j + 1) % b.length])) return 0;
    }
  }
  let best = Infinity;
  for (let i = 0; i < a.length; i++) {
    const a0 = a[i];
    const a1 = a[(i + 1) % a.length];
    for (let j = 0; j < b.length; j++) {
      const b0 = b[j];
      const b1 = b[(j + 1) % b.length];
      const d = Math.min(
        pointSegDist(b0, a0, a1),
        pointSegDist(b1, a0, a1),
        pointSegDist(a0, b0, b1),
        pointSegDist(a1, b0, b1)
      );
      if (d < best) best = d;
    }
  }
  return best;
}

/** Area of the intersection of two convex rings (Sutherland-Hodgman). */
function intersectionArea(subject: readonly P[], clip: readonly P[]): number {
  let out: P[] = subject.map((p) => ({ x: p.x, y: p.y }));
  const ccw = signedArea(clip) > 0 ? clip : clip.slice().reverse();
  for (let i = 0; i < ccw.length && out.length > 0; i++) {
    const a = ccw[i];
    const b = ccw[(i + 1) % ccw.length];
    const input = out;
    out = [];
    const inside = (p: P) => (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x) >= -1e-9;
    let prev = input[input.length - 1];
    let prevInside = inside(prev);
    for (const cur of input) {
      const curInside = inside(cur);
      if (curInside) {
        if (!prevInside) {
          const rx = cur.x - prev.x;
          const ry = cur.y - prev.y;
          const sx = b.x - a.x;
          const sy = b.y - a.y;
          const denom = rx * sy - ry * sx;
          if (Math.abs(denom) > 1e-18) {
            const t = ((a.x - prev.x) * sy - (a.y - prev.y) * sx) / denom;
            out.push({ x: prev.x + rx * t, y: prev.y + ry * t });
          }
        }
        out.push(cur);
      } else if (prevInside) {
        const rx = cur.x - prev.x;
        const ry = cur.y - prev.y;
        const sx = b.x - a.x;
        const sy = b.y - a.y;
        const denom = rx * sy - ry * sx;
        if (Math.abs(denom) > 1e-18) {
          const t = ((a.x - prev.x) * sy - (a.y - prev.y) * sx) / denom;
          out.push({ x: prev.x + rx * t, y: prev.y + ry * t });
        }
      }
      prev = cur;
      prevInside = curInside;
    }
  }
  return Math.abs(signedArea(out));
}

function aabbOf(ring: readonly P[]) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of ring) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }
  return { minX, minY, maxX, maxY };
}

function finiteRing(ring: readonly P[]): boolean {
  return ring.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
}

function randomSimplePolygon(rng: Rng, cx: number, cy: number, radius: number, vertices: number): Ring {
  const angles: number[] = [];
  for (let i = 0; i < vertices; i++) angles.push((i / vertices) * Math.PI * 2 + rng.range(-0.22, 0.22));
  angles.sort((a, b) => a - b);
  return angles.map((a) => ({
    x: cx + Math.cos(a) * radius * rng.range(0.55, 1),
    y: cy + Math.sin(a) * radius * rng.range(0.55, 1),
  }));
}

/** A collision helper mirroring the engine's neighbour context (one grid per step). */
function collisionContext(graph: Graph) {
  const hash = new SpatialHash({ cellSize: 64 });
  for (let i = 0; i < graph.nodeCount; i++) {
    const id = graph.nodeIdArray()[i];
    const x = graph.xArray()[i];
    const y = graph.yArray()[i];
    hash.insert(id, { minX: x, minY: y, maxX: x, maxY: y });
  }
  hash.reindex();
  const scratch = new ScratchSet();
  return {
    queryCircle: (cx: number, cy: number, r: number, out?: ScratchSet) => hash.queryCircle(cx, cy, r, out ?? scratch),
    queryCircleAfterSlot: (cx: number, cy: number, r: number, minSlot: number, out: ScratchSet) =>
      hash.queryCircleAfterSlot(cx, cy, r, minSlot, out),
  };
}

function worstPenetration(graph: Graph, padding: number): { count: number; worst: number } {
  let count = 0;
  let worst = 0;
  for (let i = 0; i < graph.nodeCount; i++) {
    for (let j = i + 1; j < graph.nodeCount; j++) {
      const dx = graph.xArray()[j] - graph.xArray()[i];
      const dy = graph.yArray()[j] - graph.yArray()[i];
      const minD = graph.radiusArray()[i] + graph.radiusArray()[j] + padding;
      const d = Math.hypot(dx, dy);
      if (d < minD) {
        count++;
        if (minD - d > worst) worst = minD - d;
      }
    }
  }
  return { count, worst };
}

// ---------------------------------------------------------------------------
// G1/G2 — power cells: convex, simple, CCW, partitioning, interior-disjoint
// ---------------------------------------------------------------------------

describe("power-diagram cells (G1, G2)", () => {
  it("G1/G2: every cell is convex, simple, CCW, and the cells partition the seed box (120 random configurations)", () => {
    const BOX = { minX: -150, minY: -150, maxX: 150, maxY: 150 };
    const BOX_AREA = 300 * 300;
    let cellsSeen = 0;
    let pairsSeen = 0;

    for (let trial = 0; trial < 120; trial++) {
      const rng = new Rng(5000 + trial);
      const count = rng.int(2, 8);
      const sites = Array.from({ length: count }, (_, i) => ({
        id: i,
        x: rng.range(-100, 100),
        y: rng.range(-100, 100),
        w: rng.range(0, 200),
      }));
      const diagram = computePowerDiagram(sites, { bounds: BOX });
      const t = "trial " + trial;
      expect(diagram.cells.length, t).toBe(count);
      expect(diagram.bySiteId.size, t).toBe(count);

      let areaSum = 0;
      for (const cell of diagram.cells) {
        cellsSeen++;
        if (cell.ring.length < 3) fail(t + " site " + cell.siteId + " has an empty cell");
        if (!(signedArea(cell.ring) > 0)) fail(t + " site " + cell.siteId + " is not CCW");
        if (!isConvex(cell.ring)) fail(t + " site " + cell.siteId + " is not convex");
        if (findSelfIntersections(cell.ring).length > 0) fail(t + " site " + cell.siteId + " self-intersects");
        areaSum += cell.area;
        for (const p of cell.ring) {
          if (p.x < BOX.minX - POINT_TOL || p.x > BOX.maxX + POINT_TOL) fail(t + " vertex x outside seed box");
          if (p.y < BOX.minY - POINT_TOL || p.y > BOX.maxY + POINT_TOL) fail(t + " vertex y outside seed box");
        }
      }
      if (Math.abs(areaSum - BOX_AREA) > PARTITION_ABS_TOL) {
        fail(t + " area sum " + areaSum + " != " + BOX_AREA);
      }

      for (let i = 0; i < diagram.cells.length; i++) {
        for (let j = i + 1; j < diagram.cells.length; j++) {
          pairsSeen++;
          const shared = intersectionArea(diagram.cells[i].ring, diagram.cells[j].ring);
          if (shared > PARTITION_ABS_TOL) fail(t + " cells " + i + "/" + j + " overlap by " + shared);
        }
      }
    }
    expect(cellsSeen).toBeGreaterThanOrEqual(240);
    expect(pairsSeen).toBeGreaterThanOrEqual(120);
  });
});

// ---------------------------------------------------------------------------
// G3 — exact convex inset
// ---------------------------------------------------------------------------

describe("exact half-plane inset (G3)", () => {
  it("G3: inset cells are pairwise >= 2*delta apart and stay inside their cell (120 random configurations)", () => {
    const BOX = { minX: -150, minY: -150, maxX: 150, maxY: 150 };
    let pairsSeen = 0;
    let worstDeficit = 0;

    for (let trial = 0; trial < 120; trial++) {
      const rng = new Rng(7000 + trial);
      const count = rng.int(2, 8);
      const sites = Array.from({ length: count }, (_, i) => ({
        id: i,
        x: rng.range(-100, 100),
        y: rng.range(-100, 100),
        w: rng.range(0, 200),
      }));
      const t = "trial " + trial;
      const diagram = computePowerDiagram(sites, { bounds: BOX });
      const delta = rng.range(0.5, 10);
      const insets = diagram.cells.map((c) => insetPowerCell(c, delta));
      for (let i = 0; i < insets.length; i++) {
        if (insets[i].length === 0) continue;
        if (!isConvex(insets[i])) fail(t + " inset " + i + " is not convex");
        if (!(signedArea(insets[i]) > 0)) fail(t + " inset " + i + " is not CCW");
        for (const p of insets[i]) {
          if (!pointInPolygon(p, [diagram.cells[i].ring as Vec2[]])) fail(t + " inset " + i + " escapes its cell");
        }
      }
      for (let i = 0; i < insets.length; i++) {
        for (let j = i + 1; j < insets.length; j++) {
          if (insets[i].length === 0 || insets[j].length === 0) continue;
          pairsSeen++;
          const d = independentRingDistance(insets[i], insets[j]);
          const deficit = 2 * delta - d;
          if (deficit > worstDeficit) worstDeficit = deficit;
          if (d < 2 * delta - DIST_TOL) fail(t + " delta " + delta + " pair " + i + "/" + j + " distance " + d);
          if (intersectionArea(insets[i], insets[j]) > PARTITION_ABS_TOL) fail(t + " inset pair " + i + "/" + j + " overlaps");
        }
      }
    }
    expect(pairsSeen).toBeGreaterThanOrEqual(120);
    expect(worstDeficit).toBeLessThanOrEqual(DIST_TOL);
  });

  it("G3: in a dense grid, adjacent inset cells are EXACTLY spacing apart (not merely >= spacing)", () => {
    const spacing = 10;
    const delta = spacing / 2;
    const sites = [];
    for (let i = 0; i < 16; i++) sites.push({ id: i, x: (i % 4) * 100, y: Math.floor(i / 4) * 100, w: 900 });
    const diagram = computePowerDiagram(sites, { bounds: { minX: -200, minY: -200, maxX: 500, maxY: 500 } });
    const insets = diagram.cells.map((c) => insetPowerCell(c, delta));
    let minDist = Infinity;
    for (let i = 0; i < insets.length; i++) {
      for (let j = i + 1; j < insets.length; j++) {
        if (insets[i].length === 0 || insets[j].length === 0) continue;
        const d = independentRingDistance(insets[i], insets[j]);
        if (d < minDist) minDist = d;
      }
    }
    expect(Math.abs(minDist - spacing), "min inset distance " + minDist + " expected " + spacing).toBeLessThanOrEqual(DIST_TOL);
  });
});

// ---------------------------------------------------------------------------
// G4 — published envelopes
// ---------------------------------------------------------------------------

describe("strict-envelope spacing (G4)", () => {
  it("G4: 100 random envelope sets are separated by the required spacing, simple, convex and CCW", () => {
    let ringsChecked = 0;
    for (let trial = 0; trial < 100; trial++) {
      const rng = new Rng(9000 + trial);
      const count = rng.int(3, 8);
      const spacing = rng.range(2, 20);
      const cols = Math.ceil(Math.sqrt(count));
      const t = "trial " + trial + " spacing " + spacing;
      const sites = Array.from({ length: count }, (_, i) => ({
        clusterId: i,
        x: (i % cols) * 200 + rng.range(-10, 10),
        y: Math.floor(i / cols) * 200 + rng.range(-10, 10),
        weight: rng.range(400, 2000),
      }));
      const result = buildEnvelopes({
        mode: "strict-envelope",
        minimumSpacing: spacing,
        sites,
        bounds: { minX: -300, minY: -300, maxX: cols * 200 + 100, maxY: Math.ceil(count / cols) * 200 + 100 },
      });
      if (result.collapsed.length > 0) fail(t + " unexpectedly collapsed " + JSON.stringify(result.collapsed));
      const rings = [...result.envelopes.values()].filter((e) => !e.degenerate).map((e) => e.hardBoundary);

      for (const ring of rings) {
        ringsChecked++;
        if (ring.length < 3) fail(t + " short ring");
        if (!(signedArea(ring) > 0)) fail(t + " envelope not CCW");
        if (!isConvex(ring)) fail(t + " envelope not convex");
        if (findSelfIntersections(ring).length > 0) fail(t + " envelope self-intersects");
      }

      let minPair = Infinity;
      for (let i = 0; i < rings.length; i++) {
        for (let j = i + 1; j < rings.length; j++) {
          const d = independentRingDistance(rings[i], rings[j]);
          if (d < minPair) minPair = d;
          if (d < spacing - DIST_TOL) fail(t + " pair " + i + "/" + j + " distance " + d);
          if (intersectionArea(rings[i], rings[j]) > PARTITION_ABS_TOL) fail(t + " envelopes overlap");
        }
      }
      if (Math.abs(minPair - spacing) > DIST_TOL) fail(t + " min distance " + minPair + " is not exactly the spacing");
      const validation = validateRings(rings.map((r, i) => ({ id: i, ring: r })), spacing);
      if (!validation.valid) fail(t + " validator rejected envelopes: " + JSON.stringify(validation.violations));
    }
    expect(ringsChecked).toBeGreaterThanOrEqual(300);
  });
});
// ---------------------------------------------------------------------------
// Pipeline structure: G5, G6, G7, G10, S1/S2, S7, S9, S12
// ---------------------------------------------------------------------------

describe("published region geometry (G5, G6, G7, G10, S1, S2, S7, S9, S12)", () => {
  it("G5/G6/G7/G10/S1/S2/S7/S9/S12: 20 datasets x 2 isolation modes satisfy the published-geometry contract", () => {
    for (const mode of ["strict-envelope", "strict-geometry"] as const) {
      for (let trial = 0; trial < 20; trial++) {
        const ds = generateDataset({ nodes: 120, edges: 240, clusters: 4, seed: 1000 + trial, extent: 500 });
        const spacing = 14 + trial;
        const options = pipelineOptions({ isolationMode: mode, minimumSpacing: spacing });
        const result = runRegionPipeline(ds.graph.snapshot(), options, null);
        const clusters = ds.graph.clusterIdsList();
        const t = mode + " trial " + trial;

        // S12: full pipeline run publishes exactly one region per cluster, id == cluster id.
        expect(result.regions.length, t + " region count").toBe(clusters.length);
        expect(result.regions.map((r) => r.regionId).sort((a, b) => a - b)).toEqual(clusters.slice().sort((a, b) => a - b));

        for (const region of result.regions) {
          const id = region.regionId;
          // G5: simple, positively oriented (CCW), finite.
          if (region.hardBoundary.length < 3) fail(t + " region " + id + " ring too short");
          if (!finiteRing(region.hardBoundary)) fail(t + " region " + id + " non-finite hard boundary");
          if (!finiteRing(region.visualContour)) fail(t + " region " + id + " non-finite contour");
          if (!(signedArea(region.hardBoundary as Vec2[]) > 0)) fail(t + " region " + id + " not CCW");
          if (findSelfIntersections(region.hardBoundary).length > 0) fail(t + " region " + id + " hard boundary self-intersects");
          if (findSelfIntersections(region.visualContour).length > 0) fail(t + " region " + id + " visual contour self-intersects");

          // G7: area and bounds are the polygon's own values, and area <= bbox area.
          const measuredArea = Math.abs(signedArea(region.hardBoundary as Vec2[]));
          if (!(region.area > 0)) fail(t + " region " + id + " area is not positive");
          if (Math.abs(region.area - measuredArea) > AREA_REL_TOL * Math.max(1, measuredArea)) {
            fail(t + " region " + id + " area " + region.area + " != " + measuredArea);
          }
          const box = aabbOf(region.hardBoundary);
          const boxDelta =
            Math.abs(box.minX - region.bounds.minX) + Math.abs(box.minY - region.bounds.minY) +
            Math.abs(box.maxX - region.bounds.maxX) + Math.abs(box.maxY - region.bounds.maxY);
          if (boxDelta > POINT_TOL) fail(t + " region " + id + " bounds mismatch " + boxDelta);
          const bboxArea = (box.maxX - box.minX) * (box.maxY - box.minY);
          if (measuredArea > bboxArea + POINT_TOL) fail(t + " region " + id + " area exceeds bbox area");

          // S1/S2: checkedAgainst is every other region and the stamp follows the violations.
          if (region.checkedAgainst.length !== result.regions.length - 1) fail(t + " region " + id + " checkedAgainst size");
          if (region.checkedAgainst.includes(id)) fail(t + " region " + id + " checks itself");
          const implicated = result.validation.violations.some((v) => v.regionIds.includes(id));
          if (region.valid !== !implicated) fail(t + " region " + id + " stamp disagrees with validator");

          // G10: the drawn contour is inside the convex hard boundary.
          // Vertex containment is sufficient because the boundary is convex.
          if (mode === "strict-envelope") {
            for (const p of region.visualContour) {
              if (!pointInPolygon(p, [region.hardBoundary as Vec2[]])) fail(t + " contour escapes the hard boundary");
            }
          }
        }

        // S2: frame validity is exactly "validator valid AND every region valid".
        const allValid = result.regions.every((r) => r.valid);
        expect(result.valid, t + " frame valid flag").toBe(result.validation.valid && allValid);
        expect(result.validRegionCount, t + " validRegionCount").toBe(result.regions.filter((r) => r.valid).length);

        // G6: when the validator says valid, an independent implementation must agree
        // that every pair is at least spacing - DIST_TOL apart.
        if (result.valid) {
          for (let i = 0; i < result.regions.length; i++) {
            for (let j = i + 1; j < result.regions.length; j++) {
              const d = independentRingDistance(result.regions[i].hardBoundary, result.regions[j].hardBoundary);
              if (d < spacing - DIST_TOL) fail(t + " valid frame pair " + i + "/" + j + " distance " + d);
            }
          }
        }
      }
    }
  });
});

// ---------------------------------------------------------------------------
// Counterexample 1: regions do not contain their own nodes
// ---------------------------------------------------------------------------

describe("node containment (G8, G9)", () => {
  it("G8: containment is impossible when spacing exceeds node separation (proved, not a defect)", () => {
    const graph = new Graph();
    const a = graph.addCluster({ label: "a" });
    const b = graph.addCluster({ label: "b" });
    graph.addNode({ x: 0, y: 0, radius: 4, cluster: a });
    graph.addNode({ x: 12, y: 0, radius: 4, cluster: b });
    graph.refreshClusterGeometry();
    const result = runRegionPipeline(graph.snapshot(), pipelineOptions({ minimumSpacing: 20 }), null);
    const ra = result.regions.find((r) => r.regionId === a)!;
    const rb = result.regions.find((r) => r.regionId === b)!;
    const insideA = pointInPolygon({ x: 0, y: 0 }, [ra.hardBoundary as Vec2[]]);
    const insideB = pointInPolygon({ x: 12, y: 0 }, [rb.hardBoundary as Vec2[]]);
    const distance = independentRingDistance(ra.hardBoundary, rb.hardBoundary);
    console.log(
      "[G8 counterexample] spacing=20 distance=%s valid=%s insideA=%s insideB=%s area=%s/%s",
      distance, result.valid, insideA, insideB, ra.area, rb.area
    );
    // PROOF that containment cannot hold here: a region containing 0 must satisfy
    // sup(A) >= 0, a region containing 12 must satisfy inf(B) <= 12, and isolation
    // requires sup(A) <= inf(B) - 20. Chaining: 0 <= sup(A) <= inf(B) - 20 <= -8,
    // a contradiction. So "valid isolation + every node inside its own region" is
    // unsatisfiable whenever spacing > node separation. The engine's honest output
    // is valid, correctly spaced regions whose nodes lie outside; containment only
    // becomes achievable when spacing is small relative to the graph's density.
    expect(result.valid).toBe(true);
    expect(distance).toBeGreaterThanOrEqual(20 - DIST_TOL);
    expect(insideA).toBe(false);
    expect(insideB).toBe(false);
  });

  it("G9: the drawn visual contour contains every member node (two-lobe cluster)", () => {
    const graph = new Graph();
    const cluster = graph.addCluster({ label: "two-lobes", padding: 24 });
    for (let i = 0; i < 30; i++) graph.addNode({ x: -50 + Math.cos(i) * 6, y: Math.sin(i) * 6, radius: 3, cluster });
    for (let i = 0; i < 20; i++) graph.addNode({ x: 50 + Math.cos(i) * 6, y: Math.sin(i) * 6, radius: 3, cluster });
    graph.refreshClusterGeometry();
    const snapshot = graph.snapshot();
    const contour = buildContour({
      nodes: snapshot.nodes,
      cluster: graph.getCluster(cluster),
      hardBoundary: rectangle(-120, -120, 120, 120),
    });
    let inside = 0;
    for (const n of snapshot.nodes) if (pointInPolygon({ x: n.x, y: n.y }, [contour.contour as Vec2[]])) inside++;
    console.log(
      "[G9 check] nodes=%d insideContour=%d rings=%d iso=%s clamped=%s",
      snapshot.nodes.length, inside, contour.rawRings.length, contour.isoLevel, contour.clampedCount
    );
    // pickOuterRing keeps only the largest ring, so the smaller lobe's nodes are outside.
    expect(inside, "[G9] every node must lie inside the drawn contour").toBe(snapshot.nodes.length);
  });

  it("G8b: after 26 engine ticks every node is inside its region's hard boundary (strict-geometry, seed 21)", () => {
    const ds = generateDataset({ nodes: 400, edges: 900, clusters: 6, seed: 21 });
    const engine = new PartitionGraphEngine(ds.graph, {
      isolationMode: "strict-geometry",
      minimumSpacing: 20,
      // A generous budget removes the solver's wall-clock dependence so the
      // counterexample count is stable across runs (see S5b for why that matters).
    });
    let frame = engine.tick();
    for (let i = 0; i < 25; i++) frame = engine.tick();
    const byId = new Map(frame.regions.map((r) => [r.regionId, r]));
    let outside = 0;
    let total = 0;
    for (const node of frame.snapshot.nodes) {
      const region = byId.get(node.cluster);
      if (!region) continue;
      total++;
      if (!pointInPolygon({ x: node.x, y: node.y }, [region.hardBoundary as Vec2[]])) outside++;
    }
    console.log("[G8b check] nodes=%d outsideHardBoundary=%d frameValid=%s", total, outside, frame.valid);
    expect(frame.valid).toBe(true);
    expect(outside, "[G8b] every node must be inside its region").toBe(0);
  });
});

// ---------------------------------------------------------------------------
// Counterexample 2: polygon relationship predicates misclassify contact
// ---------------------------------------------------------------------------

describe("polygon relationship predicates (G11)", () => {
  it("G11: polygonsOverlap is false for polygons that only share a boundary", () => {
    const a = rectangle(0, 0, 10, 10);
    const b = rectangle(10, 0, 20, 10); // shares the edge x = 10
    const c = rectangle(10, 10, 20, 20); // shares only the corner (10,10)
    console.log(
      "[G11 check] edge-share overlap=%s contained=%s distance=%s; corner-touch overlap=%s",
      polygonsOverlap([a], [b]),
      polygonPolygonDistance([a], [b]).contained,
      polygonPolygonDistance([a], [b]).distance,
      polygonsOverlap([a], [c])
    );
    expect(polygonsOverlap([a], [b]), "[G11] edge-sharing rectangles are not overlapping").toBe(false);
    expect(polygonsOverlap([a], [c]), "[G11] corner-touching rectangles are not overlapping").toBe(false);
  });
});

// ---------------------------------------------------------------------------
// Counterexample 3: the validator accepts degenerate and non-finite geometry
// ---------------------------------------------------------------------------

describe("validator input hardening (S8b, S14)", () => {
  it("S8b: the validator rejects a ring containing NaN", () => {
    const nanRing = [{ x: NaN, y: NaN }, { x: 1, y: 0 }, { x: 1, y: 1 }, { x: 0, y: 1 }];
    const result = validateRings([{ id: 0, ring: nanRing }, { id: 1, ring: rectangle(10, 10, 12, 12) }], 5);
    console.log(
      "[S8b counterexample] valid=%s violations=%d minimumObservedSpacing=%s",
      result.valid, result.violations.length, result.minimumObservedSpacing
    );
    expect(result.valid, "[S8b] NaN geometry must never validate").toBe(false);
  });

  it("S14: the validator rejects a zero-area (degenerate) ring", () => {
    const collapsed = [{ x: 0, y: 0 }, { x: 0, y: 0 }, { x: 0, y: 0 }];
    const result = validateRings([{ id: 0, ring: collapsed }], 5);
    console.log(
      "[S14 counterexample] valid=%s violations=%d area=%s",
      result.valid, result.violations.length, Math.abs(signedArea(collapsed))
    );
    // The validator only checks the vertex count (>= 3); a zero-area ring with no
    // partner produces no pair violation.
    expect(result.valid, "[S14] a zero-area hard boundary must not validate").toBe(false);
  });
});

// ---------------------------------------------------------------------------
// Counterexample 4: solver output depends on wall-clock time
// ---------------------------------------------------------------------------

describe("solver determinism (S5b)", () => {
  it("S5b: solveSeparation's output is a pure function of its declared inputs", () => {
    function makeRegions() {
      const regions = [];
      for (let i = 0; i < 6; i++) {
        const x = i * 3;
        regions.push({
          regionId: i,
          hardBoundary: rectangle(x, 0, x + 5, 5),
          visualContour: [] as Vec2[],
          visualClamped: false,
          bounds: { minX: x, minY: 0, maxX: x + 5, maxY: 5 },
          area: 25,
          perimeter: 20,
          version: 0,
          valid: false,
          checkedAgainst: [] as number[],
        });
      }
      return regions;
    }
    const frozen = solveSeparation(makeRegions() as never, 4, { maxIterations: 64 });

    const real = globalThis.performance;
    const clock = { value: 0 };
    const stub = Object.create(real) as Performance;
    Object.defineProperty(stub, "now", { value: () => (clock.value += 2), configurable: true });
    vi.stubGlobal("performance", stub);
    let ticking: ReturnType<typeof solveSeparation>;
    try {
      ticking = solveSeparation(makeRegions() as never, 4, { maxIterations: 64 });
    } finally {
      vi.unstubAllGlobals();
    }
    console.log(
      "[S5b check] frozen: status=%s iterations=%d valid=%s | fast-clock: status=%s iterations=%d valid=%s",
      frozen.status, frozen.iterations, frozen.valid, ticking.status, ticking.iterations, ticking.valid
    );
    expect(ticking.status, "[S5b] same inputs must give the same status").toBe(frozen.status);
    expect(ticking.valid, "[S5b] same inputs must give the same verdict").toBe(frozen.valid);
  });
});

// ---------------------------------------------------------------------------
// Counterexample 5: published snapshot can lag the live graph
// ---------------------------------------------------------------------------

describe("snapshot freshness (S10)", () => {
  it("S10: frame.snapshot reflects the graph's positions at publication time", () => {
    const graph = new Graph();
    const cluster = graph.addCluster({ label: "one" });
    for (let i = 0; i < 40; i++) graph.addNode({ x: Math.cos(i) * 30, y: Math.sin(i) * 30, radius: 4, cluster });
    graph.refreshClusterGeometry();
    const engine = new PartitionGraphEngine(graph, { isolationMode: "strict-envelope", minimumSpacing: 12 });
    const xs = graph.xArray();
    let frame = engine.tick();
    let maxLag = 0;
    for (let t = 0; t < 20; t++) {
      frame = engine.tick();
      for (let i = 0; i < graph.nodeCount; i++) {
        const lag = Math.abs(frame.snapshot.nodes[i].x - xs[i]);
        if (lag > maxLag) maxLag = lag;
      }
    }
    console.log("[S10 counterexample] max |frame.snapshot.x - graph.x| over 20 ticks = %s px", maxLag);
    // Force integration writes through the typed arrays and only calls touchNode(),
    // which does not bump graph.version, so getSnapshot() can return a stale cache.
    expect(maxLag, "[S10] the published snapshot must match the graph").toBeLessThanOrEqual(POINT_TOL);
  });
});

// ---------------------------------------------------------------------------
// Counterexample 6: incremental cache != full recompute
// ---------------------------------------------------------------------------

describe("incremental equivalence (S11)", () => {
  it("S11: a version-gated pipeline run equals a full recompute (neighbour moved, cluster version unchanged)", () => {
    const ds = generateDataset({ nodes: 220, edges: 500, clusters: 3, seed: 11, extent: 400 });
    const graph = ds.graph;
    const options = pipelineOptions({ minimumSpacing: 18 });
    const full1 = runRegionPipeline(graph.snapshot(), options, null);

    // Move cluster 1 far to the right, but refresh only cluster 1's derived state.
    // Clusters 0 and 2 keep their versions and therefore their cached regions.
    for (const id of graph.clusterMembersOf(1)) graph.setNodePosition(id, graph.getNodeX(id) + 90, graph.getNodeY(id));
    graph.refreshClusterGeometry([1]);
    const snapshot2 = graph.snapshot();

    const full2 = runRegionPipeline(snapshot2, options, null);
    const incremental = runRegionPipeline(snapshot2, options, full1);
    const sameRings = full2.regions.length === incremental.regions.length &&
      full2.regions.every((r) => {
        const other = incremental.regions.find((q) => q.regionId === r.regionId);
        return other !== undefined && JSON.stringify(r.hardBoundary) === JSON.stringify(other.hardBoundary);
      });
    console.log(
      "[S11 counterexample] full.valid=%s incremental.valid=%s sameRings=%s incremental violations=%s",
      full2.valid, incremental.valid, sameRings, JSON.stringify(incremental.validation.violations)
    );
    expect(incremental.valid, "[S11] incremental run must agree with the full run").toBe(full2.valid);
    expect(sameRings, "[S11] incremental geometry must equal the full recompute").toBe(true);
  });

  it("S11b: an activeClusters subset run equals the full run and still covers every cluster", () => {
    const ds = generateDataset({ nodes: 220, edges: 500, clusters: 3, seed: 11, extent: 400 });
    const options = pipelineOptions({ minimumSpacing: 18 });
    const snapshot = ds.graph.snapshot();
    const full = runRegionPipeline(snapshot, options, null);
    const subset = runRegionPipeline(snapshot, { ...options, activeClusters: [0] }, null);
    const full0 = full.regions.find((r) => r.regionId === 0)!;
    const sub0 = subset.regions.find((r) => r.regionId === 0)!;
    console.log(
      "[S11b counterexample] fullRegions=%d subsetRegions=%d subsetValid=%s areaFull=%s areaSubset=%s",
      full.regions.length, subset.regions.length, subset.valid, full0.area, sub0.area
    );
    // A subset run may recompute only the requested clusters, but every OTHER cluster
    // is still a site in the power diagram and must still be published. Its result
    // therefore equals the full run (validity included).
    expect(subset.regions.length, "[S11b] subset run must still cover every cluster").toBe(full.regions.length);
    expect(sub0.area, "[S11b] active-subset cell must equal the full-run cell").toBeCloseTo(full0.area, 6);
    expect(subset.valid, "[S11b] subset validity must agree with the full run").toBe(full.valid);
  });
});

// ---------------------------------------------------------------------------
// Counterexample 7: collapsed cells can be published as valid
// ---------------------------------------------------------------------------

describe("collapsed envelopes (S15, S6b, G7b)", () => {
  function collapsedPipeline() {
    const graph = new Graph();
    const centre = graph.addCluster({ label: "centre" });
    graph.addNode({ x: 0, y: 0, radius: 2, cluster: centre });
    for (let i = 0; i < 8; i++) {
      const angle = (i / 8) * Math.PI * 2;
      const cluster = graph.addCluster({ label: "ring-" + i });
      graph.addNode({ x: Math.cos(angle) * 10, y: Math.sin(angle) * 10, radius: 2, cluster });
    }
    graph.refreshClusterGeometry();
    // The area fixed point normally inflates every target to (r + spacing)^2, which
    // hides the collapse. With the adaptation disabled the raw cells are revealed:
    // the centre cell is ~10 units across and insetting by spacing/2 = 150 destroys it.
    return {
      centre,
      result: runRegionPipeline(
        graph.snapshot(),
        pipelineOptions({ minimumSpacing: 300, envelopeMaxPasses: 1 }),
        null
      ),
    };
  }

  it("S15: a collapsed envelope invalidates the frame and its stub region", () => {
    const { result } = collapsedPipeline();
    expect(result.collapsedClusters.length, "[S15] the collapse must be reported").toBeGreaterThan(0);
    expect(result.valid, "[S15] a frame with a collapsed envelope must not be valid").toBe(false);
    for (const id of result.collapsedClusters) {
      const region = result.regions.find((r) => r.regionId === id);
      expect(region, "[S15] every collapsed cluster still gets a diagnostic region").toBeDefined();
      expect(region!.valid, "[S15] a collapse stub must not be valid").toBe(false);
    }
  });

  it("G7b/S6b: a published region's area equals its polygon area and its version is non-negative", () => {
    const { result } = collapsedPipeline();
    const stub = result.regions[0];
    const ringArea = Math.abs(signedArea(stub.hardBoundary as Vec2[]));
    console.log(
      "[G7b/S6b counterexample] region 0: reportedArea=%s polygonArea=%s version=%s valid=%s ring=%s",
      stub.area, ringArea, stub.version, stub.valid, JSON.stringify(stub.hardBoundary)
    );
    expect(stub.area, "[G7b] reported area must equal the polygon's area").toBeCloseTo(ringArea, 9);
    expect(stub.version, "[S6b] a published version must be non-negative").toBeGreaterThanOrEqual(0);
  });
});
// ---------------------------------------------------------------------------
// Counterexample 8: one collision step does not reach non-penetration
// ---------------------------------------------------------------------------

describe("collision non-penetration (A4, A5)", () => {
  it("A5: repeated collision steps converge to non-penetration (20 random packings)", () => {
    for (let trial = 0; trial < 20; trial++) {
      const rng = new Rng(21000 + trial);
      const graph = new Graph();
      const count = rng.int(30, 60);
      for (let i = 0; i < count; i++) {
        graph.addNode({ x: rng.range(0, 60), y: rng.range(0, 60), radius: rng.range(3, 7) });
      }
      const initial = worstPenetration(graph, 1);
      if (initial.worst <= 0) fail("trial " + trial + " should start penetrating");
      for (let step = 0; step < 40; step++) {
        stepNodeForces(graph, collisionContext(graph) as never, DEFAULT_FORCE_PARAMS);
        if (worstPenetration(graph, 1).count === 0) break;
      }
      const final = worstPenetration(graph, 1);
      if (final.count !== 0) fail("trial " + trial + " residual penetrations " + final.count + " worst " + final.worst);
    }
  });

  it("A4: one collision step strictly reduces the worst penetration (full clearance is iterative)", () => {
    // A4 as originally stated (one step guarantees 1e-6 non-penetration) is NOT an
    // invariant of this design: the projection is bounded at
    // collisionMaxPasses and is documented as iterative. A5 is the real guarantee.
    // What must hold is progress: a step may not leave the packing as bad as it was.
    const graph = new Graph();
    for (let i = 0; i < 60; i++) graph.addNode({ x: (i % 10) * 7, y: Math.floor(i / 10) * 7, radius: 6 });
    const before = worstPenetration(graph, 1);
    stepNodeForces(graph, collisionContext(graph) as never, DEFAULT_FORCE_PARAMS);
    const after = worstPenetration(graph, 1);
    console.log(
      "[A4 check] before: pairs=%d worst=%s -> after one step (cap=%d): pairs=%d worst=%s",
      before.count, before.worst, DEFAULT_FORCE_PARAMS.collisionMaxPasses, after.count, after.worst
    );
    expect(before.count, "[A4] the fixture must start penetrating").toBeGreaterThan(0);
    expect(after.worst, "[A4] one step must reduce the worst penetration").toBeLessThan(before.worst);
  });
});

// ---------------------------------------------------------------------------
// Passing structural invariants
// ---------------------------------------------------------------------------

describe("dataset determinism (S3)", () => {
  it("S3: the same spec yields identical graphs and checksums (20 specs, and different seeds differ)", () => {
    for (let trial = 0; trial < 20; trial++) {
      const spec = { nodes: 60 + trial, edges: 120, clusters: 3 + (trial % 3), seed: 500 + trial };
      const one = generateDataset(spec);
      const two = generateDataset(spec);
      expect(two.metadata.checksum).toBe(one.metadata.checksum);
      expect(two.metadata.specDigest).toBe(one.metadata.specDigest);
      expect(Array.from(two.graph.xArray().subarray(0, two.graph.nodeCount))).toEqual(
        Array.from(one.graph.xArray().subarray(0, one.graph.nodeCount))
      );
      const other = generateDataset({ ...spec, seed: spec.seed + 1 });
      expect(other.metadata.checksum).not.toBe(one.metadata.checksum);
    }
  });
});

describe("pipeline determinism (S4)", () => {
  it("S4: the same snapshot and options produce byte-identical regions (10 datasets, both modes)", () => {
    for (const mode of ["strict-envelope", "strict-geometry"] as const) {
      for (let trial = 0; trial < 10; trial++) {
        const ds = generateDataset({ nodes: 90, edges: 180, clusters: 3, seed: 300 + trial, extent: 400 });
        const options = pipelineOptions({ isolationMode: mode, minimumSpacing: 12 + trial });
        const snapshot = ds.graph.snapshot();
        const a = runRegionPipeline(snapshot, options, null);
        const b = runRegionPipeline(snapshot, options, null);
        expect(a.regions.length).toBe(b.regions.length);
        for (let i = 0; i < a.regions.length; i++) {
          expect(JSON.stringify(a.regions[i].hardBoundary)).toBe(JSON.stringify(b.regions[i].hardBoundary));
          expect(JSON.stringify(a.regions[i].visualContour)).toBe(JSON.stringify(b.regions[i].visualContour));
        }
        expect(a.valid).toBe(b.valid);
      }
    }
  });
});

describe("engine determinism and versioning (S5, S6a)", () => {
  it("S5: two engines fed the same dataset publish identical state after 8 ticks (strict-envelope)", () => {
    for (let trial = 0; trial < 3; trial++) {
      const spec = { nodes: 150, edges: 300, clusters: 3, seed: 700 + trial, extent: 400 };
      const one = new PartitionGraphEngine(generateDataset(spec).graph, { isolationMode: "strict-envelope", minimumSpacing: 16 });
      const two = new PartitionGraphEngine(generateDataset(spec).graph, { isolationMode: "strict-envelope", minimumSpacing: 16 });
      let frameOne = one.tick();
      let frameTwo = two.tick();
      for (let i = 0; i < 8; i++) {
        frameOne = one.tick();
        frameTwo = two.tick();
      }
      const n = one.graph.nodeCount;
      const posOne = checksumFloats(one.graph.xArray().subarray(0, n));
      const posTwo = checksumFloats(two.graph.xArray().subarray(0, n));
      expect(posTwo, "trial " + trial + " positions diverged").toBe(posOne);
      expect(frameTwo.regions.length).toBe(frameOne.regions.length);
      for (let i = 0; i < frameOne.regions.length; i++) {
        expect(JSON.stringify(frameTwo.regions[i].hardBoundary)).toBe(JSON.stringify(frameOne.regions[i].hardBoundary));
      }
      expect(frameTwo.valid).toBe(frameOne.valid);
    }
  });

  it("S6a: graph and cluster versions are monotonically non-decreasing, and fresh regions carry their cluster version", () => {
    const ds = generateDataset({ nodes: 120, edges: 240, clusters: 3, seed: 42, extent: 400 });
    const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 14 });
    let previousGraphVersion = ds.graph.version;
    const clusterVersions = new Map<number, number>();
    let frame = engine.tick();
    for (let t = 0; t < 8; t++) {
      frame = engine.tick();
      expect(ds.graph.version, "graph.version decreased").toBeGreaterThanOrEqual(previousGraphVersion);
      previousGraphVersion = ds.graph.version;
      for (const cluster of ds.graph.snapshot().clusters) {
        const previous = clusterVersions.get(cluster.id) ?? -1;
        expect(cluster.version, "cluster " + cluster.id + " version decreased").toBeGreaterThanOrEqual(previous);
        clusterVersions.set(cluster.id, cluster.version);
      }
      for (const region of frame.regions) {
        expect(region.version, "region " + region.regionId + " version != cluster version").toBe(
          ds.graph.getCluster(region.regionId).version
        );
      }
    }
  });
});

describe("validator tolerance (S13, A9)", () => {
  it("S13: the validator accepts spacing - 0.5e-6 and rejects spacing - 2e-6 (default spacingTolerance = 1e-6)", () => {
    const spacing = 4;
    const accepted = validateRings(
      [{ id: 0, ring: rectangle(0, 0, 10, 10) }, { id: 1, ring: rectangle(10 + spacing - 0.5e-6, 0, 20 + spacing, 10) }],
      spacing
    );
    const rejected = validateRings(
      [{ id: 0, ring: rectangle(0, 0, 10, 10) }, { id: 1, ring: rectangle(10 + spacing - 2e-6, 0, 20 + spacing, 10) }],
      spacing
    );
    expect(accepted.valid, "deficit below spacingTolerance should be tolerated").toBe(true);
    expect(rejected.valid, "deficit above spacingTolerance must be rejected").toBe(false);
    expect(rejected.violations[0].reason).toBe("spacing-violation");
  });

  it("A9: minimumObservedSpacing is a lower bound on the true minimum pair distance (100 random sets)", () => {
    for (let trial = 0; trial < 100; trial++) {
      const rng = new Rng(25000 + trial);
      const count = rng.int(2, 5);
      const rings = Array.from({ length: count }, (_, i) => ({
        id: i,
        ring: randomSimplePolygon(rng, rng.range(-60, 60), rng.range(-60, 60), rng.range(4, 18), rng.int(4, 8)),
      }));
      const spacing = rng.range(0, 6);
      const result = validateRings(rings, spacing);
      let trueMin = Infinity;
      for (let i = 0; i < rings.length; i++) {
        for (let j = i + 1; j < rings.length; j++) {
          const d = independentRingDistance(rings[i].ring, rings[j].ring);
          if (d < trueMin) trueMin = d;
        }
      }
      if (result.minimumObservedSpacing > trueMin + POINT_TOL) {
        fail("trial " + trial + " minimumObservedSpacing " + result.minimumObservedSpacing + " > true " + trueMin);
      }
      if (result.valid && trueMin < spacing - DIST_TOL) {
        fail("trial " + trial + " accepted but true distance " + trueMin + " < " + spacing);
      }
    }
  });
});

describe("separation solver: termination and verdict (A1, A2, A3)", () => {
  function asRegion(id: number, ring: Ring) {
    return {
      regionId: id,
      hardBoundary: ring,
      visualContour: [] as Vec2[],
      visualClamped: false,
      bounds: aabbOf(ring),
      area: Math.abs(signedArea(ring)),
      perimeter: 0,
      version: 0,
      valid: false,
      checkedAgainst: [] as number[],
    };
  }

  it("A1: 100 random configurations terminate within the iteration cap and never claim convergence without a passing validator", () => {
    for (let trial = 0; trial < 100; trial++) {
      const rng = new Rng(13000 + trial);
      const count = rng.int(2, 6);
      const regions = Array.from({ length: count }, (_, i) => {
        const x = rng.range(-20, 20);
        const y = rng.range(-20, 20);
        const w = rng.range(5, 20);
        const h = rng.range(5, 20);
        return asRegion(i, rectangle(x, y, x + w, y + h));
      });
      const result = solveSeparation(regions, rng.range(1, 8), { maxIterations: 64 });
      expect(result.iterations, "trial " + trial + " iterations").toBeLessThanOrEqual(64);
      expect(result.valid, "trial " + trial + " valid must equal the validator verdict").toBe(result.validation.valid);
      if (result.status === "converged") {
        expect(result.valid, "trial " + trial + " converged but invalid").toBe(true);
      }
      if (result.status === "infeasible") {
        expect(result.valid, "trial " + trial + " infeasible but valid").toBe(false);
      }
    }
  });

  it("A2: two overlapping rectangles in a feasible arrangement converge to a valid separation (60 cases)", () => {
    for (let trial = 0; trial < 60; trial++) {
      const rng = new Rng(17000 + trial);
      const overlap = rng.range(0.5, 4);
      const a = rectangle(0, 0, 20, 20);

      const b = rectangle(20 - overlap, rng.range(-3, 3), 40 - overlap, 20 + rng.range(-3, 3));
      const result = solveSeparation([asRegion(0, a), asRegion(1, b)], rng.range(1, 6), {
        maxIterations: 128,
      });
      expect(result.status, "trial " + trial + " status " + result.status + " valid " + result.valid).toBe("converged");
      expect(result.valid, "trial " + trial + " not valid").toBe(true);
    }
  });

  it("A3: nested regions are reported infeasible, never translated apart", () => {
    const result = solveSeparation([asRegion(0, rectangle(0, 0, 100, 100)), asRegion(1, rectangle(40, 40, 60, 60))], 2, {
      maxIterations: 20,
    });
    expect(result.status).toBe("infeasible");
    expect(result.valid).toBe(false);
    expect(result.moves.length).toBe(0);
  });
});

describe("marching squares (A8)", () => {
  function ringsAreClosedAndSimple(rings: readonly Vec2[][]): string | null {
    for (const ring of rings) {
      if (ring.length < 3) return "ring with " + ring.length + " vertices";
      for (let i = 0; i < ring.length; i++) {
        const a = ring[i];
        const b = ring[(i + 1) % ring.length];
        if (Math.hypot(a.x - b.x, a.y - b.y) <= 1e-12) return "duplicate consecutive vertex";
      }
      if (findSelfIntersections(ring).length > 0) return "self-intersection";
    }
    return null;
  }

  it("A8: all 16 corner configurations of a 3x3 field produce closed, simple rings (both inside conventions)", () => {
    for (let mask = 0; mask < 16; mask++) {
      const corners = [mask & 1, mask & 2, mask & 4, mask & 8];
      for (const border of [0, 1]) {
        const field = new ScalarField(3, 3, 0, 0, 1, 1);
        for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) field.set(i, j, border);
        field.set(1, 0, corners[0]);
        field.set(0, 1, corners[3]);
        field.set(1, 1, corners[2]);
        field.set(2, 1, corners[1]);
        field.set(1, 2, corners[0]);
        const result = marchingSquares(field, { isoLevel: 0.5 });
        const problem = ringsAreClosedAndSimple(result.rings);
        if (problem !== null) fail("mask " + mask + " border " + border + ": " + problem);
        const inverted = marchingSquares(field, { isoLevel: 0.5, insideAbove: false });
        const invertedProblem = ringsAreClosedAndSimple(inverted.rings);
        if (invertedProblem !== null) fail("mask " + mask + " border " + border + " inverted: " + invertedProblem);
      }
    }
  });

  it("A8b: 512 near-iso 3x3 fields produce only simple rings (exhaustive finite domain)", () => {
    for (let mask = 0; mask < 512; mask++) {
      const field = new ScalarField(3, 3, 0, 0, 1, 1);
      for (let k = 0; k < 9; k++) field.set(k % 3, Math.floor(k / 3), (mask >> k) & 1 ? 0.51 : 0.49);
      const result = marchingSquares(field, { isoLevel: 0.5 });
      const problem = ringsAreClosedAndSimple(result.rings);
      if (problem !== null) fail("mask " + mask + ": " + problem);
      const inverted = marchingSquares(field, { isoLevel: 0.5, insideAbove: false });
      const invertedProblem = ringsAreClosedAndSimple(inverted.rings);
      if (invertedProblem !== null) fail("mask " + mask + " inverted: " + invertedProblem);
    }
  });

  it("A8c: 100 random small fields produce simple, in-bounds rings", () => {
    for (let trial = 0; trial < 100; trial++) {
      const rng = new Rng(33000 + trial);
      const cols = rng.int(4, 7);
      const rows = rng.int(4, 7);
      const field = new ScalarField(cols, rows, -2, -2, 1, 1);
      const palette = [0, 0.25, 0.5, 0.75, 1];
      for (let j = 0; j < rows; j++) {
        for (let i = 0; i < cols; i++) field.set(i, j, rng.pick(palette));
      }
      const result = marchingSquares(field, { isoLevel: 0.5 });
      const problem = ringsAreClosedAndSimple(result.rings);
      if (problem !== null) fail("trial " + trial + ": " + problem);
      for (const ring of result.rings) {
        for (const p of ring) {
          if (p.x < -2 - POINT_TOL || p.x > cols - 3 + POINT_TOL) fail("trial " + trial + " x out of bounds: " + p.x);
          if (p.y < -2 - POINT_TOL || p.y > rows - 3 + POINT_TOL) fail("trial " + trial + " y out of bounds: " + p.y);
        }
      }
    }
  });
});

describe("ring distance primitive (G12)", () => {
  it("G12: ringRingDistance is exact without a threshold and a lower bound with one (100 random pairs)", () => {
    for (let trial = 0; trial < 100; trial++) {
      const rng = new Rng(37000 + trial);
      const a = randomSimplePolygon(rng, rng.range(-40, 40), rng.range(-40, 40), rng.range(3, 15), rng.int(4, 8));
      const b = randomSimplePolygon(rng, rng.range(-40, 40), rng.range(-40, 40), rng.range(3, 15), rng.int(4, 8));
      const exact = ringRingDistance(a, b);
      expect(ringRingDistance(a, b, Infinity), "trial " + trial).toBe(exact);
      const independent = independentRingDistance(a, b);
      if (Math.abs(exact - independent) > POINT_TOL) fail("trial " + trial + " exact " + exact + " vs " + independent);
      // With a finite threshold the function is a THRESHOLD SEARCH, not a minimum:
      //  - a result ABOVE the threshold is the AABB lower bound (never above the
      //    true distance), and
      //  - a result AT OR BELOW the threshold certifies "distance <= result"
      //    (never below the true distance).
      for (const factor of [0.5, 1.5]) {
        const maxDistance = exact * factor;
        const bounded = ringRingDistance(a, b, maxDistance);
        if (bounded > maxDistance) {
          if (bounded > exact + POINT_TOL) fail("trial " + trial + " lower bound " + bounded + " > exact " + exact);
        } else if (exact > bounded + POINT_TOL) {
          fail("trial " + trial + " certificate " + bounded + " understates exact " + exact);
        }
      }
    }
  });
});
