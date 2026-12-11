import { describe, expect, it } from "vitest";
import { buildContour } from "@partitiongraph/shape"
import { ScalarField, buildBubbleField, marchingSquares, smoothCatmullRom, smoothBSpline, adaptiveResample, clampContourToBoundary, simplifyRing, evaluateBubbleFieldAt, ringArea } from "@partitiongraph/shape/internal";
import { findSelfIntersections, pointInPolygon, rectangle, type Ring } from "@partitiongraph/geometry";
import type { ClusterState, NodeView, Vec2 } from "@partitiongraph/core";

function makeNodes(count: number, cx: number, cy: number, spread: number, seed = 1): NodeView[] {
  const out: NodeView[] = [];
  let s = seed;
  const rnd = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 0x100000000;
  };
  for (let i = 0; i < count; i++) {
    const r = Math.sqrt(rnd()) * spread;
    const th = rnd() * Math.PI * 2;
    out.push({
      id: i,
      x: cx + Math.cos(th) * r,
      y: cy + Math.sin(th) * r,
      radius: 4,
      mass: 1,
      cluster: 0,
      flags: 0,
    });
  }
  return out;
}

function makeCluster(nodes: NodeView[], id = 0): ClusterState {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const n of nodes) {
    minX = Math.min(minX, n.x - n.radius);
    minY = Math.min(minY, n.y - n.radius);
    maxX = Math.max(maxX, n.x + n.radius);
    maxY = Math.max(maxY, n.y + n.radius);
  }
  return {
    id,
    label: "c",
    members: nodes.map((n) => n.id),
    targetX: (minX + maxX) / 2,
    targetY: (minY + maxY) / 2,
    attraction: 1,
    repulsion: 1,
    padding: 24,
    sigmaScale: 1,
    centroidX: (minX + maxX) / 2,
    centroidY: (minY + maxY) / 2,
    bounds: { minX, minY, maxX, maxY },
    version: 1,
  };
}

describe("ScalarField", () => {
  it("samples bilinearly", () => {
    const f = new ScalarField(3, 3, 0, 0, 1, 1);
    for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) f.set(i, j, i + j * 10);
    expect(f.sample(0, 0)).toBeCloseTo(0);
    expect(f.sample(1, 1)).toBeCloseTo(11);
    expect(f.sample(0.5, 0)).toBeCloseTo(0.5);
  });
  it("builds from bounds with a cell budget", () => {
    const f = ScalarField.fromBounds({ minX: 0, minY: 0, maxX: 1000, maxY: 500 }, 10, 64);
    expect(f.cols).toBeLessThanOrEqual(65);
    expect(f.rows).toBeLessThanOrEqual(65);
    expect(f.bounds().maxX).toBeCloseTo(1000, 0);
  });
});

describe("BubbleField", () => {
  it("peaks at node centres and decays with distance", () => {
    const nodes = makeNodes(40, 0, 0, 30);
    const cluster = makeCluster(nodes);
    const r = buildBubbleField(nodes, cluster, { resolution: 64 });
    expect(r.peak).toBeGreaterThan(0);
    const atNode = evaluateBubbleFieldAt(nodes, 0, nodes[0].x, nodes[0].y, r.sigma);
    const far = evaluateBubbleFieldAt(nodes, 0, nodes[0].x + r.sigma * 8, nodes[0].y, r.sigma);
    expect(atNode).toBeGreaterThan(far);
  });
  it("only includes its own cluster's nodes", () => {
    const a = makeNodes(10, 0, 0, 10, 1);
    const b = makeNodes(10, 500, 500, 10, 2).map((n) => ({ ...n, cluster: 1, id: n.id + 100 }));
    const cluster = makeCluster(a);
    const r = buildBubbleField([...a, ...b], cluster, { resolution: 32 });
    expect(r.bounds.maxX).toBeLessThan(100);
  });
  it("empty cluster yields zero peak", () => {
    const cluster = makeCluster([]);
    const r = buildBubbleField([], cluster);
    expect(r.peak).toBe(0);
  });
});

describe("MarchingSquares", () => {
  function radialField(cx: number, cy: number, radius: number): ScalarField {
    const size = 64;
    const f = new ScalarField(size, size, cx - 50, cy - 50, 100 / (size - 1), 100 / (size - 1));
    for (let j = 0; j < size; j++) {
      for (let i = 0; i < size; i++) {
        const x = f.xAt(i);
        const y = f.yAt(j);
        const d = Math.hypot(x - cx, y - cy);
        f.set(i, j, Math.max(0, radius - d));
      }
    }
    return f;
  }

  it("extracts a closed ring approximating a circle", () => {
    const f = radialField(0, 0, 30);
    const res = marchingSquares(f, { isoLevel: 1 });
    expect(res.closed).toBe(true);
    expect(res.outers.length).toBe(1);
    const ring = res.outers[0];
    expect(ring.length).toBeGreaterThan(16);
    // Every vertex should be about radius 30 from the centre.
    for (const p of ring) {
      expect(Math.hypot(p.x, p.y)).toBeGreaterThan(24);
      expect(Math.hypot(p.x, p.y)).toBeLessThan(36);
    }
  });

  it("produces a simple (non self-intersecting) ring", () => {
    const f = radialField(5, -5, 25);
    const res = marchingSquares(f, { isoLevel: 1 });
    expect(findSelfIntersections(res.outers[0])).toEqual([]);
  });

  it("returns nothing when the field never reaches the iso level", () => {
    const f = new ScalarField(8, 8, 0, 0, 1, 1);
    const res = marchingSquares(f, { isoLevel: 10 });
    expect(res.rings).toEqual([]);
    expect(res.closed).toBe(false);
  });

  it("resolves ambiguous cases deterministically", () => {
    // Checkerboard at the iso level produces many saddle cells.
    const size = 16;
    const f = new ScalarField(size, size, 0, 0, 1, 1);
    for (let j = 0; j < size; j++)
      for (let i = 0; i < size; i++) f.set(i, j, (i + j) % 2 === 0 ? 1 : -1);
    const a = marchingSquares(f, { isoLevel: 0 });
    const b = marchingSquares(f, { isoLevel: 0 });
    expect(a.ambiguousResolved).toBeGreaterThan(0);
    expect(JSON.stringify(a.rings)).toBe(JSON.stringify(b.rings));
  });

  it("handles a field with a hole", () => {
    const size = 64;
    const f = new ScalarField(size, size, -50, -50, 100 / (size - 1), 100 / (size - 1));
    for (let j = 0; j < size; j++)
      for (let i = 0; i < size; i++) {
        const d = Math.hypot(f.xAt(i), f.yAt(j));
        // Annulus: high value in a band around radius 30.
        f.set(i, j, Math.abs(d - 30) < 8 ? 1 : 0);
      }
    const res = marchingSquares(f, { isoLevel: 0.5 });
    expect(res.rings.length).toBeGreaterThanOrEqual(2);
  });
});

describe("Smoothing", () => {
  const square: Ring = rectangle(0, 0, 100, 100);

  it("Catmull-Rom stays near the control polygon", () => {
    const dense = adaptiveResample(square, 10);
    const s = smoothCatmullRom(dense, { subdivisions: 4 });
    expect(s.length).toBeGreaterThan(square.length);
    const b = boundingBox(s);
    expect(b.minX).toBeGreaterThan(-30);
    expect(b.maxX).toBeLessThan(130);
  });

  it("B-spline cannot overshoot the local convex hull", () => {
    const dense = adaptiveResample(square, 10);
    const s = smoothBSpline(dense, { subdivisions: 4 });
    const b = boundingBox(s);
    expect(b.minX).toBeGreaterThan(-10);
    expect(b.maxX).toBeLessThan(110);
  });

  it("Catmull-Rom preserves area approximately", () => {
    const circle: Vec2[] = [];
    for (let i = 0; i < 64; i++) {
      const a = (i / 64) * Math.PI * 2;
      circle.push({ x: Math.cos(a) * 50, y: Math.sin(a) * 50 });
    }
    const s = smoothCatmullRom(circle, { subdivisions: 3 });
    expect(Math.abs(ringArea(s) - ringArea(circle)) / Math.abs(ringArea(circle))).toBeLessThan(0.02);
  });

  it("clamping pushes escaped points inside", () => {
    const boundary = rectangle(0, 0, 100, 100);
    const outside: Vec2[] = [
      { x: -20, y: 50 },
      { x: 50, y: -30 },
      { x: 200, y: 50 },
      { x: 50, y: 300 },
    ];
    const res = clampContourToBoundary(outside, boundary);
    expect(res.clampedCount).toBe(4);
    for (const p of res.contour) {
      expect(pointInPolygon(p, [boundary])).toBe(true);
    }
  });

  it("simplifyRing preserves the shape", () => {
    const circle: Vec2[] = [];
    for (let i = 0; i < 200; i++) {
      const a = (i / 200) * Math.PI * 2;
      circle.push({ x: Math.cos(a) * 100, y: Math.sin(a) * 100 });
    }
    const simp = simplifyRing(circle, 1.5);
    expect(simp.length).toBeLessThan(circle.length);
    expect(Math.abs(ringArea(simp) - ringArea(circle)) / Math.abs(ringArea(circle))).toBeLessThan(0.05);
  });
});

describe("Contour pipeline", () => {
  it("produces a smooth closed contour for a node cloud", () => {
    const nodes = makeNodes(120, 100, 100, 60);
    const cluster = makeCluster(nodes);
    const boundary = rectangle(-40, -40, 240, 240);
    const res = buildContour({ nodes, cluster, hardBoundary: boundary, style: { resolution: 80 } });
    expect(res.contour.length).toBeGreaterThan(30);
    expect(res.insideBoundary).toBe(true);
    expect(findSelfIntersections(res.contour)).toEqual([]);
    // The contour should enclose most of the nodes.
    let inside = 0;
    for (const n of nodes) if (pointInPolygon({ x: n.x, y: n.y }, [res.contour as Vec2[]])) inside++;
    expect(inside / nodes.length).toBeGreaterThan(0.85);
  });

  it("clamps to a tight hard boundary", () => {
    const nodes = makeNodes(80, 0, 0, 50);
    const cluster = makeCluster(nodes);
    // Deliberately tight boundary, smaller than the node cloud.
    const boundary = rectangle(-25, -25, 25, 25);
    const res = buildContour({ nodes, cluster, hardBoundary: boundary, style: { resolution: 64 } });
    expect(res.insideBoundary).toBe(true);
    for (const p of res.contour) expect(pointInPolygon(p, [boundary])).toBe(true);
  });

  it("falls back to the hard boundary for an empty cluster", () => {
    const cluster = makeCluster([]);
    const boundary = rectangle(0, 0, 50, 50);
    const res = buildContour({ nodes: [], cluster, hardBoundary: boundary });
    expect(res.contour.length).toBeGreaterThanOrEqual(3);
    expect(res.insideBoundary).toBe(true);
  });
});

function boundingBox(points: readonly Vec2[]) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const p of points) {
    minX = Math.min(minX, p.x);
    minY = Math.min(minY, p.y);
    maxX = Math.max(maxX, p.x);
    maxY = Math.max(maxY, p.y);
  }
  return { minX, minY, maxX, maxY };
}
