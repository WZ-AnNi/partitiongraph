import { describe, expect, it } from "vitest";
import {
  area,
  boundsOfRing,
  centroid,
  dedupeRing,
  findSelfIntersections,
  isConvex,
  isSimpleRing,
  perimeter,
  pointInPolygon,
  pointInRing,
  pointOnRingBoundary,
  regularPolygon,
  rectangle,
  removeCollinearVertices,
  resampleRing,
  signedArea,
} from "@partitiongraph/geometry";

const square = rectangle(0, 0, 10, 10);

describe("ring metrics", () => {
  it("computes the signed area and orientation of a CCW square", () => {
    expect(signedArea(square)).toBeCloseTo(100);
    expect(signedArea(square.slice().reverse())).toBeCloseTo(-100);
  });
  it("computes absolute area", () => {
    expect(area(square.slice().reverse())).toBeCloseTo(100);
  });
  it("computes perimeter", () => {
    expect(perimeter(square)).toBeCloseTo(40);
  });
  it("computes the centroid of a square", () => {
    const c = centroid(square);
    expect(c.x).toBeCloseTo(5);
    expect(c.y).toBeCloseTo(5);
  });
  it("computes the centroid of a triangle", () => {
    const tri = [{ x: 0, y: 0 }, { x: 6, y: 0 }, { x: 0, y: 6 }];
    const c = centroid(tri);
    expect(c.x).toBeCloseTo(2);
    expect(c.y).toBeCloseTo(2);
  });
  it("computes bounds", () => {
    const b = boundsOfRing(square);
    expect(b).toEqual({ minX: 0, minY: 0, maxX: 10, maxY: 10 });
  });
  it("distinguishes convex and concave rings", () => {
    expect(isConvex(square)).toBe(true);
    expect(isConvex(regularPolygon(0, 0, 10, 8))).toBe(true);
    const star = [
      { x: 0, y: 10 },
      { x: 3, y: 3 },
      { x: 10, y: 0 },
      { x: 3, y: -3 },
      { x: 0, y: -10 },
      { x: -3, y: -3 },
      { x: -10, y: 0 },
      { x: -3, y: 3 },
    ];
    expect(isConvex(star)).toBe(false);
  });
});

describe("point predicates", () => {
  it("detects points inside a ring", () => {
    expect(pointInRing({ x: 5, y: 5 }, square)).toBe(true);
    expect(pointInRing({ x: -1, y: 5 }, square)).toBe(false);
  });
  it("treats boundary points as inside", () => {
    expect(pointInRing({ x: 0, y: 5 }, square)).toBe(true);
    expect(pointOnRingBoundary({ x: 0, y: 5 }, square)).toBe(true);
  });
  it("handles points in a concave polygon correctly", () => {
    // U shape: the notch in the middle must be outside.
    const u = [
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 10 },
      { x: 7, y: 10 },
      { x: 7, y: 3 },
      { x: 3, y: 3 },
      { x: 3, y: 10 },
      { x: 0, y: 10 },
    ];
    expect(pointInRing({ x: 5, y: 8 }, u)).toBe(false);
    expect(pointInRing({ x: 5, y: 1 }, u)).toBe(true);
    expect(pointInRing({ x: 1, y: 8 }, u)).toBe(true);
  });
  it("honours holes in pointInPolygon", () => {
    const withHole = [rectangle(0, 0, 10, 10), rectangle(3, 3, 7, 7)];
    expect(pointInPolygon({ x: 1, y: 1 }, withHole)).toBe(true);
    expect(pointInPolygon({ x: 5, y: 5 }, withHole)).toBe(false);
  });
});

describe("self intersection", () => {
  it("detects a bow-tie", () => {
    const bow = [
      { x: 0, y: 0 },
      { x: 10, y: 10 },
      { x: 10, y: 0 },
      { x: 0, y: 10 },
    ];
    expect(findSelfIntersections(bow).length).toBeGreaterThan(0);
    expect(isSimpleRing(bow)).toBe(false);
  });
  it("accepts a simple concave ring", () => {
    const ring = [
      { x: 0, y: 0 },
      { x: 6, y: 0 },
      { x: 6, y: 6 },
      { x: 3, y: 2 },
      { x: 0, y: 6 },
    ];
    expect(isSimpleRing(ring)).toBe(true);
  });
  it("rejects degenerate (zero area) rings", () => {
    const line = [
      { x: 0, y: 0 },
      { x: 5, y: 0 },
      { x: 10, y: 0 },
    ];
    expect(isSimpleRing(line)).toBe(false);
  });
});

describe("ring hygiene", () => {
  it("dedupes consecutive duplicates including wrap-around", () => {
    const ring = [
      { x: 0, y: 0 },
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 10 },
      { x: 0, y: 0 },
    ];
    expect(dedupeRing(ring)).toHaveLength(3);
  });
  it("removes collinear vertices", () => {
    const ring = [
      { x: 0, y: 0 },
      { x: 5, y: 0 },
      { x: 10, y: 0 },
      { x: 10, y: 10 },
      { x: 0, y: 10 },
    ];
    expect(removeCollinearVertices(ring)).toHaveLength(4);
  });
  it("resamples a ring to the requested count", () => {
    const r = resampleRing(square, 32);
    expect(r).toHaveLength(32);
    expect(area(r)).toBeCloseTo(100, 1);
  });
});
