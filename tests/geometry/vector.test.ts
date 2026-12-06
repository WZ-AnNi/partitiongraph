import { describe, expect, it } from "vitest";
import {
  add,
  cross,
  cross3,
  distance,
  dot,
  normalize,
  perp,
  closestPointOnSegment,
  segmentIntersection,
  segmentSegmentDistance,
  vec,
} from "@partitiongraph/geometry";

describe("Vector2", () => {
  it("adds and subtracts", () => {
    expect(add(vec(1, 2), vec(3, 4))).toEqual({ x: 4, y: 6 });
  });
  it("computes dot and cross", () => {
    expect(dot(vec(1, 0), vec(0, 1))).toBe(0);
    expect(cross(vec(1, 0), vec(0, 1))).toBe(1);
    expect(cross3(vec(0, 0), vec(1, 0), vec(0, 1))).toBe(1);
  });
  it("normalises the zero vector to zero", () => {
    expect(normalize(vec(0, 0))).toEqual({ x: 0, y: 0 });
  });
  it("perpendicular is 90 degrees", () => {
    expect(dot(perp(vec(3, 1)), vec(3, 1))).toBe(0);
  });
  it("closest point on segment clamps to endpoints", () => {
    expect(closestPointOnSegment(vec(-5, 0), vec(0, 0), vec(10, 0))).toEqual({ x: 0, y: 0 });
    expect(closestPointOnSegment(vec(15, 0), vec(0, 0), vec(10, 0))).toEqual({ x: 10, y: 0 });
    expect(closestPointOnSegment(vec(5, 5), vec(0, 0), vec(10, 0))).toEqual({ x: 5, y: 0 });
  });
});

describe("segment intersection", () => {
  it("detects a proper crossing", () => {
    const hit = segmentIntersection(vec(0, 0), vec(10, 10), vec(0, 10), vec(10, 0));
    expect(hit).not.toBeNull();
    expect(hit!.proper).toBe(true);
    expect(hit!.point.x).toBeCloseTo(5);
    expect(hit!.point.y).toBeCloseTo(5);
  });
  it("returns null for disjoint segments", () => {
    expect(segmentIntersection(vec(0, 0), vec(1, 0), vec(0, 1), vec(1, 1))).toBeNull();
  });
  it("detects touching endpoints", () => {
    const hit = segmentIntersection(vec(0, 0), vec(1, 0), vec(1, 0), vec(1, 1));
    expect(hit).not.toBeNull();
    expect(hit!.proper).toBe(false);
  });
  it("detects collinear overlap", () => {
    const hit = segmentIntersection(vec(0, 0), vec(4, 0), vec(2, 0), vec(6, 0));
    expect(hit).not.toBeNull();
    expect(hit!.collinear).toBe(true);
  });
  it("reports parallel non-collinear as null", () => {
    expect(segmentIntersection(vec(0, 0), vec(4, 0), vec(0, 1), vec(4, 1))).toBeNull();
  });
});

describe("segment-segment distance", () => {
  it("is zero for crossing segments", () => {
    expect(segmentSegmentDistance(vec(0, 0), vec(10, 10), vec(0, 10), vec(10, 0))).toBe(0);
  });
  it("measures perpendicular gap of parallel segments", () => {
    expect(segmentSegmentDistance(vec(0, 0), vec(10, 0), vec(0, 5), vec(10, 5))).toBeCloseTo(5);
  });
  it("measures endpoint gap", () => {
    expect(segmentSegmentDistance(vec(0, 0), vec(1, 0), vec(4, 0), vec(5, 0))).toBeCloseTo(3);
  });
  it("handles degenerate point segments", () => {
    expect(distance(vec(3, 4), vec(0, 0))).toBe(5);
    // Closest point on the segment is (1,0); distance is hypot(2, 4).
    expect(segmentSegmentDistance(vec(3, 4), vec(3, 4), vec(0, 0), vec(1, 0))).toBeCloseTo(Math.hypot(2, 4));
  });
});
