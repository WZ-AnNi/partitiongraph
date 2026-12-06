import type { Vec2 } from "./vector.js";

/** Axis-aligned bounding box. `min` is the corner with the smallest coordinates. */
export interface AABB {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

export function createAABB(minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity): AABB {
  return { minX, minY, maxX, maxY };
}

/** An "empty" box that absorbs any point via `expandAABBByPoint`. */
export function emptyAABB(): AABB {
  return { minX: Infinity, minY: Infinity, maxX: -Infinity, maxY: -Infinity };
}

export function aabbIsEmpty(b: AABB): boolean {
  return !(b.maxX >= b.minX && b.maxY >= b.minY);
}

export function expandAABBByPoint(b: AABB, p: Vec2): void {
  if (p.x < b.minX) b.minX = p.x;
  if (p.y < b.minY) b.minY = p.y;
  if (p.x > b.maxX) b.maxX = p.x;
  if (p.y > b.maxY) b.maxY = p.y;
}

export function expandAABBByMargin(b: AABB, margin: number): void {
  b.minX -= margin;
  b.minY -= margin;
  b.maxX += margin;
  b.maxY += margin;
}

export function unionAABB(a: AABB, b: AABB): AABB {
  return {
    minX: Math.min(a.minX, b.minX),
    minY: Math.min(a.minY, b.minY),
    maxX: Math.max(a.maxX, b.maxX),
    maxY: Math.max(a.maxY, b.maxY),
  };
}

export function aabbContainsPoint(b: AABB, p: Vec2): boolean {
  return p.x >= b.minX && p.x <= b.maxX && p.y >= b.minY && p.y <= b.maxY;
}

export function aabbIntersects(a: AABB, b: AABB): boolean {
  return a.minX <= b.maxX && b.minX <= a.maxX && a.minY <= b.maxY && b.minY <= a.maxY;
}

/** True when the boxes are strictly apart by more than `gap` on at least one axis. */
export function aabbSeparatedBy(a: AABB, b: AABB, gap: number): boolean {
  return a.maxX + gap < b.minX || b.maxX + gap < a.minX || a.maxY + gap < b.minY || b.maxY + gap < a.minY;
}

/** Distance between two AABBs (0 when they touch or overlap). */
export function aabbDistance(a: AABB, b: AABB): number {
  const dx = Math.max(0, Math.max(a.minX - b.maxX, b.minX - a.maxX));
  const dy = Math.max(0, Math.max(a.minY - b.maxY, b.minY - a.maxY));
  return Math.hypot(dx, dy);
}

export function aabbFromPoints(points: readonly Vec2[]): AABB {
  const b = emptyAABB();
  for (const p of points) expandAABBByPoint(b, p);
  return b;
}

export function aabbCenter(b: AABB): Vec2 {
  return { x: (b.minX + b.maxX) / 2, y: (b.minY + b.maxY) / 2 };
}

export function aabbWidth(b: AABB): number {
  return b.maxX - b.minX;
}

export function aabbHeight(b: AABB): number {
  return b.maxY - b.minY;
}

export function aabbArea(b: AABB): number {
  return Math.max(0, b.maxX - b.minX) * Math.max(0, b.maxY - b.minY);
}

export function cloneAABB(b: AABB): AABB {
  return { minX: b.minX, minY: b.minY, maxX: b.maxX, maxY: b.maxY };
}
