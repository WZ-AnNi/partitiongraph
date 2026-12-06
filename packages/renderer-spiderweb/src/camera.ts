import type { Viewport } from "@partitiongraph/core";

/**
 * Camera math, written to agree pixel-for-pixel with @partitiongraph/core's
 * worldToScreen / screenToWorld (and therefore with every other adapter).
 *
 * Pure: no WebGPU/WebGL import, so it is unit-testable in Node.
 */

export function safeZoom(zoom: number): number {
  return !Number.isFinite(zoom) || zoom <= 0 ? 1 : zoom;
}

export function worldToScreenX(vp: Viewport, worldX: number): number {
  return (worldX - vp.x) * safeZoom(vp.zoom) + vp.width / 2;
}

export function worldToScreenY(vp: Viewport, worldY: number): number {
  return (worldY - vp.y) * safeZoom(vp.zoom) + vp.height / 2;
}

export function screenToWorldX(vp: Viewport, sx: number): number {
  return (sx - vp.width / 2) / safeZoom(vp.zoom) + vp.x;
}

export function screenToWorldY(vp: Viewport, sy: number): number {
  return (sy - vp.height / 2) / safeZoom(vp.zoom) + vp.y;
}

/** Clip-space transform parameters, uploaded once per frame instead of transforming
 *  every vertex on the CPU. Mirrors the world->clip mapping implied above (Y down). */
export interface ClipTransform {
  /** world -> clip scale on x. */
  readonly sx: number;
  /** world -> clip scale on y (negative: screen Y grows downward). */
  readonly sy: number;
  /** clip offset x. */
  readonly tx: number;
  /** clip offset y. */
  readonly ty: number;
}

export function clipTransformFor(vp: Viewport): ClipTransform {
  const zoom = safeZoom(vp.zoom);
  const sx = (2 * zoom) / Math.max(1e-6, vp.width);
  const sy = (-2 * zoom) / Math.max(1e-6, vp.height);
  return { sx, sy, tx: -vp.x * sx, ty: -vp.y * sy };
}

/** Zoom about a fixed screen anchor; exact closed form (no iterative correction). */
export function zoomAtScreenPoint(
  vp: Viewport,
  anchorX: number,
  anchorY: number,
  nextZoom: number,
  minZoom: number,
  maxZoom: number
): Viewport {
  const zoom = clamp(safeZoom(nextZoom), minZoom, maxZoom);
  const wx = screenToWorldX(vp, anchorX);
  const wy = screenToWorldY(vp, anchorY);
  return {
    ...vp,
    x: wx - (anchorX - vp.width / 2) / zoom,
    y: wy - (anchorY - vp.height / 2) / zoom,
    zoom,
  };
}

export function panByScreenDelta(vp: Viewport, dxPx: number, dyPx: number): Viewport {
  const zoom = safeZoom(vp.zoom);
  return { ...vp, x: vp.x - dxPx / zoom, y: vp.y - dyPx / zoom };
}

export function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  if (value < min) return min;
  if (value > max) return max;
  return value;
}
