import type { Viewport } from "@partitiongraph/core";

/**
 * Pure camera math for the Pixi adapter.
 *
 * This module deliberately imports nothing from `pixi.js` so it can be unit
 * tested in plain Node. It is the single place where the adapter's camera is
 * defined, and it is written to agree *pixel for pixel* with
 * `@partitiongraph/core`'s `worldToScreen` / `screenToWorld`.
 *
 * ## Why the camera lives entirely in the stage transform
 *
 * PixiJS v8 bakes a `uProjectionMatrix` that maps **CSS pixels** (not device
 * pixels) to clip space: the projection is built from
 * `viewport.width / source.resolution`, so a coordinate that reaches the shader
 * as `(px, py)` lands at CSS pixel `(px, py)` on screen regardless of DPR. That
 * is exactly the coordinate space `worldToScreen` returns.
 *
 * The whole camera is therefore expressed as an affine transform on the Pixi
 * `stage`:
 *
 * ```text
 * screenX = (worldX - vp.x) * zoom + vp.width  / 2
 * screenY = (worldY - vp.y) * zoom + vp.height / 2
 * ```
 *
 * i.e. `stage.position = (-vp.x * zoom + width/2, -vp.y * zoom + height/2)`,
 * `stage.scale = (zoom, zoom)`, no rotation. Because every drawable is a child
 * of the stage, node/edge/region coordinates are uploaded in raw **world space**
 * and transformed on the GPU for free: no per-frame CPU transform pass, and no
 * per-backend coordinate convention to drift out of sync.
 */

/** The affine transform Pixi needs on `stage`. Dependency free so it is testable. */
export interface StageTransform {
  /** CSS-pixel x translation. */
  readonly x: number;
  /** CSS-pixel y translation. */
  readonly y: number;
  /** Uniform scale factor (== viewport.zoom). */
  readonly scaleX: number;
  readonly scaleY: number;
}

/** Clamp zoom to a sane, finite, strictly positive value. */
export function safeZoom(zoom: number): number {
  if (!Number.isFinite(zoom) || zoom <= 0) return 1;
  return zoom;
}

/** Derive the Pixi `stage` transform for a viewport. */
export function stageTransformFor(viewport: Viewport): StageTransform {
  const zoom = safeZoom(viewport.zoom);
  return {
    x: -viewport.x * zoom + viewport.width / 2,
    y: -viewport.y * zoom + viewport.height / 2,
    scaleX: zoom,
    scaleY: zoom,
  };
}

/** World x -> screen x (CSS px). Mirrors `worldToScreen`. */
export function worldToScreenX(viewport: Viewport, worldX: number): number {
  return (worldX - viewport.x) * safeZoom(viewport.zoom) + viewport.width / 2;
}

/** World y -> screen y (CSS px). Mirrors `worldToScreen`. */
export function worldToScreenY(viewport: Viewport, worldY: number): number {
  return (worldY - viewport.y) * safeZoom(viewport.zoom) + viewport.height / 2;
}

/** Screen x (CSS px) -> world x. Mirrors `screenToWorld`. */
export function screenToWorldX(viewport: Viewport, screenX: number): number {
  return (screenX - viewport.width / 2) / safeZoom(viewport.zoom) + viewport.x;
}

/** Screen y (CSS px) -> world y. Mirrors `screenToWorld`. */
export function screenToWorldY(viewport: Viewport, screenY: number): number {
  return (screenY - viewport.height / 2) / safeZoom(viewport.zoom) + viewport.y;
}

/**
 * Zoom about a fixed screen anchor (the cursor for wheel zoom).
 *
 * The invariant is that the world point under `(anchorX, anchorY)` stays under
 * the cursor. Solving `screenToWorld(next, anchor) === screenToWorld(prev, anchor)`
 * for the new camera centre gives a closed form, so this is exact: no iterative
 * correction and no drift over repeated wheel events.
 */
export function zoomAtScreenPoint(
  viewport: Viewport,
  anchorX: number,
  anchorY: number,
  nextZoom: number,
  minZoom: number,
  maxZoom: number
): Viewport {
  const zoom = clamp(safeZoom(nextZoom), minZoom, maxZoom);
  const wx = screenToWorldX(viewport, anchorX);
  const wy = screenToWorldY(viewport, anchorY);
  return {
    ...viewport,
    x: wx - (anchorX - viewport.width / 2) / zoom,
    y: wy - (anchorY - viewport.height / 2) / zoom,
    zoom,
  };
}

/** Pan by a screen-pixel delta (background drag, arrow keys). */
export function panByScreenDelta(viewport: Viewport, dxPx: number, dyPx: number): Viewport {
  const zoom = safeZoom(viewport.zoom);
  return { ...viewport, x: viewport.x - dxPx / zoom, y: viewport.y - dyPx / zoom };
}

/** True when two viewports are equal within a tolerance. */
export function viewportsEqual(a: Viewport, b: Viewport, epsilon = 1e-6): boolean {
  return (
    a.width === b.width &&
    a.height === b.height &&
    Math.abs(a.x - b.x) <= epsilon &&
    Math.abs(a.y - b.y) <= epsilon &&
    Math.abs(safeZoom(a.zoom) - safeZoom(b.zoom)) <= epsilon
  );
}

export function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  if (value < min) return min;
  if (value > max) return max;
  return value;
}
