import type { AABB, Viewport } from "@partitiongraph/renderer";

/**
 * Pure camera math for the G6 backend.
 *
 * Measured against G6 v5.1.1 (see the adapter integration test), G6's camera maps
 *
 *   screen = (world - focal) * zoom + position
 *
 * and, crucially, **`focal` is the world point displayed at the centre** while
 * `position` is the canvas centre in CSS pixels (with `z = 500`). That makes the
 * engine's {@link Viewport} — "the world point at the centre is `(x, y)`" — map
 * onto G6 almost directly:
 *
 *   focal    = (viewport.x, viewport.y, 0)
 *   position = (width / 2, height / 2, 500)
 *   zoom     = clamp(viewport.zoom)
 *
 * Everything here is pure and synchronous: no G6 import, no DOM, fully unit
 * tested. The adapter only writes these values onto the real camera.
 */

/** The z G6 uses for the default 2D camera position. */
export const CAMERA_Z = 500;

/** A G6 camera reading. Vectors are xyz because G6's camera is 3D. */
export interface BackendCamera {
  readonly zoom: number;
  /** World point shown at the centre of the viewport. */
  readonly focal: readonly [number, number, number];
  /** Canvas-space position of the camera, normally the canvas centre. */
  readonly position: readonly [number, number, number];
}

/** Viewport size in CSS pixels. */
export interface ViewportSize {
  readonly width: number;
  readonly height: number;
}

/** Minimum/maximum zoom the adapter allows; keeps the camera away from 0/Infinity. */
export const MIN_ZOOM = 0.02;
export const MAX_ZOOM = 64;

/** Clamp a zoom factor into the adapter's supported range. */
export function clampZoom(zoom: number, min = MIN_ZOOM, max = MAX_ZOOM): number {
  if (!Number.isFinite(zoom)) return min;
  if (zoom < min) return min;
  if (zoom > max) return max;
  return zoom;
}

/**
 * The camera state that displays `viewport` exactly.
 *
 * Writing these three values straight onto G6's camera is synchronous and exact;
 * going through `zoomTo` / `translateBy` instead leaves float residue and
 * resolves asynchronously, which would make `getViewport` racy.
 */
export function cameraFromViewport(viewport: Viewport, size?: ViewportSize): BackendCamera {
  const width = size?.width ?? viewport.width;
  const height = size?.height ?? viewport.height;
  return {
    zoom: clampZoom(viewport.zoom),
    focal: [viewport.x, viewport.y, 0],
    position: [width / 2, height / 2, CAMERA_Z],
  };
}

/** Screen (CSS px) position of a world point for a given camera. */
export function screenFromCamera(
  camera: BackendCamera,
  worldX: number,
  worldY: number,
): { x: number; y: number } {
  return {
    x: (worldX - camera.focal[0]) * camera.zoom + camera.position[0],
    y: (worldY - camera.focal[1]) * camera.zoom + camera.position[1],
  };
}

/** World position of a screen (CSS px) point for a given camera. */
export function worldFromCamera(
  camera: BackendCamera,
  screenX: number,
  screenY: number,
): { x: number; y: number } {
  return {
    x: (screenX - camera.position[0]) / camera.zoom + camera.focal[0],
    y: (screenY - camera.position[1]) / camera.zoom + camera.focal[1],
  };
}

/** World point currently displayed at the centre of the viewport. */
export function centreOfCamera(camera: BackendCamera, size: ViewportSize): { x: number; y: number } {
  return worldFromCamera(camera, size.width / 2, size.height / 2);
}

/**
 * Read a {@link Viewport} back out of a camera. This is the authoritative
 * reverse mapping: the adapter reports what G6 is showing, never what it merely
 * *asked* G6 to show.
 */
export function viewportFromCamera(camera: BackendCamera, size: ViewportSize, dpr = 1): Viewport {
  const centre = centreOfCamera(camera, size);
  return {
    x: centre.x,
    y: centre.y,
    zoom: camera.zoom,
    width: size.width,
    height: size.height,
    dpr,
  };
}

/**
 * Screen-space pan delta (for `graph.translateBy`) that centres the camera on
 * `(targetX, targetY)`.
 *
 * `translateBy(d)` shifts the drawing by `d` CSS pixels, moving the world point
 * at the centre by `-d / zoom`; solving for the target gives
 * `d = (centre - target) * zoom`.
 */
export function panDeltaToCentre(
  camera: BackendCamera,
  size: ViewportSize,
  targetX: number,
  targetY: number,
): [number, number] {
  const centre = centreOfCamera(camera, size);
  return [(centre.x - targetX) * camera.zoom, (centre.y - targetY) * camera.zoom];
}

/** True when the camera already shows `viewport` within `tolerance` screen pixels. */
export function cameraMatchesViewport(
  camera: BackendCamera,
  size: ViewportSize,
  viewport: Viewport,
  tolerance = 1e-3,
): boolean {
  if (Math.abs(camera.zoom - viewport.zoom) > Math.max(tolerance, tolerance * Math.abs(viewport.zoom))) {
    return false;
  }
  const actual = screenFromCamera(camera, viewport.x, viewport.y);
  return (
    Math.abs(actual.x - size.width / 2) <= tolerance &&
    Math.abs(actual.y - size.height / 2) <= tolerance
  );
}

/**
 * Zoom around a screen point, keeping the world point under that point fixed.
 * Used for wheel/keyboard zoom forwarding; returns the new viewport without
 * touching a backend.
 */
export function zoomViewportAt(
  viewport: Viewport,
  factor: number,
  screenX: number,
  screenY: number,
): Viewport {
  const previousZoom = viewport.zoom;
  const zoom = clampZoom(previousZoom * factor);
  const dx = screenX - viewport.width / 2;
  const dy = screenY - viewport.height / 2;
  // The world offset from the centre under the cursor is `dx / previousZoom`.
  // Keeping it fixed after zooming changes the centre by
  // `dx * (1/previousZoom - 1/zoom)`.
  const shift = 1 / previousZoom - 1 / zoom;
  return {
    ...viewport,
    zoom,
    x: viewport.x + dx * shift,
    y: viewport.y + dy * shift,
  };
}

/** Pan a viewport by a screen-space delta (drag gesture). */
export function panViewport(viewport: Viewport, dxScreen: number, dyScreen: number): Viewport {
  return {
    ...viewport,
    x: viewport.x - dxScreen / viewport.zoom,
    y: viewport.y - dyScreen / viewport.zoom,
  };
}

/**
 * Viewport that frames `bounds` inside `width` x `height` with the same padding
 * convention as the engine's `fittingViewport`, so "fit to view" is identical
 * across backends.
 */
export function fitViewport(bounds: AABB, width: number, height: number, padding = 1.1): Viewport {
  const w = Math.max(1, bounds.maxX - bounds.minX);
  const h = Math.max(1, bounds.maxY - bounds.minY);
  const zoom = clampZoom(Math.min(width / (w * padding), height / (h * padding)));
  return {
    x: (bounds.minX + bounds.maxX) / 2,
    y: (bounds.minY + bounds.maxY) / 2,
    zoom: Number.isFinite(zoom) && zoom > 0 ? zoom : 1,
    width,
    height,
    dpr: 1,
  };
}

/** Component-wise difference of two viewports. */
export function viewportDelta(a: Viewport, b: Viewport): {
  dx: number;
  dy: number;
  dZoom: number;
  dWidth: number;
  dHeight: number;
} {
  return {
    dx: a.x - b.x,
    dy: a.y - b.y,
    dZoom: a.zoom - b.zoom,
    dWidth: a.width - b.width,
    dHeight: a.height - b.height,
  };
}

/** True when two viewports describe the same camera within a tolerance. */
export function viewportEquals(a: Viewport, b: Viewport, tolerance = 1e-3): boolean {
  return (
    Math.abs(a.x - b.x) <= tolerance &&
    Math.abs(a.y - b.y) <= tolerance &&
    Math.abs(a.zoom - b.zoom) <= tolerance * Math.max(1, a.zoom) &&
    Math.abs(a.width - b.width) <= tolerance &&
    Math.abs(a.height - b.height) <= tolerance
  );
}
