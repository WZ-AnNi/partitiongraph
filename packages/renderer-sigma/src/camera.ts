import type { AABB, Viewport } from "@partitiongraph/renderer";

/**
 * World <-> backend coordinate transform for the Sigma adapter.
 *
 * Sigma is configured in this adapter with `autoRescale: false`,
 * `stagePadding: 0` and `angle: 0`. With that configuration Sigma's own
 * normalization extent is exactly `[-width/2, width/2] x [-height/2, height/2]`,
 * so at camera ratio 1 one graph unit equals one CSS pixel and the graph origin
 * sits at the viewport centre. The camera then reads:
 *
 *   screenX = width/2  + (gx - camWorldX) / ratio
 *   screenY = height/2 - (gy - camWorldY) / ratio
 *
 * where `camWorld = (camera.x - 0.5, camera.y - 0.5) * max(width, height)`.
 * This was derived from sigma@4.0.6 `matrixFromCamera` +
 * `createNormalizationFunction` and is pinned by tests.
 *
 * The adapter stores world coordinates with Y pointing DOWN (screen convention,
 * matching core's `worldToScreen`), whereas Sigma's graph space has Y pointing
 * UP. {@link worldToGraph} / {@link graphToWorld} convert between the two, so
 * node positions handed to Sigma are `(worldX, -worldY)`.
 */

/**
 * Sigma's graph-space Y axis points up while world Y points down; the adapter
 * flips the sign when mirroring positions into the Graphology graph.
 */
export function worldToGraph(worldX: number, worldY: number): { x: number; y: number } {
  return { x: worldX, y: -worldY };
}

/** Inverse of {@link worldToGraph}. */
export function graphToWorld(graphX: number, graphY: number): { x: number; y: number } {
  return { x: graphX, y: -graphY };
}

/** Sigma's normalization uses `max(width, height)` as the reference span. */
export function normalizationSpan(width: number, height: number): number {
  return Math.max(width, height);
}

/** Camera state shape exposed by `sigma.getCamera().getState()`. */
export interface SigmaCameraState {
  readonly x: number;
  readonly y: number;
  readonly ratio: number;
  readonly angle: number;
}

/**
 * Convert the engine's {@link Viewport} into a Sigma camera state.
 *
 * `zoom` maps to `1 / ratio` because the adapter disables sigma's autoRescale:
 * a zoom of 1 means one world unit is one pixel, which is camera ratio 1.
 */
export function cameraFromViewport(viewport: Viewport): SigmaCameraState {
  const span = normalizationSpan(viewport.width, viewport.height);
  const zoom = viewport.zoom > 0 && Number.isFinite(viewport.zoom) ? viewport.zoom : 1;
  return {
    x: 0.5 + viewport.x / span,
    y: 0.5 - viewport.y / span,
    ratio: 1 / zoom,
    angle: 0,
  };
}

/**
 * Convert a Sigma camera state back into a {@link Viewport}.
 *
 * `dpr` is not part of Sigma's state, so the caller passes the value it wants
 * preserved.
 */
export function viewportFromCamera(camera: SigmaCameraState, width: number, height: number, dpr = 1): Viewport {
  const span = normalizationSpan(width, height);
  const ratio = camera.ratio > 0 && Number.isFinite(camera.ratio) ? camera.ratio : 1;
  return {
    x: (camera.x - 0.5) * span,
    y: (0.5 - camera.y) * span,
    zoom: 1 / ratio,
    width,
    height,
    dpr,
  };
}

/** World -> screen (CSS pixels, origin top-left). Mirrors core's worldToScreen. */
export function worldToScreen(viewport: Viewport, x: number, y: number): { x: number; y: number } {
  return {
    x: (x - viewport.x) * viewport.zoom + viewport.width / 2,
    y: (y - viewport.y) * viewport.zoom + viewport.height / 2,
  };
}

/** Screen (CSS pixels) -> world. Mirrors core's screenToWorld. */
export function screenToWorld(viewport: Viewport, x: number, y: number): { x: number; y: number } {
  return {
    x: (x - viewport.width / 2) / viewport.zoom + viewport.x,
    y: (y - viewport.height / 2) / viewport.zoom + viewport.y,
  };
}

/** Visible world rectangle, matching core's `viewportWorldBounds`. */
export function visibleWorldBounds(viewport: Viewport): AABB {
  const halfW = viewport.width / (2 * viewport.zoom);
  const halfH = viewport.height / (2 * viewport.zoom);
  return {
    minX: viewport.x - halfW,
    minY: viewport.y - halfH,
    maxX: viewport.x + halfW,
    maxY: viewport.y + halfH,
  };
}

/** True when a world-space circle intersects the viewport rectangle. */
export function circleIntersectsBounds(
  bounds: AABB,
  x: number,
  y: number,
  radius: number,
): boolean {
  return (
    x + radius >= bounds.minX &&
    x - radius <= bounds.maxX &&
    y + radius >= bounds.minY &&
    y - radius <= bounds.maxY
  );
}

/**
 * Sigma reports viewport coordinates relative to the container's bounding box,
 * which already excludes page scroll. Given a container offset (the difference
 * between the sigma canvas' client rect and the world whose origin the caller
 * uses), this maps a container-relative point into world space.
 */
export function containerPointToWorld(
  viewport: Viewport,
  containerX: number,
  containerY: number,
  offsetX = 0,
  offsetY = 0,
): { x: number; y: number } {
  return screenToWorld(viewport, containerX - offsetX, containerY - offsetY);
}
