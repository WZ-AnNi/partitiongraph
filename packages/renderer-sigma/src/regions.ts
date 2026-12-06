import type { RegionGeometry, RendererTheme, Viewport } from "@partitiongraph/renderer";
import { worldToScreen } from "./camera.js";

/**
 * Region overlay rendering for the Sigma adapter.
 *
 * Sigma has no region layer, so regions are drawn on a plain 2D canvas layered
 * over (or under) the WebGL stage. This module keeps the drawing logic free of
 * any DOM access: it receives a minimal 2D-context interface, so the geometry and
 * styling decisions can be unit-tested with a recording fake.
 *
 * The overlay uses exactly the engine's {@link Viewport} and core's
 * `worldToScreen`, so it pans and zooms in lock-step with Sigma (whose camera
 * the adapter keeps in sync — see camera.ts).
 */

/** The subset of CanvasRenderingContext2D the overlay needs. */
export interface OverlayContext {
  save(): void;
  restore(): void;
  clearRect(x: number, y: number, w: number, h: number): void;
  beginPath(): void;
  moveTo(x: number, y: number): void;
  lineTo(x: number, y: number): void;
  closePath(): void;
  fill(): void;
  stroke(): void;
  setLineDash(segments: number[]): void;
  fillStyle: string | CanvasGradient | CanvasPattern;
  strokeStyle: string | CanvasGradient | CanvasPattern;
  lineWidth: number;
  globalAlpha: number;
  lineJoin: CanvasLineJoin;
}

/** One styled contour ready to be painted. */
export interface ContourDraw {
  readonly points: readonly { x: number; y: number }[];
  readonly fill: string;
  readonly stroke: string;
  readonly fillOpacity: number;
  readonly strokeWidth: number;
  readonly dash: readonly number[];
}

/** Convert a region's world-space contour into a screen-space draw command. */
export function contourDrawFor(
  region: RegionGeometry,
  viewport: Viewport,
  fill: string,
  stroke: string,
  fillOpacity: number,
  strokeWidth = 1.5,
): ContourDraw {
  return {
    points: projectContour(region.visualContour, viewport),
    fill,
    stroke,
    fillOpacity,
    strokeWidth,
    dash: [],
  };
}

/** Project a world-space point list into screen space for the given viewport. */
export function projectContour(
  points: readonly { x: number; y: number }[],
  viewport: Viewport,
): { x: number; y: number }[] {
  const out: { x: number; y: number }[] = new Array(points.length);
  for (let i = 0; i < points.length; i++) out[i] = worldToScreen(viewport, points[i].x, points[i].y);
  return out;
}

/**
 * Build every draw command for a frame.
 *
 * `visualContour` is always drawn. When the theme enables `showHardBoundary`,
 * `hardBoundary` is emitted as an additional dashed stroke — never substituted
 * for the visual contour and never invented.
 */
export function buildRegionDraws(
  regions: readonly RegionGeometry[],
  viewport: Viewport,
  theme: RendererTheme,
): ContourDraw[] {
  const draws: ContourDraw[] = [];
  for (let i = 0; i < regions.length; i++) {
    const region = regions[i];
    const fill = theme.regionFill.length > 0 ? theme.regionFill[i % theme.regionFill.length] : "transparent";
    const stroke = theme.regionStroke.length > 0 ? theme.regionStroke[i % theme.regionStroke.length] : "transparent";
    draws.push(contourDrawFor(region, viewport, fill, stroke, theme.regionFillOpacity));
    if (theme.showHardBoundary) {
      draws.push({
        points: projectContour(region.hardBoundary, viewport),
        fill: "transparent",
        stroke: theme.hardBoundaryColor,
        fillOpacity: 0,
        strokeWidth: 1,
        dash: [6, 4],
      });
    }
  }
  return draws;
}

/** Paint one contour into the given 2D context. */
export function drawContour(ctx: OverlayContext, draw: ContourDraw): void {
  const points = draw.points;
  if (points.length < 3) return;
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(points[0].x, points[0].y);
  for (let i = 1; i < points.length; i++) ctx.lineTo(points[i].x, points[i].y);
  ctx.closePath();
  const hasFill = draw.fill !== "transparent" && draw.fillOpacity > 0;
  if (hasFill) {
    ctx.globalAlpha = draw.fillOpacity;
    ctx.fillStyle = draw.fill;
    ctx.fill();
  }
  if (draw.stroke !== "transparent" && draw.strokeWidth > 0) {
    ctx.globalAlpha = 1;
    ctx.strokeStyle = draw.stroke;
    ctx.lineWidth = draw.strokeWidth;
    ctx.lineJoin = "round";
    if (draw.dash.length > 0) ctx.setLineDash([...draw.dash]);
    ctx.stroke();
  }
  ctx.restore();
}

/** Paint a whole frame's regions. */
export function drawRegions(ctx: OverlayContext, draws: readonly ContourDraw[], width: number, height: number): void {
  ctx.clearRect(0, 0, width, height);
  for (const draw of draws) drawContour(ctx, draw);
}

/** Total number of screen vertices across all draw commands (a cheap cost meter). */
export function vertexCount(draws: readonly ContourDraw[]): number {
  let total = 0;
  for (const draw of draws) total += draw.points.length;
  return total;
}

/**
 * Resize a canvas' backing store for `dpr` and return the CSS-pixel size the
 * caller should draw in. Kept dependency-free so it can run against jsdom.
 */
export function prepareOverlayCanvas(
  canvas: { width: number; height: number; style: { width: string; height: string } },
  width: number,
  height: number,
  dpr: number,
): { cssWidth: number; cssHeight: number; dpr: number } {
  const safeDpr = dpr > 0 && Number.isFinite(dpr) ? dpr : 1;
  const pixelWidth = Math.max(1, Math.round(width * safeDpr));
  const pixelHeight = Math.max(1, Math.round(height * safeDpr));
  if (canvas.width !== pixelWidth) canvas.width = pixelWidth;
  if (canvas.height !== pixelHeight) canvas.height = pixelHeight;
  canvas.style.width = width + "px";
  canvas.style.height = height + "px";
  return { cssWidth: width, cssHeight: height, dpr: safeDpr };
}
