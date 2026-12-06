import type { AABB, RegionGeometry, RendererTheme, Vec2 } from "@partitiongraph/renderer";
import { REGION_TYPE, regionKey, type NodeStyleSpec } from "./g6-data.js";

/**
 * Pure region geometry for the G6 backend.
 *
 * Regions are drawn from `frame.regions[].visualContour` — the smoothed organic
 * contour produced by core — and never from invented shapes. When
 * `theme.showHardBoundary` is on, `hardBoundary` is emitted as a *second*,
 * separate stroke so the isolation proof stays visible next to the pretty edge.
 *
 * This module only turns world-space polygons into SVG path strings and colours;
 * it does not import G6.
 */

/** Style payload for the adapter's custom region node. */
export interface RegionStyleSpec {
  x: number;
  y: number;
  /** SVG path data for the visual contour, in region-local coordinates. */
  d: string;
  /** SVG path data for the hard boundary, or "" when it must not be drawn. */
  hardD: string;
  fill: string;
  fillOpacity: number;
  stroke: string;
  lineWidth: number;
  hardStroke: string;
  hardLineWidth: number;
  hardLineDash: number;
  zIndex: number;
}

/** A G6 node datum carrying a region. */
export interface RegionDatumSpec {
  readonly id: string;
  readonly type: string;
  readonly style: RegionStyleSpec;
}

/** The point of a polygon the region element is anchored at. */
export function regionAnchor(points: readonly Vec2[]): { x: number; y: number } {
  if (points.length === 0) return { x: 0, y: 0 };
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < points.length; i++) {
    sx += points[i].x;
    sy += points[i].y;
  }
  return { x: sx / points.length, y: sy / points.length };
}

/**
 * Convert a world-space polygon into SVG path data relative to `(originX, originY)`.
 *
 * The path is built from straight segments between the published contour points:
 * core already smoothed the contour, so re-smoothing here would move the region
 * away from the geometry the validator approved. Very short duplicate segments
 * are dropped so a dense contour does not emit a path longer than it needs.
 */
export function polygonPathData(points: readonly Vec2[], originX: number, originY: number, epsilon = 1e-4): string {
  if (points.length < 3) return "";
  const parts: string[] = [];
  let lastX = Number.NaN;
  let lastY = Number.NaN;
  for (let i = 0; i < points.length; i++) {
    const x = points[i].x - originX;
    const y = points[i].y - originY;
    if (!Number.isFinite(x) || !Number.isFinite(y)) return "";
    if (i > 0 && Math.abs(x - lastX) <= epsilon && Math.abs(y - lastY) <= epsilon) continue;
    parts.push(i === 0 ? `M ${fmt(x)} ${fmt(y)}` : `L ${fmt(x)} ${fmt(y)}`);
    lastX = x;
    lastY = y;
  }
  if (parts.length < 3) return "";
  parts.push("Z");
  return parts.join(" ");
}

/** Compact number formatting: 3 decimals is sub-pixel at any sane zoom. */
function fmt(value: number): string {
  const rounded = Math.round(value * 1000) / 1000;
  return String(rounded);
}

/** Rotate through the theme's region palettes by region index. */
export function regionColors(
  regionId: number,
  index: number,
  theme: RendererTheme,
): { fill: string; stroke: string } {
  const paletteLength = theme.regionFill.length;
  const strokeLength = theme.regionStroke.length;
  const fillIndex = paletteLength > 0 ? index % paletteLength : 0;
  const strokeIndex = strokeLength > 0 ? index % strokeLength : 0;
  void regionId;
  return {
    fill: paletteLength > 0 ? theme.regionFill[fillIndex] : "transparent",
    stroke: strokeLength > 0 ? theme.regionStroke[strokeIndex] : "transparent",
  };
}

/**
 * Build the style for one region.
 *
 * The element is anchored at the contour centroid and the path is expressed
 * relative to it, so G6's camera transform applies to a shape whose local origin
 * is inside the polygon — important because G6 culls and hit-tests by bbox, and
 * a shape local to its own centroid has a tight, correct bbox.
 */
export function regionStyle(
  region: RegionGeometry,
  index: number,
  theme: RendererTheme,
  showHardBoundary: boolean,
): RegionStyleSpec {
  const anchor = regionAnchor(region.visualContour.length >= 3 ? region.visualContour : region.hardBoundary);
  const d = polygonPathData(region.visualContour, anchor.x, anchor.y);
  const hardD = showHardBoundary ? polygonPathData(region.hardBoundary, anchor.x, anchor.y) : "";
  const { fill, stroke } = regionColors(region.regionId, index, theme);
  return {
    x: anchor.x,
    y: anchor.y,
    d,
    hardD,
    fill,
    fillOpacity: theme.regionFillOpacity,
    stroke,
    lineWidth: 1.5,
    hardStroke: theme.hardBoundaryColor,
    hardLineWidth: 1,
    hardLineDash: 4,
    zIndex: 0,
  };
}

/** Node datum for a region element. */
export function toRegionDatum(
  region: RegionGeometry,
  index: number,
  theme: RendererTheme,
  showHardBoundary: boolean,
): RegionDatumSpec {
  return {
    id: regionKey(region.regionId),
    type: REGION_TYPE,
    style: regionStyle(region, index, theme, showHardBoundary),
  };
}

/** Convert every region in a frame. Regions with degenerate contours are skipped. */
export function toRegionData(
  regions: readonly RegionGeometry[],
  theme: RendererTheme,
  showHardBoundary: boolean,
): RegionDatumSpec[] {
  const out: RegionDatumSpec[] = [];
  for (let i = 0; i < regions.length; i++) {
    const style = regionStyle(regions[i], i, theme, showHardBoundary);
    if (style.d === "") continue;
    out.push({ id: regionKey(regions[i].regionId), type: REGION_TYPE, style });
  }
  return out;
}

/**
 * Region draw order: regions are painted behind nodes, and a stable sort by
 * region id keeps overlapping regions from flickering between frames.
 */
export function regionZIndex(regionCount: number): number {
  return -1000 - regionCount;
}

/** Bounds of a region's visual contour, used when a frame omits region bounds. */
export function contourBounds(points: readonly Vec2[]): AABB {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  if (!Number.isFinite(minX)) return { minX: 0, minY: 0, maxX: 0, maxY: 0 };
  return { minX, minY, maxX, maxY };
}

/** True when a region's contour can be filled at all. */
export function isRenderableRegion(region: RegionGeometry): boolean {
  return region.visualContour.length >= 3 || region.hardBoundary.length >= 3;
}

/** Cheap fingerprint of a region's geometry, so unchanged regions skip re-upload. */
export function regionFingerprint(region: RegionGeometry): string {
  return `${region.regionId}:${region.version}:${region.visualClamped ? 1 : 0}`;
}

/** Human-readable description of a region used in diagnostics. */
export function describeRegion(region: RegionGeometry): string {
  const size = region.bounds
    ? `${(region.bounds.maxX - region.bounds.minX).toFixed(1)}x${(region.bounds.maxY - region.bounds.minY).toFixed(1)}`
    : "?";
  return `region ${region.regionId} v${region.version} ${size} area=${region.area.toFixed(1)}`;
}

/** Style fragment for a region label (kept separate from the shape). */
export function regionLabelStyle(theme: RendererTheme): NodeStyleSpec_Like {
  return {
    fill: theme.labelColor,
    fontFamily: theme.fontFamily,
  };
}

/** Only the subset of node style a label needs; keeps the helper dependency-free. */
export interface NodeStyleSpec_Like {
  fill: string;
  fontFamily: string;
}
