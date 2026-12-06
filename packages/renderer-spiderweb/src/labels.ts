import type { ClusterState, Viewport } from "@partitiongraph/core";
import type { RendererTheme } from "@partitiongraph/renderer";
import { worldToScreenX, worldToScreenY } from "./camera.js";

/**
 * Region labels for spiderweb.
 *
 * Honest shape: text is **not** a GPU glyph atlas. It is a transparent 2D canvas
 * layered above the WebGPU/WebGL2 canvas, redrawn only when the scene is redrawn
 * (a static frame skips both the GPU pass and this pass). That keeps the design
 * promise of the package (no sprite/texture atlas, no per-element scene graph)
 * while giving labels that stay crisp at any zoom and cost one 2D pass only when
 * something actually changed.
 *
 * Placement is a pure function so it can be unit-tested in Node without a canvas.
 */

export interface LabelPlacement {
  readonly text: string;
  /** Screen-space position in CSS pixels (text anchor: centre/middle). */
  readonly x: number;
  readonly y: number;
  /** Cluster id, kept so tests and callers can correlate. */
  readonly clusterId: number;
}

export interface LabelOptions {
  /** Below this zoom the labels are hidden: at far-out zooms they would overlap. */
  readonly minZoom?: number;
  /** Extra pixels between the cluster centroid and the text baseline. */
  readonly offsetY?: number;
  /** Reject labels whose anchor falls this far outside the viewport. */
  readonly margin?: number;
}

export const DEFAULT_LABEL_OPTIONS: Required<LabelOptions> = {
  minZoom: 0.08,
  offsetY: 0,
  margin: 48,
};

/**
 * Compute where each non-empty cluster label goes, in CSS pixel space.
 *
 * Rules (all unit-tested):
 *  - empty labels are skipped (the engine defaults a cluster label to "");
 *  - below `minZoom` nothing is emitted (labels would pile up);
 *  - anchors outside the viewport by more than `margin` px are dropped;
 *  - a label is anchored on its cluster's current centroid, which is what the
 *    region encloses (the engine guarantees containment, so the text sits inside
 *    its own region).
 */
export function labelPlacements(
  clusters: readonly ClusterState[],
  viewport: Viewport,
  options: LabelOptions = {}
): LabelPlacement[] {
  const opt = { ...DEFAULT_LABEL_OPTIONS, ...options };
  if (!(viewport.zoom >= opt.minZoom)) return [];
  const out: LabelPlacement[] = [];
  const minX = -opt.margin;
  const maxX = viewport.width + opt.margin;
  const minY = -opt.margin;
  const maxY = viewport.height + opt.margin;
  for (const c of clusters) {
    const text = c.label ?? "";
    if (text.length === 0) continue;
    const x = worldToScreenX(viewport, c.centroidX);
    const y = worldToScreenY(viewport, c.centroidY) + opt.offsetY;
    if (x < minX || x > maxX || y < minY || y > maxY) continue;
    out.push({ text, x, y, clusterId: c.id });
  }
  return out;
}

/** A transparent 2D canvas sitting above the GPU canvas. */
export class LabelLayer {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D | null;
  private width: number;
  private height: number;
  private dpr: number;
  private drawn = 0;

  constructor(container: HTMLElement, width: number, height: number, dpr: number) {
    // The overlay must be positioned against the container, which is often a plain
    // <div> (position: static). Promote it to relative so the overlay tracks it.
    if (typeof getComputedStyle === "function") {
      const pos = getComputedStyle(container).position;
      if (!pos || pos === "static") container.style.position = "relative";
    }
    const canvas = document.createElement("canvas");
    canvas.style.position = "absolute";
    canvas.style.left = "0";
    canvas.style.top = "0";
    canvas.style.pointerEvents = "none";
    canvas.style.zIndex = "1";
    container.appendChild(canvas);
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.width = Math.max(1, Math.floor(width));
    this.height = Math.max(1, Math.floor(height));
    this.dpr = dpr || 1;
    this.applySize();
  }

  /** Number of labels drawn by the last `draw` call (diagnostics / tests). */
  get labelCount(): number {
    return this.drawn;
  }

  get element(): HTMLCanvasElement {
    return this.canvas;
  }

  resize(width: number, height: number, dpr: number): void {
    this.width = Math.max(1, Math.floor(width));
    this.height = Math.max(1, Math.floor(height));
    this.dpr = dpr || 1;
    this.applySize();
  }

  private applySize(): void {
    this.canvas.width = Math.max(1, Math.floor(this.width * this.dpr));
    this.canvas.height = Math.max(1, Math.floor(this.height * this.dpr));
    this.canvas.style.width = this.width + "px";
    this.canvas.style.height = this.height + "px";
  }

  clear(): void {
    if (!this.ctx) return;
    this.ctx.setTransform(1, 0, 0, 1, 0, 0);
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this.drawn = 0;
  }

  draw(
    clusters: readonly ClusterState[],
    viewport: Viewport,
    theme: RendererTheme,
    options: LabelOptions = {}
  ): number {
    const ctx = this.ctx;
    if (!ctx) {
      this.drawn = 0;
      return 0;
    }
    const placements = labelPlacements(clusters, viewport, options);
    this.clear();
    if (placements.length === 0) return 0;

    // Font size in CSS pixels, converted by the device-pixel transform so text is
    // sharp on HiDPI displays without rebuilding an atlas.
    const fontSize = 12;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.font = `500 ${fontSize}px ${theme.fontFamily || "system-ui, sans-serif"}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineJoin = "round";

    // Halo in the page background colour: labels stay readable over nodes, edges
    // and region fills without a filled box that would hide geometry.
    const bg = theme.background || "#0f1117";
    ctx.strokeStyle = bg;
    ctx.lineWidth = 3;
    ctx.fillStyle = theme.labelColor || "#cbd5e1";
    ctx.globalAlpha = 0.95;

    for (const p of placements) {
      ctx.strokeText(p.text, p.x, p.y);
      ctx.fillText(p.text, p.x, p.y);
    }
    ctx.globalAlpha = 1;
    this.drawn = placements.length;
    return placements.length;
  }

  destroy(): void {
    this.clear();
    if (this.canvas.parentElement) this.canvas.parentElement.removeChild(this.canvas);
  }
}
