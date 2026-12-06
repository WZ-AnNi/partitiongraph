import type { AABB } from "@partitiongraph/core";

/**
 * A scalar field sampled on a regular grid.
 *
 * The engine evaluates one scalar field **per cluster**; fields of different
 * clusters are never summed, because summing them would merge silhouettes and
 * destroy isolation. The grid is a plain `Float32Array` with origin/step metadata
 * so marching squares can walk it linearly.
 *
 * Precision note: `Float32Array` halves memory and improves cache locality vs
 * `Float64Array`, and the marching-squares interpolation tolerance is far coarser
 * than float32 epsilon, so the precision loss is irrelevant while the memory win
 * at 500 clusters x 100x100 cells is real.
 */
export class ScalarField {
  readonly cols: number;
  readonly rows: number;
  /** World coordinate of sample (0,0). */
  readonly originX: number;
  readonly originY: number;
  /** World distance between samples. */
  readonly stepX: number;
  readonly stepY: number;
  readonly values: Float32Array;

  constructor(cols: number, rows: number, originX: number, originY: number, stepX: number, stepY: number, values?: Float32Array) {
    this.cols = cols;
    this.rows = rows;
    this.originX = originX;
    this.originY = originY;
    this.stepX = stepX;
    this.stepY = stepY;
    this.values = values ?? new Float32Array(cols * rows);
  }

  static fromBounds(bounds: AABB, cellSize: number, maxCells = 512): ScalarField {
    const w = Math.max(bounds.maxX - bounds.minX, cellSize);
    const h = Math.max(bounds.maxY - bounds.minY, cellSize);
    let cols = Math.max(2, Math.ceil(w / cellSize));
    let rows = Math.max(2, Math.ceil(h / cellSize));
    // `maxCells` bounds the *longer axis* so the grid never explodes on a huge
    // extent. Enforce it on both axes after the aspect-preserving scale.
    if (cols > maxCells || rows > maxCells) {
      const scale = Math.min(maxCells / cols, maxCells / rows);
      cols = Math.max(2, Math.floor(cols * scale));
      rows = Math.max(2, Math.floor(rows * scale));
    }
    return new ScalarField(
      cols,
      rows,
      bounds.minX,
      bounds.minY,
      w / (cols - 1),
      h / (rows - 1)
    );
  }

  index(i: number, j: number): number {
    return j * this.cols + i;
  }

  get(i: number, j: number): number {
    if (i < 0 || j < 0 || i >= this.cols || j >= this.rows) return 0;
    return this.values[j * this.cols + i];
  }

  set(i: number, j: number, v: number): void {
    this.values[j * this.cols + i] = v;
  }

  /** World x of column `i`. */
  xAt(i: number): number {
    return this.originX + i * this.stepX;
  }

  /** World y of row `j`. */
  yAt(j: number): number {
    return this.originY + j * this.stepY;
  }

  bounds(): AABB {
    return {
      minX: this.originX,
      minY: this.originY,
      maxX: this.xAt(this.cols - 1),
      maxY: this.yAt(this.rows - 1),
    };
  }

  clear(): void {
    this.values.fill(0);
  }

  maxValue(): number {
    let m = -Infinity;
    const v = this.values;
    for (let i = 0; i < v.length; i++) if (v[i] > m) m = v[i];
    return m;
  }

  /** Bilinear sample at world coordinates. */
  sample(x: number, y: number): number {
    const fx = (x - this.originX) / this.stepX;
    const fy = (y - this.originY) / this.stepY;
    const i0 = Math.floor(fx);
    const j0 = Math.floor(fy);
    if (i0 < 0 || j0 < 0 || i0 >= this.cols - 1 || j0 >= this.rows - 1) {
      // Outside: clamp to the nearest sample.
      const ci = Math.min(this.cols - 1, Math.max(0, Math.round(fx)));
      const cj = Math.min(this.rows - 1, Math.max(0, Math.round(fy)));
      return this.values[cj * this.cols + ci];
    }
    const tx = fx - i0;
    const ty = fy - j0;
    const v00 = this.values[j0 * this.cols + i0];
    const v10 = this.values[j0 * this.cols + i0 + 1];
    const v01 = this.values[(j0 + 1) * this.cols + i0];
    const v11 = this.values[(j0 + 1) * this.cols + i0 + 1];
    const a = v00 + (v10 - v00) * tx;
    const b = v01 + (v11 - v01) * tx;
    return a + (b - a) * ty;
  }
}
