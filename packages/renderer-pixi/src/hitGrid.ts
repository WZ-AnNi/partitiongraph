/**
 * Uniform spatial grid over world space for fast node hit testing.
 *
 * Dependency free and unit tested in plain Node.
 *
 * ## Why a uniform grid rather than a quadtree
 *
 * After layout, partition-graph nodes are roughly uniformly dense, and the
 * dominant query is a single point ("what is under the cursor"). A uniform grid
 * answers that with a fixed, contiguous scan and no pointer chasing or
 * rebalancing. It is rebuilt only when positions move beyond a threshold (see
 * `PixiAdapter`), so its cost is fully amortised.
 *
 * ## Layout (CSR, three typed arrays)
 *
 * `cellStart[c]..cellStart[c+1]` indexes into `items`, which holds node *slots*
 * ordered by cell. Rebuild is counting-sort style: count, prefix-sum, scatter.
 * A query therefore touches contiguous memory only.
 *
 * ## Correctness detail: radius search must span cells
 *
 * A node's disc can cover a query point that sits in a neighbouring cell. The
 * grid therefore records `maxRadius` at build time and widens the query window
 * by `ceil(maxRadius / cellSize)` cells on each side. Skipping this is the classic
 * spatial-hash bug: clicks near a cell boundary silently miss wide nodes.
 */

export interface HitGridBuildStats {
  /** Cells along each axis. */
  readonly cols: number;
  readonly rows: number;
  /** World-space size of one cell (square). */
  readonly cellSize: number;
  /** World-space origin (min corner) of the grid. */
  readonly originX: number;
  readonly originY: number;
  /** Number of nodes inserted. */
  readonly count: number;
  /** Largest node radius seen at build time; drives the query window. */
  readonly maxRadius: number;
}

const EMPTY_STATS: HitGridBuildStats = {
  cols: 0,
  rows: 0,
  cellSize: 1,
  originX: 0,
  originY: 0,
  count: 0,
  maxRadius: 0,
};

export class HitGrid {
  private cols = 0;
  private rows = 0;
  private cellSize = 1;
  private originX = 0;
  private originY = 0;
  private maxRadius = 0;
  /** CSR offsets, length cols*rows + 1. */
  private cellStart: Int32Array = new Int32Array(1);
  /** Node slots ordered by cell. */
  private items: Int32Array = new Int32Array(0);
  private count = 0;
  /** Scratch buffer reused across rebuilds (no per-frame allocation). */
  private scratch: Int32Array = new Int32Array(0);

  /** Number of nodes currently indexed. */
  get size(): number {
    return this.count;
  }

  get cellCount(): number {
    return this.cols * this.rows;
  }

  get stats(): HitGridBuildStats {
    return {
      cols: this.cols,
      rows: this.rows,
      cellSize: this.cellSize,
      originX: this.originX,
      originY: this.originY,
      count: this.count,
      maxRadius: this.maxRadius,
    };
  }

  /**
   * Rebuild the grid from dense node arrays (`slot` order).
   *
   * `targetCellSize` is the desired world-space cell width, normally derived from
   * the average node radius so a cell holds a handful of nodes. The grid is padded
   * by `paddingWorld` so extreme nodes remain indexable. Cell count per axis is
   * capped so a pathological extent cannot allocate an enormous grid.
   */
  rebuild(
    xs: Float64Array,
    ys: Float64Array,
    radii: Float64Array,
    count: number,
    targetCellSize: number,
    paddingWorld: number
  ): HitGridBuildStats {
    this.count = count;
    if (count === 0) {
      this.cols = 0;
      this.rows = 0;
      this.cellSize = 1;
      this.originX = 0;
      this.originY = 0;
      this.maxRadius = 0;
      this.cellStart = new Int32Array(1);
      this.items = new Int32Array(0);
      return EMPTY_STATS;
    }

    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    let maxRadius = 0;
    for (let i = 0; i < count; i++) {
      const x = xs[i];
      const y = ys[i];
      const r = radii[i];
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (r > maxRadius) maxRadius = r;
    }
    if (!Number.isFinite(minX) || !Number.isFinite(maxX)) {
      minX = 0;
      minY = 0;
      maxX = 0;
      maxY = 0;
    }
    const pad = Number.isFinite(paddingWorld) && paddingWorld > 0 ? paddingWorld : Math.max(maxRadius, 1);
    minX -= pad;
    minY -= pad;
    maxX += pad;
    maxY += pad;

    const extentX = Math.max(maxX - minX, pad);
    const extentY = Math.max(maxY - minY, pad);
    const fallback = Math.max(extentX, extentY) / 32;
    const requested = Number.isFinite(targetCellSize) && targetCellSize > 0 ? targetCellSize : fallback;
    const maxCellsPerAxis = 1024;

    const cols = Math.max(1, Math.min(maxCellsPerAxis, Math.ceil(extentX / requested)));
    const rows = Math.max(1, Math.min(maxCellsPerAxis, Math.ceil(extentY / requested)));
    // Square-ish cells: use the larger of the two implied sizes so no cell is
    // smaller than requested (keeps the query window math simple and conservative).
    const cellSize = Math.max(extentX / cols, extentY / rows, Number.EPSILON);

    this.cols = cols;
    this.rows = rows;
    this.cellSize = cellSize;
    this.originX = minX;
    this.originY = minY;
    this.maxRadius = maxRadius;

    const cellTotal = cols * rows;
    if (this.scratch.length < cellTotal + 1) this.scratch = new Int32Array(cellTotal + 1);
    const cursor = this.scratch;
    cursor.fill(0, 0, cellTotal);

    // Pass 1: count per cell.
    for (let i = 0; i < count; i++) {
      cursor[this.cellIndexOf(xs[i], ys[i])]++;
    }

    // Prefix sum -> cellStart.
    if (this.cellStart.length < cellTotal + 1) this.cellStart = new Int32Array(cellTotal + 1);
    const start = this.cellStart;
    let running = 0;
    for (let c = 0; c < cellTotal; c++) {
      start[c] = running;
      running += cursor[c];
    }
    start[cellTotal] = running;

    // Pass 2: scatter node slots, reusing cursor as the write head.
    for (let c = 0; c < cellTotal; c++) cursor[c] = start[c];
    if (this.items.length < count) this.items = new Int32Array(count);
    const items = this.items;
    for (let i = 0; i < count; i++) {
      const c = this.cellIndexOf(xs[i], ys[i]);
      items[cursor[c]++] = i;
    }

    return this.stats;
  }

  /**
   * Node slot whose disc contains `(x, y)`, or -1.
   *
   * When several overlapping nodes contain the point, the one with the nearest
   * centre wins; ties break on the lower slot index so results are deterministic.
   */
  hit(xs: Float64Array, ys: Float64Array, radii: Float64Array, x: number, y: number): number {
    if (this.count === 0) return -1;
    const ring = this.queryRing();
    const cell = this.cellSize;
    const centreCol = Math.floor((x - this.originX) / cell);
    const centreRow = Math.floor((y - this.originY) / cell);

    const minCol = Math.max(0, centreCol - ring);
    const maxCol = Math.min(this.cols - 1, centreCol + ring);
    const minRow = Math.max(0, centreRow - ring);
    const maxRow = Math.min(this.rows - 1, centreRow + ring);

    let best = -1;
    let bestDistSq = Infinity;
    for (let row = minRow; row <= maxRow; row++) {
      const rowBase = row * this.cols;
      for (let col = minCol; col <= maxCol; col++) {
        const c = rowBase + col;
        const from = this.cellStart[c];
        const to = this.cellStart[c + 1];
        for (let k = from; k < to; k++) {
          const slot = this.items[k];
          const dx = xs[slot] - x;
          const dy = ys[slot] - y;
          const distSq = dx * dx + dy * dy;
          const r = radii[slot];
          if (distSq > r * r) continue;
          if (distSq < bestDistSq || (distSq === bestDistSq && (best === -1 || slot < best))) {
            bestDistSq = distSq;
            best = slot;
          }
        }
      }
    }
    return best;
  }

  /**
   * Node slot whose *centre* is nearest to `(x, y)` within `maxDistance`, or -1.
   *
   * Used for hover affordances where a small slack around the node is desirable.
   */
  nearest(
    xs: Float64Array,
    ys: Float64Array,
    x: number,
    y: number,
    maxDistance: number
  ): number {
    if (this.count === 0) return -1;
    const reach = Number.isFinite(maxDistance) && maxDistance > 0 ? maxDistance : 0;
    const cell = this.cellSize;
    const cellRing = Math.ceil(reach / cell);
    const ring = Math.max(this.queryRing(), cellRing);
    const centreCol = Math.floor((x - this.originX) / cell);
    const centreRow = Math.floor((y - this.originY) / cell);
    const minCol = Math.max(0, centreCol - ring);
    const maxCol = Math.min(this.cols - 1, centreCol + ring);
    const minRow = Math.max(0, centreRow - ring);
    const maxRow = Math.min(this.rows - 1, centreRow + ring);

    let best = -1;
    let bestDistSq = reach * reach;
    for (let row = minRow; row <= maxRow; row++) {
      const rowBase = row * this.cols;
      for (let col = minCol; col <= maxCol; col++) {
        const c = rowBase + col;
        const from = this.cellStart[c];
        const to = this.cellStart[c + 1];
        for (let k = from; k < to; k++) {
          const slot = this.items[k];
          const dx = xs[slot] - x;
          const dy = ys[slot] - y;
          const distSq = dx * dx + dy * dy;
          if (distSq < bestDistSq || (distSq === bestDistSq && (best === -1 || slot < best))) {
            bestDistSq = distSq;
            best = slot;
          }
        }
      }
    }
    return best;
  }

  /** Cell ring needed so that any node disc overlapping the query cell is seen. */
  private queryRing(): number {
    if (!Number.isFinite(this.maxRadius) || this.maxRadius <= 0) return 0;
    return Math.ceil(this.maxRadius / this.cellSize);
  }

  /** Cell index of a world point, clamped into range. */
  private cellIndexOf(x: number, y: number): number {
    const cell = this.cellSize;
    let col = Math.floor((x - this.originX) / cell);
    let row = Math.floor((y - this.originY) / cell);
    if (col < 0) col = 0;
    else if (col >= this.cols) col = this.cols - 1;
    if (row < 0) row = 0;
    else if (row >= this.rows) row = this.rows - 1;
    return row * this.cols + col;
  }

  /** Reset to empty, keeping allocations. */
  clear(): void {
    this.count = 0;
    this.cols = 0;
    this.rows = 0;
    this.cellSize = 1;
    this.originX = 0;
    this.originY = 0;
    this.maxRadius = 0;
    this.cellStart = new Int32Array(1);
    this.items = new Int32Array(0);
  }
}
