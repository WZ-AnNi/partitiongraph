import type { AABB } from "@partitiongraph/geometry";

/**
 * Uniform spatial hash — the primary broad-phase structure for the engine.
 *
 * Chosen over a quadtree for the hot path because:
 *  - item update is O(1) (a slot write), while quadtree update is O(log n) with
 *    node churn and per-node allocation;
 *  - it is cache-friendly: parallel typed arrays for item geometry plus a CSR
 *    bucket list;
 *  - it tolerates constantly-moving graph nodes without restructuring the tree.
 *
 * Data layout
 * -----------
 * Items live in parallel typed arrays (`ids`, `minX`, `minY`, `maxX`, `maxY`)
 * and buckets hold *slot indices* in a CSR bucket list. Removing an item swaps the
 * last slot into the hole, so insertion and removal never allocate.
 *
 * Index lifecycle
 * ---------------
 * `insert`/`update`/`remove` mutate the item arrays. Call {@link reindex} once
 * per frame after all mutations, then run any number of queries. This makes the
 * cost explicit and avoids hidden O(n) rebuilds inside a query.
 */

/** Reusable query result buffer, so hot loops do not allocate per frame. */
export class ScratchSet {
  readonly items: number[] = [];
  clear(): void {
    this.items.length = 0;
  }
  get size(): number {
    return this.items.length;
  }
}

export interface SpatialHashOptions {
  /** Target cell size in world units (~2x typical object extent). */
  readonly cellSize: number;
  /** Hard cap on grid cells (defensive against degenerate inputs). */
  readonly maxCells?: number;
}

export class SpatialHash {
  readonly cellSize: number;
  private readonly maxCells: number;

  private ids: Int32Array;
  private minX: Float64Array;
  private minY: Float64Array;
  private maxX: Float64Array;
  private maxY: Float64Array;
  private capacity: number;
  private count = 0;

  private readonly slotById = new Map<number, number>();

  private bucketStart = new Int32Array(1);
  private bucketItems = new Int32Array(0);
  private cols = 0;
  private rows = 0;
  private originX = 0;
  private originY = 0;
  private cellW = 1;
  private cellH = 1;
  private built = false;

  constructor(options: SpatialHashOptions) {
    this.cellSize = Math.max(1e-6, options.cellSize);
    this.maxCells = options.maxCells ?? 1 << 20;
    this.capacity = 64;
    this.ids = new Int32Array(this.capacity);
    this.minX = new Float64Array(this.capacity);
    this.minY = new Float64Array(this.capacity);
    this.maxX = new Float64Array(this.capacity);
    this.maxY = new Float64Array(this.capacity);
  }

  get size(): number {
    return this.count;
  }

  insert(id: number, box: AABB): boolean {
    if (this.slotById.has(id)) return false;
    if (this.count === this.capacity) this.grow();
    const slot = this.count++;
    this.setSlot(slot, id, box);
    this.slotById.set(id, slot);
    this.built = false;
    return true;
  }

  insertXY(id: number, cx: number, cy: number, halfExtent: number): boolean {
    return this.insert(id, {
      minX: cx - halfExtent,
      minY: cy - halfExtent,
      maxX: cx + halfExtent,
      maxY: cy + halfExtent,
    });
  }

  private setSlot(slot: number, id: number, box: AABB): void {
    this.ids[slot] = id;
    this.minX[slot] = box.minX;
    this.minY[slot] = box.minY;
    this.maxX[slot] = box.maxX;
    this.maxY[slot] = box.maxY;
  }

  remove(id: number): boolean {
    const slot = this.slotById.get(id);
    if (slot === undefined) return false;
    const last = this.count - 1;
    if (slot !== last) {
      const lastId = this.ids[last];
      this.ids[slot] = lastId;
      this.minX[slot] = this.minX[last];
      this.minY[slot] = this.minY[last];
      this.maxX[slot] = this.maxX[last];
      this.maxY[slot] = this.maxY[last];
      this.slotById.set(lastId, slot);
    }
    this.slotById.delete(id);
    this.count--;
    this.built = false;
    return true;
  }

  clear(): void {
    this.count = 0;
    this.slotById.clear();
    this.built = false;
    this.cols = 0;
    this.rows = 0;
    // Keep the bucket buffers: the engine clears and refills the same node set
    // every frame, and reallocating 20 KB of Int32Array per frame was avoidable GC
    // churn. `reindex` overwrites the used prefix and grows when needed.
  }

  update(id: number, box: AABB): boolean {
    const slot = this.slotById.get(id);
    if (slot === undefined) return this.insert(id, box);
    this.setSlot(slot, id, box);
    this.built = false;
    return true;
  }

  /**
   * Insert a point item without allocating an AABB.
   *
   * The collision projection inserts `n` points per call; the object literal per
   * `insert(id, { ... })` was pure GC pressure on a hot path.
   */
  insertPoint(id: number, x: number, y: number): boolean {
    if (this.slotById.has(id)) return false;
    if (this.count === this.capacity) this.grow();
    const slot = this.count;
    this.ids[slot] = id;
    this.minX[slot] = x;
    this.minY[slot] = y;
    this.maxX[slot] = x;
    this.maxY[slot] = y;
    this.slotById.set(id, slot);
    this.count++;
    this.built = false;
    return true;
  }

  /** Update a square box by id without allocating an AABB (inserts when absent). */
  updateBox(id: number, cx: number, cy: number, halfExtent: number): boolean {
    const slot = this.slotById.get(id);
    if (slot === undefined) return this.insertBox(id, cx, cy, halfExtent);
    this.minX[slot] = cx - halfExtent;
    this.minY[slot] = cy - halfExtent;
    this.maxX[slot] = cx + halfExtent;
    this.maxY[slot] = cy + halfExtent;
    this.built = false;
    return true;
  }

  /** Insert a square box centred at (cx, cy) without allocating an AABB. */
  insertBox(id: number, cx: number, cy: number, halfExtent: number): boolean {
    if (this.slotById.has(id)) return false;
    if (this.count === this.capacity) this.grow();
    const slot = this.count;
    this.ids[slot] = id;
    this.minX[slot] = cx - halfExtent;
    this.minY[slot] = cy - halfExtent;
    this.maxX[slot] = cx + halfExtent;
    this.maxY[slot] = cy + halfExtent;
    this.slotById.set(id, slot);
    this.count++;
    this.built = false;
    return true;
  }

  /**
   * Move an item that was inserted in slot order (slot index === insertion index).
   *
   * Used by the collision projection, which inserts every node exactly once in node
   * slot order and then nudges positions between passes. This bypasses the id ->
   * slot map entirely; it is not valid after a `remove` swapped slots.
   */
  setSlotPosition(slot: number, x: number, y: number): void {
    this.minX[slot] = x;
    this.minY[slot] = y;
    this.maxX[slot] = x;
    this.maxY[slot] = y;
    this.built = false;
  }

  /** O(1) geometry lookup by id. Returns null when absent. */
  getBox(id: number, out: AABB = { minX: 0, minY: 0, maxX: 0, maxY: 0 }): AABB | null {
    const slot = this.slotById.get(id);
    if (slot === undefined) return null;
    out.minX = this.minX[slot];
    out.minY = this.minY[slot];
    out.maxX = this.maxX[slot];
    out.maxY = this.maxY[slot];
    return out;
  }

  private grow(): void {
    const cap = this.capacity * 2;
    const ids = new Int32Array(cap);
    ids.set(this.ids);
    const a = new Float64Array(cap);
    a.set(this.minX);
    const b = new Float64Array(cap);
    b.set(this.minY);
    const c = new Float64Array(cap);
    c.set(this.maxX);
    const d = new Float64Array(cap);
    d.set(this.maxY);
    this.ids = ids;
    this.minX = a;
    this.minY = b;
    this.maxX = c;
    this.maxY = d;
    this.capacity = cap;
  }

  /**
   * Rebuild the CSR bucket grid from current item geometry.
   *
   * O(n + sum of per-item cell spans). Cell dimensions are derived from the
   * current extent and item count so the grid stays balanced as the graph grows.
   *
   * Allocation-free in steady state: bucket arrays are reused when their size is
   * unchanged. The three passes are written as flat loops (no per-cell callback)
   * because this runs once per frame and once per collision pass — the callback
   * form showed up as measurable allocation/closure overhead in profiles.
   */
  reindex(): void {
    const n = this.count;
    this.built = true;
    if (n === 0) {
      this.bucketStart = new Int32Array(1);
      this.bucketItems = new Int32Array(0);
      this.cols = 0;
      this.rows = 0;
      return;
    }
    let gMinX = Infinity;
    let gMinY = Infinity;
    let gMaxX = -Infinity;
    let gMaxY = -Infinity;
    const minX = this.minX;
    const minY = this.minY;
    const maxX = this.maxX;
    const maxY = this.maxY;
    for (let i = 0; i < n; i++) {
      const a = minX[i];
      const b = minY[i];
      const c = maxX[i];
      const d = maxY[i];
      if (a < gMinX) gMinX = a;
      if (b < gMinY) gMinY = b;
      if (c > gMaxX) gMaxX = c;
      if (d > gMaxY) gMaxY = d;
    }
    const w = Math.max(gMaxX - gMinX, this.cellSize);
    const h = Math.max(gMaxY - gMinY, this.cellSize);

    // Grid sizing rule: never make a cell *smaller* than `cellSize`, because the
    // caller chose that to match its query radius. Within that constraint, aim for
    // a cell that holds a handful of items (fewer buckets to scan per query while
    // keeping bucket occupancy low). Both bounds matter: too-small cells make a
    // large-radius query touch hundreds of empty buckets; too-large cells make
    // every query scan the whole population.
    const minCols = Math.max(1, Math.min(4096, Math.floor(w / this.cellSize)));
    const minRows = Math.max(1, Math.min(4096, Math.floor(h / this.cellSize)));
    let cols = Math.max(minCols, Math.min(4096, Math.round(Math.sqrt(n * (w / h)))));
    let rows = Math.max(minRows, Math.min(4096, Math.ceil(n / Math.max(1, cols))));
    const spanScale = Math.min(1, this.maxCells / (cols * rows));
    if (spanScale < 1) {
      cols = Math.max(minCols, Math.floor(cols * spanScale));
      rows = Math.max(minRows, Math.floor(rows * spanScale));
    }
    cols = Math.min(cols, 4096);
    rows = Math.min(rows, 4096);

    this.originX = gMinX;
    this.originY = gMinY;
    this.cols = cols;
    this.rows = rows;
    this.cellW = w / cols;
    this.cellH = h / rows;

    const cellCount = cols * rows;
    if (this.bucketStart.length < cellCount + 1) this.bucketStart = new Int32Array(cellCount + 1);
    const bucketStart = this.bucketStart;
    bucketStart.fill(0, 0, cellCount + 1);

    const invW = 1 / this.cellW;
    const invH = 1 / this.cellH;

    // Pass 1: total span count (inline, no callbacks).
    let total = 0;
    for (let i = 0; i < n; i++) {
      let c0 = ((minX[i] - gMinX) * invW) | 0;
      let c1 = ((maxX[i] - gMinX) * invW) | 0;
      let r0 = ((minY[i] - gMinY) * invH) | 0;
      let r1 = ((maxY[i] - gMinY) * invH) | 0;
      if (c0 < 0) c0 = 0; else if (c0 >= cols) c0 = cols - 1;
      if (c1 < 0) c1 = 0; else if (c1 >= cols) c1 = cols - 1;
      if (r0 < 0) r0 = 0; else if (r0 >= rows) r0 = rows - 1;
      if (r1 < 0) r1 = 0; else if (r1 >= rows) r1 = rows - 1;
      total += (c1 - c0 + 1) * (r1 - r0 + 1);
    }
    if (this.bucketItems.length < total) this.bucketItems = new Int32Array(total);
    const bucketItems = this.bucketItems;

    // Pass 2: count per cell (into bucketStart[cell+1]).
    for (let i = 0; i < n; i++) {
      let c0 = ((minX[i] - gMinX) * invW) | 0;
      let c1 = ((maxX[i] - gMinX) * invW) | 0;
      let r0 = ((minY[i] - gMinY) * invH) | 0;
      let r1 = ((maxY[i] - gMinY) * invH) | 0;
      if (c0 < 0) c0 = 0; else if (c0 >= cols) c0 = cols - 1;
      if (c1 < 0) c1 = 0; else if (c1 >= cols) c1 = cols - 1;
      if (r0 < 0) r0 = 0; else if (r0 >= rows) r0 = rows - 1;
      if (r1 < 0) r1 = 0; else if (r1 >= rows) r1 = rows - 1;
      for (let r = r0; r <= r1; r++) {
        const base = r * cols;
        for (let c = c0; c <= c1; c++) bucketStart[base + c + 1]++;
      }
    }
    for (let k = 0; k < cellCount; k++) bucketStart[k + 1] += bucketStart[k];

    // Pass 3: scatter using a cursor copy of bucketStart.
    if (!this.cursor || this.cursor.length < cellCount) this.cursor = new Int32Array(cellCount);
    const cursor = this.cursor;
    for (let k = 0; k < cellCount; k++) cursor[k] = bucketStart[k];
    for (let i = 0; i < n; i++) {
      let c0 = ((minX[i] - gMinX) * invW) | 0;
      let c1 = ((maxX[i] - gMinX) * invW) | 0;
      let r0 = ((minY[i] - gMinY) * invH) | 0;
      let r1 = ((maxY[i] - gMinY) * invH) | 0;
      if (c0 < 0) c0 = 0; else if (c0 >= cols) c0 = cols - 1;
      if (c1 < 0) c1 = 0; else if (c1 >= cols) c1 = cols - 1;
      if (r0 < 0) r0 = 0; else if (r0 >= rows) r0 = rows - 1;
      if (r1 < 0) r1 = 0; else if (r1 >= rows) r1 = rows - 1;
      for (let r = r0; r <= r1; r++) {
        const base = r * cols;
        for (let c = c0; c <= c1; c++) bucketItems[cursor[base + c]++] = i;
      }
    }
  }

  /**
   * Re-scatter the existing slots into the CURRENT grid, without recomputing the
   * grid's origin or dimensions.
   *
   * This exists for iterative solvers (the collision projection in `@partitiongraph/layout`)
   * that nudge node positions by a tiny amount many times per step: a full
   * {@link reindex} rescans the bounds, re-derives cols/rows and reallocates the
   * bucket arrays on every pass — measured at 31% of the projection cost across 24
   * passes at 5k nodes.
   *
   * Correctness: the grid geometry is only reused when every item still lies inside
   * the existing extent (checked in O(n), allocation-free). Otherwise this defers to
   * a full reindex, so a caller that moves an item far still gets correct results.
   * Small nudges keep the same extent, which is exactly the projection case.
   */
  reindexInPlace(): void {
    const n = this.count;
    if (n === 0 || this.cols === 0 || !Number.isFinite(this.originX)) {
      this.reindex();
      return;
    }
    const minX = this.minX;
    const minY = this.minY;
    const maxX = this.maxX;
    const maxY = this.maxY;
    const cols = this.cols;
    const rows = this.rows;
    const originX = this.originX;
    const originY = this.originY;
    const invW = 1 / this.cellW;
    const invH = 1 / this.cellH;
    const maxGridX = originX + cols * this.cellW;
    const maxGridY = originY + rows * this.cellH;
    // Extent guard: bail out to a full reindex if anything left the grid.
    for (let i = 0; i < n; i++) {
      if (minX[i] < originX || minY[i] < originY || maxX[i] > maxGridX || maxY[i] > maxGridY) {
        this.reindex();
        return;
      }
    }
    const cellCount = cols * rows;
    if (this.bucketStart.length < cellCount + 1) this.bucketStart = new Int32Array(cellCount + 1);
    const bucketStart = this.bucketStart;
    bucketStart.fill(0, 0, cellCount + 1);

    let total = 0;
    for (let i = 0; i < n; i++) {
      let c0 = ((minX[i] - originX) * invW) | 0;
      let c1 = ((maxX[i] - originX) * invW) | 0;
      let r0 = ((minY[i] - originY) * invH) | 0;
      let r1 = ((maxY[i] - originY) * invH) | 0;
      if (c0 < 0) c0 = 0; else if (c0 >= cols) c0 = cols - 1;
      if (c1 < 0) c1 = 0; else if (c1 >= cols) c1 = cols - 1;
      if (r0 < 0) r0 = 0; else if (r0 >= rows) r0 = rows - 1;
      if (r1 < 0) r1 = 0; else if (r1 >= rows) r1 = rows - 1;
      total += (c1 - c0 + 1) * (r1 - r0 + 1);
    }
    if (this.bucketItems.length < total) this.bucketItems = new Int32Array(total);
    const bucketItems = this.bucketItems;

    for (let i = 0; i < n; i++) {
      let c0 = ((minX[i] - originX) * invW) | 0;
      let c1 = ((maxX[i] - originX) * invW) | 0;
      let r0 = ((minY[i] - originY) * invH) | 0;
      let r1 = ((maxY[i] - originY) * invH) | 0;
      if (c0 < 0) c0 = 0; else if (c0 >= cols) c0 = cols - 1;
      if (c1 < 0) c1 = 0; else if (c1 >= cols) c1 = cols - 1;
      if (r0 < 0) r0 = 0; else if (r0 >= rows) r0 = rows - 1;
      if (r1 < 0) r1 = 0; else if (r1 >= rows) r1 = rows - 1;
      for (let r = r0; r <= r1; r++) {
        const base = r * cols;
        for (let c = c0; c <= c1; c++) bucketStart[base + c + 1]++;
      }
    }
    for (let k = 0; k < cellCount; k++) bucketStart[k + 1] += bucketStart[k];

    if (!this.cursor || this.cursor.length < cellCount) this.cursor = new Int32Array(cellCount);
    const cursor = this.cursor;
    for (let k = 0; k < cellCount; k++) cursor[k] = bucketStart[k];
    for (let i = 0; i < n; i++) {
      let c0 = ((minX[i] - originX) * invW) | 0;
      let c1 = ((maxX[i] - originX) * invW) | 0;
      let r0 = ((minY[i] - originY) * invH) | 0;
      let r1 = ((maxY[i] - originY) * invH) | 0;
      if (c0 < 0) c0 = 0; else if (c0 >= cols) c0 = cols - 1;
      if (c1 < 0) c1 = 0; else if (c1 >= cols) c1 = cols - 1;
      if (r0 < 0) r0 = 0; else if (r0 >= rows) r0 = rows - 1;
      if (r1 < 0) r1 = 0; else if (r1 >= rows) r1 = rows - 1;
      for (let r = r0; r <= r1; r++) {
        const base = r * cols;
        for (let c = c0; c <= c1; c++) bucketItems[cursor[base + c]++] = i;
      }
    }
    this.built = true;
  }

  private cursor: Int32Array | null = null;

  /**
   * Query ids whose AABB intersects `box`.
   * Automatically indexes once if {@link reindex} was not called after mutation.
   */
  query(box: AABB, out: ScratchSet = new ScratchSet()): ScratchSet {
    out.clear();
    if (this.count === 0) return out;
    if (!this.built) this.reindex();
    if (this.cols === 0) return out;
    const cols = this.cols;
    const rows = this.rows;
    const c0 = Math.max(0, Math.min(cols - 1, Math.floor((box.minX - this.originX) / this.cellW)));
    const c1 = Math.max(0, Math.min(cols - 1, Math.floor((box.maxX - this.originX) / this.cellW)));
    const r0 = Math.max(0, Math.min(rows - 1, Math.floor((box.minY - this.originY) / this.cellH)));
    const r1 = Math.max(0, Math.min(rows - 1, Math.floor((box.maxY - this.originY) / this.cellH)));

    // Deduplicate slots that span multiple queried cells. A small stamp array is
    // cheaper than a Set for the common case.
    if (this.stamp.length < this.count) this.stamp = new Uint32Array(this.capacity);
    const stamp = this.stamp;
    const gen = ++this.stampGen;

    for (let r = r0; r <= r1; r++) {
      for (let c = c0; c <= c1; c++) {
        const k = r * cols + c;
        const s = this.bucketStart[k];
        const e = this.bucketStart[k + 1];
        for (let p = s; p < e; p++) {
          const slot = this.bucketItems[p];
          if (stamp[slot] === gen) continue;
          stamp[slot] = gen;
          if (
            this.maxX[slot] < box.minX ||
            this.minX[slot] > box.maxX ||
            this.maxY[slot] < box.minY ||
            this.minY[slot] > box.maxY
          ) {
            continue;
          }
          out.items.push(this.ids[slot]);
        }
      }
    }
    return out;
  }

  private stamp = new Uint32Array(64);
  private stampGen = 0;

  queryCircle(cx: number, cy: number, radius: number, out: ScratchSet = new ScratchSet()): ScratchSet {
    return this.query({ minX: cx - radius, minY: cy - radius, maxX: cx + radius, maxY: cy + radius }, out);
  }

  /**
   * Allocation-free circle query.
   *
   * Identical result to {@link queryCircle}, but takes the bounds as numbers and reuses
   * one scratch box owned by this instance. The force step calls this ~n times per
   * frame (20k at large scale); the object literal per call in `queryCircle` was a
   * measurable share of the step's cost through GC pressure alone.
   */
  queryCircleInto(cx: number, cy: number, radius: number, out: ScratchSet): ScratchSet {
    const box = this.scratchBox;
    box.minX = cx - radius;
    box.minY = cy - radius;
    box.maxX = cx + radius;
    box.maxY = cy + radius;
    return this.query(box, out);
  }

  private readonly scratchBox: AABB = { minX: 0, minY: 0, maxX: 0, maxY: 0 };

  /**
   * Circle query that only returns items whose SLOT is greater than `minSlot`.
   *
   * The force step evaluates each unordered pair once, using the node's array slot as
   * the tiebreak. Doing that filter inside the scan instead of in the caller skips
   * roughly half of all candidates at the source: measured at 20k nodes, 2.35M
   * candidates were enumerated to produce 1.17M pairs, so ~1.18M were pure overhead.
   *
   * Slots (not ids) are compared because `slot` is the position in the caller's node
   * arrays, which is what the pair loop indexes. Items are stored by slot, so this is
   * a single integer compare on data already in hand.
   */
  queryCircleAfterSlot(cx: number, cy: number, radius: number, minSlot: number, out: ScratchSet): ScratchSet {
    const box = this.scratchBox;
    box.minX = cx - radius;
    box.minY = cy - radius;
    box.maxX = cx + radius;
    box.maxY = cy + radius;
    out.clear();
    if (this.count === 0) return out;
    if (!this.built) this.reindex();
    if (this.cols === 0) return out;
    const cols = this.cols;
    const rows = this.rows;
    const c0 = Math.max(0, Math.min(cols - 1, Math.floor((box.minX - this.originX) / this.cellW)));
    const c1 = Math.max(0, Math.min(cols - 1, Math.floor((box.maxX - this.originX) / this.cellW)));
    const r0 = Math.max(0, Math.min(rows - 1, Math.floor((box.minY - this.originY) / this.cellH)));
    const r1 = Math.max(0, Math.min(rows - 1, Math.floor((box.maxY - this.originY) / this.cellH)));
    if (this.stamp.length < this.count) this.stamp = new Uint32Array(this.capacity);
    const stamp = this.stamp;
    const gen = ++this.stampGen;
    const bucketStart = this.bucketStart;
    const bucketItems = this.bucketItems;
    for (let r = r0; r <= r1; r++) {
      for (let c = c0; c <= c1; c++) {
        const k = r * cols + c;
        const e = bucketStart[k + 1];
        for (let p = bucketStart[k]; p < e; p++) {
          const slot = bucketItems[p];
          if (slot <= minSlot) continue; // half the candidates die here, before dedup
          if (stamp[slot] === gen) continue;
          stamp[slot] = gen;
          if (
            this.maxX[slot] < box.minX ||
            this.minX[slot] > box.maxX ||
            this.maxY[slot] < box.minY ||
            this.minY[slot] > box.maxY
          ) {
            continue;
          }
          out.items.push(this.ids[slot]);
        }
      }
    }
    return out;
  }

  /**
   * Allocation-free, id-free variant of {@link queryCircleAfterSlot}: writes the
   * matching SLOT indices straight into `out` and returns the count.
   *
   * The force step only ever needs the slot (it indexes the caller's typed arrays
   * by it), so going through ids forced a per-candidate `ids[slot]` read, an
   * `items.push` into a growable JS array, and then a `slotById[id]` lookup to get
   * the slot back. Profiling put that round trip at the top of the whole frame.
   * `out` must have room for at least `size` entries.
   */
  querySlotsAfterSlot(
    cx: number,
    cy: number,
    radius: number,
    minSlot: number,
    out: Int32Array,
    /**
     * When false, skip the per-item AABB test. Callers must then reject false
     * positives with their own exact distance test. Touched cells always contain
     * every item whose indexed AABB intersects the box, so this is safe; it just
     * trades four random geometry reads per candidate for a few more candidates.
     */
    filterBox = true
  ): number {
    if (this.count === 0) return 0;
    if (!this.built) this.reindex();
    if (this.cols === 0) return 0;
    const box = this.scratchBox;
    box.minX = cx - radius;
    box.minY = cy - radius;
    box.maxX = cx + radius;
    box.maxY = cy + radius;
    const cols = this.cols;
    const rows = this.rows;
    const c0 = Math.max(0, Math.min(cols - 1, Math.floor((box.minX - this.originX) / this.cellW)));
    const c1 = Math.max(0, Math.min(cols - 1, Math.floor((box.maxX - this.originX) / this.cellW)));
    const r0 = Math.max(0, Math.min(rows - 1, Math.floor((box.minY - this.originY) / this.cellH)));
    const r1 = Math.max(0, Math.min(rows - 1, Math.floor((box.maxY - this.originY) / this.cellH)));
    if (this.stamp.length < this.count) this.stamp = new Uint32Array(this.capacity);
    const stamp = this.stamp;
    const gen = ++this.stampGen;
    const bucketStart = this.bucketStart;
    const bucketItems = this.bucketItems;
    const minX = this.minX;
    const minY = this.minY;
    const maxX = this.maxX;
    const maxY = this.maxY;
    let n = 0;
    for (let r = r0; r <= r1; r++) {
      const rowBase = r * cols;
      for (let c = c0; c <= c1; c++) {
        const k = rowBase + c;
        const e = bucketStart[k + 1];
        for (let p = bucketStart[k]; p < e; p++) {
          const slot = bucketItems[p];
          if (slot <= minSlot) continue;
          if (stamp[slot] === gen) continue;
          stamp[slot] = gen;
          if (filterBox && (maxX[slot] < box.minX || minX[slot] > box.maxX || maxY[slot] < box.minY || minY[slot] > box.maxY)) {
            continue;
          }
          out[n++] = slot;
        }
      }
    }
    return n;
  }

  /**
   * Allocation-free box query that writes SLOT indices into `out`.
   * Used by the collision projection, which also only needs slots.
   */
  querySlotsBox(minXb: number, minYb: number, maxXb: number, maxYb: number, out: Int32Array, filterBox = true): number {
    if (this.count === 0) return 0;
    if (!this.built) this.reindex();
    if (this.cols === 0) return 0;
    const cols = this.cols;
    const rows = this.rows;
    const c0 = Math.max(0, Math.min(cols - 1, Math.floor((minXb - this.originX) / this.cellW)));
    const c1 = Math.max(0, Math.min(cols - 1, Math.floor((maxXb - this.originX) / this.cellW)));
    const r0 = Math.max(0, Math.min(rows - 1, Math.floor((minYb - this.originY) / this.cellH)));
    const r1 = Math.max(0, Math.min(rows - 1, Math.floor((maxYb - this.originY) / this.cellH)));
    if (this.stamp.length < this.count) this.stamp = new Uint32Array(this.capacity);
    const stamp = this.stamp;
    const gen = ++this.stampGen;
    const bucketStart = this.bucketStart;
    const bucketItems = this.bucketItems;
    const minX = this.minX;
    const minY = this.minY;
    const maxX = this.maxX;
    const maxY = this.maxY;
    let n = 0;
    for (let r = r0; r <= r1; r++) {
      const rowBase = r * cols;
      for (let c = c0; c <= c1; c++) {
        const k = rowBase + c;
        const e = bucketStart[k + 1];
        for (let p = bucketStart[k]; p < e; p++) {
          const slot = bucketItems[p];
          if (stamp[slot] === gen) continue;
          stamp[slot] = gen;
          if (filterBox && (maxX[slot] < minXb || minX[slot] > maxXb || maxY[slot] < minYb || minY[slot] > maxYb)) continue;
          out[n++] = slot;
        }
      }
    }
    return n;
  }

  forEach(fn: (id: number, minX: number, minY: number, maxX: number, maxY: number) => void): void {
    for (let i = 0; i < this.count; i++) fn(this.ids[i], this.minX[i], this.minY[i], this.maxX[i], this.maxY[i]);
  }

  allIds(out: number[] = []): number[] {
    out.length = 0;
    for (let i = 0; i < this.count; i++) out.push(this.ids[i]);
    return out;
  }

  /** Diagnostics: grid dimensions and fill factor. */
  stats(): { count: number; cols: number; rows: number; cells: number; occupancy: number } {
    const cells = this.cols * this.rows;
    let used = 0;
    for (let k = 0; k < cells; k++) if (this.bucketStart[k + 1] > this.bucketStart[k]) used++;
    return { count: this.count, cols: this.cols, rows: this.rows, cells, occupancy: cells === 0 ? 0 : used / cells };
  }
}
