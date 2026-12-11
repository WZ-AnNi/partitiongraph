/**
 * Node hit-test grid.
 *
 * The adapter advertises nativeHitTesting:false because this is an adapter-side
 * acceleration structure (the contract only requires a correct hitTest). A uniform
 * grid keyed by an integer cell coordinate gives O(1) lookup; rebuilt only when node
 * positions change, then queried on pointer events (not per frame).
 */

export class NodeHitGrid {
  private cellSize = 32;
  private readonly cells = new Map<number, number[]>();
  private xs: Float64Array = new Float64Array(0);
  private ys: Float64Array = new Float64Array(0);
  private radii: Float64Array = new Float64Array(0);
  private ids: Int32Array = new Int32Array(0);
  private count = 0;

  rebuild(xs: Float64Array, ys: Float64Array, radii: Float64Array, ids: Int32Array, count: number): void {
    this.xs = xs;
    this.ys = ys;
    this.radii = radii;
    this.ids = ids;
    this.count = count;
    this.cells.clear();
    if (count === 0) return;
    let maxR = 1;
    for (let i = 0; i < count; i++) if (radii[i] > maxR) maxR = radii[i];
    // Cell at least as large as the biggest node, so one lookup covers any hit.
    this.cellSize = Math.max(8, maxR * 2);
    for (let i = 0; i < count; i++) {
      const key = this.key(xs[i], ys[i]);
      const list = this.cells.get(key);
      if (list) list.push(i);
      else this.cells.set(key, [i]);
    }
  }

  private key(x: number, y: number): number {
    const cx = Math.floor(x / this.cellSize);
    const cy = Math.floor(y / this.cellSize);
    // Collision-free for the coordinate ranges a graph uses; 2^20 cells per axis.
    return (cx + 1048576) * 2097152 + (cy + 1048576);
  }

  /**
   * Returns the id of the nearest node whose disc (expanded by `slop` world units)
   * contains the point, or null.
   *
   * `slop` exists because node discs are tiny at typical zoom: a 1px-radius node is
   * almost impossible to click, which made selection feel broken. The caller supplies
   * a slop derived from a fixed screen-pixel target so the hit area stays usable at
   * every zoom level.
   */
  hit(worldX: number, worldY: number, slop = 0): number | null {
    if (this.count === 0) return null;
    const cx = Math.floor(worldX / this.cellSize);
    const cy = Math.floor(worldY / this.cellSize);
    // A node centre can be up to one cell away and still contain the point.
    let bestId: number | null = null;
    let bestD2 = Infinity;
    for (let oy = -1; oy <= 1; oy++) {
      for (let ox = -1; ox <= 1; ox++) {
        const key = (cx + ox + 1048576) * 2097152 + (cy + oy + 1048576);
        const list = this.cells.get(key);
        if (!list) continue;
        for (const i of list) {
          const dx = worldX - this.xs[i];
          const dy = worldY - this.ys[i];
          const r = this.radii[i] + slop;
          if (dx * dx + dy * dy <= r * r) {
            const d2 = dx * dx + dy * dy;
            // Nearest centre wins; ties resolve to the lower id for determinism.
            if (d2 < bestD2 || (d2 === bestD2 && bestId !== null && this.ids[i] < bestId)) {
              bestD2 = d2;
              bestId = this.ids[i];
            }
          }
        }
      }
    }
    return bestId;
  }
}
