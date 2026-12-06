import type { AABB } from "@partitiongraph/geometry";
import { ScratchSet, SpatialHash } from "./spatial-hash.js";

/**
 * Broad-phase collision detection on top of the spatial hash.
 *
 * Emits candidate *pairs*; the narrow phase (exact polygon geometry) runs only on
 * those. Pairs are deduplicated with a symmetric key so the constraint solver
 * never sees both (a,b) and (b,a).
 */
export class BroadPhase {
  private readonly hash: SpatialHash;
  private readonly scratch = new ScratchSet();
  private readonly seen = new Set<number>();
  /** Pair key stride; safe for ids < 2^24. */
  private static readonly STRIDE = 1 << 24;

  constructor(cellSize: number) {
    this.hash = new SpatialHash({ cellSize });
  }

  get index(): SpatialHash {
    return this.hash;
  }

  insert(id: number, box: AABB): void {
    this.hash.insert(id, box);
  }

  update(id: number, box: AABB): void {
    this.hash.update(id, box);
  }

  remove(id: number): void {
    this.hash.remove(id);
  }

  clear(): void {
    this.hash.clear();
    this.seen.clear();
  }

  /** Rebuild the grid; call once per frame after mutations. */
  reindex(): void {
    this.hash.reindex();
  }

  /**
   * Collect every pair whose boxes come within `padding` of each other.
   *
   * @param padding extra clearance added around each box; pass `minimumSpacing`
   *        to find pairs close enough to violate separation, not only overlapping
   *        ones.
   * @param out receives a flat [idA, idB, idA, idB, ...] buffer, grown as needed.
   */
  collectPairs(padding: number, out: Int32Array = new Int32Array(1024)): Int32Array {
    this.seen.clear();
    let write = 0;
    const n = this.hash.size;
    const box: AABB = { minX: 0, minY: 0, maxX: 0, maxY: 0 };
    const ids = this.hash.allIds();
    for (const id of ids) {
      const b = this.hash.getBox(id, box);
      if (!b) continue;
      const query = {
        minX: b.minX - padding,
        minY: b.minY - padding,
        maxX: b.maxX + padding,
        maxY: b.maxY + padding,
      };
      this.hash.query(query, this.scratch);
      for (const other of this.scratch.items) {
        if (other === id) continue;
        const lo = id < other ? id : other;
        const hi = id < other ? other : id;
        const key = lo * BroadPhase.STRIDE + hi;
        if (this.seen.has(key)) continue;
        this.seen.add(key);
        if (write + 2 > out.length) {
          const bigger = new Int32Array(Math.max(16, out.length * 2));
          bigger.set(out);
          out = bigger;
        }
        out[write++] = lo;
        out[write++] = hi;
      }
    }
    void n;
    return out.subarray(0, write);
  }
}
