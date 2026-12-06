import type { AABB } from "@partitiongraph/geometry";

/**
 * Dynamic loose quadtree for hierarchical spatial queries.
 *
 * Used where the engine needs *level-of-detail* spatial reasoning rather than
 * flat proximity tests — e.g. finding which clusters a viewport overlaps, or
 * computing adaptive bubble-field sampling density.
 *
 * Nodes are pooled and reused; `clear()` resets the pool without deallocating.
 * Items are stored in leaves only; a leaf splits when it exceeds `maxItems`.
 */

export interface QuadtreeOptions {
  readonly bounds: AABB;
  readonly maxItems?: number;
  readonly maxDepth?: number;
}

interface Node {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  depth: number;
  children: [Node, Node, Node, Node] | null;
  /** Item slots stored in this node (leaves only). */
  items: number[];
}

interface Item {
  id: number;
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

export class Quadtree {
  private readonly root: Node;
  private readonly maxItems: number;
  private readonly maxDepth: number;
  private readonly items: Item[] = [];
  private readonly slotById = new Map<number, number>();
  private readonly pool: Node[] = [];

  constructor(options: QuadtreeOptions) {
    this.maxItems = options.maxItems ?? 8;
    this.maxDepth = options.maxDepth ?? 8;
    const b = options.bounds;
    this.root = this.newNode(b.minX, b.minY, b.maxX, b.maxY, 0);
  }

  private newNode(minX: number, minY: number, maxX: number, maxY: number, depth: number): Node {
    const pooled = this.pool.pop();
    if (pooled) {
      pooled.minX = minX;
      pooled.minY = minY;
      pooled.maxX = maxX;
      pooled.maxY = maxY;
      pooled.depth = depth;
      pooled.children = null;
      pooled.items.length = 0;
      return pooled;
    }
    return { minX, minY, maxX, maxY, depth, children: null, items: [] };
  }

  get size(): number {
    return this.items.length;
  }

  insert(id: number, box: AABB): boolean {
    if (this.slotById.has(id)) return false;
    const slot = this.items.length;
    this.items.push({ id, minX: box.minX, minY: box.minY, maxX: box.maxX, maxY: box.maxY });
    this.slotById.set(id, slot);
    this.insertInto(this.root, slot);
    return true;
  }

  private insertInto(node: Node, slot: number): void {
    // Depth-first descend while the item fits entirely in one child quadrant.
    let current = node;
    while (current.children) {
      const child = this.childFor(current, slot);
      if (!child) break;
      current = child;
    }
    current.items.push(slot);
    // Split only leaves that still overflow. `split` redistributes the node's own
    // items into its children and keeps the ones that straddle a quadrant
    // boundary, so this never recurses into the same node again.
    if (current.items.length > this.maxItems && current.depth < this.maxDepth) {
      this.split(current);
      // Items that straddle a boundary stay in `current`; items that moved into a
      // child may now overflow that child, so push them down one more level.
      const overflowed = current.items;
      if (overflowed.length > this.maxItems && current.children) {
        const moved = overflowed.splice(0, overflowed.length);
        for (const s of moved) {
          const child = this.childFor(current, s);
          if (child) this.insertInto(child, s);
          else current.items.push(s);
        }
      }
    }
  }

  private childFor(node: Node, slot: number): Node | null {
    const it = this.items[slot];
    const children = node.children;
    if (!children) return null;
    const midX = (node.minX + node.maxX) / 2;
    const midY = (node.minY + node.maxY) / 2;
    // Only place in a child when the item is fully within one quadrant.
    if (it.maxX <= midX) {
      if (it.maxY <= midY) return children[0];
      if (it.minY >= midY) return children[2];
      return null;
    }
    if (it.minX >= midX) {
      if (it.maxY <= midY) return children[1];
      if (it.minY >= midY) return children[3];
      return null;
    }
    return null;
  }

  private split(node: Node): void {
    const midX = (node.minX + node.maxX) / 2;
    const midY = (node.minY + node.maxY) / 2;
    const d = node.depth + 1;
    node.children = [
      this.newNode(node.minX, node.minY, midX, midY, d),
      this.newNode(midX, node.minY, node.maxX, midY, d),
      this.newNode(node.minX, midY, midX, node.maxY, d),
      this.newNode(midX, midY, node.maxX, node.maxY, d),
    ];
    const existing = node.items;
    node.items = [];
    for (const slot of existing) {
      const child = this.childFor(node, slot);
      if (child) this.insertInto(child, slot);
      else node.items.push(slot);
    }
  }

  remove(id: number): boolean {
    const slot = this.slotById.get(id);
    if (slot === undefined) return false;
    const removed = this.removeFrom(this.root, slot);
    this.slotById.delete(id);
    void removed;
    return true;
  }

  private removeFrom(node: Node, slot: number): boolean {
    const idx = node.items.indexOf(slot);
    if (idx >= 0) {
      node.items.splice(idx, 1);
      return true;
    }
    if (node.children) {
      for (const c of node.children) if (this.removeFrom(c, slot)) return true;
    }
    return false;
  }

  /** Re-insert an item after its geometry changed. */
  update(id: number, box: AABB): boolean {
    const slot = this.slotById.get(id);
    if (slot === undefined) return this.insert(id, box);
    this.removeFrom(this.root, slot);
    const it = this.items[slot];
    it.minX = box.minX;
    it.minY = box.minY;
    it.maxX = box.maxX;
    it.maxY = box.maxY;
    this.insertInto(this.root, slot);
    return true;
  }

  clear(): void {
    this.items.length = 0;
    this.slotById.clear();
    // Recycle descendants only. The root must never enter the pool: it is a
    // permanent field, and pooling it would let a later insert pop it and attach
    // it below itself, creating a cycle.
    if (this.root.children) {
      for (const c of this.root.children) this.release(c);
      this.root.children = null;
    }
    this.root.items.length = 0;
  }

  private release(node: Node): void {
    if (node.children) {
      for (const c of node.children) this.release(c);
      node.children = null;
    }
    node.items.length = 0;
    if (this.pool.length < 4096) this.pool.push(node);
  }

  /** All ids whose AABB intersects `box`. */
  query(box: AABB, out: number[] = []): number[] {
    out.length = 0;
    this.queryNode(this.root, box, out);
    return out;
  }

  private queryNode(node: Node, box: AABB, out: number[]): void {
    if (node.maxX < box.minX || node.minX > box.maxX || node.maxY < box.minY || node.minY > box.maxY) return;
    for (const slot of node.items) {
      const it = this.items[slot];
      if (it.maxX < box.minX || it.minX > box.maxX || it.maxY < box.minY || it.minY > box.maxY) continue;
      out.push(it.id);
    }
    if (node.children) for (const c of node.children) this.queryNode(c, box, out);
  }

  /** Items in the same leaf/sibling region as the given box — cheap neighbour candidate set. */
  queryNeighbours(box: AABB, out: number[] = []): number[] {
    const pad = Math.max(box.maxX - box.minX, box.maxY - box.minY);
    return this.query(
      { minX: box.minX - pad, minY: box.minY - pad, maxX: box.maxX + pad, maxY: box.maxY + pad },
      out
    );
  }

  depthOfTree(): { nodes: number; maxDepth: number; leaves: number } {
    let nodes = 0;
    let leaves = 0;
    let maxDepth = 0;
    const walk = (n: Node) => {
      nodes++;
      if (n.depth > maxDepth) maxDepth = n.depth;
      if (n.children) for (const c of n.children) walk(c);
      else leaves++;
    };
    walk(this.root);
    return { nodes, maxDepth, leaves };
  }
}
