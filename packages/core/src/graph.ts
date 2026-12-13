import type { AABB, ClusterId, EdgeId, NodeId } from "./types.js";

/**
 * The graph store.
 *
 * Design constraints that shaped this class:
 *
 *  - **No renderer coupling.** Nothing here knows about canvases, DOM or a
 *    specific library. A renderer receives an immutable {@link GraphSnapshot}.
 *  - **Hot-loop friendly.** Node state lives in parallel typed arrays
 *    (`Float64Array` for positions/velocities, `Int32Array` for ids and cluster
 *    assignment) so the force solver walks contiguous memory.
 *  - **Incremental by default.** Every mutation bumps a version and records the
 *    affected id in a dirty set. Consumers (layout, shape, renderers) read the
 *    dirty set instead of diffing the whole graph. `clearDirty()` is the only
 *    place that resets it, so a slow consumer can never miss an update.
 *  - **Stable numeric ids.** Ids are dense integers assigned by the store, which
 *    makes them directly usable as array indices and spatial-hash keys.
 */

/** Per-node structural flags. */
export const NodeFlag = {
  None: 0,
  /** Node cannot be moved by the layout solver. */
  Fixed: 1,
  /** Node is currently selected/highlighted (renderer hint only). */
  Selected: 2,
  /** Node is being dragged by the user. */
  Dragging: 4,
  /** Node is hidden from rendering (still participates in layout). */
  Hidden: 8,
} as const;

export interface NodeInit {
  readonly id?: NodeId;
  readonly x: number;
  readonly y: number;
  readonly radius?: number;
  readonly mass?: number;
  readonly cluster?: ClusterId;
  readonly flags?: number;
  readonly vx?: number;
  readonly vy?: number;
  /** Arbitrary user payload; never inspected by the engine. */
  readonly data?: unknown;
}

export interface EdgeInit {
  readonly id?: EdgeId;
  readonly source: NodeId;
  readonly target: NodeId;
  readonly weight?: number;
  /** Free-form edge type tag (e.g. "dependency", "call"). */
  readonly kind?: string;
  readonly data?: unknown;
}

export interface ClusterInit {
  readonly id?: ClusterId;
  readonly label?: string;
  /** Desired centroid. When undefined the layout derives it from members. */
  readonly targetX?: number;
  readonly targetY?: number;
  /** Weight of the cluster's pull toward `target`. */
  readonly attraction?: number;
  /** Repulsion strength against other clusters. */
  readonly repulsion?: number;
  /** Extra padding around the member set for the bubble field. */
  readonly padding?: number;
  /** Bubble-field influence radius (sigma) multiplier. */
  readonly sigmaScale?: number;
  readonly data?: unknown;
}

export interface ClusterState {
  readonly id: ClusterId;
  readonly label: string;
  readonly members: readonly NodeId[];
  readonly targetX: number;
  readonly targetY: number;
  readonly attraction: number;
  readonly repulsion: number;
  readonly padding: number;
  readonly sigmaScale: number;
  /** Derived: current centroid of member positions. */
  readonly centroidX: number;
  readonly centroidY: number;
  /** Derived: bounding box of members expanded by radius. */
  readonly bounds: AABB;
  readonly version: number;
  readonly data?: unknown;
}

/** Immutable view of the graph handed to renderers and outer systems. */
export interface GraphSnapshot {
  readonly nodes: readonly NodeView[];
  readonly edges: readonly EdgeView[];
  readonly clusters: readonly ClusterState[];
  readonly nodeCount: number;
  readonly edgeCount: number;
  readonly clusterCount: number;
  readonly version: number;
  readonly bounds: AABB;
}

export interface NodeView {
  readonly id: NodeId;
  readonly x: number;
  readonly y: number;
  readonly radius: number;
  readonly mass: number;
  readonly cluster: ClusterId;
  readonly flags: number;
  readonly data?: unknown;
}

export interface EdgeView {
  readonly id: EdgeId;
  readonly source: NodeId;
  readonly target: NodeId;
  readonly weight: number;
  readonly kind?: string | undefined;
  readonly data?: unknown;
}

const DEFAULT_RADIUS = 4;
const DEFAULT_MASS = 1;

export class Graph {
  // --- Node SoA (grown geometrically) ---
  private capacity = 0;
  nodeCount = 0;
  private nodeIds!: Int32Array;
  private nodeX!: Float64Array;
  private nodeY!: Float64Array;
  private nodeVx!: Float64Array;
  private nodeVy!: Float64Array;
  private nodeRadius!: Float64Array;
  private nodeMass!: Float64Array;
  private nodeCluster!: Int32Array;
  private nodeFlags!: Int32Array;
  private nodeData: unknown[] = [];
  /** Dense slot index by node id (-1 when absent). */
  private readonly nodeSlot = new Map<NodeId, number>();
  /** Reverse: id at each slot. */
  private nodeIdAt: number[] = [];

  // --- Edges (adjacency in CSR, rebuilt lazily) ---
  edgeCount = 0;
  /**
   * Immutable edge views reused across snapshots. Node motion changes only node
   * views; an edge add/remove invalidates this. At 15k edges this is the bulk of a
   * snapshot's allocations, and the engine now snapshots once per frame to keep the
   * published state fresh (invariant S10).
   */
  private cachedEdgeViews: EdgeView[] | null = null;
  private edgeIds: number[] = [];
  private edgeSource: number[] = [];
  private edgeTarget: number[] = [];
  private edgeWeight: number[] = [];
  private edgeKind: (string | undefined)[] = [];
  private edgeData: unknown[] = [];
  private readonly edgeSlot = new Map<EdgeId, number>();
  private outgoing: number[][] = [];
  private incoming: number[][] = [];
  private adjacencyDirty = true;

  // --- Clusters ---
  clusterCount = 0;
  private clusterIds: number[] = [];
  private clusterLabel: string[] = [];
  private clusterTargetX: number[] = [];
  private clusterTargetY: number[] = [];
  private clusterAttraction: number[] = [];
  private clusterRepulsion: number[] = [];
  private clusterPadding: number[] = [];
  private clusterSigma: number[] = [];
  private clusterMembers: Set<number>[] = [];
  private clusterData: unknown[] = [];
  private readonly clusterSlot = new Map<ClusterId, number>();
  private clusterVersion: number[] = [];
  private clusterCentroidX: number[] = [];
  private clusterCentroidY: number[] = [];
  private clusterBoundsCache: AABB[] = [];

  // --- Versioning / dirty tracking ---
  private _version = 0;
  private nextNodeId = 0;
  private nextEdgeId = 0;
  private nextClusterId = 0;

  private dirtyNodes = new Set<NodeId>();
  private dirtyEdges = new Set<EdgeId>();
  private dirtyClusters = new Set<ClusterId>();
  /** Nodes whose *position* changed since the last clear (subset of dirtyNodes). */
  private movedNodes = new Set<NodeId>();
  private structureDirty = false;

  constructor(initialCapacity = 1024) {
    this.allocate(Math.max(16, initialCapacity));
  }

  // ------------------------------------------------------------------
  // Node API
  // ------------------------------------------------------------------

  private allocate(capacity: number): void {
    const next = new Float64Array(capacity);
    if (this.capacity > 0) next.set(this.nodeX.subarray(0, this.nodeCount));
    this.nodeX = next;
    const ny = new Float64Array(capacity);
    if (this.capacity > 0) ny.set(this.nodeY.subarray(0, this.nodeCount));
    this.nodeY = ny;
    const vx = new Float64Array(capacity);
    if (this.capacity > 0) vx.set(this.nodeVx.subarray(0, this.nodeCount));
    this.nodeVx = vx;
    const vy = new Float64Array(capacity);
    if (this.capacity > 0) vy.set(this.nodeVy.subarray(0, this.nodeCount));
    this.nodeVy = vy;
    const r = new Float64Array(capacity);
    if (this.capacity > 0) r.set(this.nodeRadius.subarray(0, this.nodeCount));
    this.nodeRadius = r;
    const m = new Float64Array(capacity);
    if (this.capacity > 0) m.set(this.nodeMass.subarray(0, this.nodeCount));
    this.nodeMass = m;
    const c = new Int32Array(capacity);
    if (this.capacity > 0) c.set(this.nodeCluster.subarray(0, this.nodeCount));
    this.nodeCluster = c;
    const f = new Int32Array(capacity);
    if (this.capacity > 0) f.set(this.nodeFlags.subarray(0, this.nodeCount));
    this.nodeFlags = f;
    const ids = new Int32Array(capacity);
    if (this.capacity > 0) ids.set(this.nodeIds.subarray(0, this.nodeCount));
    this.nodeIds = ids;
    this.capacity = capacity;
  }

  addNode(init: NodeInit): NodeId {
    if (this.nodeCount === this.capacity) this.allocate(this.capacity * 2);
    const slot = this.nodeCount++;
    const id = init.id ?? this.nextNodeId++;
    if (id >= this.nextNodeId) this.nextNodeId = id + 1;
    if (this.nodeSlot.has(id)) throw new Error(`duplicate node id ${id}`);
    this.nodeSlot.set(id, slot);
    this.nodeIdAt[slot] = id;
    this.nodeIds[slot] = id;
    this.nodeX[slot] = init.x;
    this.nodeY[slot] = init.y;
    this.nodeVx[slot] = init.vx ?? 0;
    this.nodeVy[slot] = init.vy ?? 0;
    this.nodeRadius[slot] = init.radius ?? DEFAULT_RADIUS;
    this.nodeMass[slot] = Math.max(1e-6, init.mass ?? DEFAULT_MASS);
    this.nodeCluster[slot] = init.cluster ?? -1;
    this.nodeFlags[slot] = init.flags ?? 0;
    this.nodeData[slot] = init.data;
    this.dirtyNodes.add(id);
    this.movedNodes.add(id);
    this.structureDirty = true;
    this._version++;
    if (init.cluster !== undefined && init.cluster >= 0) this.addMember(init.cluster, id);
    if (this.outgoing.length <= slot) {
      this.outgoing.length = slot + 1;
      this.incoming.length = slot + 1;
    }
    if (!this.outgoing[slot]) this.outgoing[slot] = [];
    if (!this.incoming[slot]) this.incoming[slot] = [];
    return id;
  }

  private slotOf(id: NodeId): number {
    const s = this.nodeSlot.get(id);
    if (s === undefined) throw new Error(`unknown node ${id}`);
    return s;
  }

  hasNode(id: NodeId): boolean {
    return this.nodeSlot.has(id);
  }

  nodeSlotIndex(id: NodeId): number {
    return this.slotOf(id);
  }

  getNodeX(id: NodeId): number {
    return this.nodeX[this.slotOf(id)];
  }
  getNodeY(id: NodeId): number {
    return this.nodeY[this.slotOf(id)];
  }
  getNodeRadius(id: NodeId): number {
    return this.nodeRadius[this.slotOf(id)];
  }
  getNodeMass(id: NodeId): number {
    return this.nodeMass[this.slotOf(id)];
  }
  getNodeCluster(id: NodeId): ClusterId {
    return this.nodeCluster[this.slotOf(id)];
  }
  getNodeFlags(id: NodeId): number {
    return this.nodeFlags[this.slotOf(id)];
  }
  isNodeFixed(id: NodeId): boolean {
    return (this.nodeFlags[this.slotOf(id)] & NodeFlag.Fixed) !== 0;
  }

  setNodePosition(id: NodeId, x: number, y: number): void {
    const s = this.slotOf(id);
    if (this.nodeX[s] === x && this.nodeY[s] === y) return;
    this.nodeX[s] = x;
    this.nodeY[s] = y;
    this.nodeVx[s] = 0;
    this.nodeVy[s] = 0;
    this.dirtyNodes.add(id);
    this.movedNodes.add(id);
    this._version++;
  }

  setNodeVelocity(id: NodeId, vx: number, vy: number): void {
    const s = this.slotOf(id);
    this.nodeVx[s] = vx;
    this.nodeVy[s] = vy;
  }

  getNodeVelocity(id: NodeId): { vx: number; vy: number } {
    const s = this.slotOf(id);
    return { vx: this.nodeVx[s], vy: this.nodeVy[s] };
  }

  setNodeFlags(id: NodeId, flags: number): void {
    const s = this.slotOf(id);
    if (this.nodeFlags[s] === flags) return;
    this.nodeFlags[s] = flags;
    this.dirtyNodes.add(id);
    this._version++;
  }

  setNodeFixed(id: NodeId, fixed: boolean): void {
    const s = this.slotOf(id);
    const flags = fixed ? this.nodeFlags[s] | NodeFlag.Fixed : this.nodeFlags[s] & ~NodeFlag.Fixed;
    this.setNodeFlags(id, flags);
  }

  /** Move a node into a cluster (or out of any when `cluster < 0`). */
  assignNodeToCluster(id: NodeId, cluster: ClusterId): void {
    const s = this.slotOf(id);
    const prev = this.nodeCluster[s];
    if (prev === cluster) return;
    if (prev >= 0) this.removeMember(prev, id);
    this.nodeCluster[s] = cluster;
    if (cluster >= 0) this.addMember(cluster, id);
    this.dirtyNodes.add(id);
    this.structureDirty = true;
    this._version++;
  }

  removeNode(id: NodeId): boolean {
    const slot = this.nodeSlot.get(id);
    if (slot === undefined) return false;
    const last = this.nodeCount - 1;
    if (slot !== last) {
      const lastId = this.nodeIdAt[last];
      this.nodeIdAt[slot] = lastId;
      this.nodeIds[slot] = lastId;
      this.nodeX[slot] = this.nodeX[last];
      this.nodeY[slot] = this.nodeY[last];
      this.nodeVx[slot] = this.nodeVx[last];
      this.nodeVy[slot] = this.nodeVy[last];
      this.nodeRadius[slot] = this.nodeRadius[last];
      this.nodeMass[slot] = this.nodeMass[last];
      this.nodeCluster[slot] = this.nodeCluster[last];
      this.nodeFlags[slot] = this.nodeFlags[last];
      this.nodeData[slot] = this.nodeData[last];
      const o = this.outgoing[last];
      const i = this.incoming[last];
      this.outgoing[slot] = o;
      this.incoming[slot] = i;
      this.nodeSlot.set(lastId, slot);
    }
    this.outgoing.length = last;
    this.incoming.length = last;
    this.nodeSlot.delete(id);
    this.nodeIdAt.length = last;
    this.nodeCount--;
    const cluster = this.nodeCluster[slot] ?? -1;
    if (cluster >= 0) this.removeMember(cluster, id);
    // Drop incident edges.
    for (let e = this.edgeCount - 1; e >= 0; e--) {
      if (this.edgeSource[e] === id || this.edgeTarget[e] === id) this.removeEdgeAt(e);
    }
    this.dirtyNodes.add(id);
    this.structureDirty = true;
    this._version++;
    return true;
  }

  // ------------------------------------------------------------------
  // Edge API
  // ------------------------------------------------------------------

  addEdge(init: EdgeInit): EdgeId {
    if (!this.nodeSlot.has(init.source)) throw new Error(`edge source ${init.source} missing`);
    if (!this.nodeSlot.has(init.target)) throw new Error(`edge target ${init.target} missing`);
    const id = init.id ?? this.nextEdgeId++;
    if (id >= this.nextEdgeId) this.nextEdgeId = id + 1;
    if (this.edgeSlot.has(id)) throw new Error(`duplicate edge id ${id}`);
    const slot = this.edgeCount++;
    this.edgeSlot.set(id, slot);
    this.edgeIds[slot] = id;
    this.edgeSource[slot] = init.source;
    this.edgeTarget[slot] = init.target;
    this.edgeWeight[slot] = init.weight ?? 1;
    this.edgeKind[slot] = init.kind;
    this.edgeData[slot] = init.data;
    this.cachedEdgeViews = null;
    this.adjacencyDirty = true;
    this.dirtyEdges.add(id);
    this.structureDirty = true;
    this._version++;
    return id;
  }

  hasEdge(id: EdgeId): boolean {
    return this.edgeSlot.has(id);
  }

  removeEdge(id: EdgeId): boolean {
    const slot = this.edgeSlot.get(id);
    if (slot === undefined) return false;
    this.removeEdgeAt(slot);
    return true;
  }

  private removeEdgeAt(slot: number): void {
    this.cachedEdgeViews = null;
    const id = this.edgeIds[slot];
    const last = this.edgeCount - 1;
    if (slot !== last) {
      this.edgeIds[slot] = this.edgeIds[last];
      this.edgeSource[slot] = this.edgeSource[last];
      this.edgeTarget[slot] = this.edgeTarget[last];
      this.edgeWeight[slot] = this.edgeWeight[last];
      this.edgeKind[slot] = this.edgeKind[last];
      this.edgeData[slot] = this.edgeData[last];
      this.edgeSlot.set(this.edgeIds[slot], slot);
    }
    this.edgeIds.length = last;
    this.edgeSource.length = last;
    this.edgeTarget.length = last;
    this.edgeWeight.length = last;
    this.edgeKind.length = last;
    this.edgeData.length = last;
    this.edgeSlot.delete(id);
    this.edgeCount--;
    this.adjacencyDirty = true;
    this.dirtyEdges.add(id);
    this.structureDirty = true;
    this._version++;
  }

  getEdgeEndpoints(id: EdgeId): { source: NodeId; target: NodeId; weight: number } {
    const s = this.edgeSlot.get(id);
    if (s === undefined) throw new Error(`unknown edge ${id}`);
    return { source: this.edgeSource[s], target: this.edgeTarget[s], weight: this.edgeWeight[s] };
  }

  /** Adjacency as node-id lists. Built lazily on structure change. */
  getAdjacency(): { outgoing: ReadonlyMap<NodeId, readonly NodeId[]>; incoming: ReadonlyMap<NodeId, readonly NodeId[]> } {
    if (this.adjacencyDirty) this.rebuildAdjacency();
    const outMap = new Map<NodeId, readonly NodeId[]>();
    const inMap = new Map<NodeId, readonly NodeId[]>();
    for (let i = 0; i < this.nodeCount; i++) {
      const id = this.nodeIdAt[i];
      outMap.set(id, this.outgoing[i] ?? []);
      inMap.set(id, this.incoming[i] ?? []);
    }
    return { outgoing: outMap, incoming: inMap };
  }

  private rebuildAdjacency(): void {
    const slots = new Map<NodeId, number>();
    for (let i = 0; i < this.nodeCount; i++) slots.set(this.nodeIdAt[i], i);
    this.outgoing = new Array(this.nodeCount);
    this.incoming = new Array(this.nodeCount);
    for (let i = 0; i < this.nodeCount; i++) {
      this.outgoing[i] = [];
      this.incoming[i] = [];
    }
    for (let e = 0; e < this.edgeCount; e++) {
      const si = slots.get(this.edgeSource[e]);
      const ti = slots.get(this.edgeTarget[e]);
      if (si === undefined || ti === undefined) continue;
      this.outgoing[si].push(this.edgeTarget[e]);
      this.incoming[ti].push(this.edgeSource[e]);
    }
    this.adjacencyDirty = false;
  }

  // ------------------------------------------------------------------
  // Cluster API
  // ------------------------------------------------------------------

  addCluster(init: ClusterInit = {}): ClusterId {
    const id = init.id ?? this.nextClusterId++;
    if (id >= this.nextClusterId) this.nextClusterId = id + 1;
    if (this.clusterSlot.has(id)) throw new Error(`duplicate cluster id ${id}`);
    const slot = this.clusterCount++;
    this.clusterSlot.set(id, slot);
    this.clusterIds[slot] = id;
    this.clusterLabel[slot] = init.label ?? `cluster-${id}`;
    this.clusterTargetX[slot] = init.targetX ?? Number.NaN;
    this.clusterTargetY[slot] = init.targetY ?? Number.NaN;
    this.clusterAttraction[slot] = init.attraction ?? 1;
    this.clusterRepulsion[slot] = init.repulsion ?? 1;
    this.clusterPadding[slot] = init.padding ?? 24;
    this.clusterSigma[slot] = init.sigmaScale ?? 1;
    this.clusterMembers[slot] = new Set();
    this.clusterData[slot] = init.data;
    this.clusterVersion[slot] = 0;
    this.clusterCentroidX[slot] = 0;
    this.clusterCentroidY[slot] = 0;
    this.clusterBoundsCache[slot] = { minX: 0, minY: 0, maxX: 0, maxY: 0 };
    this.dirtyClusters.add(id);
    this._version++;
    return id;
  }

  hasCluster(id: ClusterId): boolean {
    return this.clusterSlot.has(id);
  }

  private clusterSlotOf(id: ClusterId): number {
    const s = this.clusterSlot.get(id);
    if (s === undefined) throw new Error(`unknown cluster ${id}`);
    return s;
  }

  private addMember(cluster: ClusterId, node: NodeId): void {
    const s = this.clusterSlot.get(cluster);
    if (s === undefined) return;
    this.clusterMembers[s].add(node);
    this.clusterVersion[s]++;
    this.dirtyClusters.add(cluster);
  }

  private removeMember(cluster: ClusterId, node: NodeId): void {
    const s = this.clusterSlot.get(cluster);
    if (s === undefined) return;
    if (this.clusterMembers[s].delete(node)) {
      this.clusterVersion[s]++;
      this.dirtyClusters.add(cluster);
    }
  }

  clusterMembersOf(id: ClusterId): readonly NodeId[] {
    const s = this.clusterSlotOf(id);
    return Array.from(this.clusterMembers[s]);
  }

  /** Recompute centroids/bounds for the requested clusters (or all when omitted). */
  refreshClusterGeometry(only?: readonly ClusterId[]): void {
    const targets = only ?? this.clusterIds.slice(0, this.clusterCount);
    for (const cid of targets) {
      const s = this.clusterSlot.get(cid);
      if (s === undefined) continue;
      const members = this.clusterMembers[s];
      if (members.size === 0) {
        this.clusterCentroidX[s] = 0;
        this.clusterCentroidY[s] = 0;
        this.clusterBoundsCache[s] = { minX: 0, minY: 0, maxX: 0, maxY: 0 };
        this.clusterVersion[s]++;
        continue;
      }
      let sx = 0;
      let sy = 0;
      let minX = Infinity;
      let minY = Infinity;
      let maxX = -Infinity;
      let maxY = -Infinity;
      for (const nid of members) {
        const ns = this.nodeSlot.get(nid);
        if (ns === undefined) continue;
        const x = this.nodeX[ns];
        const y = this.nodeY[ns];
        const r = this.nodeRadius[ns];
        sx += x;
        sy += y;
        if (x - r < minX) minX = x - r;
        if (y - r < minY) minY = y - r;
        if (x + r > maxX) maxX = x + r;
        if (y + r > maxY) maxY = y + r;
      }
      const count = members.size;
      this.clusterCentroidX[s] = sx / count;
      this.clusterCentroidY[s] = sy / count;
      this.clusterBoundsCache[s] = { minX, minY, maxX, maxY };
      this.clusterVersion[s]++;
      this.dirtyClusters.add(cid);
    }
  }

  /** Merge cluster `from` into `into`; the former is removed. */
  mergeClusters(into: ClusterId, from: ClusterId): void {
    const target = this.clusterSlotOf(into);
    const source = this.clusterSlotOf(from);
    for (const nid of this.clusterMembers[source]) {
      this.clusterMembers[target].add(nid);
      const ns = this.nodeSlot.get(nid);
      if (ns !== undefined) this.nodeCluster[ns] = into;
    }
    this.clusterMembers[source].clear();
    this.clusterVersion[target]++;
    this.clusterVersion[source]++;
    this.dirtyClusters.add(into);
    this.dirtyClusters.add(from);
    this.structureDirty = true;
    this._version++;
  }

  /**
   * Split a subset of members out of `source` into a new cluster.
   * Returns the new cluster id. Members not listed stay in `source`.
   */
  splitCluster(source: ClusterId, members: readonly NodeId[], init: ClusterInit = {}): ClusterId {
    const s = this.clusterSlotOf(source);
    const created = this.addCluster(init);
    const target = this.clusterSlotOf(created);
    for (const nid of members) {
      if (!this.clusterMembers[s].has(nid)) continue;
      this.clusterMembers[s].delete(nid);
      this.clusterMembers[target].add(nid);
      const ns = this.nodeSlot.get(nid);
      if (ns !== undefined) this.nodeCluster[ns] = created;
    }
    this.clusterVersion[s]++;
    this.clusterVersion[target]++;
    this.dirtyClusters.add(source);
    this.dirtyClusters.add(created);
    this.structureDirty = true;
    this._version++;
    return created;
  }

  removeCluster(id: ClusterId): boolean {
    const slot = this.clusterSlot.get(id);
    if (slot === undefined) return false;
    for (const nid of this.clusterMembers[slot]) {
      const ns = this.nodeSlot.get(nid);
      if (ns !== undefined) this.nodeCluster[ns] = -1;
    }
    const last = this.clusterCount - 1;
    if (slot !== last) {
      const lastId = this.clusterIds[last];
      this.clusterIds[slot] = lastId;
      this.clusterLabel[slot] = this.clusterLabel[last];
      this.clusterTargetX[slot] = this.clusterTargetX[last];
      this.clusterTargetY[slot] = this.clusterTargetY[last];
      this.clusterAttraction[slot] = this.clusterAttraction[last];
      this.clusterRepulsion[slot] = this.clusterRepulsion[last];
      this.clusterPadding[slot] = this.clusterPadding[last];
      this.clusterSigma[slot] = this.clusterSigma[last];
      this.clusterMembers[slot] = this.clusterMembers[last];
      this.clusterData[slot] = this.clusterData[last];
      this.clusterVersion[slot] = this.clusterVersion[last];
      this.clusterCentroidX[slot] = this.clusterCentroidX[last];
      this.clusterCentroidY[slot] = this.clusterCentroidY[last];
      this.clusterBoundsCache[slot] = this.clusterBoundsCache[last];
      this.clusterSlot.set(lastId, slot);
    }
    this.clusterIds.length = last;
    this.clusterLabel.length = last;
    this.clusterMembers.length = last;
    this.clusterCount--;
    this.clusterSlot.delete(id);
    this.dirtyClusters.add(id);
    this.structureDirty = true;
    this._version++;
    return true;
  }

  getCluster(id: ClusterId): ClusterState {
    const s = this.clusterSlotOf(id);
    return {
      id,
      label: this.clusterLabel[s],
      members: Array.from(this.clusterMembers[s]),
      targetX: this.clusterTargetX[s],
      targetY: this.clusterTargetY[s],
      attraction: this.clusterAttraction[s],
      repulsion: this.clusterRepulsion[s],
      padding: this.clusterPadding[s],
      sigmaScale: this.clusterSigma[s],
      centroidX: this.clusterCentroidX[s],
      centroidY: this.clusterCentroidY[s],
      bounds: this.clusterBoundsCache[s],
      version: this.clusterVersion[s],
      data: this.clusterData[s],
    };
  }

  setClusterTarget(id: ClusterId, x: number, y: number): void {
    const s = this.clusterSlotOf(id);
    this.clusterTargetX[s] = x;
    this.clusterTargetY[s] = y;
    this.clusterVersion[s]++;
    this.dirtyClusters.add(id);
    this._version++;
  }

  setClusterPadding(id: ClusterId, padding: number): void {
    const s = this.clusterSlotOf(id);
    this.clusterPadding[s] = padding;
    this.clusterVersion[s]++;
    this.dirtyClusters.add(id);
    this._version++;
  }

  clusterIdsList(): ClusterId[] {
    return this.clusterIds.slice(0, this.clusterCount);
  }

  // ------------------------------------------------------------------
  // Direct array access for hot loops (documented as read-only views)
  // ------------------------------------------------------------------

  /** Raw node x coordinates indexed by slot. Do not retain across mutations. */
  xArray(): Float64Array {
    return this.nodeX;
  }
  yArray(): Float64Array {
    return this.nodeY;
  }
  vxArray(): Float64Array {
    return this.nodeVx;
  }
  vyArray(): Float64Array {
    return this.nodeVy;
  }
  radiusArray(): Float64Array {
    return this.nodeRadius;
  }
  massArray(): Float64Array {
    return this.nodeMass;
  }
  clusterArray(): Int32Array {
    return this.nodeCluster;
  }
  flagsArray(): Int32Array {
    return this.nodeFlags;
  }
  nodeIdArray(): Int32Array {
    return this.nodeIds;
  }

  edgeSourceArray(): readonly number[] {
    return this.edgeSource;
  }
  edgeTargetArray(): readonly number[] {
    return this.edgeTarget;
  }
  edgeWeightArray(): readonly number[] {
    return this.edgeWeight;
  }

  // ------------------------------------------------------------------
  // Snapshot / views
  // ------------------------------------------------------------------

  get version(): number {
    return this._version;
  }

  /**
   * Invalidate version-keyed caches after positions were written directly through
   * {@link xArray}/{@link yArray}.
   *
   * Those accessors exist for hot loops that cannot pay per-node setter overhead, but
   * writing through them bypasses the automatic version bump. Engine.getSnapshot() and
   * the renderers key their caches off `version`, so an unbumped write leaves every
   * consumer looking at stale coordinates — which is exactly what broke hit testing when
   * the decoupled path mirrored worker positions into the graph.
   */
  markPositionsChanged(): void {
    this._version++;
  }

  /** Immutable snapshot for renderers. Allocates; cache it when hot. */
  snapshot(): GraphSnapshot {
    const nodes: NodeView[] = new Array(this.nodeCount);
    for (let i = 0; i < this.nodeCount; i++) {
      nodes[i] = {
        id: this.nodeIdAt[i],
        x: this.nodeX[i],
        y: this.nodeY[i],
        radius: this.nodeRadius[i],
        mass: this.nodeMass[i],
        cluster: this.nodeCluster[i],
        flags: this.nodeFlags[i],
        data: this.nodeData[i],
      };
    }
    let edges: EdgeView[];
    if (this.cachedEdgeViews) {
      edges = this.cachedEdgeViews;
    } else {
      edges = new Array(this.edgeCount);
      for (let i = 0; i < this.edgeCount; i++) {
        edges[i] = {
          id: this.edgeIds[i],
          source: this.edgeSource[i],
          target: this.edgeTarget[i],
          weight: this.edgeWeight[i],
          kind: this.edgeKind[i],
          data: this.edgeData[i],
        };
      }
      this.cachedEdgeViews = edges;
    }
    const clusters: ClusterState[] = [];
    for (let i = 0; i < this.clusterCount; i++) clusters.push(this.getCluster(this.clusterIds[i]));
    return {
      nodes,
      edges,
      clusters,
      nodeCount: this.nodeCount,
      edgeCount: this.edgeCount,
      clusterCount: this.clusterCount,
      version: this._version,
      bounds: this.computeBounds(),
    };
  }

  computeBounds(): AABB {
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < this.nodeCount; i++) {
      const r = this.nodeRadius[i];
      if (this.nodeX[i] - r < minX) minX = this.nodeX[i] - r;
      if (this.nodeY[i] - r < minY) minY = this.nodeY[i] - r;
      if (this.nodeX[i] + r > maxX) maxX = this.nodeX[i] + r;
      if (this.nodeY[i] + r > maxY) maxY = this.nodeY[i] + r;
    }
    if (!Number.isFinite(minX)) return { minX: 0, minY: 0, maxX: 0, maxY: 0 };
    return { minX, minY, maxX, maxY };
  }

  // ------------------------------------------------------------------
  // Dirty tracking
  // ------------------------------------------------------------------

  getDirtyNodes(): ReadonlySet<NodeId> {
    return this.dirtyNodes;
  }

  getMovedNodes(): ReadonlySet<NodeId> {
    return this.movedNodes;
  }

  getDirtyEdges(): ReadonlySet<EdgeId> {
    return this.dirtyEdges;
  }

  getDirtyClusters(): ReadonlySet<ClusterId> {
    return this.dirtyClusters;
  }

  isStructureDirty(): boolean {
    return this.structureDirty;
  }

  /** Clear dirty sets. Only call after every consumer has consumed them. */
  clearDirty(): void {
    this.dirtyNodes.clear();
    this.movedNodes.clear();
    this.dirtyEdges.clear();
    this.dirtyClusters.clear();
    this.structureDirty = false;
  }

  /** Convenience: mark a node as moved without changing its position. */
  touchNode(id: NodeId): void {
    this.dirtyNodes.add(id);
    this.movedNodes.add(id);
  }
}
