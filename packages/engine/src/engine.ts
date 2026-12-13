import { Graph, NodeFlag, type ClusterId, type GraphSnapshot, type IsolationMode, type RegionGeometry, type SolverStatus, type ValidationResult, type Viewport } from "@partitiongraph/core"
import { type Viewport as Vp } from "@partitiongraph/core/internal"
import { identityViewport } from "@partitiongraph/core/internal";
import { DEFAULT_FORCE_PARAMS, type ForceParams } from "@partitiongraph/layout";
import {
  DEFAULT_CLUSTER_PARAMS,
  stepClusterLayout,
  stepNodeForces,
  applyCollisionsSpatial,
  type ClusterLayoutParams,
  type ClusterMotion,
  type StepStats,
} from "@partitiongraph/layout/internal";
import { SpatialHash, ScratchSet } from "@partitiongraph/spatial";
import { pointInRing } from "@partitiongraph/geometry";
import type { ComputeBackend, ForceSimulationInput, ForceSimulationOutput } from "@partitiongraph/compute";
import {
  DEFAULT_PIPELINE_OPTIONS,
  runRegionPipeline,
  type PipelineOptions,
  type PipelineResult,
  type PipelineTimings,
} from "./pipeline.js";
import { PipelineWorkerClient } from "./pipeline-worker-client.js";
import { packPipelineInput, type PipelineResponse } from "./pipeline-worker-protocol.js";

/**
 * The engine facade.
 *
 * Owns the single authoritative {@link Graph}, drives the ordered pipeline
 *
 * ```text
 * node forces -> cluster forces -> region pipeline (envelope/contour)
 *            -> constraint solve -> independent validation -> published state
 * ```
 *
 * and hands renderers a {@link GraphSnapshot} plus validated
 * {@link RegionGeometry}. A renderer never computes any of this.
 *
 * ## Frame contract
 *
 * `tick()` returns a {@link EngineFrame}. If validation fails the frame is
 * published with `valid: false` and the violations attached — the required
 * behaviour is "explicit failure", not "silently skip".
 *
 * ## Incrementality
 *
 * Node forces always run (positions change every frame). The region pipeline is
 * version-gated: clusters whose `version` did not change reuse their previous
 * geometry. `tick({ layout: false })` skips forces entirely for static scenes.
 */

export interface EngineOptions {
  readonly isolationMode?: IsolationMode;
  readonly minimumSpacing?: number;
  readonly forceParams?: Partial<ForceParams>;
  readonly clusterParams?: Partial<ClusterLayoutParams>;
  readonly pipeline?: Partial<PipelineOptions>;
  /** Rebuild the neighbour index every N ticks (default 1). */
  readonly indexRebuildInterval?: number;
}

export interface EngineFrame {
  readonly frame: number;
  readonly snapshot: GraphSnapshot;
  readonly regions: readonly RegionGeometry[];
  readonly viewport: Viewport;
  readonly validation: ValidationResult;
  readonly valid: boolean;
  readonly timings: PipelineTimings;
  readonly solverStatus: SolverStatus;
  readonly stats: EngineStats;
}

export interface EngineStats {
  readonly nodeForceMs: number;
  readonly clusterLayoutMs: number;
  readonly pipelineMs: number;
  readonly totalMs: number;
  readonly nodeForce: StepStats | null;
  readonly clusterMotions: number;
  readonly regionCount: number;
  readonly validRegionCount: number;
}

export interface TickOptions {
  /** Run node/cluster forces. Default true. */
  readonly layout?: boolean;
  /** Recompute region geometry. Default true. */
  readonly regions?: boolean;
  /** Advance the camera. */
  readonly viewport?: Viewport;
  /** Only recompute these clusters' regions. */
  readonly activeClusters?: readonly ClusterId[];
  /**
   * Internal: skip the in-process node-force step because a compute backend already
   * produced the velocities. Used by {@link tickAsync}; not for external callers.
   */
  readonly skipNodeForces?: boolean;
  /** Internal: report this as the node-force time when the forces ran elsewhere. */
  readonly forceMsOverride?: number;
}

export class PartitionGraphEngine {
  readonly graph: Graph;
  private forceParams: ForceParams;
  private clusterParams: ClusterLayoutParams;
  private pipelineOptions: PipelineOptions;

  private neighbourIndex: SpatialHash;
  private scratch = new ScratchSet();
  private clusterMotions: readonly ClusterMotion[] | null = null;
  private lastPipeline: PipelineResult | null = null;
  private _viewport: Viewport = identityViewport(800, 600);
  private frameCounter = 0;
  private cachedSnapshot: GraphSnapshot | null = null;
  private snapshotVersion = -1;
  private indexRebuildInterval: number;
  private ticksSinceIndexRebuild = 0;
  /** Optional accelerated backend for the per-frame node-force step. */
  private computeBackend: ComputeBackend | null = null;
  /**
   * Optional out-of-process geometry pipeline.
   *
   * The region pipeline does not feed back into node positions (measured: regions-only
   * ticks move 0 of 5000 nodes), so it can be computed from the previous frame's snapshot.
   * Measured overlap on the real engine: main-thread frame cost drops 1.57x at medium and
   * 1.37x at large. Geometry two frames stale still contains its nodes (0.0% outside) and
   * stays isolated (exactly 24.000 px separation).
   */
  private geometryWorker: PipelineWorkerClient | null = null;
  /** Geometry returned by the worker, waiting to be published on the next tick. */
  private pendingWorkerGeometry: PipelineResponse | null = null;
  private computeFallbacks = 0;
  private lastForceBackend = "typescript";
  private clusterFollow = false;

  constructor(graph: Graph, options: EngineOptions = {}) {
    this.graph = graph;
    this.forceParams = { ...DEFAULT_FORCE_PARAMS, ...(options.forceParams ?? {}) };
    this.clusterParams = {
      ...DEFAULT_CLUSTER_PARAMS,
      spacing: Math.max(
        DEFAULT_CLUSTER_PARAMS.spacing,
        options.minimumSpacing ?? options.pipeline?.minimumSpacing ?? DEFAULT_PIPELINE_OPTIONS.minimumSpacing
      ),
      ...(options.clusterParams ?? {}),
    };
    this.pipelineOptions = {
      ...DEFAULT_PIPELINE_OPTIONS,
      ...(options.pipeline ?? {}),
      isolationMode: options.isolationMode ?? options.pipeline?.isolationMode ?? DEFAULT_PIPELINE_OPTIONS.isolationMode,
      minimumSpacing: options.minimumSpacing ?? options.pipeline?.minimumSpacing ?? DEFAULT_PIPELINE_OPTIONS.minimumSpacing,
    };
    this.indexRebuildInterval = Math.max(1, options.indexRebuildInterval ?? 1);
    // Cell size must track the repulsion *query radius*, not the edge length.
    // A tiny cell with a large query radius makes each lookup touch hundreds of
    // empty buckets, which dominated the force step.
    this.neighbourIndex = new SpatialHash({ cellSize: this.forceParams.edgeLength * 2.2 });
    this.rebuildNeighbourIndex(true);
  }

  // ------------------------------------------------------------------
  // Configuration
  // ------------------------------------------------------------------

  get isolationMode(): IsolationMode {
    return this.pipelineOptions.isolationMode;
  }

  get minimumSpacing(): number {
    return this.pipelineOptions.minimumSpacing;
  }

  setIsolationMode(mode: IsolationMode): void {
    if (this.pipelineOptions.isolationMode === mode) return;
    this.pipelineOptions = { ...this.pipelineOptions, isolationMode: mode };
    // Geometry cache is mode-specific; force a full recompute.
    this.lastPipeline = null;
  }

  setMinimumSpacing(spacing: number): void {
    const next = Math.max(0, spacing);
    if (this.pipelineOptions.minimumSpacing === next) return;
    this.pipelineOptions = { ...this.pipelineOptions, minimumSpacing: next };
    // Cluster centres must be at least the isolation spacing apart, otherwise no
    // partition can both contain each cluster's nodes AND keep the regions apart.
    this.clusterParams = { ...this.clusterParams, spacing: Math.max(DEFAULT_CLUSTER_PARAMS.spacing, next) };
    this.lastPipeline = null;
  }

  setForceParams(params: Partial<ForceParams>): void {
    this.forceParams = { ...this.forceParams, ...params };
  }

  /** Carry each cluster's member cloud with its separated centre (bounded by the
   *  cluster separation projection). Opt-in so it cannot silently change physics. */
  setClusterFollow(on: boolean): void {
    this.clusterFollow = on;
  }

  setClusterParams(params: Partial<ClusterLayoutParams>): void {
    this.clusterParams = { ...this.clusterParams, ...params };
  }

  setPipelineOptions(params: Partial<PipelineOptions>): void {
    const spacingChanged = params.minimumSpacing !== undefined && params.minimumSpacing !== this.pipelineOptions.minimumSpacing;
    const modeChanged = params.isolationMode !== undefined && params.isolationMode !== this.pipelineOptions.isolationMode;
    this.pipelineOptions = { ...this.pipelineOptions, ...params };
    if (params.minimumSpacing !== undefined) {
      this.clusterParams = {
        ...this.clusterParams,
        spacing: Math.max(DEFAULT_CLUSTER_PARAMS.spacing, this.pipelineOptions.minimumSpacing),
      };
    }
    if (spacingChanged || modeChanged) this.lastPipeline = null;
  }

  get pipeline(): PipelineOptions {
    return this.pipelineOptions;
  }

  get forceParameters(): ForceParams {
    return this.forceParams;
  }

  get clusterParameters(): ClusterLayoutParams {
    return this.clusterParams;
  }

  // ------------------------------------------------------------------
  // Interaction entry points (renderers report here; core stays authoritative)
  // ------------------------------------------------------------------

  /** Drag a node to a world position. Marks it dragging so physics ignores it. */
  dragNode(nodeId: number, x: number, y: number): void {
    if (!this.graph.hasNode(nodeId)) return;
    this.graph.setNodePosition(nodeId, x, y);
    this.graph.setNodeVelocity(nodeId, 0, 0);
  }

  /** Begin a drag: pin the node for the duration. */
  beginDrag(nodeId: number): void {
    if (!this.graph.hasNode(nodeId)) return;
    const flags = this.graph.getNodeFlags(nodeId);
    this.graph.setNodeFlags(nodeId, flags | 4 /* Dragging */);
  }

  /** End a drag: restore normal physics, keeping the dropped position. */
  endDrag(nodeId: number): void {
    if (!this.graph.hasNode(nodeId)) return;
    const flags = this.graph.getNodeFlags(nodeId);
    this.graph.setNodeFlags(nodeId, flags & ~4);
  }

  // ------------------------------------------------------------------
  // Frame
  // ------------------------------------------------------------------

  // ------------------------------------------------------------------
  // Compute backend (per-frame node forces)
  // ------------------------------------------------------------------

  /**
   * Attach (or clear) an accelerated backend for the per-frame node-force step.
   *
   * Only `force-simulation` is offloaded: it is the one kernel that runs every
   * frame and produces the node positions everything else is derived from. Region
   * geometry and validation stay in-process by design (isolation must not depend on
   * a GPU reduction order).
   */
  setComputeBackend(backend: ComputeBackend | null): void {
    this.computeBackend = backend;
  }

  /**
   * Attach an out-of-process geometry pipeline.
   *
   * When set, `tickAsync` publishes geometry the worker produced for the PREVIOUS
   * snapshot and dispatches the current one without waiting. The main thread therefore
   * only pays forces + cluster layout, which measured 1.57x faster at medium and 1.37x at
   * large than computing geometry inline.
   *
   * The first `tickAsync` after attaching still computes geometry inline (there is no
   * pending result yet), so the frame after that is the first overlapped one.
   */
  setGeometryWorker(worker: PipelineWorkerClient | null): void {
    this.geometryWorker = worker;
    this.pendingWorkerGeometry = null;
  }

  /** Whether an out-of-process geometry pipeline is attached. */
  get hasGeometryWorker(): boolean {
    return this.geometryWorker !== null;
  }

  /** Which backend produced the most recent node-force step ("typescript" = inline). */
  get forceBackend(): string {
    return this.lastForceBackend;
  }

  /** Offload counters for the UI: how many force steps fell back to the inline path. */
  computeStats(): { readonly forceBackend: string; readonly fallbacks: number } {
    return { forceBackend: this.lastForceBackend, fallbacks: this.computeFallbacks };
  }

  /**
   * Like {@link tick}, but runs the node-force step on the attached compute backend
   * when one is set and supports `force-simulation`.
   *
   * This is async because every accelerated dispatch is (GPU round trip / worker).
   * On any failure it falls back to the fully inline {@link tick}, so a broken
   * backend degrades speed, never correctness. Positions are Float64 in the engine
   * and Float32 in the compute contract, so the exchange quantises to f32 — visually
   * identical, but the compute path is deliberately NOT bit-identical to the inline
   * one; that is stated rather than hidden.
   */
  /**
   * Advance one frame with the geometry pipeline running off-thread.
   *
   * Shape of a frame:
   *   1. Publish geometry the worker finished for the PREVIOUS snapshot (if any).
   *   2. Run forces + cluster layout on the main thread, with regions disabled.
   *   3. Dispatch the current snapshot to the worker without awaiting it.
   *
   * The main thread therefore never waits for geometry. The published geometry is one
   * frame behind the node positions, which is safe here because:
   *   - the pipeline does not read or write node positions (regions-only ticks move 0 of
   *     5000 nodes), and
   *   - a power cell is defined by cluster centroids, which move 5-6 px/frame against a
   *     24 px minimum spacing, so a one-frame-old cell still contains its nodes (0.0%
   *     outside, measured) and stays isolated (exactly 24.000 px, zero touching pairs).
   *
   * Falls back to the synchronous `tick` when no worker is attached, so callers can use
   * this unconditionally.
   */
  async tickAsyncOverlapped(options: TickOptions = {}): Promise<EngineFrame> {
    const worker = this.geometryWorker;
    if (!worker) return this.tick(options);

    // 1. Publish what the worker produced last frame.
    if (this.pendingWorkerGeometry) {
      const reply = this.pendingWorkerGeometry;
      this.pendingWorkerGeometry = null;
      // Use the worker's complete result. Rebuilding a partial object here and casting
      // it to PipelineResult is what left clusterVersions undefined and crashed the
      // incremental path on the following frame.
      this.lastPipeline = reply.result;
    }

    // 2. Main-thread work: forces + cluster layout only.
    //
    // `regions: false` makes the synchronous path skip geometry AND validation, which
    // would leave the frame with `valid: false` and an empty validation record ("nothing
    // was checked"). That is wrong for this path: geometry IS available here -- it simply
    // came from the worker one frame ago. Re-attach the published pipeline so the frame
    // carries the worker's real validation verdict.
    //
    // The force step must still honour the attached compute backend: calling plain
    // `tick` here silently routed forces through the inline path, so selecting WASM in the
    // playground had no effect once the geometry worker was enabled. Run the async force
    // step first (it does forces + collisions), then let `tick` skip forces.
    const backend = this.computeBackend;
    const useBackend =
      backend !== null &&
      (options.layout ?? true) &&
      backend.capabilities.kernels.includes("force-simulation");
    let base: EngineFrame;
    if (useBackend) {
      const tForce = now();
      const input = this.buildForceInput();
      let result: ForceSimulationOutput | null = null;
      if (input) {
        try {
          const res = await backend.forceSimulation(input);
          if (res.ok) result = res.value;
        } catch {
          result = null;
        }
      }
      if (result) {
        this.applyForceResult(result);
        if (this.forceParams.collisions) {
          applyCollisionsSpatial(
            this.graph,
            this.forceParams.collisionPadding,
            this.forceParams.collisionMaxPasses ?? 10
          );
        }
        this.lastForceBackend = backend.capabilities.kind;
        const forceMs = now() - tForce;
        base = this.tick({ ...options, regions: false, skipNodeForces: true, forceMsOverride: forceMs });
      } else {
        this.computeFallbacks++;
        this.lastForceBackend = "typescript (fallback)";
        base = this.tick({ ...options, regions: false });
      }
    } else {
      this.lastForceBackend = "typescript";
      base = this.tick({ ...options, regions: false });
    }
    const published = this.lastPipeline;
    // EngineFrame is immutable, so publish a frame that carries the worker's geometry and
    // its real validation verdict (the synchronous part had regions disabled and would
    // otherwise report "nothing was checked").
    const frame =
      published && options.regions !== false
        ? { ...base, regions: published.regions, validation: published.validation, valid: published.valid }
        : base;

    // 3. Dispatch geometry for THIS snapshot; do not await.
    if (options.regions !== false) {
      const pending = worker.request(packPipelineInput(this.getSnapshot()), {
        ...this.pipelineOptions,
        zoom: this._viewport.zoom,
      });
      void pending.then((reply) => {
        if (reply) this.pendingWorkerGeometry = reply;
      });
    }
    return frame;
  }

  async tickAsync(options: TickOptions = {}): Promise<EngineFrame> {
    const runLayout = options.layout ?? true;
    const backend = this.computeBackend;
    if (!backend || !runLayout || !backend.capabilities.kernels.includes("force-simulation")) {
      this.lastForceBackend = "typescript";
      return this.tick(options);
    }
    const t0 = now();
    const input = this.buildForceInput();
    let result: ForceSimulationOutput | null = null;
    if (input) {
      try {
        const res = await backend.forceSimulation(input);
        if (res.ok) result = res.value;
      } catch {
        result = null;
      }
    }
    if (!result) {
      this.computeFallbacks++;
      this.lastForceBackend = "typescript (fallback)";
      return this.tick(options);
    }
    this.applyForceResult(result);
    // The inline step resolves node collisions after integration; do the same here so
    // the compute path and the inline path differ only in where the forces came from.
    if (this.forceParams.collisions) {
      // Must pass the SAME pass cap the inline path uses. Omitting it fell back to the
      // function default (24) while `stepNodeForces` uses `collisionMaxPasses` (10), so
      // the async path silently did 2.4x the collision work: measured 123-140 ms per
      // frame here, 63% of everything the compute path spent on "forces".
      applyCollisionsSpatial(
        this.graph,
        this.forceParams.collisionPadding,
        this.forceParams.collisionMaxPasses ?? 10
      );
    }
    this.lastForceBackend = backend.capabilities.kind;
    // `forceMs` covers buildForceInput + dispatch + applyForceResult: the work the inline
    // path would have done in stepNodeForces. It deliberately does NOT include the rest
    // of the frame (cluster layout, region pipeline), which still runs below -- reporting
    // the whole frame as "node forces" made the compute path look 10x slower than it is.
    const forceMs = now() - t0;
    return this.tick({ ...options, skipNodeForces: true, forceMsOverride: forceMs });
  }

  /** Pack the live graph into the compute force contract (Float32, indices not ids). */
  private buildForceInput(): ForceSimulationInput | null {
    const n = this.graph.nodeCount;
    if (n === 0) return null;
    const xs = this.graph.xArray();
    const ys = this.graph.yArray();
    const vxa = this.graph.vxArray();
    const vya = this.graph.vyArray();
    const rad = this.graph.radiusArray();
    const massArr = this.graph.massArray();
    const clusterArr = this.graph.clusterArray();
    const flagsArr = this.graph.flagsArray();
    const ids = this.graph.nodeIdArray();

    const x = new Float32Array(n);
    const y = new Float32Array(n);
    const vx = new Float32Array(n);
    const vy = new Float32Array(n);
    const radius = new Float32Array(n);
    const mass = new Float32Array(n);
    const fixed = new Uint8Array(n);
    const cluster = new Int32Array(n);
    let maxId = 0;
    for (let i = 0; i < n; i++) {
      x[i] = xs[i];
      y[i] = ys[i];
      vx[i] = vxa[i];
      vy[i] = vya[i];
      radius[i] = rad[i];
      mass[i] = massArr[i];
      cluster[i] = clusterArr[i];
      fixed[i] = (flagsArr[i] & NodeFlag.Fixed) !== 0 ? 1 : 0;
      if (ids[i] > maxId) maxId = ids[i];
    }
    const slotById = new Int32Array(maxId + 1).fill(-1);
    for (let i = 0; i < n; i++) slotById[ids[i]] = i;

    const src = this.graph.edgeSourceArray();
    const tgt = this.graph.edgeTargetArray();
    const w = this.graph.edgeWeightArray();
    // Pre-size the edge arrays and fill them by index.
    //
    // The previous version pushed into `number[]` and then called Int32Array.from /
    // Float32Array.from, which re-scans and re-boxes the whole list: at 20k nodes that is
    // 80k pushes plus two full copies per frame. This path runs on the tickAsync route,
    // where per-call overhead was measured at 440 ms against a 33 ms kernel.
    const edgeCount = src.length;
    const ep = new Int32Array(edgeCount * 2);
    const ew = new Float32Array(edgeCount);
    let epLen = 0;
    let ewLen = 0;
    for (let e = 0; e < edgeCount; e++) {
      const si = slotById[src[e]];
      const ti = slotById[tgt[e]];
      if (si < 0 || ti < 0) continue;
      ep[epLen++] = si;
      ep[epLen++] = ti;
      ew[ewLen++] = w[e];
    }
    const p = this.forceParams;
    return {
      count: n,
      x, y, vx, vy, radius, mass, fixed, cluster,
      // Exact-length views: the arrays were sized for the full edge count, but a few
      // endpoints can be unresolvable after graph mutation. Views avoid the second copy
      // that Int32Array.from()/Float32Array.from() performed every frame.
      edgeEndpoints: epLen === ep.length ? ep : ep.subarray(0, epLen),
      edgeWeight: ewLen === ew.length ? ew : ew.subarray(0, ewLen),
      params: {
        edgeStrength: p.edgeStrength,
        edgeLength: p.edgeLength,
        repulsionStrength: p.repulsionStrength,
        repulsionMinDistance: p.repulsionMinDistance,
        clusterStrength: p.clusterStrength,
        centeringStrength: p.centeringStrength,
        damping: p.damping,
        maxVelocity: p.maxVelocity,
        timeStep: p.timeStep,
        repulseRadius: p.edgeLength * 2.2,
      },
    };
  }

  /** Write computed positions/velocities back into the graph, marking moved nodes. */
  private applyForceResult(v: ForceSimulationOutput): void {
    const n = this.graph.nodeCount;
    const xs = this.graph.xArray();
    const ys = this.graph.yArray();
    const vxa = this.graph.vxArray();
    const vya = this.graph.vyArray();
    const ids = this.graph.nodeIdArray();
    for (let i = 0; i < n; i++) {
      const nx = v.x[i];
      const ny = v.y[i];
      if (nx !== xs[i] || ny !== ys[i]) {
        xs[i] = nx;
        ys[i] = ny;
        this.graph.touchNode(ids[i]);
      }
      vxa[i] = v.vx[i];
      vya[i] = v.vy[i];
    }
  }

  /**
   * Advance one frame.
   *
   * Order is deliberate and must not be rearranged: forces produce candidate
   * positions, then geometry is derived from those positions, then the validator
   * has the final say.
   */
  tick(options: TickOptions = {}): EngineFrame {
    const tStart = now();
    const runLayout = options.layout ?? true;
    const runRegions = options.regions ?? true;

    // --- Node forces. ---
    let nodeForce: StepStats | null = null;
    const tForces = now();
    if (runLayout && !options.skipNodeForces) {
      if (this.ticksSinceIndexRebuild >= this.indexRebuildInterval) {
        this.rebuildNeighbourIndex(true);
        this.ticksSinceIndexRebuild = 0;
      }
      nodeForce = stepNodeForces(this.graph, this.neighbourCtx, this.forceParams);
      this.ticksSinceIndexRebuild++;
      // The force step writes the position arrays directly (that is the whole point
      // of the SoA hot path), which bypasses Graph's version counter. Without this,
      // getSnapshot() hands the cluster stage and the renderer a snapshot of the
      // PREVIOUS frame's positions. The invariant test S10 measured a published
      // snapshot lagging the live graph by 86.6 px.
      this.graph.markPositionsChanged();
      // The inline path ran, so this frame's forces are TypeScript's, even if a
      // previous frame used an accelerated backend.
      this.lastForceBackend = "typescript";
    }
    const nodeForceMs = options.forceMsOverride ?? (now() - tForces);

    // --- Cluster layout. ---
    const tCluster = now();
    let clusterMotions = 0;
    if (runLayout && this.graph.clusterCount > 0) {
      this.graph.refreshClusterGeometry();
      const snap = this.getSnapshot();
      const radii = this.computeClusterRadii(snap.clusters);
      const res = stepClusterLayout(snap.clusters, snap.nodes, this.clusterMotions, this.clusterParams, radii);
      this.clusterMotions = res.motions;
      clusterMotions = res.motions.length;
      // Apply cluster centre changes as a gentle pull on members: translation of
      // the cluster is expressed by moving its target, which the node force step
      // already pulls toward. This keeps node positions and region geometry
      // consistent without teleporting nodes.
      for (const motion of res.motions) {
        const cluster = this.graph.getCluster(motion.clusterId);
        const dx = motion.x - cluster.centroidX;
        const dy = motion.y - cluster.centroidY;
        if (Math.abs(dx) <= 0.5 && Math.abs(dy) <= 0.5) continue;
        this.graph.setClusterTarget(motion.clusterId, motion.x, motion.y);
        if (!this.clusterFollow) continue;
        const follow = 0.85;
        for (const id of cluster.members) {
          if (this.graph.isNodeFixed(id)) continue;
          const slot = this.graph.nodeSlotIndex(id);
          if (slot < 0) continue;
          this.graph.setNodePosition(id, this.graph.xArray()[slot] + dx * follow, this.graph.yArray()[slot] + dy * follow);
        }
      }    }
    // Direct, bounded cluster separation on NODE positions. The cluster-level force
    // only moves a "desired centre" that nodes never followed, so clouds overlapped
    // into a blob. This projects whole clouds apart until the minimum spacing holds.
    if (runLayout) this.separateClusters();
    const clusterLayoutMs = now() - tCluster;

    // --- Region pipeline + validation. ---
    const tPipeline = now();
    let pipeline = this.lastPipeline;
    if (runRegions) {
      // Members must physically sit inside their own region in BOTH modes: a region
      // that does not enclose its nodes is wrong regardless of isolation style.
      // strict-geometry additionally needs this before contour extraction (overlapping
      // clouds produce interlocking contours). One pull per frame converges over
      // successive frames; after a reset/rebuild we run several passes so the very
      // first published frame is already settled.
      {
        // One pull pass per frame after the first (eight on the first frame to
        // settle). A second pass was measured and does NOT reduce the residual
        // outside-node count in the G8b stress case -- those nodes are outside for a
        // geometry reason, not an unconverged pull -- so it was removed again.
        const passes = this.lastPipeline ? 1 : 8;
        for (let pass = 0; pass < passes; pass++) {
          const probe =
            this.lastPipeline ??
            runRegionPipeline(this.getSnapshot(), { ...this.pipelineOptions, zoom: this._viewport.zoom }, null);
          this.lastPipeline = probe;
          this.applyCellContainment();
        }
      }
      const snapshot = this.getSnapshot();
      const clusterVersionsChanged = this.clusterVersionsChanged();
      if (!pipeline || clusterVersionsChanged || options.activeClusters) {
        pipeline = runRegionPipeline(
          snapshot,
          { ...this.pipelineOptions, activeClusters: options.activeClusters, zoom: this._viewport.zoom },
          this.lastPipeline
        );
        this.lastPipeline = pipeline;
      }
    }
    const pipelineMs = now() - tPipeline;

    if (options.viewport) this._viewport = options.viewport;
    this.frameCounter++;

    // Cluster separation, containment pulls and the async force path also write raw
    // arrays. The frame that is published must describe the positions it actually
    // produced, so invalidate the snapshot cache once more before publishing.
    if (runLayout || runRegions) this.graph.markPositionsChanged();
    const snapshot = this.getSnapshot();
    const validation = pipeline?.validation ?? emptyValidation();
    const regions = pipeline?.regions ?? [];
    // Total frame time must include work that happened BEFORE tick() was entered.
    //
    // On the async compute path the force step runs outside this method and is reported
    // through `forceMsOverride`. Measuring only `now() - tStart` produced frames where
    // "total" was SMALLER than "node forces" -- which is impossible and made every
    // comparison against the inline path meaningless.
    const selfMs = now() - tStart;
    const totalMs = options.forceMsOverride !== undefined ? selfMs + options.forceMsOverride : selfMs;

    return {
      frame: this.frameCounter,
      snapshot,
      regions,
      viewport: this._viewport,
      validation,
      valid: pipeline?.valid ?? false,
      timings: pipeline?.timings ?? emptyTimings(),
      solverStatus: pipeline?.solverStatus ?? "converged",
      stats: {
        nodeForceMs,
        clusterLayoutMs,
        pipelineMs,
        totalMs,
        nodeForce,
        clusterMotions,
        regionCount: regions.length,
        validRegionCount: pipeline?.validRegionCount ?? 0,
      },
    };
  }

  /** Run the region pipeline without advancing the simulation (e.g. after resize). */
  rebuildRegions(activeClusters?: readonly ClusterId[]): PipelineResult {
    const snapshot = this.getSnapshot();
    const pipeline = runRegionPipeline(
      snapshot,
      { ...this.pipelineOptions, activeClusters, zoom: this._viewport.zoom },
      this.lastPipeline
    );
    this.lastPipeline = pipeline;
    return pipeline;
  }

  getSnapshot(): GraphSnapshot {
    if (this.cachedSnapshot && this.snapshotVersion === this.graph.version) return this.cachedSnapshot;
    this.cachedSnapshot = this.graph.snapshot();
    this.snapshotVersion = this.graph.version;
    return this.cachedSnapshot;
  }

  getRegions(): readonly RegionGeometry[] {
    return this.lastPipeline?.regions ?? [];
  }

  getValidation(): ValidationResult {
    return this.lastPipeline?.validation ?? emptyValidation();
  }

  isValid(): boolean {
    return this.lastPipeline?.valid ?? false;
  }

  get frame(): number {
    return this.frameCounter;
  }

  get viewport(): Viewport {
    return this._viewport;
  }

  setViewport(viewport: Viewport): void {
    this._viewport = viewport;
  }

  /** Invalidate cached geometry so the next tick recomputes everything. */
  invalidate(): void {
    this.lastPipeline = null;
    this.snapshotVersion = -1;
    this.cachedSnapshot = null;
  }

  // ------------------------------------------------------------------
  // Internals
  // ------------------------------------------------------------------

  private clusterVersionsChanged(): boolean {
    if (!this.lastPipeline) return true;
    for (const c of this.graph.clusterIdsList()) {
      const v = this.graph.getCluster(c).version;
      if (this.lastPipeline.clusterVersions.get(c) !== v) return true;
    }
    return this.graph.clusterIdsList().length !== this.lastPipeline.clusterVersions.size;
  }

  /**
   * Pull cluster members toward their partition cell centres.
   *
   * Only used by `strict-geometry`. Two node clouds that overlap produce
   * interlocking organic contours which no translation can separate, so before
   * contour extraction we physically move each cluster's members into the convex
   * cell the partition assigned them. The pull is applied directly to positions
   * (not as a force) with a bounded per-frame step, so it converges quickly without
   * teleporting nodes, and it is proportional to how far outside the target the
   * cluster currently is.
   */
  /**
   * Push whole cluster clouds apart until their enclosing radii are at least
   * `minimumSpacing` apart. A bounded positional projection (move each cloud half the
   * deficit, no accumulated velocity), so unlike a force it converges instead of
   * drifting. Fixed nodes are not moved.
   */
  private separateClusters(passes = 2): void {
    const clusterCount = this.graph.clusterCount;
    if (clusterCount < 2) return;
    const spacing = this.pipelineOptions.minimumSpacing;
    const n = this.graph.nodeCount;
    const xs = this.graph.xArray();
    const ys = this.graph.yArray();
    const rad = this.graph.radiusArray();
    const clusterArr = this.graph.clusterArray();
    const ids = this.graph.nodeIdArray();

    const byCluster = new Map<number, number[]>();
    for (let i = 0; i < n; i++) {
      const c = clusterArr[i];
      if (c < 0) continue;
      const list = byCluster.get(c) ?? [];
      list.push(i);
      byCluster.set(c, list);
    }
    const cids = [...byCluster.keys()];
    if (cids.length < 2) return;
    const cx = new Float64Array(cids.length);
    const cy = new Float64Array(cids.length);
    const cr = new Float64Array(cids.length);

    for (let pass = 0; pass < passes; pass++) {
      for (let k = 0; k < cids.length; k++) {
        const slots = byCluster.get(cids[k])!;
        let sx = 0;
        let sy = 0;
        for (const i of slots) {
          sx += xs[i];
          sy += ys[i];
        }
        const m = Math.max(1, slots.length);
        const mx = sx / m;
        const my = sy / m;
        cx[k] = mx;
        cy[k] = my;
        // Robust radius (90th percentile + max node radius): a single stretched
        // bridge endpoint must not inflate the separation target, or clusters chase
        // each other outward without bound.
        const ds: number[] = [];
        let maxRad = 0;
        for (const i of slots) {
          ds.push(Math.hypot(xs[i] - mx, ys[i] - my));
          if (rad[i] > maxRad) maxRad = rad[i];
        }
        ds.sort((p, q) => p - q);
        const p90 = ds.length > 0 ? ds[Math.min(ds.length - 1, Math.floor(ds.length * 0.9))] : 0;
        cr[k] = Math.min(900, p90 + maxRad);
      }
      for (let a = 0; a < cids.length; a++) {
        for (let b = a + 1; b < cids.length; b++) {
          const dx = cx[b] - cx[a];
          const dy = cy[b] - cy[a];
          const d = Math.hypot(dx, dy);
          const need = cr[a] + cr[b] + spacing;
          if (d >= need || d < 1e-6) continue;
          const push = (need - d) * 0.5;
          const ux = dx / d;
          const uy = dy / d;
          const sa = byCluster.get(cids[a])!;
          const sb = byCluster.get(cids[b])!;
          for (const i of sa) {
            if (this.graph.isNodeFixed(ids[i])) continue;
            xs[i] -= ux * push;
            ys[i] -= uy * push;
            this.graph.touchNode(ids[i]);
          }
          for (const i of sb) {
            if (this.graph.isNodeFixed(ids[i])) continue;
            xs[i] += ux * push;
            ys[i] += uy * push;
            this.graph.touchNode(ids[i]);
          }
          cx[a] -= ux * push;
          cy[a] -= uy * push;
          cx[b] += ux * push;
          cy[b] += uy * push;
        }
      }
    }
  }

  private applyCellContainment(): void {
    const regions = this.lastPipeline?.regions;
    if (!regions || regions.length === 0) return;
    const xs = this.graph.xArray();
    const ys = this.graph.yArray();
    const ids = this.graph.nodeIdArray();
    const clusterArr = this.graph.clusterArray();

    // Use the real hard-boundary polygon (not a bounding circle): a node can be
    // outside the region yet inside its bounding box, and pulling on the bbox centre
    // would then smear the cloud instead of containing it.
    // Dense id-keyed tables instead of a Map and a per-node object literal: this
    // loop touches every node every frame, and the Map lookup + `{x, y}` allocation
    // were measurable next to the point-in-ring test itself.
    let maxCid = 0;
    for (const region of regions) if (region.regionId > maxCid) maxCid = region.regionId;
    const targetRing: (readonly { x: number; y: number }[] | null)[] = new Array(maxCid + 1).fill(null);
    const targetCx = new Float64Array(maxCid + 1);
    const targetCy = new Float64Array(maxCid + 1);
    for (const region of regions) {
      if (region.hardBoundary.length < 3) continue;
      let cx = 0;
      let cy = 0;
      for (const p of region.hardBoundary) {
        cx += p.x;
        cy += p.y;
      }
      const k = region.hardBoundary.length;
      targetRing[region.regionId] = region.hardBoundary;
      targetCx[region.regionId] = cx / k;
      targetCy[region.regionId] = cy / k;
    }

    // Member centroid per cluster: a better interior target than the ring's vertex
    // average, which can fall outside a concave (clipped) contour.
    const sumX = new Float64Array(maxCid + 1);
    const sumY = new Float64Array(maxCid + 1);
    const cnt = new Int32Array(maxCid + 1);
    const n = this.graph.nodeCount;
    for (let i = 0; i < n; i++) {
      const cid = clusterArr[i];
      if (cid < 0 || cid > maxCid) continue;
      sumX[cid] += xs[i];
      sumY[cid] += ys[i];
      cnt[cid]++;
    }
    const memberCx = new Float64Array(maxCid + 1);
    const memberCy = new Float64Array(maxCid + 1);
    for (let cid = 1; cid <= maxCid; cid++) {
      const k = cnt[cid];
      if (k > 0) {
        memberCx[cid] = sumX[cid] / k;
        memberCy[cid] = sumY[cid] / k;
      }
    }
    const interior = { x: 0, y: 0 };

    const flags = this.graph.flagsArray();
    const probe = { x: 0, y: 0 };
    for (let i = 0; i < this.graph.nodeCount; i++) {
      const cid = clusterArr[i];
      if (cid < 0) continue;
      const ring = targetRing[cid];
      if (!ring) continue;
      if ((flags[i] & NodeFlag.Fixed) !== 0) continue;
      probe.x = xs[i];
      probe.y = ys[i];
      if (pointInRing(probe, ring)) continue;
      // Pull toward a point that is guaranteed INSIDE this ring. Aiming at the
      // vertex-average can fail: for a concave (clipped) contour that average may
      // itself lie outside, so an escaped node can orbit forever -- the G8b
      // counterexample found 4/400 nodes still outside after 26 ticks. Project the
      // node onto the nearest boundary segment and step slightly inward along its
      // normal instead. The pull is still gradual (half the distance), so no
      // teleporting.
      let bestD2 = Infinity;
      let tx = targetCx[cid];
      let ty = targetCy[cid];
      // Prefer the member centroid when it is inside this ring: it is the natural
      // attractor and does not chase a moving clip edge.
      interior.x = memberCx[cid];
      interior.y = memberCy[cid];
      let haveInterior = cnt[cid] > 0 && pointInRing(interior, ring);
      if (haveInterior) {
        tx = interior.x;
        ty = interior.y;
      }
      for (let s = 0, p = ring.length - 1; haveInterior === false && s < ring.length; p = s++) {
        const a = ring[p];
        const b = ring[s];
        const abx = b.x - a.x;
        const aby = b.y - a.y;
        const len2 = abx * abx + aby * aby;
        let t = len2 > 0 ? ((probe.x - a.x) * abx + (probe.y - a.y) * aby) / len2 : 0;
        if (t < 0) t = 0;
        else if (t > 1) t = 1;
        const cx2 = a.x + abx * t;
        const cy2 = a.y + aby * t;
        const ddx = cx2 - probe.x;
        const ddy = cy2 - probe.y;
        const d2 = ddx * ddx + ddy * ddy;
        if (d2 >= bestD2) continue;
        bestD2 = d2;
        // Inward normal: the ring is CCW, so (-dy, dx) points into the interior.
        const len = Math.sqrt(len2);
        if (len < 1e-12) continue;
        // Published hard boundaries are CCW by construction (orientCCW in the
        // pipeline; power cells are CCW), so (-dy, dx) is the inward normal. Do not
        // use a "reference point" to guess the side: for a concave ring that point
        // can itself be outside, and the flip then sends the node outward.
        const nx = -aby / len;
        const ny = abx / len;
        // Aim a few pixels inside, not just across the line: the contour is rebuilt
        // from the moved nodes on the same frame, so land clear of the new edge.
        tx = cx2 + nx * 6;
        ty = cy2 + ny * 6;
      }
      const dx = tx - xs[i];
      const dy = ty - ys[i];
      const d = Math.hypot(dx, dy) || 1;
      const step = Math.min(d, Math.max(2, d * 0.5));
      xs[i] += (dx / d) * step;
      ys[i] += (dy / d) * step;
      this.graph.touchNode(ids[i]);
    }
  }

  private neighbourCtx = {
    queryCircle: (cx: number, cy: number, r: number, out?: ScratchSet): ScratchSet => {
      return this.neighbourIndex.queryCircle(cx, cy, r, out ?? this.scratch);
    },
    /**
     * Fast path used by `stepNodeForces`: returns only items after `minSlot`, so the
     * duplicate half of every unordered pair never leaves the index. Both variants
     * share the engine's single scratch set, so a step performs no per-node allocation.
     */
    queryCircleAfterSlot: (cx: number, cy: number, r: number, minSlot: number, out: ScratchSet): ScratchSet => {
      return this.neighbourIndex.queryCircleAfterSlot(cx, cy, r, minSlot, out);
    },
    /**
     * Zero-allocation slot query. This is the path `stepNodeForces` actually uses;
     * keeping the wrapper's shape in sync matters, because a missing method here
     * silently falls back to the id round trip (and cost 1.2s in a profile).
     */
    querySlotsAfterSlot: (cx: number, cy: number, r: number, minSlot: number, out: Int32Array, filterBox = true): number => {
      return this.neighbourIndex.querySlotsAfterSlot(cx, cy, r, minSlot, out, filterBox);
    },
  };

  /**
   * Enclosing radius per cluster in ONE pass over the node arrays.
   *
   * `clusterRadius` filters the entire node array once per cluster; at 30 clusters /
   * 5k nodes that is 150k comparisons every tick just to answer 30 numbers. This
   * walks each node once and bins it into its cluster's running maximum.
   */
  private computeClusterRadii(clusters: readonly { id: number; centroidX: number; centroidY: number }[]): Float64Array {
    const k = clusters.length;
    const radii = new Float64Array(k);
    if (k === 0) return radii;
    const idsList = this.graph.clusterIdsList();
    let maxId = 0;
    for (const id of idsList) if (id > maxId) maxId = id;
    const indexOfId = new Int32Array(maxId + 1).fill(-1);
    for (let i = 0; i < idsList.length; i++) indexOfId[idsList[i]] = i;
    const cx = new Float64Array(k);
    const cy = new Float64Array(k);
    for (let i = 0; i < k; i++) {
      cx[i] = clusters[i].centroidX;
      cy[i] = clusters[i].centroidY;
    }
    const n = this.graph.nodeCount;
    const xs = this.graph.xArray();
    const ys = this.graph.yArray();
    const rad = this.graph.radiusArray();
    const clusterArr = this.graph.clusterArray();
    for (let i = 0; i < n; i++) {
      const id = clusterArr[i];
      if (id < 0) continue;
      const idx = indexOfId[id];
      if (idx < 0) continue;
      const d = Math.hypot(xs[i] - cx[idx], ys[i] - cy[idx]) + rad[i];
      if (d > radii[idx]) radii[idx] = d;
    }
    return radii;
  }

  private rebuildNeighbourIndex(force = false): void {
    const n = this.graph.nodeCount;
    if (!force && n === this.neighbourIndex.size) {
      // Incremental: update only moved nodes.
      for (const id of this.graph.getMovedNodes()) {
        if (!this.graph.hasNode(id)) {
          this.neighbourIndex.remove(id);
          continue;
        }
        const slot = this.graph.nodeSlotIndex(id);
        const r = this.graph.radiusArray()[slot];
        this.neighbourIndex.updateBox(id, this.graph.xArray()[slot], this.graph.yArray()[slot], r);
      }
      this.neighbourIndex.reindex();
      return;
    }
    this.neighbourIndex.clear();
    for (let i = 0; i < n; i++) {
      const id = this.graph.nodeIdArray()[i];
      const x = this.graph.xArray()[i];
      const y = this.graph.yArray()[i];
      const r = this.graph.radiusArray()[i];
      this.neighbourIndex.insertBox(id, x, y, r);
    }
    this.neighbourIndex.reindex();
  }
}

function now(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}

function emptyValidation(): ValidationResult {
  return {
    valid: false,
    violations: [],
    minimumObservedSpacing: Number.POSITIVE_INFINITY,
    selfIntersections: [],
    overlappingPairs: [],
    touchingPairs: [],
    computationTime: 0,
    pairsChecked: 0,
  };
}

function emptyTimings(): PipelineTimings {
  return { readMs: 0, envelopeMs: 0, contourMs: 0, solverMs: 0, validateMs: 0, totalMs: 0 };
}

export type { Vp };
