import { NodeFlag } from "@partitiongraph/core";
import {
  ComputeScheduler,
  TypeScriptBackend,
  detectEnvironment,
  type BubbleFieldInput,
  type CollisionCandidatesInput,
  type ComputeBackend,
  type ForceSimulationInput,
  type KernelName,
} from "@partitiongraph/compute";
import { DEFAULT_FORCE_PARAMS } from "@partitiongraph/layout";
import type { GraphSnapshot } from "@partitiongraph/renderer";

/**
 * Compute-backend panel.
 *
 * Lets the playground pair the rendering backend with a COMPUTE backend
 * (TypeScript / Rust-WASM / WASM-SIMD / WebGPU / auto-scheduler) and actually run
 * the engine's hot kernels on the live dataset through it, reporting timing and
 * whether the result matches the TypeScript reference.
 *
 * Why it dispatches directly instead of pushing the backend into the engine: the
 * engine's tick() is synchronous while every accelerated dispatch is async (GPU /
 * worker), so it computes inline for now. This panel is the honest way to exercise
 * the compute layer against the real dataset without faking a synchronous GPU call.
 */

export type ComputeKind = "auto" | "typescript" | "wasm" | "wasm-simd" | "webgpu";

const LABELS: Record<ComputeKind, string> = {
  typescript: "TypeScript (inline, default)",
  wasm: "Rust / WASM",
  "wasm-simd": "Rust / WASM SIMD",
  webgpu: "WebGPU compute",
  auto: "Auto (scheduler)",
};

export interface ComputePanelEls {
  readonly select: HTMLSelectElement;
  readonly env: HTMLElement;
  readonly run: HTMLButtonElement;
  readonly status: HTMLElement;
  readonly results: HTMLElement;
}

interface Row {
  readonly kernel: string;
  readonly size: number;
  readonly backend: string;
  readonly kernelMs: number | null;
  readonly wallMs: number | null;
  readonly check: string;
  readonly pass: boolean;
  readonly note: string;
}

function msg(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

const MAX_NODES = 3000;

function buildForceInput(snap: GraphSnapshot): { input: ForceSimulationInput; note: string } {
  const n = Math.min(snap.nodes.length, MAX_NODES);
  const x = new Float32Array(n), y = new Float32Array(n);
  const vx = new Float32Array(n), vy = new Float32Array(n);
  const radius = new Float32Array(n), mass = new Float32Array(n);
  const fixed = new Uint8Array(n), cluster = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const nd = snap.nodes[i];
    x[i] = nd.x; y[i] = nd.y; radius[i] = nd.radius; mass[i] = nd.mass;
    cluster[i] = nd.cluster;
    fixed[i] = (nd.flags & NodeFlag.Fixed) !== 0 ? 1 : 0;
  }
  const ep: number[] = [];
  const ew: number[] = [];
  for (const e of snap.edges) {
    if (e.source < n && e.target < n) { ep.push(e.source, e.target); ew.push(e.weight); }
  }
  const params = {
    edgeStrength: DEFAULT_FORCE_PARAMS.edgeStrength,
    edgeLength: DEFAULT_FORCE_PARAMS.edgeLength,
    repulsionStrength: DEFAULT_FORCE_PARAMS.repulsionStrength,
    repulsionMinDistance: DEFAULT_FORCE_PARAMS.repulsionMinDistance,
    clusterStrength: DEFAULT_FORCE_PARAMS.clusterStrength,
    centeringStrength: DEFAULT_FORCE_PARAMS.centeringStrength,
    damping: DEFAULT_FORCE_PARAMS.damping,
    maxVelocity: DEFAULT_FORCE_PARAMS.maxVelocity,
    timeStep: DEFAULT_FORCE_PARAMS.timeStep,
    // The engine's neighbour index uses edgeLength * 2.2 as the query radius.
    repulseRadius: DEFAULT_FORCE_PARAMS.edgeLength * 2.2,
  };
  return {
    input: {
      count: n, x, y, vx, vy, radius, mass, fixed, cluster,
      edgeEndpoints: Int32Array.from(ep), edgeWeight: Float32Array.from(ew), params,
    },
    note: n < snap.nodes.length ? `sampled ${n}/${snap.nodes.length} nodes` : "",
  };
}

function buildCollisionInput(snap: GraphSnapshot): { input: CollisionCandidatesInput; note: string } {
  const n = Math.min(snap.nodes.length, MAX_NODES);
  const x = new Float32Array(n), y = new Float32Array(n), radius = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const nd = snap.nodes[i];
    x[i] = nd.x; y[i] = nd.y; radius[i] = nd.radius;
  }
  return {
    input: { count: n, x, y, radius, cellSize: DEFAULT_FORCE_PARAMS.edgeLength, padding: 1 },
    note: n < snap.nodes.length ? `sampled ${n}/${snap.nodes.length} nodes` : "",
  };
}

function buildBubbleInput(snap: GraphSnapshot): { input: BubbleFieldInput; size: number; note: string } | null {
  if (snap.clusters.length === 0) return null;
  const byId = new Map<number, { x: number; y: number }>();
  for (const nd of snap.nodes) byId.set(nd.id, { x: nd.x, y: nd.y });
  // Pick the cluster with the most members that still resolve to node positions.
  let best: { id: number; pts: { x: number; y: number }[] } | null = null;
  for (const cl of snap.clusters) {
    const pts: { x: number; y: number }[] = [];
    for (const id of cl.members) {
      const p = byId.get(id);
      if (p) pts.push(p);
    }
    if (pts.length > 0 && (best === null || pts.length > best.pts.length)) best = { id: cl.id, pts };
  }
  if (best === null) return null;
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of best.pts) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const cols = 64, rows = 64;
  const pad = 20;
  const stepX = Math.max(1, (maxX - minX + pad * 2) / (cols - 1));
  const stepY = Math.max(1, (maxY - minY + pad * 2) / (rows - 1));
  const sigma = Math.max(4, Math.max(stepX, stepY) * 1.5);
  const nodeX = new Float32Array(best.pts.length), nodeY = new Float32Array(best.pts.length), nodeWeight = new Float32Array(best.pts.length).fill(1);
  for (let i = 0; i < best.pts.length; i++) { nodeX[i] = best.pts[i].x; nodeY[i] = best.pts[i].y; }
  return {
    input: {
      nodeCount: best.pts.length, nodeX, nodeY, nodeWeight,
      cols, rows,
      originX: minX - pad, originY: minY - pad,
      stepX, stepY, sigma, cutoff: sigma * 3,
    },
    size: cols * rows,
    note: `cluster ${best.id}, ${best.pts.length} nodes`,
  };
}

function forceDelta(a: { x: Float32Array; y: Float32Array }, b: { x: Float32Array; y: Float32Array }): { maxAbs: number } {
  let maxAbs = 0;
  const n = Math.min(a.x.length, b.x.length);
  for (let i = 0; i < n; i++) {
    const dx = Math.abs(a.x[i] - b.x[i]);
    const dy = Math.abs(a.y[i] - b.y[i]);
    if (dx > maxAbs) maxAbs = dx;
    if (dy > maxAbs) maxAbs = dy;
  }
  return { maxAbs };
}

function pairSetMatch(a: Int32Array, b: Int32Array): boolean {
  const key = (p: Int32Array) => {
    const out: string[] = [];
    for (let i = 0; i < p.length; i += 2) out.push(`${p[i]}:${p[i + 1]}`);
    return out.sort().join("|");
  };
  return key(a) === key(b);
}

export class ComputePanel {
  private kind: ComputeKind = "typescript";
  private readonly built = new Map<ComputeKind, ComputeBackend>();
  private readonly scheduler = new ComputeScheduler();
  private readonly reference = new TypeScriptBackend();
  private refReady = false;
  private running = false;
  private autoPrepared = false;

  constructor(private readonly els: ComputePanelEls, private readonly getSnapshot: () => GraphSnapshot | null) {}

  async init(): Promise<void> {
    for (const k of Object.keys(LABELS) as ComputeKind[]) {
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = LABELS[k];
      this.els.select.appendChild(opt);
    }
    this.els.select.value = this.kind;
    this.els.status.innerHTML =
      'Backend applies to the <b>live</b> per-frame node-force step (watch “Node forces” / FPS). ' +
      'Heads-up: the WASM force kernel now uses a spatial grid and is <b>faster</b> than the inline step above ~1k nodes ' +
      '(measured 1.3x at 5k and 1.9x at 20k for repulsion; the whole force step lands near parity because collision ' +
      'projection — which the kernel does not touch — is the larger half). Offload also costs one async hop per frame, ' +
      'so prefer it when the force step dominates the frame.';
    this.els.select.addEventListener("change", () => {
      this.kind = this.els.select.value as ComputeKind;
      this.els.status.textContent = `selected ${LABELS[this.kind]}`;
      // Results from another backend would be misleading; clear them.
      this.els.results.innerHTML = '<p class="hint">Backend changed — press "Run compute check".</p>';
    });
    this.els.run.addEventListener("click", () => void this.runCheck());
    void this.showEnv();
  }

  private async showEnv(): Promise<void> {
    try {
      const e = await detectEnvironment();
      const bits = [
        `cores ${e.hardwareConcurrency}`,
        `wasm ${e.hasWebAssembly ? "yes" : "no"}`,
        `simd ${e.webAssemblySimd ? "yes" : "no"}`,
        `threads ${e.webAssemblyThreads ? "yes" : "no"}`,
        `webgpu ${e.hasWebGPU ? "yes" : "no"}`,
      ];
      this.els.env.textContent = bits.join(" · ");
    } catch (err) {
      this.els.env.textContent = `environment probe failed: ${msg(err)}`;
    }
  }

  /** Build (once) and initialise the backend for a concrete kind. */
  private async ensure(kind: ComputeKind): Promise<ComputeBackend | null> {
    if (kind === "auto") return null;
    const existing = this.built.get(kind);
    if (existing) return existing;
    let backend: ComputeBackend;
    try {
      if (kind === "typescript") {
        backend = new TypeScriptBackend();
      } else if (kind === "wasm") {
        const m = await import("@partitiongraph/compute-wasm");
        backend = m.createWasmBackend();
      } else if (kind === "wasm-simd") {
        const m = await import("@partitiongraph/compute-wasm");
        backend = m.createWasmSimdBackend();
      } else {
        const m = await import("@partitiongraph/compute-webgpu");
        backend = new m.WebGpuBackend();
      }
    } catch (err) {
      this.els.status.textContent = `${LABELS[kind]} failed to load: ${msg(err)}`;
      return null;
    }
    this.built.set(kind, backend);
    const res = await backend.init();
    if (!res.ok) {
      this.els.status.textContent = `${LABELS[kind]}: unavailable — ${res.error.message}`;
      return backend;
    }
    // Only register a backend the scheduler may route to once it initialised cleanly.
    this.scheduler.register(backend);
    this.els.status.textContent = `${LABELS[kind]}: ready · ${backend.capabilities.kernels.length} kernels · deterministic=${backend.capabilities.deterministic}`;
    return backend;
  }

  private async ensureReference(): Promise<void> {
    if (this.refReady) return;
    await this.reference.init();
    this.scheduler.register(this.reference);
    this.refReady = true;
  }

  private async prepareAuto(): Promise<void> {
    for (const k of ["typescript", "wasm", "wasm-simd", "webgpu"] as ComputeKind[]) {
      await this.ensure(k);
    }
  }

  private pickBackend(kernel: KernelName, size: number): { backend: ComputeBackend; label: string; reason?: string } {
    if (this.kind === "auto") {
      const d = this.scheduler.route({ kernel, size });
      const b = this.scheduler.getBackend(d.backend) ?? this.reference;
      return { backend: b, label: d.backend, reason: d.reason };
    }
    const b = this.built.get(this.kind) ?? this.reference;
    return { backend: b, label: this.kind };
  }

  private async row<T>(
    kernel: KernelName,
    size: number,
    note: string,
    refCall: () => Promise<{ ok: boolean; value?: T; error?: { message: string }; elapsedMs: number }>,
    candCall: (b: ComputeBackend) => Promise<{ ok: boolean; value?: T; error?: { message: string }; elapsedMs: number }>,
    metric: (ref: T, cand: T) => { pass: boolean; text: string }
  ): Promise<Row> {
    const ref = await refCall();
    if (!ref.ok || ref.value === undefined) {
      return { kernel, size, backend: "—", kernelMs: null, wallMs: null, check: `reference failed: ${ref.error?.message ?? "?"}`, pass: false, note };
    }
    const { backend, label } = this.pickBackend(kernel, size);
    const t0 = performance.now();
    let cand: { ok: boolean; value?: T; error?: { message: string }; elapsedMs: number };
    try {
      cand = await candCall(backend);
    } catch (err) {
      return { kernel, size, backend: label, kernelMs: null, wallMs: null, check: `threw: ${msg(err)}`, pass: false, note };
    }
    const wallMs = performance.now() - t0;
    if (!cand.ok || cand.value === undefined) {
      return { kernel, size, backend: label, kernelMs: cand.elapsedMs, wallMs, check: `failed: ${cand.error?.message ?? "?"}`, pass: false, note };
    }
    const m = metric(ref.value, cand.value);
    return { kernel, size, backend: label, kernelMs: cand.elapsedMs, wallMs, check: m.text, pass: m.pass, note };
  }

  /**
   * Which backend should drive the LIVE per-frame node-force step right now.
   *
   * Returned `backend: null` means "use the engine's inline TypeScript path"
   * (either the user chose TypeScript, or Auto routed to TypeScript at this size).
   */
  async resolveFrameBackend(): Promise<{ backend: ComputeBackend | null; label: string }> {
    if (this.kind === "typescript") return { backend: null, label: "typescript" };
    if (this.kind === "auto") {
      if (!this.autoPrepared) {
        await this.prepareAuto();
        this.autoPrepared = true;
      }
      const snap = this.getSnapshot();
      const size = snap ? snap.nodes.length : 0;
      const d = this.scheduler.route({ kernel: "force-simulation", size });
      const b = this.scheduler.getBackend(d.backend);
      if (!b || d.backend === "typescript") return { backend: null, label: "typescript" };
      return { backend: b, label: d.backend };
    }
    const b = await this.ensure(this.kind);
    if (!b) return { backend: null, label: this.kind + " (unavailable)" };
    const ready = b.capabilities.available && b.capabilities.kernels.includes("force-simulation");
    return { backend: ready ? b : null, label: ready ? this.kind : this.kind + " (unavailable)" };
  }

  /** One-line description of which backend the live frame loop is currently using. */
  describeActive(): string {
    return this.kind;
  }

  async runCheck(): Promise<void> {
    if (this.running) return;
    const snap = this.getSnapshot();
    if (!snap) { this.els.results.innerHTML = '<p class="hint">Build a dataset first.</p>'; return; }
    this.running = true;
    this.els.run.disabled = true;
    this.els.results.innerHTML = '<p class="hint">Running…</p>';
    try {
      await this.ensureReference();
      if (this.kind === "auto") await this.prepareAuto();
      else {
        const b = await this.ensure(this.kind);
        if (!b) { this.els.results.innerHTML = `<p class="hint">${LABELS[this.kind]} could not be loaded.</p>`; return; }
      }

      const rows: Row[] = [];
      const force = buildForceInput(snap);
      rows.push(await this.row("force-simulation", force.input.count, force.note,
        () => this.reference.forceSimulation(force.input),
        (b) => b.forceSimulation(force.input),
        (ref, cand) => {
          const d = forceDelta(ref, cand);
          return { pass: d.maxAbs < 1e-2, text: `max|Δ| ${d.maxAbs.toExponential(2)} px` };
        }));

      const coll = buildCollisionInput(snap);
      rows.push(await this.row("collision-candidates", coll.input.count, coll.note,
        () => this.reference.collisionCandidates(coll.input),
        (b) => b.collisionCandidates(coll.input),
        (ref, cand) => ({
          pass: pairSetMatch(ref.pairs, cand.pairs) && ref.pairCount === cand.pairCount,
          text: `${cand.pairCount} pairs (${pairSetMatch(ref.pairs, cand.pairs) ? "same set" : "DIFFER"})`,
        })));

      const bubble = buildBubbleInput(snap);
      if (bubble) {
        rows.push(await this.row("bubble-field", bubble.size, bubble.note,
          () => this.reference.bubbleField(bubble.input),
          (b) => b.bubbleField(bubble.input),
          (ref, cand) => {
            const scale = Math.max(1e-6, ref.peak);
            let maxRel = 0;
            for (let i = 0; i < ref.values.length; i++) maxRel = Math.max(maxRel, Math.abs(ref.values[i] - cand.values[i]) / scale);
            return { pass: maxRel < 1e-3, text: `max rel ${maxRel.toExponential(2)}` };
          }));
      }

      this.renderRows(rows);
    } catch (err) {
      this.els.results.innerHTML = `<p class="hint">compute check failed: ${msg(err)}</p>`;
    } finally {
      this.running = false;
      this.els.run.disabled = false;
    }
  }

  private renderRows(rows: readonly Row[]): void {
    const body = rows
      .map((r) => {
        const ms = r.kernelMs === null ? "—" : r.kernelMs.toFixed(2);
        const wall = r.wallMs === null ? "—" : r.wallMs.toFixed(2);
        const badge = r.pass ? '<span class="pill ok">✓</span>' : '<span class="pill bad">✗</span>';
        return `<tr><td>${r.kernel}</td><td>${r.size}</td><td>${r.backend}</td><td>${ms}</td><td>${wall}</td><td>${badge} ${r.check}</td></tr>`;
      })
      .join("");
    const notes = rows.filter((r) => r.note).map((r) => `${r.kernel}: ${r.note}`);
    this.els.results.innerHTML =
      `<table><thead><tr><th>Kernel</th><th>Size</th><th>Backend</th><th>kernel ms</th><th>wall ms</th><th>Check</th></tr></thead><tbody>${body}</tbody></table>` +
      (notes.length ? `<p class="hint">${notes.join(" · ")}</p>` : "");
  }
}
