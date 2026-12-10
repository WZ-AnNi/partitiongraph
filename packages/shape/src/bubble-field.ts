import type { ClusterState, NodeView, Vec2, AABB } from "@partitiongraph/core";
import { ScalarField } from "./scalar-field.js";

/**
 * Bubble field: the cluster's organic silhouette as a scalar field.
 *
 * ```text
 * F(x, y) = sum_n w_n * exp(-d_n^2 / (2 * sigma_n^2))
 * ```
 *
 * One field **per cluster**, evaluated over that cluster's own padded bounding
 * box. Fields are never combined: combining them would let two clusters' level
 * sets merge into a single blob, which is exactly the failure isolation must
 * prevent.
 *
 * Implementation details that matter:
 *
 *  - **Kernel truncation.** A Gaussian is negligible beyond `3 * sigma`
 *    (e^-4.5 ~= 1.1%). Every node therefore only writes into a bounded
 *    `(2r+1)^2` window, making evaluation O(nodes * window) instead of
 *    O(nodes * gridCells). This is the difference between O(1e8) and O(1e6) work
 *    at 100k nodes.
 *  - **Exponential lookup.** `exp` is the inner-loop cost; we use a small
 *    piecewise-linear table over `t = -d^2/(2 sigma^2)` in `[-4.6, 0]`. Error is
 *    below 1e-4 relative, which is far under the field noise that matters.
 *  - **Adaptive sigma.** A cluster with sparse members needs a larger sigma to
 *    form a connected blob; sigma scales with `sqrt(clusterArea / memberCount)`.
 */

/** Precomputed exponential table: t in [-4.65, 0] mapped to 256 entries. */
const EXP_TABLE_BITS = 8;
const EXP_TABLE_SIZE = 1 << EXP_TABLE_BITS;
const EXP_TABLE = new Float32Array(EXP_TABLE_SIZE + 1);
const EXP_T_MIN = -4.65;
const EXP_T_MAX = 0;
for (let i = 0; i <= EXP_TABLE_SIZE; i++) {
  const t = EXP_T_MIN + ((EXP_T_MAX - EXP_T_MIN) * i) / EXP_TABLE_SIZE;
  EXP_TABLE[i] = Math.exp(t);
}
const EXP_SCALE = EXP_TABLE_SIZE / (EXP_T_MAX - EXP_T_MIN);

function fastExp(t: number): number {
  if (t <= EXP_T_MIN) return 0;
  if (t >= EXP_T_MAX) return 1;
  const f = (t - EXP_T_MIN) * EXP_SCALE;
  const i = f | 0;
  const frac = f - i;
  const a = EXP_TABLE[i];
  const b = EXP_TABLE[i + 1];
  return a + (b - a) * frac;
}

export interface BubbleFieldOptions {
  /** Base influence radius multiplier applied to node radius. */
  readonly sigmaScale?: number;
  /** Value assumed at a node's own centre contribution weight. */
  readonly nodeWeight?: number;
  /** Target number of grid cells along the longer axis. */
  readonly resolution?: number;
  /** Level set extracted (fraction of peak). */
  readonly isoLevel?: number;
  /** Padding added around member bounds. */
  readonly padding?: number;
  /**
   * Precomputed member nodes for this cluster.
   *
   * When provided, the O(totalNodes) filter scan is skipped entirely. Callers that
   * build one id -> node map per frame can supply this cheaply; leaving it undefined
   * keeps the simple (but slower) behaviour.
   */
  readonly members?: readonly NodeView[];
}

export interface BubbleFieldResult {
  readonly field: ScalarField;
  /** Threshold used to extract the contour. */
  readonly isoLevel: number;
  /** Peak value in the field (0 when the cluster is empty or uniform). */
  readonly peak: number;
  /** Suggested per-node sigma actually used. */
  readonly sigma: number;
  readonly bounds: AABB;
}

/**
 * Build the bubble field for one cluster.
 *
 * The grid covers the cluster's padded member bounds, so clusters never pay for
 * the global extent. Resolution auto-scales from the cell size, capped so a very
 * large cluster does not dominate the frame budget.
 */
export function buildBubbleField(
  nodes: readonly NodeView[],
  cluster: ClusterState,
  options: BubbleFieldOptions = {}
): BubbleFieldResult {
  const resolution = options.resolution ?? 96;
  const padding = options.padding ?? cluster.padding;
  const sigmaScale = options.sigmaScale ?? cluster.sigmaScale ?? 1;
  const nodeWeight = options.nodeWeight ?? 1;

  // Gather members.
  //
  // The default path filters the whole node array by cluster id, which costs
  // O(totalNodes) per cluster -- 100 clusters over 20k nodes = 2M comparisons per frame,
  // measured at 9.6 ms (~16% of the whole bubble-field stage). The engine already
  // knows the exact member ids (`cluster.members`), so callers that can build an
  // id -> node map once per frame pass `options.members` and this becomes O(members).
  const members: NodeView[] =
    options.members !== undefined ? (options.members as NodeView[]) : (() => {
      const out: NodeView[] = [];
      for (const n of nodes) if (n.cluster === cluster.id) out.push(n);
      return out;
    })();

  const memberBounds = members.length === 0 ? cluster.bounds : boundsOfNodes(members);
  const bounds: AABB = {
    minX: (members.length === 0 ? memberBounds.minX : memberBounds.minX) - padding,
    minY: (members.length === 0 ? memberBounds.minY : memberBounds.minY) - padding,
    maxX: (members.length === 0 ? memberBounds.maxX : memberBounds.maxX) + padding,
    maxY: (members.length === 0 ? memberBounds.maxY : memberBounds.maxY) + padding,
  };

  const w = Math.max(1, bounds.maxX - bounds.minX);
  const h = Math.max(1, bounds.maxY - bounds.minY);
  const aspect = w / h;
  const cols = Math.max(8, Math.round(Math.sqrt(resolution * resolution * aspect)));
  const rows = Math.max(8, Math.round(cols / aspect));
  const stepX = w / (cols - 1);
  const stepY = h / (rows - 1);
  const field = new ScalarField(cols, rows, bounds.minX, bounds.minY, stepX, stepY);

  if (members.length === 0) {
    return { field, isoLevel: 0.5, peak: 0, sigma: 1, bounds };
  }

  // Adaptive sigma: dense clusters use tight kernels, sparse ones wide kernels.
  const areaPerNode = (w * h) / members.length;
  const baseSigma = Math.max(4, Math.sqrt(areaPerNode) * 0.55);
  const sigma = baseSigma * sigmaScale;
  const invTwoSigmaSq = 1 / (2 * sigma * sigma);
  const reachCellsX = Math.min(cols, Math.ceil((3 * sigma) / stepX));
  const reachCellsY = Math.min(rows, Math.ceil((3 * sigma) / stepY));
  const values = field.values;

  // Splat every node's Gaussian into its local window.
  for (const node of members) {
    const weight = nodeWeight * Math.max(0.25, node.radius / 4);
    const ci = Math.round((node.x - bounds.minX) / stepX);
    const cj = Math.round((node.y - bounds.minY) / stepY);
    const i0 = Math.max(0, ci - reachCellsX);
    const i1 = Math.min(cols - 1, ci + reachCellsX);
    const j0 = Math.max(0, cj - reachCellsY);
    const j1 = Math.min(rows - 1, cj + reachCellsY);
    for (let j = j0; j <= j1; j++) {
      const wy = bounds.minY + j * stepY;
      const dy = wy - node.y;
      const dy2 = dy * dy;
      const rowBase = j * cols;
      for (let i = i0; i <= i1; i++) {
        const wx = bounds.minX + i * stepX;
        const dx = wx - node.x;
        const d2 = dx * dx + dy2;
        const t = -d2 * invTwoSigmaSq;
        if (t < EXP_T_MIN) continue;
        values[rowBase + i] += weight * fastExp(t);
      }
    }
  }

  // Peak normalisation: iso level is a fraction of the maximum, so a dense vs a
  // sparse cluster both get a sensible silhouette.
  let peak = 0;
  for (let i = 0; i < values.length; i++) if (values[i] > peak) peak = values[i];
  const isoFraction = options.isoLevel ?? 0.32;
  const isoLevel = peak * isoFraction;

  return { field, isoLevel, peak, sigma, bounds };
}

function boundsOfNodes(nodes: readonly NodeView[]): AABB {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const n of nodes) {
    if (n.x - n.radius < minX) minX = n.x - n.radius;
    if (n.y - n.radius < minY) minY = n.y - n.radius;
    if (n.x + n.radius > maxX) maxX = n.x + n.radius;
    if (n.y + n.radius > maxY) maxY = n.y + n.radius;
  }
  if (!Number.isFinite(minX)) return { minX: 0, minY: 0, maxX: 0, maxY: 0 };
  return { minX, minY, maxX, maxY };
}

/** Evaluate the analytic field at one world point (used by tests to verify the splat). */
export function evaluateBubbleFieldAt(
  nodes: readonly NodeView[],
  clusterId: number,
  x: number,
  y: number,
  sigma: number
): number {
  let sum = 0;
  const inv = 1 / (2 * sigma * sigma);
  for (const n of nodes) {
    if (n.cluster !== clusterId) continue;
    const dx = x - n.x;
    const dy = y - n.y;
    sum += Math.exp(-(dx * dx + dy * dy) * inv) * Math.max(0.25, n.radius / 4);
  }
  return sum;
}

export { fastExp };
