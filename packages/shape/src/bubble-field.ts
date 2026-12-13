import type { ClusterState, NodeView, AABB } from "@partitiongraph/core";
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

/**
 * Kernel cutoff: samples with t = -d^2/(2 sigma^2) below this are treated as
 * zero. The 256-entry exp lookup table that used to live here became dead when the
 * splat switched to separable exact exponentials (one exp per row/column); only the
 * cutoff is still needed.
 */
const EXP_T_MIN = -4.65;

// Reusable 1-D Gaussian factor buffers (the splat is separable). Grown, never
// shrunk; a module instance is single-threaded per worker.
let scratchRow = new Float64Array(0);
let scratchCol = new Float64Array(0);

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
  const values = field.values;

  // Splat every node's Gaussian into its local window.
  //
  // The Gaussian is SEPARABLE: exp(-(dx^2+dy^2)/2s^2) = expX(dx) * expY(dy).
  // Evaluating it as a 2D function costs one exp per cell; evaluating the two 1D
  // factors once per row/column and multiplying them costs a handful of exps plus
  // one multiply per cell. On the real 5k/30-cluster graph this is the difference
  // between ~170 exps and ~26 per node.
  // Match the historical support exactly: a ceiled (3-sigma / step) window around
  // the node's rounded cell, with a per-sample cutoff at EXP_T_MIN. Truncating at
  // an exact 3-sigma radius instead measurably changes the iso level (the tail sum
  // is ~1% per node) and shifted a real contour into a self-intersection.
  const reachCellsX = Math.min(cols, Math.ceil((3 * sigma) / stepX));
  const reachCellsY = Math.min(rows, Math.ceil((3 * sigma) / stepY));
  const minD2 = EXP_T_MIN / -invTwoSigmaSq;
  for (const node of members) {
    const weight = nodeWeight * Math.max(0.25, node.radius / 4);
    const ci = Math.round((node.x - bounds.minX) / stepX);
    const cj = Math.round((node.y - bounds.minY) / stepY);
    const i0 = Math.max(0, ci - reachCellsX);
    const i1 = Math.min(cols - 1, ci + reachCellsX);
    const j0 = Math.max(0, cj - reachCellsY);
    const j1 = Math.min(rows - 1, cj + reachCellsY);
    const ni = i1 - i0 + 1;
    const nj = j1 - j0 + 1;
    if (scratchRow.length < ni) scratchRow = new Float64Array(ni);
    if (scratchCol.length < nj) scratchCol = new Float64Array(nj);
    const rf = scratchRow;
    const cf = scratchCol;
    // Separable 1-D factors: exp(-(dx^2+dy^2)/2s^2) = expX(dx) * expY(dy).
    // One exp per row plus one per column, then a multiply per cell, instead of one
    // exp per cell (~170 -> ~26 per node at the default resolution).
    for (let i = i0; i <= i1; i++) {
      const dx = bounds.minX + i * stepX - node.x;
      rf[i - i0] = Math.exp(-dx * dx * invTwoSigmaSq);
    }
    for (let j = j0; j <= j1; j++) {
      const dy = bounds.minY + j * stepY - node.y;
      cf[j - j0] = Math.exp(-dy * dy * invTwoSigmaSq) * weight;
    }
    for (let j = j0; j <= j1; j++) {
      const rowBase = j * cols;
      const cy = cf[j - j0];
      const wy = bounds.minY + j * stepY - node.y;
      const wy2 = wy * wy;
      for (let i = i0; i <= i1; i++) {
        const wx = bounds.minX + i * stepX - node.x;
        // Per-sample cutoff, identical to the original field.
        if (wx * wx + wy2 > minD2) continue;
        values[rowBase + i] += rf[i - i0] * cy;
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
