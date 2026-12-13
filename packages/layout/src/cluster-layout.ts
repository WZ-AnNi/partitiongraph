import type { ClusterId, ClusterState, NodeView } from "@partitiongraph/core";

/**
 * Cluster-level layout.
 *
 * Node-level forces decide where *nodes* want to be. Cluster-level forces decide
 * where **regions** want to be, and the two must not fight: a cluster's members
 * are pulled toward the cluster centre, and the cluster centre is pushed away from
 * other clusters. That two-level structure is what lets the system keep clusters
 * apart even when intra-cluster edges are dense.
 *
 * This module computes *desired cluster centres*. It never moves nodes and never
 * writes geometry — the engine applies the result through the constraint solver,
 * so an illegal cluster motion can always be rejected.
 *
 * Forces:
 *  - **Repulsion** between cluster centroids (inverse square, using the cluster's
 *    effective radius so large clusters push harder).
 *  - **Attraction** toward each cluster's user-specified target (if any). This
 *    anchors the layout so a user can pin a cluster in place.
 *  - **Collision/separation** between cluster bounding radii: a hard positional
 *    correction so clusters never get closer than the sum of their radii plus
 *    spacing. Like node collision this is a projection, not a force.
 */

export interface ClusterLayoutParams {
  /** Repulsion constant between cluster centres. */
  readonly repulsion: number;
  /** Multiplier applied to the sum of the two clusters' effective radii. */
  readonly separationScale: number;
  /** Extra clearance between cluster envelopes. */
  readonly spacing: number;
  /** Strength of the pull toward each cluster's target. */
  readonly targetAttraction: number;
  /** Velocity damping. */
  readonly damping: number;
  /** Velocity clamp. */
  readonly maxSpeed: number;
  /** Per-step time scale. */
  readonly timeStep: number;
}

export const DEFAULT_CLUSTER_PARAMS: ClusterLayoutParams = {
  repulsion: 2400,
  separationScale: 1,
  spacing: 18,
  targetAttraction: 0.02,
  damping: 0.8,
  maxSpeed: 30,
  timeStep: 1,
};

export interface ClusterMotion {
  readonly clusterId: ClusterId;
  readonly x: number;
  readonly y: number;
  readonly vx: number;
  readonly vy: number;
  /** Effective radius used for collision/separation. */
  readonly radius: number;
}

export interface ClusterStepResult {
  readonly motions: readonly ClusterMotion[];
  readonly maxDisplacement: number;
  readonly separatedPairs: number;
}

/**
 * Effective radius of a cluster: the radius of the smallest circle that encloses
 * its members plus their node radii. Computed from live positions.
 */
export function clusterRadius(cluster: ClusterState, nodes: readonly NodeView[]): number {
  let maxD = 0;
  const cx = cluster.centroidX;
  const cy = cluster.centroidY;
  for (const n of nodes) {
    if (n.cluster !== cluster.id) continue;
    const d = Math.hypot(n.x - cx, n.y - cy) + n.radius;
    if (d > maxD) maxD = d;
  }
  return maxD;
}

/**
 * Advance cluster centres one step.
 *
 * State (positions/velocities) lives in the returned motions; the engine owns
 * persistence and feeds previous motions back in, so this function stays pure.
 */
export function stepClusterLayout(
  clusters: readonly ClusterState[],
  nodes: readonly NodeView[],
  previous: readonly ClusterMotion[] | null,
  params: ClusterLayoutParams = DEFAULT_CLUSTER_PARAMS,
  /**
   * Optional precomputed enclosing radius per cluster, aligned with `clusters`.
   * `clusterRadius` filters the whole node array per cluster (O(clusters x nodes));
   * callers that already have a cheap O(n) computation can provide the answer here.
   */
  precomputedRadii?: ArrayLike<number>
): ClusterStepResult {
  const n = clusters.length;
  const prevById = new Map<ClusterId, ClusterMotion>();
  if (previous) for (const m of previous) prevById.set(m.clusterId, m);

  // Working arrays.
  const px: number[] = new Array(n);
  const py: number[] = new Array(n);
  const vx: number[] = new Array(n);
  const vy: number[] = new Array(n);
  const rad: number[] = new Array(n);
  const ids: ClusterId[] = new Array(n);

  for (let i = 0; i < n; i++) {
    const c = clusters[i];
    const prev = prevById.get(c.id);
    ids[i] = c.id;
    px[i] = prev ? prev.x : c.centroidX;
    py[i] = prev ? prev.y : c.centroidY;
    vx[i] = prev ? prev.vx : 0;
    vy[i] = prev ? prev.vy : 0;
    rad[i] = Math.max(1, precomputedRadii?.[i] ?? clusterRadius(c, nodes));
  }

  // Repulsion + target attraction.
  for (let i = 0; i < n; i++) {
    let fx = 0;
    let fy = 0;
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const dx = px[i] - px[j];
      const dy = py[i] - py[j];
      const d2 = dx * dx + dy * dy;
      if (d2 < 1e-6) {
        // Deterministic separation for coincident centroids.
        const angle = ((i * 2654435761 + j * 40503) % 10000) / 10000 * Math.PI * 2;
        fx += Math.cos(angle);
        fy += Math.sin(angle);
        continue;
      }
      const d = Math.sqrt(d2);
      const f = (params.repulsion * (rad[i] + rad[j])) / d2;
      fx += (dx / d) * f;
      fy += (dy / d) * f;
    }
    const c = clusters[i];
    if (Number.isFinite(c.targetX) && Number.isFinite(c.targetY)) {
      fx += (c.targetX - px[i]) * params.targetAttraction * c.attraction;
      fy += (c.targetY - py[i]) * params.targetAttraction * c.attraction;
    }
    vx[i] = (vx[i] + fx * params.timeStep) * params.damping;
    vy[i] = (vy[i] + fy * params.timeStep) * params.damping;
  }

  // Velocity clamp + integrate.
  let maxDisplacement = 0;
  const maxV2 = params.maxSpeed * params.maxSpeed;
  for (let i = 0; i < n; i++) {
    let v2 = vx[i] * vx[i] + vy[i] * vy[i];
    if (v2 > maxV2) {
      const s = params.maxSpeed / Math.sqrt(v2);
      vx[i] *= s;
      vy[i] *= s;
    }
    const dx = vx[i] * params.timeStep;
    const dy = vy[i] * params.timeStep;
    px[i] += dx;
    py[i] += dy;
    const disp = Math.abs(dx) + Math.abs(dy);
    if (disp > maxDisplacement) maxDisplacement = disp;
  }

  // Hard separation projection between cluster circles.
  let separatedPairs = 0;
  for (let iter = 0; iter < 4; iter++) {
    let any = false;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const minD = (rad[i] + rad[j]) * params.separationScale + params.spacing;
        const dx = px[j] - px[i];
        const dy = py[j] - py[i];
        const d2 = dx * dx + dy * dy;
        if (d2 >= minD * minD) continue;
        const d = Math.sqrt(d2);
        if (d < 1e-9) {
          const angle = ((i * 7919 + j * 104729) % 1000) / 1000 * Math.PI * 2;
          px[j] += Math.cos(angle) * minD * 0.5;
          py[j] += Math.sin(angle) * minD * 0.5;
          any = true;
          separatedPairs++;
          continue;
        }
        const overlap = minD - d;
        const ux = dx / d;
        const uy = dy / d;
        px[i] -= ux * overlap * 0.5;
        py[i] -= uy * overlap * 0.5;
        px[j] += ux * overlap * 0.5;
        py[j] += uy * overlap * 0.5;
        any = true;
        separatedPairs++;
      }
    }
    if (!any) break;
  }

  const motions: ClusterMotion[] = new Array(n);
  for (let i = 0; i < n; i++) {
    motions[i] = { clusterId: ids[i], x: px[i], y: py[i], vx: vx[i], vy: vy[i], radius: rad[i] };
  }
  return { motions, maxDisplacement, separatedPairs };
}
