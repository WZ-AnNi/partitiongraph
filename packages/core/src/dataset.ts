import { Graph } from "./graph.js";
import { Rng, checksumFloats } from "./prng.js";
import type { AABB, ClusterId } from "./types.js";

/**
 * Deterministic benchmark dataset generator.
 *
 * Everything here is driven by a seeded {@link Rng}, so `generate(spec)` is a
 * pure function of its spec: the same spec always yields byte-identical node
 * positions, edge endpoints and cluster membership, and therefore the same
 * checksum. That is what makes the three-renderer comparison fair and the results
 * reproducible.
 *
 * The generator produces *clustered* graphs because the engine's whole purpose is
 * partitioning: nodes are laid out in Gaussian blobs around cluster centres, with
 * some inter-cluster bridges. Intra-cluster edges dominate (realistic community
 * structure), which is also what stresses the region outlines.
 */

export const DATASET_SCALES = {
  small: { nodes: 1_000, edges: 2_000, clusters: 10 },
  medium: { nodes: 5_000, edges: 15_000, clusters: 30 },
  large: { nodes: 20_000, edges: 80_000, clusters: 100 },
  xlarge: { nodes: 50_000, edges: 200_000, clusters: 200 },
  stress: { nodes: 100_000, edges: 500_000, clusters: 500 },
} as const;

export type DatasetScale = keyof typeof DATASET_SCALES;

export interface DatasetSpec {
  readonly scale?: DatasetScale;
  readonly nodes: number;
  readonly edges: number;
  readonly clusters: number;
  readonly seed: number;
  /** World-space extent of the generated layout. */
  readonly extent?: number;
  /** Standard deviation of nodes around their cluster centre. */
  readonly clusterSpread?: number;
  /** Fraction of edges that cross cluster boundaries. */
  readonly crossClusterEdgeRatio?: number;
  /** Node radius range. */
  readonly radiusRange?: readonly [number, number];
  /** Fraction of nodes pinned as fixed. */
  readonly fixedRatio?: number;
}

export interface DatasetMetadata {
  readonly seed: number;
  readonly scale: DatasetScale | "custom";
  readonly nodeCount: number;
  readonly edgeCount: number;
  readonly clusterCount: number;
  readonly extent: number;
  readonly clusterSpread: number;
  readonly crossClusterEdgeRatio: number;
  readonly radiusRange: readonly [number, number];
  readonly fixedRatio: number;
  /** Structural checksum over node positions, cluster assignment and edge endpoints. */
  readonly checksum: number;
  /** Deterministic digest of the whole spec, stable across runs. */
  readonly specDigest: string;
}

export interface Dataset {
  readonly graph: Graph;
  readonly metadata: DatasetMetadata;
  readonly clusterIds: readonly ClusterId[];
}

export function scaleSpec(scale: DatasetScale, seed: number): DatasetSpec {
  const s = DATASET_SCALES[scale];
  return { scale, nodes: s.nodes, edges: s.edges, clusters: s.clusters, seed };
}

export function normalizeSpec(spec: DatasetSpec): Required<Omit<DatasetSpec, "scale">> & { scale: DatasetScale | "custom" } {
  const extentDefault = Math.max(1200, Math.sqrt(spec.nodes) * 44);
  return {
    scale: spec.scale ?? "custom",
    nodes: spec.nodes,
    edges: spec.edges,
    clusters: spec.clusters,
    seed: spec.seed,
    extent: spec.extent ?? extentDefault,
    clusterSpread: spec.clusterSpread ?? Math.max(40, extentDefault / Math.sqrt(Math.max(1, spec.clusters)) / 2.2),
    crossClusterEdgeRatio: spec.crossClusterEdgeRatio ?? 0.12,
    radiusRange: spec.radiusRange ?? [2.5, 5.5],
    fixedRatio: spec.fixedRatio ?? 0.01,
  };
}

/** Generate a full, deterministic dataset. */
/** Convenience: generate straight from a named scale. Documented in docs/api.md. */
export function generateScale(scale: DatasetScale, seed: number): Dataset {
  return generateDataset(scaleSpec(scale, seed));
}

export function generateDataset(spec: DatasetSpec): Dataset {
  const s = normalizeSpec(spec);
  const rng = new Rng(s.seed);
  const graph = new Graph(Math.max(64, s.nodes));

  // --- Cluster centres on a jittered grid, so blobs do not overlap at t=0. ---
  const cols = Math.ceil(Math.sqrt(s.clusters));
  const rows = Math.ceil(s.clusters / cols);
  const half = s.extent / 2;
  const cellW = s.extent / cols;
  const cellH = s.extent / rows;
  const clusterIds: ClusterId[] = [];
  for (let i = 0; i < s.clusters; i++) {
    const cx = -half + (i % cols) * cellW + cellW / 2;
    const cy = -half + Math.floor(i / cols) * cellH + cellH / 2;
    const jitter = Math.min(cellW, cellH) * 0.12;
    const tx = cx + rng.range(-jitter, jitter);
    const ty = cy + rng.range(-jitter, jitter);
    const id = graph.addCluster({
      label: `cluster-${i}`,
      targetX: tx,
      targetY: ty,
      padding: Math.max(16, s.clusterSpread * 0.9),
      sigmaScale: 1,
    });
    clusterIds.push(id);
  }

  // --- Nodes: gaussian blobs around their cluster target. ---
  const nodeCluster: number[] = new Array(s.nodes);
  const minR = s.radiusRange[0];
  const maxR = s.radiusRange[1];
  for (let i = 0; i < s.nodes; i++) {
    const ci = i % s.clusters;
    const cid = clusterIds[ci];
    const state = graph.getCluster(cid);
    // Squared radial distribution keeps the blob dense in the middle.
    const r = Math.sqrt(rng.next()) * s.clusterSpread;
    const theta = rng.next() * Math.PI * 2;
    const x = state.targetX + Math.cos(theta) * r;
    const y = state.targetY + Math.sin(theta) * r;
    const radius = minR + rng.next() * (maxR - minR);
    const fixed = rng.chance(s.fixedRatio);
    graph.addNode({
      x,
      y,
      radius,
      mass: 1,
      cluster: cid,
      flags: fixed ? 1 : 0,
    });
    nodeCluster[i] = ci;
  }

  // --- Edges: intra-cluster preferential, plus a controlled cross-cluster share. ---
  // Build per-cluster member lists first so edge sampling is O(1)-ish.
  const membersByCluster: number[][] = Array.from({ length: s.clusters }, () => []);
  for (let i = 0; i < s.nodes; i++) membersByCluster[nodeCluster[i]].push(i);

  const crossCount = Math.round(s.edges * s.crossClusterEdgeRatio);
  const intraCount = s.edges - crossCount;

  const addRandomEdge = (a: number, b: number) => {
    if (a === b) return false;
    graph.addEdge({ source: a, target: b, weight: 0.5 + rng.next() * 1.5, kind: "generated" });
    return true;
  };

  let created = 0;
  let guard = 0;
  while (created < intraCount && guard++ < intraCount * 8) {
    const ci = rng.int(0, s.clusters - 1);
    const pool = membersByCluster[ci];
    if (pool.length < 2) continue;
    const a = pool[rng.int(0, pool.length - 1)];
    const b = pool[rng.int(0, pool.length - 1)];
    if (addRandomEdge(a, b)) created++;
  }
  let crossCreated = 0;
  guard = 0;
  while (crossCreated < crossCount && guard++ < crossCount * 8) {
    const ci = rng.int(0, s.clusters - 1);
    let cj = rng.int(0, s.clusters - 1);
    if (cj === ci) cj = (ci + 1) % s.clusters;
    const pa = membersByCluster[ci];
    const pb = membersByCluster[cj];
    if (pa.length === 0 || pb.length === 0) continue;
    const a = pa[rng.int(0, pa.length - 1)];
    const b = pb[rng.int(0, pb.length - 1)];
    if (addRandomEdge(a, b)) crossCreated++;
  }

  graph.refreshClusterGeometry(clusterIds);

  // --- Checksum over the generated geometry. ---
  const xs = graph.xArray().subarray(0, graph.nodeCount);
  const ys = graph.yArray().subarray(0, graph.nodeCount);
  const clusters = graph.clusterArray().subarray(0, graph.nodeCount);
  const combined = new Float64Array(xs.length * 3);
  for (let i = 0; i < xs.length; i++) {
    combined[i * 3] = xs[i];
    combined[i * 3 + 1] = ys[i];
    combined[i * 3 + 2] = clusters[i];
  }
  const edgeChecksum = checksumFloats(
    Float64Array.from([...graph.edgeSourceArray(), ...graph.edgeTargetArray()].map(Number))
  );
  const checksum = (checksumFloats(combined) ^ edgeChecksum) >>> 0;

  const metadata: DatasetMetadata = {
    seed: s.seed,
    scale: s.scale,
    nodeCount: graph.nodeCount,
    edgeCount: graph.edgeCount,
    clusterCount: graph.clusterCount,
    extent: s.extent,
    clusterSpread: s.clusterSpread,
    crossClusterEdgeRatio: s.crossClusterEdgeRatio,
    radiusRange: s.radiusRange,
    fixedRatio: s.fixedRatio,
    checksum,
    specDigest: digestSpec(s),
  };

  return { graph, metadata, clusterIds };
}

/** Stable textual digest of a normalised spec (for result filenames and assertions). */
export function digestSpec(s: ReturnType<typeof normalizeSpec>): string {
  return [
    s.scale,
    `n${s.nodes}`,
    `e${s.edges}`,
    `c${s.clusters}`,
    `s${s.seed}`,
    `x${s.extent.toFixed(2)}`,
    `k${s.clusterSpread.toFixed(2)}`,
    `r${s.crossClusterEdgeRatio.toFixed(3)}`,
  ].join("-");
}

/**
 * Initial viewport that frames the dataset.
 * Datasets share this so every renderer starts from the identical camera.
 */
export function fittingViewport(bounds: AABB, width: number, height: number, padding = 1.1): {
  x: number;
  y: number;
  zoom: number;
} {
  const w = Math.max(1, bounds.maxX - bounds.minX);
  const h = Math.max(1, bounds.maxY - bounds.minY);
  const zoom = Math.min(width / (w * padding), height / (h * padding));
  return {
    x: (bounds.minX + bounds.maxX) / 2,
    y: (bounds.minY + bounds.maxY) / 2,
    zoom: Number.isFinite(zoom) && zoom > 0 ? zoom : 1,
  };
}

/** Cheap structural validation used by tests and benchmark sanity checks. */
export function verifyDataset(d: Dataset): { ok: boolean; problems: string[] } {
  const problems: string[] = [];
  const g = d.graph;
  if (g.nodeCount !== d.metadata.nodeCount) problems.push("nodeCount mismatch");
  if (g.edgeCount !== d.metadata.edgeCount) problems.push(`edgeCount mismatch: ${g.edgeCount} != ${d.metadata.edgeCount}`);
  if (g.clusterCount !== d.metadata.clusterCount) problems.push("clusterCount mismatch");
  const xs = g.xArray();
  const ys = g.yArray();
  for (let i = 0; i < g.nodeCount; i++) {
    if (!Number.isFinite(xs[i]) || !Number.isFinite(ys[i])) {
      problems.push(`non-finite position at slot ${i}`);
      break;
    }
  }
  // Every cluster must be non-empty for the default generator.
  for (const cid of d.clusterIds) {
    if (g.clusterMembersOf(cid).length === 0) problems.push(`empty cluster ${cid}`);
  }
  return { ok: problems.length === 0, problems };
}
