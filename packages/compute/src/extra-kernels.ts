/**
 * Pure implementations of the six kernels added to close the compute-coverage gap:
 * polygon intersection, per-vertex polygon offset, uniform spatial hash, quadtree,
 * Chaikin spline smoothing, and a vector axpy. They are deliberately self-contained
 * (no dependency on @partitiongraph/geometry) so the compute layer stays beneath the
 * geometry layer, and so every accelerated backend can be diffed against this file.
 *
 * Numeric rules for cross-backend parity: only IEEE-754 correctly-rounded operations
 * (+ - * / and Math.sqrt) are used. Math.hypot is avoided because V8 implements it
 * with a Kahan-scaled algorithm that is not correctly rounded and would not match Rust.
 */
import type {
  PolygonIntersectionBatchInput,
  PolygonIntersectionBatchOutput,
  PolygonOffsetBatchInput,
  PolygonOffsetBatchOutput,
  SpatialHashBuildInput,
  SpatialHashBuildOutput,
  QuadtreeBuildInput,
  QuadtreeBuildOutput,
  SplineBatchInput,
  SplineBatchOutput,
  VectorOpsBatchInput,
  VectorOpsBatchOutput,
} from "./types.js";

/** Prefix-sum vertex offsets for a packed ring list. */
export function ringOffsets(ringSizes: Int32Array): Int32Array {
  const off = new Int32Array(ringSizes.length + 1);
  for (let i = 0; i < ringSizes.length; i++) off[i + 1] = off[i] + ringSizes[i];
  return off;
}

export function vectorOpsBatch(input: VectorOpsBatchInput): VectorOpsBatchOutput {
  const n = input.a.length;
  const out = new Float32Array(n);
  let dot = 0;
  for (let i = 0; i < n; i++) {
    const av = input.a[i];
    const bv = input.b[i];
    out[i] = av * input.alpha + bv;
    dot += av * bv;
  }
  return { out, dot };
}

/** One Chaikin corner-cutting pass. A ring of m vertices yields 2m points. */
export function splineBatch(input: SplineBatchInput): SplineBatchOutput {
  const off = ringOffsets(input.ringSizes);
  let outLen = 0;
  for (let r = 0; r < input.ringSizes.length; r++) outLen += input.ringSizes[r] * 2;
  const vertices = new Float32Array(outLen * 2);
  const ringSizes = new Int32Array(input.ringSizes.length);
  let w = 0;
  for (let r = 0; r < input.ringSizes.length; r++) {
    const m = input.ringSizes[r];
    ringSizes[r] = m * 2;
    const base = off[r] * 2;
    for (let i = 0; i < m; i++) {
      const j = i + 1 === m ? 0 : i + 1;
      const ax = input.vertices[base + i * 2];
      const ay = input.vertices[base + i * 2 + 1];
      const bx = input.vertices[base + j * 2];
      const by = input.vertices[base + j * 2 + 1];
      vertices[w++] = ax * 0.75 + bx * 0.25;
      vertices[w++] = ay * 0.75 + by * 0.25;
      vertices[w++] = ax * 0.25 + bx * 0.75;
      vertices[w++] = ay * 0.25 + by * 0.75;
    }
  }
  return { vertices, ringSizes };
}

/** Deterministic uniform-grid hash bucket per point. */
export function spatialHashBuild(input: SpatialHashBuildInput): SpatialHashBuildOutput {
  const n = input.count;
  const cells = input.cellSize;
  const buckets = Math.max(1, input.bucketCount | 0);
  const bucketOf = new Int32Array(n);
  const counts = new Int32Array(buckets);
  for (let i = 0; i < n; i++) {
    const cx = Math.floor(input.x[i] / cells);
    const cy = Math.floor(input.y[i] / cells);
    // 32-bit wrapping integer hash. This is deliberately NOT the f64 product form:
    // the GPU only has f32/u32, and a product of ~4.6e9 is not exactly representable
    // in f32, so the bucket would differ across backends. Math.imul reproduces the
    // same mod-2^32 product as WGSL u32 arithmetic and Rust wrapping_mul.
    const ux = cx >>> 0;
    const uy = cy >>> 0;
    const h = (Math.imul(ux, 92837111) ^ Math.imul(uy, 689287499)) >>> 0;
    const b = h % buckets;
    bucketOf[i] = b;
    counts[b]++;
  }
  const start = new Int32Array(buckets + 1);
  for (let b = 0; b < buckets; b++) start[b + 1] = start[b] + counts[b];
  const cursor = start.slice(0, buckets);
  const sortedOrder = new Int32Array(n);
  const sortedBucket = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const b = bucketOf[i];
    const dst = cursor[b]++;
    sortedOrder[dst] = i;
    sortedBucket[dst] = b;
  }
  return { bucketOf, sortedOrder, sortedBucket };
}

// ---- polygon predicates -----------------------------------------------------
function orient(ax: number, ay: number, bx: number, by: number, cx: number, cy: number): number {
  return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}
function onSegment(ax: number, ay: number, bx: number, by: number, px: number, py: number): boolean {
  return Math.min(ax, bx) <= px && px <= Math.max(ax, bx) && Math.min(ay, by) <= py && py <= Math.max(ay, by);
}
/** Segment intersection, counting touching and collinear overlap as an intersection. */
export function segmentsIntersect(
  ax: number, ay: number, bx: number, by: number,
  cx: number, cy: number, dx: number, dy: number
): boolean {
  const d1 = orient(cx, cy, dx, dy, ax, ay);
  const d2 = orient(cx, cy, dx, dy, bx, by);
  const d3 = orient(ax, ay, bx, by, cx, cy);
  const d4 = orient(ax, ay, bx, by, dx, dy);
  if (((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0))) return true;
  if (d1 === 0 && onSegment(cx, cy, dx, dy, ax, ay)) return true;
  if (d2 === 0 && onSegment(cx, cy, dx, dy, bx, by)) return true;
  if (d3 === 0 && onSegment(ax, ay, bx, by, cx, cy)) return true;
  if (d4 === 0 && onSegment(ax, ay, bx, by, dx, dy)) return true;
  return false;
}
/** Point in ring; points on the boundary count as inside. */
export function pointInRing(px: number, py: number, v: Float32Array, base: number, m: number): boolean {
  let inside = false;
  for (let i = 0, j = m - 1; i < m; j = i++) {
    const xi = v[base + i * 2];
    const yi = v[base + i * 2 + 1];
    const xj = v[base + j * 2];
    const yj = v[base + j * 2 + 1];
    if (orient(xj, yj, xi, yi, px, py) === 0 && onSegment(xj, yj, xi, yi, px, py)) return true;
    if (yi > py !== yj > py) {
      const xCross = ((xj - xi) * (py - yi)) / (yj - yi) + xi;
      if (px < xCross) inside = !inside;
    }
  }
  return inside;
}

export function polygonIntersectionBatch(input: PolygonIntersectionBatchInput): PolygonIntersectionBatchOutput {
  const off = ringOffsets(input.ringSizes);
  const pairCount = input.pairs.length / 2;
  const flags = new Uint8Array(pairCount);
  let intersectingPairs = 0;
  const v = input.vertices;
  for (let p = 0; p < pairCount; p++) {
    const ra = input.pairs[p * 2];
    const rb = input.pairs[p * 2 + 1];
    const ma = input.ringSizes[ra];
    const mb = input.ringSizes[rb];
    const ba = off[ra] * 2;
    const bb = off[rb] * 2;
    let hit = false;
    let aminx = Infinity, aminy = Infinity, amaxx = -Infinity, amaxy = -Infinity;
    for (let i = 0; i < ma; i++) {
      const x = v[ba + i * 2], y = v[ba + i * 2 + 1];
      if (x < aminx) aminx = x;
      if (x > amaxx) amaxx = x;
      if (y < aminy) aminy = y;
      if (y > amaxy) amaxy = y;
    }
    let bminx = Infinity, bminy = Infinity, bmaxx = -Infinity, bmaxy = -Infinity;
    for (let i = 0; i < mb; i++) {
      const x = v[bb + i * 2], y = v[bb + i * 2 + 1];
      if (x < bminx) bminx = x;
      if (x > bmaxx) bmaxx = x;
      if (y < bminy) bminy = y;
      if (y > bmaxy) bmaxy = y;
    }
    if (!(amaxx < bminx || bmaxx < aminx || amaxy < bminy || bmaxy < aminy)) {
      for (let i = 0; i < ma && !hit; i++) {
        const i2 = i + 1 === ma ? 0 : i + 1;
        const ax = v[ba + i * 2], ay = v[ba + i * 2 + 1];
        const bx = v[ba + i2 * 2], by = v[ba + i2 * 2 + 1];
        for (let j = 0; j < mb; j++) {
          const j2 = j + 1 === mb ? 0 : j + 1;
          const cx = v[bb + j * 2], cy = v[bb + j * 2 + 1];
          const dx = v[bb + j2 * 2], dy = v[bb + j2 * 2 + 1];
          if (segmentsIntersect(ax, ay, bx, by, cx, cy, dx, dy)) {
            hit = true;
            break;
          }
        }
      }
      if (!hit && ma > 0 && mb > 0) {
        if (pointInRing(v[bb], v[bb + 1], v, ba, ma)) hit = true;
        else if (pointInRing(v[ba], v[ba + 1], v, bb, mb)) hit = true;
      }
    }
    flags[p] = hit ? 1 : 0;
    if (hit) intersectingPairs++;
  }
  return { flags, intersectingPairs };
}

/** Per-vertex mitered offset; output keeps the input vertex count. */
export function polygonOffsetBatch(input: PolygonOffsetBatchInput): PolygonOffsetBatchOutput {
  const off = ringOffsets(input.ringSizes);
  const vertices = new Float32Array(input.vertices);
  const v = input.vertices;
  const limit = input.miterLimit;
  for (let r = 0; r < input.ringSizes.length; r++) {
    const m = input.ringSizes[r];
    const delta = input.deltas[r];
    const base = off[r] * 2;
    if (m < 3 || delta === 0) continue;
    let area2 = 0;
    for (let i = 0; i < m; i++) {
      const j = i + 1 === m ? 0 : i + 1;
      area2 += v[base + i * 2] * v[base + j * 2 + 1] - v[base + j * 2] * v[base + i * 2 + 1];
    }
    const sign = area2 >= 0 ? 1 : -1;
    for (let i = 0; i < m; i++) {
      const ip = i === 0 ? m - 1 : i - 1;
      const inx = i + 1 === m ? 0 : i + 1;
      const px = v[base + i * 2], py = v[base + i * 2 + 1];
      const ppx = v[base + ip * 2], ppy = v[base + ip * 2 + 1];
      const npx = v[base + inx * 2], npy = v[base + inx * 2 + 1];
      let e1x = px - ppx, e1y = py - ppy;
      let e2x = npx - px, e2y = npy - py;
      const l1 = Math.sqrt(e1x * e1x + e1y * e1y);
      const l2 = Math.sqrt(e2x * e2x + e2y * e2y);
      if (l1 === 0 || l2 === 0) continue;
      e1x /= l1;
      e1y /= l1;
      e2x /= l2;
      e2y /= l2;
      const n1x = e1y * sign, n1y = -e1x * sign;
      const n2x = e2y * sign, n2y = -e2x * sign;
      let mx = n1x + n2x, my = n1y + n2y;
      const ml = Math.sqrt(mx * mx + my * my);
      if (ml < 1e-12) {
        mx = n2x;
        my = n2y;
      } else {
        mx /= ml;
        my /= ml;
      }
      let cosHalf = mx * n2x + my * n2y;
      if (cosHalf < 1e-6) cosHalf = 1e-6;
      let len = delta / cosHalf;
      const cap = Math.abs(delta) * limit;
      if (Math.abs(len) > cap) len = len > 0 ? cap : -cap;
      vertices[base + i * 2] = px + mx * len;
      vertices[base + i * 2 + 1] = py + my * len;
    }
  }
  return { vertices };
}

// ---- quadtree ---------------------------------------------------------------
export function quadtreeBuild(input: QuadtreeBuildInput): QuadtreeBuildOutput {
  const n = input.count;
  const size0 = Math.max(input.boundsMaxX - input.boundsMinX, input.boundsMaxY - input.boundsMinY);
  const cap = Math.max(1, input.leafCapacity | 0);
  const maxDepth = Math.max(0, input.maxDepth | 0);

  const nodeMinX: number[] = [];
  const nodeMinY: number[] = [];
  const nodeSize: number[] = [];
  const nodeFirstChild: number[] = [];
  const nodeDepth: number[] = [];
  const nodeFirstPoint: number[] = [];
  const nodePointCount: number[] = [];
  const pointOrder = new Int32Array(n);
  for (let i = 0; i < n; i++) pointOrder[i] = i;

  const stack: { node: number; depth: number; start: number; count: number }[] = [];
  const pushNode = (minX: number, minY: number, sz: number, depth: number, start: number, count: number): number => {
    const idx = nodeMinX.length;
    nodeMinX.push(minX);
    nodeMinY.push(minY);
    nodeSize.push(sz);
    nodeFirstChild.push(-1);
    nodeDepth.push(depth);
    nodeFirstPoint.push(-1);
    nodePointCount.push(0);
    stack.push({ node: idx, depth, start, count });
    return idx;
  };
  pushNode(input.boundsMinX, input.boundsMinY, size0, 0, 0, n);

  while (stack.length > 0) {
    const item = stack.pop() as { node: number; depth: number; start: number; count: number };
    const { node, depth, start, count } = item;
    const sz = nodeSize[node];
    const half = sz * 0.5;
    if (count <= cap || depth >= maxDepth || half <= 0) {
      nodeFirstPoint[node] = start;
      nodePointCount[node] = count;
      continue;
    }
    const midX = nodeMinX[node] + half;
    const midY = nodeMinY[node] + half;
    const groups: number[][] = [[], [], [], []];
    for (let k = 0; k < count; k++) {
      const pi = pointOrder[start + k];
      const xh = input.x[pi] >= midX ? 1 : 0;
      const yh = input.y[pi] >= midY ? 1 : 0;
      groups[xh + 2 * yh].push(pi);
    }
    let cursor = start;
    const childStarts: number[] = [];
    const childCounts: number[] = [];
    for (let c = 0; c < 4; c++) {
      const g = groups[c];
      for (let t = 0; t < g.length; t++) pointOrder[cursor + t] = g[t];
      childStarts.push(cursor);
      childCounts.push(g.length);
      cursor += g.length;
    }
    const base = nodeMinX.length;
    nodeFirstChild[node] = base;
    for (let c = 0; c < 4; c++) {
      const cx = nodeMinX[node] + (c & 1 ? half : 0);
      const cy = nodeMinY[node] + (c & 2 ? half : 0);
      pushNode(cx, cy, half, depth + 1, childStarts[c], childCounts[c]);
    }
  }

  return {
    nodeCount: nodeMinX.length,
    nodeMinX: Float32Array.from(nodeMinX),
    nodeMinY: Float32Array.from(nodeMinY),
    nodeSize: Float32Array.from(nodeSize),
    nodeFirstChild: Int32Array.from(nodeFirstChild),
    nodeDepth: Int32Array.from(nodeDepth),
    nodeFirstPoint: Int32Array.from(nodeFirstPoint),
    nodePointCount: Int32Array.from(nodePointCount),
    pointOrder,
  };
}
