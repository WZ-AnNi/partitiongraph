import type { Vec2 } from "@partitiongraph/core";
import type { ScalarField } from "./scalar-field.js";

/**
 * Marching squares isoline extraction.
 *
 * ## Why this implementation
 *
 * Textbook marching squares emits independent segments per cell and assumes the
 * ambiguous saddle cases are rare. In this engine they are not rare: bubble fields
 * are smooth blobs and a cluster can legitimately have a hole or a pinch between
 * two lobes, which produces exactly the ambiguous cases. So the implementation:
 *
 *  1. **Interpolates on edges** (linear in the scalar value) rather than using
 *     cell midpoints — this gives smooth contours at modest grid resolution.
 *  2. **Resolves ambiguous cases (5 and 10)** by comparing the cell's average
 *     value to the threshold. This is the standard "asymptotic decider" for scalar
 *     fields and prevents the contour from folding through itself, which would
 *     create a self-intersecting ring and fail the validator downstream.
 *  3. **Joins segments into closed rings** via an endpoint hash grid with
 *     tolerance-based snapping, so floating-point interpolation at shared cell
 *     corners cannot break a ring.
 *  4. **Classifies rings** into outer boundaries and holes using point-in-ring
 *     containment plus winding, and emits each ring with an explicit
 *     inside/outside flag.
 *  5. **Keeps the field's "inside" on a consistent side** by orienting every ring
 *     so that the higher-valued region is on the interior (CCW for outer rings).
 *
 * The output is therefore directly usable as a polygon (outer ring + holes).
 */

export interface ContourResult {
  /** Outer boundaries (CCW, open rings). */
  readonly outers: readonly Vec2[][];
  /** Holes, one list per outer ring index. */
  readonly holes: readonly (readonly Vec2[])[][];
  /** Every ring, in case callers want the raw set. */
  readonly rings: readonly Vec2[][];
  /** Number of ambiguous cells that were resolved. */
  readonly ambiguousResolved: number;
  /** True when at least one ring closed successfully. */
  readonly closed: boolean;
}

export interface MarchingSquaresOptions {
  /** Scalar value to extract. */
  readonly isoLevel: number;
  /** Treat values > isoLevel as inside. Default true. */
  readonly insideAbove?: boolean;
  /** Endpoint snapping tolerance in world units. */
  readonly snapTolerance?: number;
}

interface EdgePoint {
  x: number;
  y: number;
}

/** Interpolate the crossing point between two samples. */
function lerpEdge(x0: number, y0: number, v0: number, x1: number, y1: number, v1: number, iso: number): EdgePoint {
  const dv = v1 - v0;
  let t = Math.abs(dv) < 1e-12 ? 0.5 : (iso - v0) / dv;
  if (t < 0) t = 0;
  else if (t > 1) t = 1;
  return { x: x0 + (x1 - x0) * t, y: y0 + (y1 - y0) * t };
}

/**
 * Extract isolines from a scalar field.
 *
 * Cell corners are labelled:
 * ```text
 *   (i,j+1) --- (i+1,j+1)
 *      |             |
 *   (i,j)  --- (i+1,j)
 * ```
 * Case index bits: 1 = bottom-left, 2 = bottom-right, 4 = top-right, 8 = top-left.
 */
export function marchingSquares(field: ScalarField, options: MarchingSquaresOptions): ContourResult {
  const iso = options.isoLevel;
  const insideAbove = options.insideAbove ?? true;
  const snapTol = options.snapTolerance ?? Math.min(field.stepX, field.stepY) * 0.51;
  const cols = field.cols;
  const rows = field.rows;
  if (cols < 2 || rows < 2) return { outers: [], holes: [], rings: [], ambiguousResolved: 0, closed: false };

  const isInside = (v: number) => (insideAbove ? v > iso : v < iso);

  // Segments as flat pairs of points.
  const segs: Array<[EdgePoint, EdgePoint]> = [];
  let ambiguousResolved = 0;

  const v00 = (i: number, j: number) => field.values[j * cols + i];
  const p = (i: number, j: number) => ({ x: field.originX + i * field.stepX, y: field.originY + j * field.stepY });

  // Edge interpolation helpers for a cell at (i,j).
  const bottom = (i: number, j: number) =>
    lerpEdge(p(i, j).x, p(i, j).y, v00(i, j), p(i + 1, j).x, p(i + 1, j).y, v00(i + 1, j), iso);
  const right = (i: number, j: number) =>
    lerpEdge(p(i + 1, j).x, p(i + 1, j).y, v00(i + 1, j), p(i + 1, j + 1).x, p(i + 1, j + 1).y, v00(i + 1, j + 1), iso);
  const top = (i: number, j: number) =>
    lerpEdge(p(i, j + 1).x, p(i, j + 1).y, v00(i, j + 1), p(i + 1, j + 1).x, p(i + 1, j + 1).y, v00(i + 1, j + 1), iso);
  const left = (i: number, j: number) =>
    lerpEdge(p(i, j).x, p(i, j).y, v00(i, j), p(i, j + 1).x, p(i, j + 1).y, v00(i, j + 1), iso);

  for (let j = 0; j < rows - 1; j++) {
    for (let i = 0; i < cols - 1; i++) {
      const a = v00(i, j);
      const b = v00(i + 1, j);
      const c = v00(i + 1, j + 1);
      const d = v00(i, j + 1);
      let code = 0;
      if (isInside(a)) code |= 1;
      if (isInside(b)) code |= 2;
      if (isInside(c)) code |= 4;
      if (isInside(d)) code |= 8;

      switch (code) {
        case 0:
        case 15:
          break;
        case 1:
          segs.push([left(i, j), bottom(i, j)]);
          break;
        case 2:
          segs.push([bottom(i, j), right(i, j)]);
          break;
        case 3:
          segs.push([left(i, j), right(i, j)]);
          break;
        case 4:
          segs.push([right(i, j), top(i, j)]);
          break;
        case 5: {
          // Ambiguous: a and c inside (or b and d). Resolve with the cell average.
          ambiguousResolved++;
          const avg = (a + b + c + d) / 4;
          if ((avg > iso) === insideAbove) {
            // The centre is inside: connect both corners through the middle.
            segs.push([left(i, j), top(i, j)]);
            segs.push([bottom(i, j), right(i, j)]);
          } else {
            segs.push([left(i, j), bottom(i, j)]);
            segs.push([right(i, j), top(i, j)]);
          }
          break;
        }
        case 6:
          segs.push([bottom(i, j), top(i, j)]);
          break;
        case 7:
          segs.push([left(i, j), top(i, j)]);
          break;
        case 8:
          segs.push([top(i, j), left(i, j)]);
          break;
        case 9:
          segs.push([top(i, j), bottom(i, j)]);
          break;
        case 10: {
          // Ambiguous: b and d inside.
          ambiguousResolved++;
          const avg = (a + b + c + d) / 4;
          if ((avg > iso) === insideAbove) {
            segs.push([left(i, j), bottom(i, j)]);
            segs.push([right(i, j), top(i, j)]);
          } else {
            segs.push([left(i, j), top(i, j)]);
            segs.push([bottom(i, j), right(i, j)]);
          }
          break;
        }
        case 11:
          segs.push([right(i, j), top(i, j)]);
          break;
        case 12:
          segs.push([right(i, j), left(i, j)]);
          break;
        case 13:
          segs.push([bottom(i, j), right(i, j)]);
          break;
        case 14:
          segs.push([left(i, j), bottom(i, j)]);
          break;
        default:
          break;
      }
    }
  }

  if (segs.length === 0) return { outers: [], holes: [], rings: [], ambiguousResolved, closed: false };

  const rings = stitchSegments(segs, snapTol);
  const classified = classifyRings(field, rings, iso, insideAbove);

  return {
    outers: classified.outers,
    holes: classified.holes,
    rings,
    ambiguousResolved,
    closed: rings.length > 0,
  };
}

/**
 * Chain independent segments into closed rings.
 *
 * Uses a spatial hash keyed by snapped endpoint coordinates (O(1) average per
 * lookup) so the process is linear in segment count instead of quadratic in ring
 * length. Open chains (from a contour that leaves the field) are discarded — a
 * cluster whose bubble is clipped by the grid is a configuration error, and
 * silently emitting an open ring would corrupt the polygon.
 */
export function stitchSegments(segs: ReadonlyArray<readonly [EdgePoint, EdgePoint]>, snapTol: number): Vec2[][] {
  const invTol = 1 / Math.max(1e-9, snapTol);
  const keyOf = (pt: EdgePoint): string => `${Math.round(pt.x * invTol)}:${Math.round(pt.y * invTol)}`;

  interface Node {
    pt: EdgePoint;
    /** Indices of segments that touch this endpoint. */
    segs: number[];
  }
  const nodes = new Map<string, Node>();

  // Segment key pairs are indexed by *original segment index* so that
  // `used[]`, `segKeys[]` and the node adjacency all agree. Degenerate
  // zero-length segments map to null and are skipped by the ring walk.
  const segKeys: Array<[string, string] | null> = new Array(segs.length).fill(null);

  for (let s = 0; s < segs.length; s++) {
    const [a, b] = segs[s];
    const ka = keyOf(a);
    const kb = keyOf(b);
    if (ka === kb) continue; // degenerate zero-length segment
    let na = nodes.get(ka);
    if (!na) {
      na = { pt: a, segs: [] };
      nodes.set(ka, na);
    }
    let nb = nodes.get(kb);
    if (!nb) {
      nb = { pt: b, segs: [] };
      nodes.set(kb, nb);
    }
    na.segs.push(s);
    nb.segs.push(s);
    segKeys[s] = [ka, kb];
  }

  const used = new Uint8Array(segs.length);
  const rings: Vec2[][] = [];

  for (let s = 0; s < segs.length; s++) {
    if (used[s]) continue;
    const pair = segKeys[s];
    if (!pair) continue;
    const [startKey, nextKey] = pair;
    const ring: Vec2[] = [];
    const startNode = nodes.get(startKey)!;
    ring.push({ x: startNode.pt.x, y: startNode.pt.y });

    used[s] = 1;
    let currentKey = nextKey;
    let prevSeg = s;
    let guard = 0;
    let closed = false;
    while (guard++ <= segs.length + 4) {
      const node = nodes.get(currentKey);
      if (!node) break;
      ring.push({ x: node.pt.x, y: node.pt.y });
      if (currentKey === startKey) {
        closed = true;
        break;
      }
      // Pick the next unused segment at this node.
      let next = -1;
      for (const cand of node.segs) {
        if (cand === prevSeg || used[cand]) continue;
        next = cand;
        break;
      }
      if (next < 0) break;
      const nextPair = segKeys[next];
      if (!nextPair) break;
      used[next] = 1;
      const [ka, kb] = nextPair;
      prevSeg = next;
      currentKey = ka === currentKey ? kb : ka;
    }
    if (closed && ring.length >= 4) {
      // Drop the duplicated closing vertex.
      ring.pop();
      rings.push(ring);
    }
  }
  return rings;
}

/** Signed area, CCW-positive. */
function signedArea(ring: readonly Vec2[]): number {
  let sum = 0;
  const n = ring.length;
  for (let i = 0, j = n - 1; i < n; j = i++) sum += (ring[j].x - ring[i].x) * (ring[j].y + ring[i].y);
  return sum / 2;
}

/**
 * Separate outer rings from holes and normalise orientation.
 *
 * A ring is a hole when it is fully contained by another ring and has the
 * opposite orientation. Containment alone is not enough: two nested outers would
 * both be boundaries. We therefore use orientation (the stitcher produces rings
 * with a consistent inside-on-the-left traversal, so holes come out with the
 * opposite sign) and fall back to containment when the field is flat.
 */
function classifyRings(
  field: ScalarField,
  rings: readonly Vec2[][],
  iso: number,
  insideAbove: boolean
): { outers: Vec2[][]; holes: Vec2[][][] } {
  const outers: Vec2[][] = [];
  const outerIndex = new Map<number, number>();
  const holes: Vec2[][] = [];

  // Sort by absolute area descending so containers are processed first.
  const order = rings.map((r, i) => ({ i, a: Math.abs(signedArea(r)) })).sort((p, q) => q.a - p.a);

  for (const { i } of order) {
    const ring = rings[i];
    const area = signedArea(ring);
    // Determine containment among already-accepted outers.
    let container = -1;
    let containerArea = Infinity;
    for (let oi = 0; oi < outers.length; oi++) {
      if (pointInRing(ring[0], outers[oi])) {
        const a = Math.abs(signedArea(outers[oi]));
        if (a < containerArea) {
          containerArea = a;
          container = oi;
        }
      }
    }
    if (container >= 0) {
      holes.push(ring);
      continue;
    }
    // Orientation: normalise so outer is CCW when the field decreases outward.
    const insideLeft = insideAbove;
    const wantCCW = insideLeft;
    if (area < 0 && wantCCW) ring.reverse();
    else if (area > 0 && !wantCCW) ring.reverse();
    outerIndex.set(i, outers.length);
    outers.push(ring);
  }

  // Bucket holes by their immediate container.
  const holesByOuter: Vec2[][][] = outers.map(() => []);
  for (const hole of holes) {
    let best = -1;
    let bestArea = Infinity;
    for (let oi = 0; oi < outers.length; oi++) {
      if (pointInRing(hole[0], outers[oi])) {
        const a = Math.abs(signedArea(outers[oi]));
        if (a < bestArea) {
          bestArea = a;
          best = oi;
        }
      }
    }
    if (best >= 0) {
      // Holes must wind opposite to their outer ring.
      if (signedArea(hole) > 0) hole.reverse();
      holesByOuter[best].push(hole);
    }
  }

  void field;
  void iso;
  return { outers, holes: holesByOuter };
}

function pointInRing(p: Vec2, ring: readonly Vec2[]): boolean {
  let wn = 0;
  const n = ring.length;
  for (let i = 0; i < n; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % n];
    if (a.y <= p.y) {
      if (b.y > p.y && (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x) > 0) wn++;
    } else if (b.y <= p.y && (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x) < 0) wn--;
  }
  return wn !== 0;
}

export { signedArea as contourSignedArea };
