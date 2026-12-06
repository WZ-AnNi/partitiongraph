/**
 * Ear-clipping triangulation for one closed ring.
 *
 * Region contours are generally CONCAVE in strict-geometry mode, so a centroid fan
 * is wrong (it produces triangles outside the polygon). Ear clipping is O(n^2) worst
 * case but region rings are small (tens to low hundreds of vertices), and it runs
 * once per changed region thanks to the engine's versioning, not per frame.
 *
 * Returns indices into the input ring, three per triangle. Degenerate input yields
 * an empty array rather than throwing or looping forever.
 */

const EPS = 1e-12;

function signedArea(xs: Float64Array, ys: Float64Array, order: readonly number[]): number {
  let sum = 0;
  const n = order.length;
  for (let i = 0; i < n; i++) {
    const a = order[i];
    const b = order[(i + 1) % n];
    sum += xs[a] * ys[b] - xs[b] * ys[a];
  }
  return sum * 0.5;
}

function cross(ax: number, ay: number, bx: number, by: number, cx: number, cy: number): number {
  return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

function pointInTriangle(
  px: number, py: number,
  ax: number, ay: number, bx: number, by: number, cx: number, cy: number
): boolean {
  const d1 = cross(ax, ay, bx, by, px, py);
  const d2 = cross(bx, by, cx, cy, px, py);
  const d3 = cross(cx, cy, ax, ay, px, py);
  const hasNeg = d1 < -EPS || d2 < -EPS || d3 < -EPS;
  const hasPos = d1 > EPS || d2 > EPS || d3 > EPS;
  return !(hasNeg && hasPos);
}

/**
 * Triangulate the ring given as flat interleaved coordinates.
 * @param xy ring vertices, x then y interleaved (length 2 * count)
 * @param count number of vertices
 */
export function triangulateRing(xy: Float64Array | Float32Array | readonly number[], count: number): Uint32Array {
  if (count < 3) return new Uint32Array(0);
  const xs = new Float64Array(count);
  const ys = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    xs[i] = xy[i * 2];
    ys[i] = xy[i * 2 + 1];
  }
  let order: number[] = [];
  for (let i = 0; i < count; i++) order.push(i);
  // A zero-area ring (collinear points) has no interior: emitting a sliver triangle
  // would paint a line, so report nothing.
  const area = signedArea(xs, ys, order);
  if (Math.abs(area) <= 1e-9) return new Uint32Array(0);
  // Work counter-clockwise so "convex" means cross > 0.
  if (area < 0) order.reverse();

  const out: number[] = [];
  let guard = 0;
  const maxIterations = order.length * order.length + 16;
  while (order.length > 3 && guard++ < maxIterations) {
    let clipped = false;
    for (let i = 0; i < order.length; i++) {
      const n = order.length;
      const ia = order[(i + n - 1) % n];
      const ib = order[i];
      const ic = order[(i + 1) % n];
      const ax = xs[ia], ay = ys[ia];
      const bx = xs[ib], by = ys[ib];
      const cx = xs[ic], cy = ys[ic];
      // Convex corner of a CCW polygon.
      if (cross(ax, ay, bx, by, cx, cy) <= EPS) continue;
      // No other vertex may lie inside this ear.
      let blocked = false;
      for (let k = 0; k < n; k++) {
        const ip = order[k];
        if (ip === ia || ip === ib || ip === ic) continue;
        if (pointInTriangle(xs[ip], ys[ip], ax, ay, bx, by, cx, cy)) {
          blocked = true;
          break;
        }
      }
      if (blocked) continue;
      out.push(ia, ib, ic);
      order.splice(i, 1);
      clipped = true;
      break;
    }
    if (!clipped) break; // degenerate / self-intersecting ring: stop, emit what we have
  }
  if (order.length === 3) out.push(order[0], order[1], order[2]);
  return Uint32Array.from(out);
}
