/**
 * 2D viewport frustum culling for batched line-segment instances.
 *
 * 3D engines reject whole subtrees outside the view frustum. The 2D analogue rejects
 * primitives whose bounding box lies outside the viewport rectangle. Here it packs the
 * VISIBLE subset of an instance buffer into a compact scratch array so the GPU draws
 * fewer instances.
 *
 * The instance layout is fixed: 8 floats per segment
 *   [ax, ay, bx, by, halfWidth, packedColour, pad, pad].
 * Only the first four are needed for the bbox test, so the test is cheap and the rest of
 * the instance is copied verbatim.
 *
 * Conservatism is deliberate: a segment is kept when its bbox merely TOUCHES the viewport.
 * That guarantees no visible segment is ever dropped; it can keep a few off-screen
 * segments whose diagonal bbox overlaps the corner, which is harmless.
 */

export interface CullRect {
  readonly minX: number;
  readonly minY: number;
  readonly maxX: number;
  readonly maxY: number;
}

/** World-space viewport rectangle from a clip transform (inverse of world->clip). */
export function viewportRect(clip: readonly [number, number, number, number], width: number, height: number, padPx = 0): CullRect {
  const [sx, sy, tx, ty] = clip;
  // clip = world * s + t  =>  world = (clip - t) / s. Clip space is [-1, 1].
  const inv = (c: number, s: number, t: number) => (c - t) / s;
  const padX = padPx / Math.max(1e-9, Math.abs(sx)) * 2 / Math.max(1, width);
  const padY = padPx / Math.max(1e-9, Math.abs(sy)) * 2 / Math.max(1, height);
  const left = inv(-1 - padX, sx, tx);
  const right = inv(1 + padX, sx, tx);
  const top = inv(-1 - padY, sy, ty);
  const bottom = inv(1 + padY, sy, ty);
  return {
    minX: Math.min(left, right),
    maxX: Math.max(left, right),
    minY: Math.min(top, bottom),
    maxY: Math.max(top, bottom),
  };
}

/** Result of a cull pass; `out` holds `count * floatsPerInstance` packed floats. */
export interface CullResult {
  readonly out: Float32Array<ArrayBuffer>;
  readonly count: number;
}

/**
 * Pack only the instances whose segment bbox intersects `rect`.
 *
 * `out` is reused across frames (no per-frame allocation). It must have capacity for
 * `maxInstances * floatsPerInstance` floats; it grows geometrically if needed.
 */
export function cullSegmentsInto(
  src: Float32Array,
  srcCount: number,
  rect: CullRect,
  out: Float32Array<ArrayBuffer>,
  floatsPerInstance = 8
): CullResult {
  const needed = srcCount * floatsPerInstance;
  let target = out;
  if (target.length < needed) {
    let cap = Math.max(64, target.length || 64);
    while (cap < needed) cap *= 2;
    target = new Float32Array(cap);
  }
  let count = 0;
  const { minX, minY, maxX, maxY } = rect;
  for (let i = 0; i < srcCount; i++) {
    const base = i * floatsPerInstance;
    const ax = src[base], ay = src[base + 1], bx = src[base + 2], by = src[base + 3];
    const loX = ax < bx ? ax : bx;
    const hiX = ax > bx ? ax : bx;
    const loY = ay < by ? ay : by;
    const hiY = ay > by ? ay : by;
    if (hiX < minX || loX > maxX || hiY < minY || loY > maxY) continue;
    const dst = count * floatsPerInstance;
    for (let k = 0; k < floatsPerInstance; k++) target[dst + k] = src[base + k];
    count++;
  }
  return { out: target, count };
}
/**
 * Pack only TRIANGLES whose bbox intersects `rect`, preserving whole triangles.
 *
 * Fill geometry is drawn with draw(vertexCount), so dropping one vertex of a triangle
 * would corrupt it. This helper keeps or discards all three vertices together and packs
 * the survivors contiguously. Layout: 3 floats per vertex (x, y, packed colour), so one
 * triangle is 9 floats.
 */
export function cullTrianglesInto(
  src: Float32Array,
  triangleCount: number,
  rect: CullRect,
  out: Float32Array<ArrayBuffer>
): { out: Float32Array<ArrayBuffer>; count: number } {
  const floatsPerTriangle = 9;
  const needed = triangleCount * floatsPerTriangle;
  let target = out;
  if (target.length < needed) {
    let cap = Math.max(64, target.length || 64);
    while (cap < needed) cap *= 2;
    target = new Float32Array(cap);
  }
  const { minX, minY, maxX, maxY } = rect;
  let count = 0;
  for (let t = 0; t < triangleCount; t++) {
    const srcBase = t * floatsPerTriangle;
    const x0 = src[srcBase], y0 = src[srcBase + 1];
    const x1 = src[srcBase + 3], y1 = src[srcBase + 4];
    const x2 = src[srcBase + 6], y2 = src[srcBase + 7];
    const loX = Math.min(x0, x1, x2);
    const hiX = Math.max(x0, x1, x2);
    const loY = Math.min(y0, y1, y2);
    const hiY = Math.max(y0, y1, y2);
    if (hiX < minX || loX > maxX || hiY < minY || loY > maxY) continue;
    const dst = count * floatsPerTriangle;
    for (let k = 0; k < floatsPerTriangle; k++) target[dst + k] = src[srcBase + k];
    count++;
  }
  return { out: target, count };
}
