import type { ComputeBackend } from "./interface.js";
import type {
  BackendCapabilities,
  BubbleFieldInput,
  BubbleFieldOutput,
  CollisionCandidatesInput,
  CollisionCandidatesOutput,
  ConstraintProjectionInput,
  ConstraintProjectionOutput,
  DispatchOptions,
  DispatchResult,
  ForceSimulationInput,
  ForceSimulationOutput,
  KernelName,
  MarchingSquaresInput,
  MarchingSquaresOutput,
  PolygonDistanceBatchInput,
  PolygonDistanceBatchOutput,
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
import {
  polygonIntersectionBatch,
  polygonOffsetBatch,
  spatialHashBuild,
  quadtreeBuild,
  splineBatch,
  vectorOpsBatch,
} from "./extra-kernels.js";

/**
 * The TypeScript reference backend.
 *
 * This is the **source of truth for correctness**. Every other backend (WASM,
 * SIMD, threads, WebGPU) is validated by diffing its output against this one within
 * a documented tolerance. It is also the mandatory fallback: if no accelerated
 * backend is available the engine still works, just slower.
 *
 * The kernels here mirror the engine's own implementations but operate on flat
 * transferable buffers, so they can run unchanged inside a worker.
 */

const ALL_KERNELS: readonly KernelName[] = [
  "force-simulation",
  "collision-candidates",
  "polygon-distance-batch",
  "polygon-intersection-batch",
  "polygon-offset-batch",
  "bubble-field",
  "marching-squares",
  "constraint-projection",
  "spatial-hash-build",
  "quadtree-build",
  "spline-batch",
  "vector-ops-batch",
];

function now(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}

function ok<T>(value: T, startedAt: number, backend: BackendCapabilities["kind"]): DispatchResult<T> {
  return { ok: true, value, elapsedMs: now() - startedAt, backend };
}

function fail<T>(
  code: DispatchResult<T> extends { ok: false; error: { code: infer C } } ? C : never,
  message: string,
  startedAt: number,
  backend: BackendCapabilities["kind"]
): DispatchResult<T> {
  return { ok: false, error: { code, message }, elapsedMs: now() - startedAt, backend };
}

export class TypeScriptBackend implements ComputeBackend {
  readonly capabilities: BackendCapabilities = {
    kind: "typescript",
    available: true,
    parallelism: 1,
    supportsLargeBuffers: true,
    transferCostly: false,
    deterministic: true,
    kernels: ALL_KERNELS,
  };

  supports(kernel: KernelName): boolean {
    return ALL_KERNELS.includes(kernel);
  }

  async polygonIntersectionBatch(
    input: PolygonIntersectionBatchInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<PolygonIntersectionBatchOutput>> {
    const started = now();
    void options;
    return ok(polygonIntersectionBatch(input), started, "typescript");
  }

  async polygonOffsetBatch(
    input: PolygonOffsetBatchInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<PolygonOffsetBatchOutput>> {
    const started = now();
    void options;
    return ok(polygonOffsetBatch(input), started, "typescript");
  }

  async spatialHashBuild(
    input: SpatialHashBuildInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<SpatialHashBuildOutput>> {
    const started = now();
    void options;
    return ok(spatialHashBuild(input), started, "typescript");
  }

  async quadtreeBuild(
    input: QuadtreeBuildInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<QuadtreeBuildOutput>> {
    const started = now();
    void options;
    return ok(quadtreeBuild(input), started, "typescript");
  }

  async splineBatch(
    input: SplineBatchInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<SplineBatchOutput>> {
    const started = now();
    void options;
    return ok(splineBatch(input), started, "typescript");
  }

  async vectorOpsBatch(
    input: VectorOpsBatchInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<VectorOpsBatchOutput>> {
    const started = now();
    void options;
    return ok(vectorOpsBatch(input), started, "typescript");
  }

  /** The reference backend owns no external resources. */
  async dispose(): Promise<void> {
    /* nothing to release: all buffers are plain typed arrays owned by callers */
  }

  async init(): Promise<DispatchResult<void>> {
    return { ok: true, value: undefined, elapsedMs: 0, backend: "typescript" };
  }

  async forceSimulation(
    input: ForceSimulationInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<ForceSimulationOutput>> {
    const started = now();
    const n = input.count;
    const p = input.params;
    const x = Float32Array.from(input.x);
    const y = Float32Array.from(input.y);
    const vx = Float32Array.from(input.vx);
    const vy = Float32Array.from(input.vy);

    // Repulsion + cluster attraction + centering.
    const clusterSumX = new Map<number, number>();
    const clusterSumY = new Map<number, number>();
    const clusterCount = new Map<number, number>();
    for (let i = 0; i < n; i++) {
      const c = input.cluster[i];
      if (c < 0) continue;
      clusterSumX.set(c, (clusterSumX.get(c) ?? 0) + x[i]);
      clusterSumY.set(c, (clusterSumY.get(c) ?? 0) + y[i]);
      clusterCount.set(c, (clusterCount.get(c) ?? 0) + 1);
    }

    const r2 = p.repulseRadius * p.repulseRadius;
    const fx = new Float32Array(n);
    const fy = new Float32Array(n);
    // Symmetric pair evaluation, matching the engine's production implementation.
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const dx = x[i] - x[j];
        const dy = y[i] - y[j];
        const d2 = dx * dx + dy * dy;
        if (d2 > r2) continue;
        if (d2 < 1e-6) continue;
        const f = p.repulsionStrength / Math.max(d2, p.repulsionMinDistance * p.repulsionMinDistance);
        const invD = 1 / Math.sqrt(d2);
        const px = dx * invD * f;
        const py = dy * invD * f;
        fx[i] += px * input.mass[j];
        fy[i] += py * input.mass[j];
        fx[j] -= px * input.mass[i];
        fy[j] -= py * input.mass[i];
      }
    }

    for (let i = 0; i < n; i++) {
      if (input.fixed[i]) {
        vx[i] = 0;
        vy[i] = 0;
        continue;
      }
      const m = input.mass[i];
      let ax = fx[i] - x[i] * p.centeringStrength * m;
      let ay = fy[i] - y[i] * p.centeringStrength * m;
      const c = input.cluster[i];
      if (c >= 0) {
        const cnt = clusterCount.get(c) ?? 0;
        if (cnt > 1) {
          ax += ((clusterSumX.get(c) ?? 0) / cnt - x[i]) * p.clusterStrength * m;
          ay += ((clusterSumY.get(c) ?? 0) / cnt - y[i]) * p.clusterStrength * m;
        }
      }
      vx[i] = (vx[i] + ax * p.timeStep) * p.damping;
      vy[i] = (vy[i] + ay * p.timeStep) * p.damping;
    }

    // Edge springs.
    //
    // Cross-cluster edges are SKIPPED here on purpose, matching the engine's inline
    // layout. They are drawn bridges, not layout constraints: letting them pull drags
    // separate clusters into one blob and stretches bridge endpoints into spikes. The
    // engine's own `stepNodeForces` has done this since the containment work, but this
    // reference (and the WASM port behind it) still pulled on every edge -- so selecting
    // a compute backend silently changed the layout and made the picture jitter.
    // Keeping the two paths identical is the whole point of a reference backend.
    const ec = input.edgeEndpoints.length / 2;
    for (let e = 0; e < ec; e++) {
      const s = input.edgeEndpoints[e * 2];
      const t = input.edgeEndpoints[e * 2 + 1];
      if (input.cluster[s] !== input.cluster[t]) continue;
      const dx = x[t] - x[s];
      const dy = y[t] - y[s];
      const d = Math.hypot(dx, dy) || 1e-6;
      const rest = p.edgeLength + input.radius[s] + input.radius[t];
      const f = p.edgeStrength * input.edgeWeight[e] * (d - rest);
      const ux = dx / d;
      const uy = dy / d;
      const fixedS = input.fixed[s] !== 0;
      const fixedT = input.fixed[t] !== 0;
      const share = fixedS || fixedT ? 1 : 0.5;
      if (!fixedS) {
        vx[s] += ux * f * share;
        vy[s] += uy * f * share;
      }
      if (!fixedT) {
        vx[t] -= ux * f * share;
        vy[t] -= uy * f * share;
      }
    }

    // Integrate with velocity clamp.
    const maxV2 = p.maxVelocity * p.maxVelocity;
    for (let i = 0; i < n; i++) {
      if (input.fixed[i]) continue;
      let v2 = vx[i] * vx[i] + vy[i] * vy[i];
      if (v2 > maxV2) {
        const s = p.maxVelocity / Math.sqrt(v2);
        vx[i] *= s;
        vy[i] *= s;
      }
      x[i] += vx[i] * p.timeStep;
      y[i] += vy[i] * p.timeStep;
    }

    void options;
    return ok({ x, y, vx, vy }, started, "typescript");
  }

  async collisionCandidates(
    input: CollisionCandidatesInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<CollisionCandidatesOutput>> {
    const started = now();
    const n = input.count;
    const out: number[] = [];
    // The reference implementation is deliberately simple and obviously correct:
    // an O(n^2) scan. Accelerated backends must agree with it exactly.
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const dx = input.x[i] - input.x[j];
        const dy = input.y[i] - input.y[j];
        const minD = input.radius[i] + input.radius[j] + input.padding;
        if (dx * dx + dy * dy < minD * minD) {
          out.push(i, j);
        }
      }
    }
    void options;
    return ok({ pairs: Int32Array.from(out), pairCount: out.length / 2 }, started, "typescript");
  }

  async polygonDistanceBatch(
    input: PolygonDistanceBatchInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<PolygonDistanceBatchOutput>> {
    const started = now();
    const pairCount = input.pairs.length / 2;
    const distances = new Float32Array(pairCount);
    const offsets = new Int32Array(input.ringSizes.length + 1);
    for (let i = 0; i < input.ringSizes.length; i++) offsets[i + 1] = offsets[i] + input.ringSizes[i];

    for (let p = 0; p < pairCount; p++) {
      const a = input.pairs[p * 2];
      const b = input.pairs[p * 2 + 1];
      distances[p] = ringRingDistance(
        input.vertices,
        offsets[a],
        input.ringSizes[a],
        input.vertices,
        offsets[b],
        input.ringSizes[b]
      );
    }
    void options;
    return ok({ distances }, started, "typescript");
  }

  async bubbleField(input: BubbleFieldInput, options?: DispatchOptions): Promise<DispatchResult<BubbleFieldOutput>> {
    const started = now();
    const values = new Float32Array(input.cols * input.rows);
    const invTwoSigmaSq = 1 / (2 * input.sigma * input.sigma);
    const cutoff2 = input.cutoff * input.cutoff;

    for (let ni = 0; ni < input.nodeCount; ni++) {
      const nx = input.nodeX[ni];
      const ny = input.nodeY[ni];
      const w = input.nodeWeight[ni];
      // Restrict the splat to the cells the Gaussian can reach.
      const c0 = Math.max(0, Math.floor((nx - input.cutoff - input.originX) / input.stepX));
      const c1 = Math.min(input.cols - 1, Math.ceil((nx + input.cutoff - input.originX) / input.stepX));
      const r0 = Math.max(0, Math.floor((ny - input.cutoff - input.originY) / input.stepY));
      const r1 = Math.min(input.rows - 1, Math.ceil((ny + input.cutoff - input.originY) / input.stepY));
      for (let r = r0; r <= r1; r++) {
        const wy = input.originY + r * input.stepY;
        const dy = wy - ny;
        const dy2 = dy * dy;
        if (dy2 > cutoff2) continue;
        for (let c = c0; c <= c1; c++) {
          const wx = input.originX + c * input.stepX;
          const dx = wx - nx;
          const d2 = dx * dx + dy2;
          if (d2 > cutoff2) continue;
          values[r * input.cols + c] += w * Math.exp(-d2 * invTwoSigmaSq);
        }
      }
    }

    let peak = 0;
    for (let i = 0; i < values.length; i++) if (values[i] > peak) peak = values[i];
    void options;
    return ok({ values, peak }, started, "typescript");
  }

  async marchingSquares(
    input: MarchingSquaresInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<MarchingSquaresOutput>> {
    const started = now();
    const { cols, rows, values, isoLevel, insideAbove } = input;
    const segments: number[] = [];
    let ambiguous = 0;
    const isInside = (v: number) => (insideAbove ? v > isoLevel : v < isoLevel);
    const px = (i: number) => input.originX + i * input.stepX;
    const py = (j: number) => input.originY + j * input.stepY;
    const lerp = (a: number, b: number, va: number, vb: number): number => {
      const dv = vb - va;
      const t = Math.abs(dv) < 1e-12 ? 0.5 : (isoLevel - va) / dv;
      return a + (b - a) * (t < 0 ? 0 : t > 1 ? 1 : t);
    };

    for (let j = 0; j < rows - 1; j++) {
      for (let i = 0; i < cols - 1; i++) {
        const a = values[j * cols + i];
        const b = values[j * cols + i + 1];
        const c = values[(j + 1) * cols + i + 1];
        const d = values[(j + 1) * cols + i];
        let code = 0;
        if (isInside(a)) code |= 1;
        if (isInside(b)) code |= 2;
        if (isInside(c)) code |= 4;
        if (isInside(d)) code |= 8;
        if (code === 0 || code === 15) continue;

        const bottomX = lerp(px(i), px(i + 1), a, b);
        const bottomY = py(j);
        const rightX = px(i + 1);
        const rightY = lerp(py(j), py(j + 1), b, c);
        const topX = lerp(px(i), px(i + 1), d, c);
        const topY = py(j + 1);
        const leftX = px(i);
        const leftY = lerp(py(j), py(j + 1), a, d);

        const push = (x0: number, y0: number, x1: number, y1: number) => {
          segments.push(x0, y0, x1, y1);
        };
        switch (code) {
          case 1:
            push(leftX, leftY, bottomX, bottomY);
            break;
          case 2:
            push(bottomX, bottomY, rightX, rightY);
            break;
          case 3:
            push(leftX, leftY, rightX, rightY);
            break;
          case 4:
            push(rightX, rightY, topX, topY);
            break;
          case 5: {
            ambiguous++;
            const avg = (a + b + c + d) / 4;
            if ((avg > isoLevel) === insideAbove) {
              push(leftX, leftY, topX, topY);
              push(bottomX, bottomY, rightX, rightY);
            } else {
              push(leftX, leftY, bottomX, bottomY);
              push(rightX, rightY, topX, topY);
            }
            break;
          }
          case 6:
            push(bottomX, bottomY, topX, topY);
            break;
          case 7:
            push(leftX, leftY, topX, topY);
            break;
          case 8:
            push(topX, topY, leftX, leftY);
            break;
          case 9:
            push(topX, topY, bottomX, bottomY);
            break;
          case 10: {
            ambiguous++;
            const avg = (a + b + c + d) / 4;
            if ((avg > isoLevel) === insideAbove) {
              push(leftX, leftY, bottomX, bottomY);
              push(rightX, rightY, topX, topY);
            } else {
              push(leftX, leftY, topX, topY);
              push(bottomX, bottomY, rightX, rightY);
            }
            break;
          }
          case 11:
            push(rightX, rightY, topX, topY);
            break;
          case 12:
            push(rightX, rightY, leftX, leftY);
            break;
          case 13:
            push(bottomX, bottomY, rightX, rightY);
            break;
          case 14:
            push(leftX, leftY, bottomX, bottomY);
            break;
          default:
            break;
        }
      }
    }
    void options;
    return ok(
      { segments: Float32Array.from(segments), segmentCount: segments.length / 4, ambiguousCells: ambiguous },
      started,
      "typescript"
    );
  }

  async constraintProjection(
    input: ConstraintProjectionInput,
    options?: DispatchOptions
  ): Promise<DispatchResult<ConstraintProjectionOutput>> {
    const started = now();
    const n = input.regionCount;
    const cx = Float32Array.from(input.centreX);
    const cy = Float32Array.from(input.centreY);
    let corrections = 0;

    for (let iter = 0; iter < input.iterations; iter++) {
      let moved = false;
      for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
          const dx = cx[j] - cx[i];
          const dy = cy[j] - cy[i];
          const minD = input.radius[i] + input.radius[j] + input.minimumSpacing;
          const d2 = dx * dx + dy * dy;
          if (d2 >= minD * minD) continue;
          const d = Math.sqrt(d2);
          let ux: number;
          let uy: number;
          if (d < 1e-9) {
            const angle = (((i * 7919 + j * 104729) % 1000) / 1000) * Math.PI * 2;
            ux = Math.cos(angle);
            uy = Math.sin(angle);
          } else {
            ux = dx / d;
            uy = dy / d;
          }
          const overlap = minD - (d < 1e-9 ? 0 : d);
          const push = (overlap / 2) * input.relaxation;
          cx[i] -= ux * push;
          cy[i] -= uy * push;
          cx[j] += ux * push;
          cy[j] += uy * push;
          corrections++;
          moved = true;
        }
      }
      if (!moved) break;
    }
    void options;
    return ok({ centreX: cx, centreY: cy, corrections }, started, "typescript");
  }
}

/** Minimum boundary distance between two rings stored in a shared vertex buffer. */
function ringRingDistance(
  buf: Float32Array,
  offA: number,
  lenA: number,
  _buf2: Float32Array,
  offB: number,
  lenB: number
): number {
  let best = Infinity;
  for (let i = 0; i < lenA; i++) {
    const a0x = buf[(offA + i) * 2];
    const a0y = buf[(offA + i) * 2 + 1];
    const ni = (i + 1) % lenA;
    const a1x = buf[(offA + ni) * 2];
    const a1y = buf[(offA + ni) * 2 + 1];
    const aMinX = Math.min(a0x, a1x);
    const aMaxX = Math.max(a0x, a1x);
    const aMinY = Math.min(a0y, a1y);
    const aMaxY = Math.max(a0y, a1y);
    for (let j = 0; j < lenB; j++) {
      const b0x = buf[(offB + j) * 2];
      const b0y = buf[(offB + j) * 2 + 1];
      const nj = (j + 1) % lenB;
      const b1x = buf[(offB + nj) * 2];
      const b1y = buf[(offB + nj) * 2 + 1];
      // Box lower bound.
      const gx = Math.max(0, Math.max(aMinX - Math.max(b0x, b1x), Math.min(b0x, b1x) - aMaxX));
      const gy = Math.max(0, Math.max(aMinY - Math.max(b0y, b1y), Math.min(b0y, b1y) - aMaxY));
      if (Math.hypot(gx, gy) >= best) continue;
      const d = segmentSegmentDistance(a0x, a0y, a1x, a1y, b0x, b0y, b1x, b1y);
      if (d < best) best = d;
    }
  }
  return Number.isFinite(best) ? best : 0;
}

function orient(ax: number, ay: number, bx: number, by: number, cx: number, cy: number): number {
  return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

function onSeg(ax: number, ay: number, bx: number, by: number, px: number, py: number): boolean {
  return (
    Math.min(ax, bx) - 1e-9 <= px &&
    px <= Math.max(ax, bx) + 1e-9 &&
    Math.min(ay, by) - 1e-9 <= py &&
    py <= Math.max(ay, by) + 1e-9
  );
}

function segmentsIntersect(ax: number, ay: number, bx: number, by: number, cx: number, cy: number, dx: number, dy: number): boolean {
  const d1 = orient(cx, cy, dx, dy, ax, ay);
  const d2 = orient(cx, cy, dx, dy, bx, by);
  const d3 = orient(ax, ay, bx, by, cx, cy);
  const d4 = orient(ax, ay, bx, by, dx, dy);
  if (((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0))) return true;
  if (d1 === 0 && onSeg(cx, cy, dx, dy, ax, ay)) return true;
  if (d2 === 0 && onSeg(cx, cy, dx, dy, bx, by)) return true;
  if (d3 === 0 && onSeg(ax, ay, bx, by, cx, cy)) return true;
  if (d4 === 0 && onSeg(ax, ay, bx, by, dx, dy)) return true;
  return false;
}

function pointSegmentDistanceSq(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const abx = bx - ax;
  const aby = by - ay;
  const len2 = abx * abx + aby * aby;
  if (len2 < 1e-18) {
    const dx = px - ax;
    const dy = py - ay;
    return dx * dx + dy * dy;
  }
  let t = ((px - ax) * abx + (py - ay) * aby) / len2;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  const dx = ax + abx * t - px;
  const dy = ay + aby * t - py;
  return dx * dx + dy * dy;
}

function segmentSegmentDistance(
  a0x: number, a0y: number, a1x: number, a1y: number,
  b0x: number, b0y: number, b1x: number, b1y: number
): number {
  if (segmentsIntersect(a0x, a0y, a1x, a1y, b0x, b0y, b1x, b1y)) return 0;
  let best = pointSegmentDistanceSq(a0x, a0y, b0x, b0y, b1x, b1y);
  const d1 = pointSegmentDistanceSq(a1x, a1y, b0x, b0y, b1x, b1y);
  if (d1 < best) best = d1;
  const d2 = pointSegmentDistanceSq(b0x, b0y, a0x, a0y, a1x, a1y);
  if (d2 < best) best = d2;
  const d3 = pointSegmentDistanceSq(b1x, b1y, a0x, a0y, a1x, a1y);
  if (d3 < best) best = d3;
  return Math.sqrt(best);
}

export { fail };
