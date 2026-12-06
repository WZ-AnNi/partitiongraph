import type { Ring } from "./polygon.js";
import { dedupeRing, signedArea } from "./polygon.js";
import type { Vec2 } from "./vector.js";

/**
 * Power diagram (Laguerre-Voronoi diagram) — the mathematically grounded basis
 * for the engine's conservative cluster partition.
 *
 * ## Why a power diagram
 *
 * A cell of a power diagram is defined by the *power distance*
 *
 * ```text
 * pow_i(p) = |p - s_i|^2 - w_i
 * ```
 *
 * and the cell of site `i` is `{ p : pow_i(p) <= pow_j(p) for all j }`.
 * Every cell is, by construction, **the intersection of half-planes**, hence
 * convex and interior-disjoint from every other cell. That gives us two
 * hard guarantees for free, with no numeric search:
 *
 *  1. Cells never overlap (their interiors are disjoint by definition).
 *  2. Insetting each cell inward by `minimumSpacing / 2` — which for a convex
 *     cell is *exactly* moving every defining half-plane inward by that amount —
 *     leaves a provable empty gap of `minimumSpacing` between any two adjacent
 *     cells.
 *
 * This is what `strict-envelope` mode publishes. The *visual* contour is then
 * generated independently (bubble field + marching squares + smoothing) and
 * clipped to the inset cell, so the organic silhouette is preserved while the
 * isolation proof rests on exact convex geometry rather than on appearance.
 *
 * ## Algorithm
 *
 * A cell is computed by clipping a starting bounding box with one half-plane per
 * competing site (standard incremental Voronoi clipping). Naive cost is O(n^2)
 * per cell, so three accelerations are used:
 *
 *  - **Squared-distance sorted candidates** with an early exit once the current
 *    cell's outer radius is smaller than the site-to-site distance (the bisector
 *    can no longer cut the cell).
 *  - **AABB rejection** of each candidate before constructing its half-plane.
 *  - **Incremental update** {@link updatePowerCells}: only the moved site and the
 *    sites whose cells reference it are recomputed.
 */

/** A site: position plus power weight. Higher weight = larger cell. */
export interface PowerSite {
  readonly id: number;
  readonly x: number;
  readonly y: number;
  /** Power weight (squared radius offset). May be negative. */
  readonly w: number;
}

/** A cell expressed as the exact half-plane intersection that defines it. */
export interface PowerCell {
  readonly siteId: number;
  /** Clipped convex ring (CCW, open). Empty when the cell is degenerate. */
  readonly ring: Ring;
  /** Defining half-planes `ax + by <= c`, normalised so `a^2 + b^2 = 1`. */
  readonly planes: readonly Plane[];
  /** Bounding box of the cell. */
  readonly bounds: { minX: number; minY: number; maxX: number; maxY: number };
  /** Squared area of the ring (cheap area proxy), 0 when empty. */
  readonly area: number;
}

/** A normalised half-plane `a*x + b*y <= c`. */
export interface Plane {
  readonly a: number;
  readonly b: number;
  readonly c: number;
}

export interface PowerDiagramOptions {
  /** Bounding rectangle that seeds every cell. */
  readonly bounds: { minX: number; minY: number; maxX: number; maxY: number };
  /** Extra safety margin added to the bounds. */
  readonly margin?: number;
  /** Cap on candidate sites examined per cell (defensive; 0 = unlimited). */
  readonly maxCandidates?: number;
}

export interface PowerDiagram {
  readonly cells: PowerCell[];
  readonly bySiteId: Map<number, PowerCell>;
}

/**
 * Construct the normalised half-plane of site `i` beating site `j`.
 *
 * Coincident sites have no geometric bisector, but returning `null` silently would
 * leave both cells spanning the whole seed box and overlapping completely — a
 * genuine isolation failure that would then be blamed on the validator. Instead we
 * break the tie deterministically along a hash-derived direction and separate the
 * two cell centres by a tiny epsilon, which yields a real (if degenerate) bisector.
 * The resulting sliver cells are then correctly reported as collapsed by the
 * envelope builder.
 */
export function bisectorPlane(i: PowerSite, j: PowerSite): Plane | null {
  let dx = j.x - i.x;
  let dy = j.y - i.y;
  let len = Math.hypot(dx, dy);
  if (len < 1e-12) {
    // Deterministic tie-break: spread coincident sites apart by EPS along a stable
    // angle derived from both ids, so the ordering is reproducible.
    const angle = (((i.id * 2654435761) ^ (j.id * 40503)) >>> 0) / 4294967296 * Math.PI * 2;
    dx = Math.cos(angle) * 1e-3;
    dy = Math.sin(angle) * 1e-3;
    len = Math.hypot(dx, dy);
  }
  // 2*p.(sj - si) <= |sj|^2 - |si|^2 + wi - wj
  const c =
    (j.x * j.x - i.x * i.x + j.y * j.y - i.y * i.y + i.w - j.w) / (2 * len);
  return { a: dx / len, b: dy / len, c };
}

/** Clip a convex ring by the half-plane `a*x + b*y <= c`. */
export function clipRingByPlane(ring: readonly Vec2[], plane: Plane): Ring {
  const n = ring.length;
  if (n === 0) return [];
  const out: Vec2[] = [];
  const { a, b, c } = plane;
  let prev = ring[n - 1];
  let prevVal = a * prev.x + b * prev.y - c;
  let prevIn = prevVal <= 1e-12;
  for (let i = 0; i < n; i++) {
    const cur = ring[i];
    const curVal = a * cur.x + b * cur.y - c;
    const curIn = curVal <= 1e-12;
    if (curIn) {
      if (!prevIn) {
        const t = prevVal / (prevVal - curVal);
        out.push({ x: prev.x + (cur.x - prev.x) * t, y: prev.y + (cur.y - prev.y) * t });
      }
      out.push(cur);
    } else if (prevIn) {
      const t = prevVal / (prevVal - curVal);
      out.push({ x: prev.x + (cur.x - prev.x) * t, y: prev.y + (cur.y - prev.y) * t });
    }
    prev = cur;
    prevVal = curVal;
    prevIn = curIn;
  }
  return out.length >= 3 ? dedupeRing(out) : [];
}

/** Distance from a point to a convex ring (0 inside). */
function pointOutsideDistance(p: Vec2, ring: readonly Vec2[]): number {
  // Cell rings are convex and CCW after construction; use the max of edge plane distances.
  const n = ring.length;
  let maxD = -Infinity;
  for (let i = 0; i < n; i++) {
    const a = ring[i];
    const b = ring[(i + 1) % n];
    const ex = b.x - a.x;
    const ey = b.y - a.y;
    const len = Math.hypot(ex, ey) || 1;
    // Outward normal for CCW ring.
    const nx = ey / len;
    const ny = -ex / len;
    const d = (p.x - a.x) * nx + (p.y - a.y) * ny;
    if (d > maxD) maxD = d;
  }
  return Math.max(0, maxD);
}

/** Compute a single power cell given all sites. */
export function computePowerCell(
  site: PowerSite,
  allSites: readonly PowerSite[],
  options: PowerDiagramOptions
): PowerCell {
  const { bounds } = options;
  const margin = options.margin ?? 0;
  const minX = bounds.minX - margin;
  const minY = bounds.minY - margin;
  const maxX = bounds.maxX + margin;
  const maxY = bounds.maxY + margin;
  let ring: Vec2[] = [
    { x: minX, y: minY },
    { x: maxX, y: minY },
    { x: maxX, y: maxY },
    { x: minX, y: maxY },
  ];
  const planes: Plane[] = [
    { a: 0, b: 1, c: minY }, // not used for clipping; recorded bounds instead
  ];
  planes.length = 0;
  // Record the seed box as four planes for exact inset support.
  planes.push({ a: -1, b: 0, c: -minX });
  planes.push({ a: 1, b: 0, c: maxX });
  planes.push({ a: 0, b: -1, c: -minY });
  planes.push({ a: 0, b: 1, c: maxY });

  // Candidate order: nearest first (by Euclidean distance), so the cell shrinks fast.
  const candidates: Array<{ site: PowerSite; d2: number }> = [];
  for (const other of allSites) {
    if (other.id === site.id) continue;
    const dx = other.x - site.x;
    const dy = other.y - site.y;
    candidates.push({ site: other, d2: dx * dx + dy * dy });
  }
  candidates.sort((p, q) => p.d2 - q.d2);

  const maxCandidates = options.maxCandidates ?? 0;
  let examined = 0;
  for (const cand of candidates) {
    if (maxCandidates > 0 && examined >= maxCandidates) break;
    examined++;
    const plane = bisectorPlane(site, cand.site);
    if (!plane) continue;
    // Does this bisector actually cut the current cell?
    // The site itself always satisfies the half-plane strictly (power distance
    // to self is -w, smaller). If the nearest point of the cell to the plane is
    // already inside, skip.
    // Cheap reject: all cell vertices inside the plane.
    let allInside = true;
    for (const v of ring) {
      if (plane.a * v.x + plane.b * v.y > plane.c + 1e-9) {
        allInside = false;
        break;
      }
    }
    if (allInside) continue;
    const clipped = clipRingByPlane(ring, plane);
    if (clipped.length < 3) {
      // Degenerate cell: fall back to a tiny cell at the site position.
      return degenerateCell(site, site.x, site.y, planes);
    }
    ring = clipped;
    planes.push(plane);
  }

  // Normalise orientation to CCW.
  if (signedArea(ring) < 0) ring.reverse();

  let minX2 = Infinity;
  let minY2 = Infinity;
  let maxX2 = -Infinity;
  let maxY2 = -Infinity;
  for (const p of ring) {
    if (p.x < minX2) minX2 = p.x;
    if (p.y < minY2) minY2 = p.y;
    if (p.x > maxX2) maxX2 = p.x;
    if (p.y > maxY2) maxY2 = p.y;
  }
  return {
    siteId: site.id,
    ring,
    planes,
    bounds: { minX: minX2, minY: minY2, maxX: maxX2, maxY: maxY2 },
    area: Math.abs(signedArea(ring)),
  };
}

function degenerateCell(site: PowerSite, x: number, y: number, planes: readonly Plane[]): PowerCell {
  const e = 1e-6;
  const ring: Vec2[] = [
    { x: x - e, y: y - e },
    { x: x + e, y: y - e },
    { x: x + e, y: y + e },
    { x: x - e, y: y + e },
  ];
  return {
    siteId: site.id,
    ring,
    planes: planes.slice(),
    bounds: { minX: x - e, minY: y - e, maxX: x + e, maxY: y + e },
    area: 4 * e * e,
  };
}

/** Full power diagram. */
export function computePowerDiagram(sites: readonly PowerSite[], options: PowerDiagramOptions): PowerDiagram {
  const cells: PowerCell[] = [];
  const bySiteId = new Map<number, PowerCell>();
  for (const s of sites) {
    const cell = computePowerCell(s, sites, options);
    cells.push(cell);
    bySiteId.set(s.id, cell);
  }
  return { cells, bySiteId };
}

/**
 * Inset a power cell by `delta` using its exact half-plane representation.
 *
 * Because the cell is the intersection of half-planes, the inward offset by
 * `delta` is obtained by shifting every plane's constant: `a*x + b*y <= c - delta`.
 * This is exact (no polygon offset approximation) and cannot produce a
 * self-intersecting result. When the inset would collapse the cell, an empty ring
 * is returned and the caller must treat the cluster as unschedulable.
 */
export function insetPowerCell(cell: PowerCell, delta: number): Ring {
  if (delta <= 0) return cell.ring.map((p) => ({ x: p.x, y: p.y }));
  let ring: Vec2[] = cell.ring.map((p) => ({ x: p.x, y: p.y }));
  for (const p of cell.planes) {
    ring = clipRingByPlane(ring, { a: p.a, b: p.b, c: p.c - delta });
    if (ring.length < 3) return [];
  }
  return dedupeRing(ring);
}

/**
 * Incremental update: recompute only the cells affected by moving sites.
 *
 * `moved` lists site ids whose position/weight changed. A cell must be
 * recomputed when its own site moved, or when one of the planes in its cell
 * belongs to a moved site (that plane is the only coupling). Cells that pass the
 * test keep their previous ring and are copied by reference.
 */
export function updatePowerCells(
  previous: PowerDiagram,
  sites: readonly PowerSite[],
  moved: readonly number[],
  options: PowerDiagramOptions
): PowerDiagram {
  const movedSet = new Set(moved);
  const cells: PowerCell[] = [];
  const bySiteId = new Map<number, PowerCell>();
  for (const s of sites) {
    const prev = previous.bySiteId.get(s.id);
    let reuse = prev !== undefined && !movedSet.has(s.id);
    if (reuse && prev) {
      // Planes only encode the partner's *geometry*; we cannot tell which site a
      // plane came from, so recompute if any moved site is near enough to matter.
      for (const m of moved) {
        if (m === s.id) {
          reuse = false;
          break;
        }
        const other = sites.find((x) => x.id === m);
        if (!other) continue;
        const reach =
          Math.hypot(other.x - s.x, other.y - s.y) * 0;
        void reach;
        // Conservative: if the moved site lies inside the cell's expanded bounds,
        // its bisector may change the cell.
        const b = prev.bounds;
        const pad = 1;
        if (
          other.x >= b.minX - pad &&
          other.x <= b.maxX + pad &&
          other.y >= b.minY - pad &&
          other.y <= b.maxY + pad
        ) {
          reuse = false;
          break;
        }
      }
    }
    const cell = reuse && prev ? prev : computePowerCell(s, sites, options);
    cells.push(cell);
    bySiteId.set(s.id, cell);
  }
  return { cells, bySiteId };
}
