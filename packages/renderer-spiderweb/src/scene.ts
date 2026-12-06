import { NodeFlag, type GraphSnapshot, type RegionGeometry } from "@partitiongraph/core";
import type { RenderFrame, RendererTheme } from "@partitiongraph/renderer";
import { parseColor, packRGBA, withAlpha } from "./colors.js";
import { triangulateRing } from "./triangulate.js";

/**
 * Scene builder: turns one RenderFrame into flat typed arrays a GPU can consume
 * with a handful of draw calls and no per-node objects.
 *
 * Specialisation for PartitionGraph (this is why the package exists):
 *  - nodes are (x, y, radius, colour) instances, drawn as one instanced SDF circle
 *    pass; the radius is a world quantity scaled in the vertex shader;
 *  - edges and region outlines are *segments* (x0, y0, x1, y1, halfWidthPx) built as
 *    instanced quads on the GPU, so there is no Canvas/Path/SVG object per element;
 *  - region fills are ear-clipped triangles, cached per (regionId, version) so a
 *    frame only re-triangulates regions the engine actually changed.
 *
 * The builder reuses its output arrays between frames (grow-only), so a steady
 * frame allocates nothing.
 */

export interface SceneArrays {
  nodeCount: number;
  /** (x, y, radiusWorld) per node. */
  nodeXyr: Float32Array;
  /** Packed RGBA per node. */
  nodeColor: Uint32Array;

  edgeCount: number;
  /**
   * Interleaved (source, target) **node array indices** per edge. Positions are not
   * duplicated here: the vertex shader reads them from the node buffer. Keeping only
   * the topology is what makes the edge index persistent and upload-free per frame.
   */
  edgeEnds: Uint32Array;
  /** Packed RGBA applied to every edge (a single uniform in the edge shader). */
  edgeColorPacked: number;
  /** Bumped only when `edgeEnds` (the topology) actually changed. */
  edgeTopology: number;

  /** Region fill: interleaved (x, y) per triangle vertex. */
  fillVertexCount: number;
  fillXy: Float32Array;
  fillColor: Uint32Array;

  strokeCount: number;
  strokeSeg: Float32Array;
  strokeColor: Uint32Array;

  hardCount: number;
  hardSeg: Float32Array;
  hardColor: Uint32Array;

  /** Monotonic content revision: bumped on every build that changed any array. */
  revision: number;

  /** Node positions as (x, y) for the hit grid. */
  hitCount: number;
  hitXy: Float32Array;
  hitRadius: Float32Array;
  hitId: Int32Array;
}

interface CachedRegion {
  version: number;
  /** Interleaved (x, y) triangle vertices. */
  tris: Float32Array;
}

function growF32(current: Float32Array, needed: number) {
  if (current.length >= needed) return current;
  let next = current.length || 64;
  while (next < needed) next *= 2;
  return new Float32Array(next);
}

function growI32(current: Int32Array, needed: number) {
  if (current.length >= needed) return current;
  let next = current.length || 64;
  while (next < needed) next *= 2;
  return new Int32Array(next);
}

function growU32(current: Uint32Array, needed: number) {
  if (current.length >= needed) return current;
  let next = current.length || 64;
  while (next < needed) next *= 2;
  return new Uint32Array(next);
}

export class SceneBuilder {
  private nodeXyr: Float32Array = new Float32Array(0);
  private nodeColor: Uint32Array = new Uint32Array(0);
  private edgeEnds: Uint32Array = new Uint32Array(0);
  /** FNV-1a signature of the edge topology; a match means no index rewrite/upload. */
  private edgeSig = -1;
  private edgeTopology = 0;
  private revision = 0;
  private fillXy: Float32Array = new Float32Array(0);
  private fillColor: Uint32Array = new Uint32Array(0);
  private strokeSeg: Float32Array = new Float32Array(0);
  private strokeColor: Uint32Array = new Uint32Array(0);
  private hardSeg: Float32Array = new Float32Array(0);
  private hardColor: Uint32Array = new Uint32Array(0);
  private hitXy: Float32Array = new Float32Array(0);
  private hitRadius: Float32Array = new Float32Array(0);
  private hitId: Int32Array = new Int32Array(0);
  private readonly regionCache = new Map<number, CachedRegion>();
  private readonly out: SceneArrays = {
    nodeCount: 0, nodeXyr: this.nodeXyr, nodeColor: this.nodeColor,
    edgeCount: 0, edgeEnds: this.edgeEnds, edgeColorPacked: 0, edgeTopology: 0, revision: 0,
    fillVertexCount: 0, fillXy: this.fillXy, fillColor: this.fillColor,
    strokeCount: 0, strokeSeg: this.strokeSeg, strokeColor: this.strokeColor,
    hardCount: 0, hardSeg: this.hardSeg, hardColor: this.hardColor,
    hitCount: 0, hitXy: this.hitXy, hitRadius: this.hitRadius, hitId: this.hitId,
  };

  /** Drop cached triangulations (dataset replaced). */
  reset(): void {
    this.regionCache.clear();
  }

  build(
    frame: RenderFrame,
    theme: RendererTheme,
    showHardBoundary: boolean,
    zoom: number,
    edgeHalfWidthPx: number,
    strokeHalfWidthPx: number
  ): SceneArrays {
    const nodes = frame.nodes;
    const n = nodes.length;
    this.nodeXyr = growF32(this.nodeXyr, n * 3);
    this.nodeColor = growU32(this.nodeColor, n);
    this.hitXy = growF32(this.hitXy, n * 2);
    this.hitRadius = growF32(this.hitRadius, n);
    this.hitId = growI32(this.hitId, n);

    const nodeBase = parseColor(theme.nodeColor);
    const nodeFixed = parseColor(theme.nodeColorFixed);
    const nodeSelected = parseColor(theme.nodeColorSelected);
    for (let i = 0; i < n; i++) {
      const nd = nodes[i];
      this.nodeXyr[i * 3] = nd.x;
      this.nodeXyr[i * 3 + 1] = nd.y;
      this.nodeXyr[i * 3 + 2] = nd.radius;
      const fixed = (nd.flags & NodeFlag.Fixed) !== 0;
      const dragging = (nd.flags & 4) !== 0;
      this.nodeColor[i] = packRGBA(fixed ? nodeFixed : dragging ? nodeSelected : nodeBase);
      this.hitXy[i * 2] = nd.x;
      this.hitXy[i * 2 + 1] = nd.y;
      this.hitRadius[i] = nd.radius;
      this.hitId[i] = nd.id;
    }

    // --- edges: persistent topology, no per-frame edge vertex build ---
    //
    // An edge contributes exactly two integers (its endpoint node indices). The
    // positions come from the node buffer in the vertex shader, so a frame whose
    // topology is unchanged uploads **zero** edge bytes and touches no per-edge
    // float math on the CPU. Only a topology change rewrites (and re-uploads) the
    // index list. That is the "persistent edge index" this renderer was missing.
    const edges = frame.edges;
    const m = edges.length;
    this.edgeEnds = growU32(this.edgeEnds, m * 2);
    // FNV-1a over (source, target): a mismatch means the list must be rebuilt.
    let sig = 0x811c9dc5;
    for (let e = 0; e < m; e++) {
      const ed = edges[e];
      sig = Math.imul(sig ^ (ed.source | 0), 16777619) >>> 0;
      sig = Math.imul(sig ^ (ed.target | 0), 16777619) >>> 0;
    }
    if (sig !== this.edgeSig) {
      for (let e = 0; e < m; e++) {
        this.edgeEnds[e * 2] = edges[e].source;
        this.edgeEnds[e * 2 + 1] = edges[e].target;
      }
      this.edgeSig = sig;
      this.edgeTopology++;
    }
    // Unused here (the shader takes the colour as a uniform) but kept for symmetry is
    // not needed: edgeHalfWidthPx is likewise a uniform.
    void edgeHalfWidthPx;

    // --- regions: fills + outlines (+ hard boundaries) ---
    const regions = frame.regions;
    const scale = Math.max(1e-6, zoom);
    const strokeHalf = strokeHalfWidthPx / scale;
    let fillVerts = 0;
    let strokeCount = 0;
    let hardCount = 0;
    for (const r of regions) {
      const cached = this.cachedRegion(r);
      fillVerts += cached.tris.length / 2;
      strokeCount += r.visualContour.length;
      if (showHardBoundary && r.hardBoundary.length >= 3) hardCount += r.hardBoundary.length;
    }
    this.fillXy = growF32(this.fillXy, fillVerts * 2);
    this.fillColor = growU32(this.fillColor, fillVerts);
    this.strokeSeg = growF32(this.strokeSeg, strokeCount * 5);
    this.strokeColor = growU32(this.strokeColor, strokeCount);
    this.hardSeg = growF32(this.hardSeg, hardCount * 5);
    this.hardColor = growU32(this.hardColor, hardCount);

    let fv = 0;
    let si = 0;
    let hi = 0;
    for (let ri = 0; ri < regions.length; ri++) {
      const r = regions[ri];
      const fillCol = withAlpha(parseColor(theme.regionFill[ri % theme.regionFill.length]), theme.regionFillOpacity);
      const fillPacked = packRGBA(fillCol);
      const strokePacked = packRGBA(parseColor(theme.regionStroke[ri % theme.regionStroke.length]));

      const cached = this.cachedRegion(r);
      for (let v = 0; v < cached.tris.length; v += 2) {
        this.fillXy[fv * 2] = cached.tris[v];
        this.fillXy[fv * 2 + 1] = cached.tris[v + 1];
        this.fillColor[fv] = fillPacked;
        fv++;
      }

      const c = r.visualContour;
      for (let i = 0; i < c.length; i++) {
        const a = c[i];
        const b = c[i + 1 === c.length ? 0 : i + 1];
        this.strokeSeg[si * 5] = a.x;
        this.strokeSeg[si * 5 + 1] = a.y;
        this.strokeSeg[si * 5 + 2] = b.x;
        this.strokeSeg[si * 5 + 3] = b.y;
        this.strokeSeg[si * 5 + 4] = strokeHalf;
        this.strokeColor[si] = strokePacked;
        si++;
      }

      if (showHardBoundary && r.hardBoundary.length >= 3) {
        const hb = r.hardBoundary;
        const hardPacked = packRGBA(parseColor(theme.hardBoundaryColor));
        for (let i = 0; i < hb.length; i++) {
          const a = hb[i];
          const b = hb[i + 1 === hb.length ? 0 : i + 1];
          this.hardSeg[hi * 5] = a.x;
          this.hardSeg[hi * 5 + 1] = a.y;
          this.hardSeg[hi * 5 + 2] = b.x;
          this.hardSeg[hi * 5 + 3] = b.y;
          this.hardSeg[hi * 5 + 4] = strokeHalf;
          this.hardColor[hi] = hardPacked;
          hi++;
        }
      }
    }

    this.out.nodeCount = n;
    this.out.nodeXyr = this.nodeXyr;
    this.out.nodeColor = this.nodeColor;
    this.out.edgeCount = m;
    this.out.edgeEnds = this.edgeEnds;
    this.out.edgeColorPacked = packRGBA(withAlpha(parseColor(theme.edgeColor), theme.edgeOpacity));
    this.out.edgeTopology = this.edgeTopology;
    this.out.revision = ++this.revision;
    this.out.fillVertexCount = fv;
    this.out.fillXy = this.fillXy;
    this.out.fillColor = this.fillColor;
    this.out.strokeCount = si;
    this.out.strokeSeg = this.strokeSeg;
    this.out.strokeColor = this.strokeColor;
    this.out.hardCount = hi;
    this.out.hardSeg = this.hardSeg;
    this.out.hardColor = this.hardColor;
    this.out.hitCount = n;
    this.out.hitXy = this.hitXy;
    this.out.hitRadius = this.hitRadius;
    this.out.hitId = this.hitId;
    return this.out;
  }

  private cachedRegion(r: RegionGeometry): CachedRegion {
    const hit = this.regionCache.get(r.regionId);
    if (hit && hit.version === r.version) return hit;
    const c = r.visualContour;
    const flat = new Float64Array(c.length * 2);
    for (let i = 0; i < c.length; i++) {
      flat[i * 2] = c[i].x;
      flat[i * 2 + 1] = c[i].y;
    }
    const idx = triangulateRing(flat, c.length);
    const tris = new Float32Array((idx.length / 3) * 6);
    for (let t = 0, w = 0; t < idx.length; t += 3) {
      for (let k = 0; k < 3; k++) {
        const p = idx[t + k];
        tris[w++] = flat[p * 2];
        tris[w++] = flat[p * 2 + 1];
      }
    }
    const entry: CachedRegion = { version: r.version, tris };
    this.regionCache.set(r.regionId, entry);
    return entry;
  }
}

/** Fill the hit arrays' first frame cheaply from a snapshot (used before any frame). */
export function nodeCountOf(graph: GraphSnapshot): number {
  return graph.nodeCount;
}
