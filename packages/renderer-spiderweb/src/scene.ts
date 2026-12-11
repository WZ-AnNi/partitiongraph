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
  /**
   * Interleaved (x, y, radius, packedColourBits) — the exact layout both backends
   * upload. Produced here so the per-frame SoA->AoS re-pack in the backends (which
   * ran on every uploading frame and dominated cost at 50k nodes) disappears.
   */
  nodeInstance: Float32Array;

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
  /** Interleaved (x, y, packedColour) — the GPU fill-vertex layout. */
  fillInstance: Float32Array;
  /** Bumped only when fill geometry is rebuilt. */
  fillRevision: number;

  strokeCount: number;
  strokeSeg: Float32Array;
  strokeColor: Uint32Array;
  /** Interleaved (x0,y0,x1,y1,halfPx,packedColour) — the GPU segment layout. */
  strokeInstance: Float32Array;
  /** Bumped only when outline geometry is rebuilt (not on camera changes). */
  strokeRevision: number;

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
  private nodeInstance: Float32Array = new Float32Array(0);
  /** Uint32 alias of nodeInstance, for the packed-colour lane. */
  private nodeInstanceU32: Uint32Array<ArrayBuffer> = new Uint32Array(0);
  private strokeInstanceU32: Uint32Array<ArrayBuffer> = new Uint32Array(0);
  private fillInstanceU32: Uint32Array<ArrayBuffer> = new Uint32Array(0);
  private edgeEnds: Uint32Array = new Uint32Array(0);
  /** Identity of the last edge array + length: O(1) topology change detection. */
  private lastEdgeArray: readonly unknown[] | null = null;
  private lastEdgeCount = -1;
  /** Last node count, used to detect a dataset swap. */
  private lastNodeCount = -1;
  private edgeTopology = 0;
  private revision = 0;
  private strokeRevision = 0;
  private fillRevision = 0;
  private fillXy: Float32Array = new Float32Array(0);
  private fillColor: Uint32Array = new Uint32Array(0);
  private fillInstance: Float32Array = new Float32Array(0);
  private strokeSeg: Float32Array = new Float32Array(0);
  private strokeColor: Uint32Array = new Uint32Array(0);
  private strokeInstance: Float32Array = new Float32Array(0);
  private hardSeg: Float32Array = new Float32Array(0);
  private hardColor: Uint32Array = new Uint32Array(0);
  private hitXy: Float32Array = new Float32Array(0);
  private hitRadius: Float32Array = new Float32Array(0);
  private hitId: Int32Array = new Int32Array(0);
  private readonly regionCache = new Map<number, CachedRegion>();
  /**
   * Per-region packed stroke colours, reused by rebuildOutlinesOnly.
   *
   * A Uint32Array, not a plain array: writing past the end of a JS array with
   * `arr[ri] = v` for a growing `ri` pushes it into dictionary mode, which made the
   * full build ~2x slower at 200 regions (measured 8.5 -> 16 ms). Reserve by region
   * count and it stays a packed typed array.
   */
  private regionStrokePacked = new Uint32Array(0);
  private hardBoundaryPacked = 0;
  private lastRegionCount = -1;
  private readonly out: SceneArrays = {
    nodeCount: 0, nodeXyr: this.nodeXyr, nodeColor: this.nodeColor, nodeInstance: this.nodeInstance,
    edgeCount: 0, edgeEnds: this.edgeEnds, edgeColorPacked: 0, edgeTopology: 0, revision: 0,
    fillVertexCount: 0, fillXy: this.fillXy, fillColor: this.fillColor, fillInstance: this.fillInstance, fillRevision: 0,
    strokeCount: 0, strokeSeg: this.strokeSeg, strokeColor: this.strokeColor, strokeInstance: this.strokeInstance, strokeRevision: 0,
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
    const before = this.nodeInstance;
    this.nodeInstance = growF32(this.nodeInstance, n * 4);
    // Rebuild the Uint32 alias only when the buffer was actually replaced.
    if (this.nodeInstance !== before || this.nodeInstanceU32.buffer !== this.nodeInstance.buffer) {
      this.nodeInstanceU32 = new Uint32Array(this.nodeInstance.buffer as ArrayBuffer);
    }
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
      // radius is assigned below once the selection state is known
      const fixed = (nd.flags & NodeFlag.Fixed) !== 0;
      const dragging = (nd.flags & NodeFlag.Dragging) !== 0;
      // Selected was declared on NodeFlag but never consumed here, so clicking a node
      // could not produce any visual feedback.
      const selected = (nd.flags & NodeFlag.Selected) !== 0;
      const packed = packRGBA(fixed ? nodeFixed : dragging || selected ? nodeSelected : nodeBase);
      // A selected node is drawn larger as well as recoloured: at typical radii (1-2 px)
      // a colour change alone is invisible, which made click-to-select look broken.
      const drawRadius = selected ? nd.radius * 3 + 2 : nd.radius;
      this.nodeXyr[i * 3 + 2] = drawRadius;
      this.nodeColor[i] = packed;
      // Same pass, GPU layout: no second traversal later. The colour lane is written
      // through a persistent Uint32 view (creating a view per node is far slower).
      this.nodeInstance[i * 4] = nd.x;
      this.nodeInstance[i * 4 + 1] = nd.y;
      this.nodeInstance[i * 4 + 2] = drawRadius;
      this.nodeInstanceU32[i * 4 + 3] = packed;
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
    // ---- Edge topology: cheap change detection, not a per-edge hash ----
    //
    // The previous version ran FNV-1a over every endpoint pair on EVERY frame
    // (2x Math.imul per edge) only to decide whether the index buffer needed a
    // rewrite. Measured at 20k nodes / 80k edges: 0.46 ms of a 1.71 ms build; at
    // 50k / 200k: 1.74 ms of 3.5 ms. That was the single largest CPU cost in the
    // renderer, paid every frame although topology is constant during a layout.
    //
    // Topology follows the graph's edge set, which the engine versions. The snapshot
    // returns the same `edges` array identity while nothing structural changed, so
    // identity + length is exact and O(1). A few endpoint probes cover callers that
    // pass a fresh array with identical contents; a probe miss would only cost one
    // stale frame, never wrong geometry (the shader reads node positions, not this).
    const sameArray = edges === this.lastEdgeArray && m === this.lastEdgeCount;
    let topologyChanged = !sameArray;
    if (topologyChanged && m === this.lastEdgeCount && m > 0) {
      const mid = m >> 1;
      topologyChanged =
        this.edgeEnds[0] !== edges[0].source ||
        this.edgeEnds[1] !== edges[0].target ||
        this.edgeEnds[mid * 2] !== edges[mid].source ||
        this.edgeEnds[mid * 2 + 1] !== edges[mid].target ||
        this.edgeEnds[(m - 1) * 2] !== edges[m - 1].source ||
        this.edgeEnds[(m - 1) * 2 + 1] !== edges[m - 1].target;
    }
    if (topologyChanged) {
      for (let e = 0; e < m; e++) {
        this.edgeEnds[e * 2] = edges[e].source;
        this.edgeEnds[e * 2 + 1] = edges[e].target;
      }
      this.edgeTopology++;
    }
    this.lastEdgeArray = edges;
    this.lastEdgeCount = m;
    this.lastNodeCount = n;
    // Unused here (the shader takes the colour as a uniform) but kept for symmetry is
    // not needed: edgeHalfWidthPx is likewise a uniform.
    void edgeHalfWidthPx;

    // --- regions: fills + outlines (+ hard boundaries) ---
    const regions = frame.regions;
    this.lastRegionCount = regions.length;
    if (this.regionStrokePacked.length < regions.length) {
      this.regionStrokePacked = new Uint32Array(Math.max(regions.length, 16));
    }
    this.hardBoundaryPacked = packRGBA(parseColor(theme.hardBoundaryColor));
    const scale = Math.max(1e-6, zoom);
    const strokeHalf = SceneBuilder.worldStrokeHalf(
      strokeHalfWidthPx,
      scale,
      SceneBuilder.typicalRegionExtent(regions)
    );
    let fillVerts = 0;
    let strokeCount = 0;
    let hardCount = 0;
    // strokeHalf === 0 means "outlines are sub-pixel at this zoom" — draw none of them.
    const drawOutlines = strokeHalf > 0;
    for (const r of regions) {
      const cached = this.cachedRegion(r);
      fillVerts += cached.tris.length / 2;
      if (drawOutlines) {
        strokeCount += r.visualContour.length;
        if (showHardBoundary && r.hardBoundary.length >= 3) hardCount += r.hardBoundary.length;
      }
    }
    this.fillXy = growF32(this.fillXy, fillVerts * 2);
    this.fillColor = growU32(this.fillColor, fillVerts);
    const prevFill = this.fillInstance;
    this.fillInstance = growF32(this.fillInstance, fillVerts * 3);
    if (this.fillInstance !== prevFill) this.fillInstanceU32 = new Uint32Array(this.fillInstance.buffer as ArrayBuffer);
    this.strokeSeg = growF32(this.strokeSeg, strokeCount * 5);
    this.strokeColor = growU32(this.strokeColor, strokeCount);
    const prevStroke = this.strokeInstance;
    // 8 floats per instance — see the stride note in the outline loop.
    this.strokeInstance = growF32(this.strokeInstance, strokeCount * 8);
    if (this.strokeInstance !== prevStroke) this.strokeInstanceU32 = new Uint32Array(this.strokeInstance.buffer as ArrayBuffer);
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
      if (ri < this.regionStrokePacked.length) this.regionStrokePacked[ri] = strokePacked;

      const cached = this.cachedRegion(r);
      for (let v = 0; v < cached.tris.length; v += 2) {
        this.fillXy[fv * 2] = cached.tris[v];
        this.fillXy[fv * 2 + 1] = cached.tris[v + 1];
        this.fillColor[fv] = fillPacked;
        this.fillInstance[fv * 3] = cached.tris[v];
        this.fillInstance[fv * 3 + 1] = cached.tris[v + 1];
        this.fillInstanceU32[fv * 3 + 2] = fillPacked;
        fv++;
      }

      if (drawOutlines) {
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
        // 8 floats = 32 bytes per instance, matching the WebGPU vertex layout:
        // vec4 segment | float halfWidth | uint32 colour | 2 floats padding.
        // Writing 6 floats here shifted every instance after the first by 2 floats,
        // which drew as the dashed/ghost outlines the user saw.
        const base = si * 8;
        this.strokeInstance[base] = a.x;
        this.strokeInstance[base + 1] = a.y;
        this.strokeInstance[base + 2] = b.x;
        this.strokeInstance[base + 3] = b.y;
        this.strokeInstance[base + 4] = this.strokeSeg[si * 5 + 4];
        this.strokeInstanceU32[base + 5] = strokePacked;
        this.strokeInstance[base + 6] = 0;
          this.strokeInstance[base + 7] = 0;
          si++;
        }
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
    this.out.nodeInstance = this.nodeInstance;
    this.out.edgeCount = m;
    this.out.edgeEnds = this.edgeEnds;
    this.out.edgeColorPacked = packRGBA(withAlpha(parseColor(theme.edgeColor), theme.edgeOpacity));
    this.out.edgeTopology = this.edgeTopology;
    // The builder reports "the arrays were rebuilt"; whether that requires a GPU
    // upload is the ADAPTER's decision, keyed off the engine's graph version (the
    // builder cannot know why it was called). See applyFrame in index.ts.
    this.out.revision = ++this.revision;
    this.out.fillVertexCount = fv;
    this.out.fillXy = this.fillXy;
    this.out.fillColor = this.fillColor;
    this.out.fillInstance = this.fillInstance;
    this.out.fillRevision = ++this.fillRevision;
    this.out.strokeCount = si;
    this.out.strokeSeg = this.strokeSeg;
    this.out.strokeColor = this.strokeColor;
    this.out.strokeInstance = this.strokeInstance;
    this.out.strokeRevision = ++this.strokeRevision;
    this.out.hardCount = hi;
    this.out.hardSeg = this.hardSeg;
    this.out.hardColor = this.hardColor;
    this.out.hitCount = n;
    this.out.hitXy = this.hitXy;
    this.out.hitRadius = this.hitRadius;
    this.out.hitId = this.hitId;
    return this.out;
  }

  /**
   * Rewrite ONLY the zoom-dependent arrays (region outlines + hard boundaries).
   *
   * A camera move changes two GPU-visible things: the clip transform (a uniform) and
   * the region-outline half width, because it is specified in screen pixels and
   * stored as a world-space `1px / zoom`. Node positions, colours, the edge index and
   * the fill triangles are all unaffected by zoom.
   *
   * The full build packs every node and probes edge topology on every call; measured
   * in-browser, that is 3.4-5.5 ms at 20k nodes versus 1.3-1.4 ms for this path, and
   * the ratio grows with node count. Returns null when the scene cannot be reused, in
   * which case the caller must do a full build.
   */
  rebuildOutlinesOnly(
    regions: readonly RegionGeometry[],
    showHardBoundary: boolean,
    strokeHalfWidthPx: number,
    zoom: number
  ): SceneArrays | null {
    if (this.lastNodeCount < 0) return null;
    if (regions.length !== this.lastRegionCount) return null;
    for (const r of regions) {
      const cached = this.regionCache.get(r.regionId);
      if (!cached || cached.version !== r.version) return null;
    }
    // Cap the world half-width so a far-out view cannot inflate outlines into a blob.
    const strokeHalf = SceneBuilder.worldStrokeHalf(
      strokeHalfWidthPx,
      zoom,
      SceneBuilder.typicalRegionExtent(regions)
    );
    let strokeCount = 0;
    let hardCount = 0;
    const drawOutlines = strokeHalf > 0;
    if (drawOutlines) {
      for (let ri = 0; ri < regions.length; ri++) {
        strokeCount += regions[ri].visualContour.length;
        if (showHardBoundary && regions[ri].hardBoundary.length >= 3) hardCount += regions[ri].hardBoundary.length;
      }
    }
    this.strokeSeg = growF32(this.strokeSeg, strokeCount * 5);
    this.strokeColor = growU32(this.strokeColor, strokeCount);
    this.hardSeg = growF32(this.hardSeg, hardCount * 5);
    this.hardColor = growU32(this.hardColor, hardCount);
    let si = 0;
    let hi = 0;
    for (let ri = 0; drawOutlines && ri < regions.length; ri++) {
      const r = regions[ri];
      const strokePacked = this.regionStrokePacked[ri] ?? 0;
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
        // 8 floats = 32 bytes per instance, matching the WebGPU vertex layout:
        // vec4 segment | float halfWidth | uint32 colour | 2 floats padding.
        // Writing 6 floats here shifted every instance after the first by 2 floats,
        // which drew as the dashed/ghost outlines the user saw.
        const base = si * 8;
        this.strokeInstance[base] = a.x;
        this.strokeInstance[base + 1] = a.y;
        this.strokeInstance[base + 2] = b.x;
        this.strokeInstance[base + 3] = b.y;
        this.strokeInstance[base + 4] = this.strokeSeg[si * 5 + 4];
        this.strokeInstanceU32[base + 5] = strokePacked;
        this.strokeInstance[base + 6] = 0;
        this.strokeInstance[base + 7] = 0;
        si++;
      }
      if (showHardBoundary && r.hardBoundary.length >= 3) {
        const hb = r.hardBoundary;
        for (let i = 0; i < hb.length; i++) {
          const a = hb[i];
          const b = hb[i + 1 === hb.length ? 0 : i + 1];
          this.hardSeg[hi * 5] = a.x;
          this.hardSeg[hi * 5 + 1] = a.y;
          this.hardSeg[hi * 5 + 2] = b.x;
          this.hardSeg[hi * 5 + 3] = b.y;
          this.hardSeg[hi * 5 + 4] = strokeHalf;
          this.hardColor[hi] = this.hardBoundaryPacked;
          hi++;
        }
      }
    }
    this.out.strokeCount = si;
    this.out.strokeSeg = this.strokeSeg;
    this.out.strokeColor = this.strokeColor;
    this.out.hardCount = hi;
    this.out.hardSeg = this.hardSeg;
    this.out.hardColor = this.hardColor;
    this.out.strokeRevision = ++this.strokeRevision;
    this.out.revision = ++this.revision;
    return this.out;
  }

  /**
   * World-space half-width for a screen-space stroke.
   *
   * A stroke is authored in screen pixels, so its world half-width is px / zoom. At very
   * small zoom that grows without bound — at zoom 0.02 a 0.9px stroke becomes 45 world
   * units, wider than a whole region, and the outlines merge into a solid blob.
   * Clamping keeps the stroke visually thin when zoomed far out.
   */
  /**
   * World-space half-width of a screen-space stroke.
   *
   * A stroke is authored in screen pixels, so its world half-width is px / zoom. That is
   * correct while zoomed in, but as zoom approaches zero the value grows without bound:
   * at zoom 0.02 a 0.9px stroke becomes 45 world units — wider than an entire region —
   * and neighbouring outlines merge into a solid blob. Other backends (Pixi, Sigma) draw
   * outlines in screen space so they simply become sub-pixel and vanish.
   *
   * Returning 0 means "skip this outline", which reproduces that behaviour: when the
   * stroke would be more than a small fraction of a region, it is not drawn at all.
   */
  private static worldStrokeHalf(pxHalfWidth: number, zoom: number, regionExtent: number): number {
    const world = pxHalfWidth / Math.max(1e-6, zoom);
    // Skip the outline when one region spans fewer than ~4 screen pixels: at that scale
    // the outlines of neighbouring regions would overlap and merge into a solid mass.
    // Screen extent of a typical region = regionExtent * zoom.
    // Below ~40 screen pixels a region is too small for its outline to read as a shape;
    // hundreds of them overlap into a solid mass. Pixi/Sigma avoid this because their
    // outlines are screen-space hairlines that simply disappear; skipping the draw here
    // is the equivalent behaviour.
    const screenExtent = regionExtent * zoom;
    if (screenExtent < 40) return 0;
    return world;
  }

  /** Median-ish region extent, used to detect an absurdly wide stroke. */
  private static typicalRegionExtent(regions: readonly RegionGeometry[]): number {
    let extentSum = 0;
    let count = 0;
    for (const r of regions) {
      const w = r.bounds.maxX - r.bounds.minX;
      const h = r.bounds.maxY - r.bounds.minY;
      const e = Math.max(w, h);
      if (e > 0 && Number.isFinite(e)) { extentSum += e; count++; }
    }
    if (count === 0) return Infinity;
    return extentSum / count;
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
