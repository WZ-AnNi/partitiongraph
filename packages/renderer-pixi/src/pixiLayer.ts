import {
  Buffer,
  BufferUsage,
  Geometry,
  GlProgram,
  Graphics,
  Mesh,
  Shader,
  Texture,
  UniformGroup,
} from "pixi.js";
import {
  EDGE_FRAGMENT_GLSL,
  EDGE_VERTEX_GLSL,
  NODE_FRAGMENT_GLSL,
  NODE_VERTEX_GLSL,
  buildDiscFanGeometry,
} from "./nodeShaders.js";
import {
  EDGE_VERTEX_FLOATS,
  NODE_INSTANCE_FLOATS,
  NODE_INSTANCE_STRIDE,
  type EdgeVertexData,
  type NodeInstanceData,
  type RegionRenderData,
} from "./geometryData.js";

/**
 * The PIXI-bound half of the adapter.
 *
 * Everything here exists purely to get {@link GeometryBuilder} output onto the GPU
 * with the fewest possible draw calls. Three layers:
 *
 *  1. {@link NodeLayer}  - one instanced disc mesh for every visible node.
 *  2. {@link EdgeLayer}  - one line-list mesh for every visible edge.
 *  3. {@link RegionLayer} - one \`Graphics\` for every region in the frame.
 *
 * Regions deliberately use \`Graphics\` instead of a mesh: contours are arbitrary
 * closed polygons rather than a shared primitive, so there is nothing to instance.
 * Pixi batches all fills/strokes issued in one frame into a single geometry upload,
 * which is why "one Graphics for all regions" beats "one Graphics per region":
 * one tessellation and one draw instead of 500.
 */

/** Default background texture for shaders that do not sample one. */
const NO_TEXTURE = Texture.WHITE;

/**
 * Instanced node layer: a single mesh, one draw call for the whole node set.
 *
 * The unit-disc geometry is created once; only the per-instance buffer is refilled
 * per frame. \`instanceCount\` is updated in place rather than rebuilding geometry,
 * so growing/shrinking visibility costs nothing and never re-uploads the disc.
 */
export class NodeLayer {
  readonly mesh: Mesh<Geometry, Shader>;
  private readonly instanceBuffer: Buffer;
  private readonly positionBuffer: Buffer;
  private readonly localBuffer: Buffer;
  private readonly indexBuffer: Buffer;
  private readonly geometry: Geometry;
  private readonly shader: Shader;
  /** Number of instances the GPU buffer can currently hold. */
  private capacity = 1;
  /** Per-shader uniform group carrying the device pixel ratio. */
  private dprGroup: UniformGroup | null = null;

  constructor() {
    const disc = buildDiscFanGeometry();
    this.positionBuffer = new Buffer({ data: disc.positions, usage: BufferUsage.VERTEX | BufferUsage.STATIC });
    this.localBuffer = new Buffer({ data: disc.locals, usage: BufferUsage.VERTEX | BufferUsage.STATIC });
    this.indexBuffer = new Buffer({ data: disc.indices, usage: BufferUsage.INDEX | BufferUsage.STATIC });
    this.instanceBuffer = new Buffer({
      // One dummy instance keeps the buffer valid before the first upload.
      data: new Float32Array(NODE_INSTANCE_FLOATS),
      usage: BufferUsage.VERTEX,
      label: "pg-node-instances",
      // Never shrink: a visible count that oscillates while panning must not
      // recreate the GPU buffer each frame.
      shrinkToFit: false,
    });
    this.geometry = new Geometry({
      label: "pg-node-disc",
      attributes: {
        aPosition: { buffer: this.positionBuffer, format: "float32x2" },
        aLocal: { buffer: this.localBuffer, format: "float32x2" },
        aCenter: {
          buffer: this.instanceBuffer,
          format: "float32x2",
          stride: NODE_INSTANCE_STRIDE,
          offset: 0,
          instance: true,
        },
        aRadius: {
          buffer: this.instanceBuffer,
          format: "float32",
          stride: NODE_INSTANCE_STRIDE,
          offset: 8,
          instance: true,
        },
        aColor: {
          buffer: this.instanceBuffer,
          format: "float32x3",
          stride: NODE_INSTANCE_STRIDE,
          offset: 12,
          instance: true,
        },
      },
      indexBuffer: this.indexBuffer,
      topology: "triangle-list",
      instanceCount: 0,
    });
    this.shader = new Shader({
      glProgram: new GlProgram({
        name: "pg-node",
        vertex: NODE_VERTEX_GLSL,
        fragment: NODE_FRAGMENT_GLSL,
      }),
      resources: {
        // Pixi's Mesh adaptor expects a texture binding even when the shader never
        // samples it; WHITE keeps the pipeline valid at zero cost.
        uTexture: NO_TEXTURE.source,
        uNodeUniforms: {
          uDpr: { value: 1, type: "f32" },
        },
      },
    });
    this.dprGroup = this.shader.resources.uNodeUniforms as UniformGroup;
    this.mesh = new Mesh({ geometry: this.geometry, shader: this.shader, label: "pg-nodes" });
    this.mesh.visible = false;
  }

  /** Device pixel ratio, used to keep the analytic rim one device pixel wide. */
  setDpr(dpr: number): void {
    if (!this.dprGroup) return;
    const next = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
    if (this.dprGroup.uniforms.uDpr === next) return;
    this.dprGroup.uniforms.uDpr = next;
    this.dprGroup.update();
  }

  /**
   * Upload the visible node instances.
   *
   * The instance buffer grows geometrically and is never shrunk, so a graph whose
   * visible count oscillates does not recreate the GPU buffer. Only the live prefix
   * is uploaded; \`geometry.instanceCount\` selects how much of it is drawn.
   */
  upload(data: NodeInstanceData): void {
    const floatsNeeded = data.count * NODE_INSTANCE_FLOATS;
    if (data.count > this.capacity) {
      this.capacity = Math.max(data.count, Math.ceil(this.capacity * 1.5), 256);
      const grown = new Float32Array(this.capacity * NODE_INSTANCE_FLOATS);
      grown.set(data.data.subarray(0, floatsNeeded));
      this.instanceBuffer.data = grown;
    } else if (floatsNeeded > 0) {
      const target = this.instanceBuffer.data as Float32Array;
      target.set(data.data.subarray(0, floatsNeeded));
      this.instanceBuffer.update(floatsNeeded * 4);
    }
    this.geometry.instanceCount = data.count;
    this.mesh.visible = data.count > 0;
  }

  destroy(): void {
    this.mesh.visible = false;
    this.mesh.destroy({ children: true, texture: false, textureSource: false });
    // \`Geometry.destroy()\` does not destroy its buffers; do it explicitly so the
    // GPU allocations are actually released.
    this.geometry.destroy();
    this.instanceBuffer.destroy();
    this.positionBuffer.destroy();
    this.localBuffer.destroy();
    this.indexBuffer.destroy();
    this.shader.destroy(true);
  }
}

/**
 * Batched edge layer: one line-list mesh for every visible edge.
 *
 * ### Why the vertex buffer is exactly sized
 *
 * Pixi derives \`Geometry.vertexCount\` from the *length of the first non-instanced
 * attribute buffer*, and the Mesh pipe draws that many vertices (there is no way to
 * pass an explicit draw size through \`MeshPipe\`). An over-allocated buffer would
 * therefore draw stale vertices past the live range.
 *
 * The fix is to keep the buffer's data array at exactly \`live vertex count * 6\`
 * floats. When the vertex count changes the array is reallocated once (a single
 * GPU buffer recreation); when it is stable — the common case after layout settles
 * — only the contents are uploaded. No index buffer is involved, which also avoids
 * the dangling-reference hazard of swapping an index buffer inside a live geometry.
 */
export class EdgeLayer {
  readonly mesh: Mesh<Geometry, Shader>;
  private readonly vertexBuffer: Buffer;
  private readonly geometry: Geometry;
  private readonly shader: Shader;
  /** Length in floats of the currently allocated vertex array. */
  private allocatedFloats = 0;
  private vertexCount = 0;

  constructor() {
    this.vertexBuffer = new Buffer({
      data: new Float32Array(EDGE_VERTEX_FLOATS),
      usage: BufferUsage.VERTEX,
      label: "pg-edge-vertices",
      shrinkToFit: true,
    });
    this.allocatedFloats = EDGE_VERTEX_FLOATS;
    this.geometry = new Geometry({
      label: "pg-edges",
      attributes: {
        aPosition: {
          buffer: this.vertexBuffer,
          format: "float32x2",
          stride: EDGE_VERTEX_FLOATS * 4,
          offset: 0,
        },
        aColor: {
          buffer: this.vertexBuffer,
          format: "float32x4",
          stride: EDGE_VERTEX_FLOATS * 4,
          offset: 8,
        },
      },
      topology: "line-list",
    });
    this.shader = new Shader({
      glProgram: new GlProgram({
        name: "pg-edge",
        vertex: EDGE_VERTEX_GLSL,
        fragment: EDGE_FRAGMENT_GLSL,
      }),
      resources: { uTexture: NO_TEXTURE.source },
    });
    this.mesh = new Mesh({ geometry: this.geometry, shader: this.shader, label: "pg-edge-mesh" });
    this.mesh.visible = false;
  }

  upload(data: EdgeVertexData): void {
    const floatsNeeded = data.vertexCount * EDGE_VERTEX_FLOATS;
    if (floatsNeeded !== this.allocatedFloats) {
      // Resize: a single GPU buffer recreation. Steady-state frames skip this.
      const sized = new Float32Array(Math.max(floatsNeeded, EDGE_VERTEX_FLOATS));
      if (floatsNeeded > 0) sized.set(data.data.subarray(0, floatsNeeded));
      this.vertexBuffer.data = sized;
      this.allocatedFloats = sized.length;
    } else if (floatsNeeded > 0) {
      const target = this.vertexBuffer.data as Float32Array;
      target.set(data.data.subarray(0, floatsNeeded));
      this.vertexBuffer.update(floatsNeeded * 4);
    }
    this.vertexCount = data.vertexCount;
    this.mesh.visible = data.vertexCount > 0;
  }

  /** Live vertex count (the geometry's derived count must equal this). */
  get liveVertexCount(): number {
    return this.vertexCount;
  }

  destroy(): void {
    this.mesh.visible = false;
    this.mesh.destroy({ children: true, texture: false, textureSource: false });
    this.geometry.destroy();
    this.vertexBuffer.destroy();
    this.shader.destroy(true);
  }
}

/**
 * Region layer: a single \`Graphics\` holding every region fill, visual-contour
 * stroke and optional hard-boundary stroke.
 *
 * Rebuild policy: the context is cleared and redrawn only when the region payload
 * or the theme changes. Regions are static relative to the camera (the stage
 * transform handles view changes), so panning and zooming never rebuild this — the
 * property that keeps 500 regions cheap.
 */
export class RegionLayer {
  readonly graphics: Graphics;
  private lastKey = "";
  private rebuilds = 0;
  private regionCount = 0;
  private contourVertices = 0;

  constructor() {
    this.graphics = new Graphics();
    this.graphics.label = "pg-regions";
    this.graphics.visible = false;
  }

  /**
   * Rebuild region geometry when its identity changed.
   *
   * \`key\` is a cheap structural digest (region ids + versions + theme + boundary
   * flag). When it matches the previous build the GPU geometry is reused untouched.
   */
  update(regions: readonly RegionRenderData[], key: string, lineWidth: number): boolean {
    if (key === this.lastKey) return false;
    this.lastKey = key;
    this.rebuilds++;
    this.regionCount = regions.length;
    this.contourVertices = 0;
    const g = this.graphics;
    g.clear();
    if (regions.length === 0) {
      g.visible = false;
      return true;
    }
    g.visible = true;
    for (const region of regions) {
      if (region.contour.length >= 6) {
        this.contourVertices += region.contour.length >> 1;
        // Fill from visualContour: the smoothed organic shape is what users see.
        tracePolygon(g, region.contour);
        g.fill({ color: region.fillColor, alpha: region.fillAlpha });
        tracePolygon(g, region.contour);
        g.stroke({ color: region.strokeColor, alpha: region.strokeAlpha, width: lineWidth, join: "round" });
      }
      // The hard boundary is a separate, explicitly requested stroke. It is never
      // merged into the visual contour: the contour must stay smooth while the
      // hard boundary stays machine-checkable.
      if (region.hardBoundary.length >= 6) {
        tracePolygon(g, region.hardBoundary);
        g.stroke({ color: region.hardBoundaryColor, alpha: 1, width: lineWidth * 1.5, join: "round" });
      }
    }
    return true;
  }

  /** Build statistics, exposed for integration tests and diagnostics. */
  stats(): { rebuilds: number; regionCount: number; contourVertices: number } {
    return {
      rebuilds: this.rebuilds,
      regionCount: this.regionCount,
      contourVertices: this.contourVertices,
    };
  }

  destroy(): void {
    this.graphics.destroy({ children: true });
  }
}

/** Feed a flattened contour into a Graphics path. */
function tracePolygon(g: Graphics, flat: Float64Array): void {
  const count = flat.length >> 1;
  g.moveTo(flat[0], flat[1]);
  for (let i = 1; i < count; i++) {
    g.lineTo(flat[i * 2], flat[i * 2 + 1]);
  }
  g.closePath();
}
