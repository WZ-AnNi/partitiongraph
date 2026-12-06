/**
 * Shader sources and shared unit-disc geometry for the instanced node layer.
 *
 * ## Node batching: one instanced draw for the whole visible node set
 *
 * The node layer is a single `Mesh` whose geometry is a **unit disc fan** (34
 * vertices: centre + 33 rim samples -> 32 triangles) and whose per-instance
 * attribute carries centre, radius and colour. The entire visible node set is one
 * `drawElementsInstanced` call with zero per-frame CPU tessellation.
 *
 * This was chosen over "one `Graphics` with `circle()` per node" because Pixi
 * triangulates `circle()` on the CPU and re-tessellates the whole path whenever it
 * changes - i.e. every frame while nodes move. At 20k nodes that is 20k disc
 * tessellations per frame. The instanced fan pays it exactly once at startup and
 * thereafter only fills a Float32Array.
 *
 * ## Projection: reuse Pixi's global uniforms
 *
 * Both GLSL and WGSL declare the same global uniform block Pixi binds for every
 * drawable (`uProjectionMatrix`, `uWorldTransformMatrix`, `uWorldColorAlpha`,
 * `uResolution`). The vertex shader therefore projects with exactly the maths Pixi
 * uses for every other object, which is what makes this adapter agree with
 * `worldToScreen` pixel-for-pixel.
 *
 * ## Antialiasing
 *
 * The rim is an analytic ~1-device-pixel `smoothstep` falloff computed in the
 * fragment stage from the interpolated unit-space local coordinate. Being analytic,
 * node edges stay clean with `antialias: false` - the fast path chosen for large
 * graphs - instead of depending on MSAA.
 */

/** Perimeter segments of the shared unit disc. */
export const DISC_SEGMENTS = 32;

/** Vertex count of the shared disc (centre + rim with duplicated seam). */
export const DISC_VERTEX_COUNT = DISC_SEGMENTS + 2;

/**
 * Build the shared unit-disc fan geometry used by every node instance.
 *
 * `positions` is what the vertex shader scales by the instance radius; `locals`
 * carries the same unit-space vector to the fragment stage for the rim falloff.
 */
export function buildDiscFanGeometry(): {
  positions: Float32Array;
  locals: Float32Array;
  indices: Uint16Array;
  vertexCount: number;
} {
  const segments = DISC_SEGMENTS;
  const vertexCount = segments + 2;
  const positions = new Float32Array(vertexCount * 2);
  for (let i = 0; i <= segments; i++) {
    const angle = (i / segments) * Math.PI * 2;
    const o = (i + 1) * 2;
    positions[o] = Math.cos(angle);
    positions[o + 1] = Math.sin(angle);
  }
  const locals = new Float32Array(positions);
  const indices = new Uint16Array(segments * 3);
  let k = 0;
  for (let i = 0; i < segments; i++) {
    indices[k++] = 0;
    indices[k++] = i + 1;
    indices[k++] = i + 2;
  }
  return { positions, locals, indices, vertexCount };
}

/**
 * Vertex program for the instanced node disc.
 *
 * Attributes: `aPosition`/`aLocal` are the shared per-vertex unit disc;
 * `aCenter`/`aRadius`/`aColor` are per-instance (divisor 1).
 */
export const NODE_VERTEX_GLSL = "precision highp float;\n\nin vec2 aPosition;\nin vec2 aLocal;\n\nin vec2 aCenter;\nin float aRadius;\nin vec3 aColor;\n\nuniform mat3 uProjectionMatrix;\nuniform mat3 uWorldTransformMatrix;\nuniform vec4 uWorldColorAlpha;\nuniform vec2 uResolution;\nuniform float uDpr;\n\nout vec2 vLocal;\nout vec3 vColor;\nout float vScreenRadius;\n\nvoid main(void) {\n    vec2 world = aCenter + aPosition * aRadius;\n    vec3 clip = uProjectionMatrix * (uWorldTransformMatrix * vec3(world, 1.0));\n    vLocal = aLocal;\n    vColor = aColor;\n    // On-screen radius in DEVICE pixels:\n    //   radius * stageScale            -> CSS pixels\n    //   uProjectionMatrix[0][0]        == 2 / viewportWidth (CSS px -> NDC)\n    //   uResolution.x * 0.5            -> back from NDC to CSS px\n    //   uDpr                           -> CSS px to device px\n    vScreenRadius = aRadius * length(uWorldTransformMatrix[0].xy)\n                  * uProjectionMatrix[0][0] * uResolution.x * 0.5 * uDpr;\n    gl_Position = vec4(clip.xy, 0.0, 1.0);\n}";

/**
 * Fragment program for the instanced node disc: analytic antialiased rim.
 *
 * `vScreenRadius` is the node's on-screen radius in CSS pixels, so the falloff is
 * exactly one device pixel wide regardless of zoom or DPR.
 */
export const NODE_FRAGMENT_GLSL = "precision mediump float;\n\nin vec2 vLocal;\nin vec3 vColor;\nin float vScreenRadius;\n\nuniform vec4 uWorldColorAlpha;\n\nout vec4 finalColor;\n\nvoid main(void) {\n    float d = length(vLocal);\n    // One-device-pixel analytic rim, expressed in unit-disc space.\n    float edge = 1.0 / max(vScreenRadius, 0.75);\n    float aa = 1.0 - smoothstep(1.0 - edge, 1.0, d);\n    if (aa <= 0.002) discard;\n    finalColor = vec4(vColor, aa) * uWorldColorAlpha;\n}";

/** Vertex program for the batched edge pass: world-space, colour per vertex. */
export const EDGE_VERTEX_GLSL = "precision highp float;\n\nin vec2 aPosition;\nin vec4 aColor;\n\nuniform mat3 uProjectionMatrix;\nuniform mat3 uWorldTransformMatrix;\nuniform vec4 uWorldColorAlpha;\n\nout vec4 vColor;\n\nvoid main(void) {\n    vec3 clip = uProjectionMatrix * (uWorldTransformMatrix * vec3(aPosition, 1.0));\n    vColor = aColor * uWorldColorAlpha;\n    gl_Position = vec4(clip.xy, 0.0, 1.0);\n}";

/** Fragment program for the batched edge pass. */
export const EDGE_FRAGMENT_GLSL = "precision mediump float;\n\nin vec4 vColor;\nout vec4 finalColor;\n\nvoid main(void) {\n    if (vColor.a <= 0.002) discard;\n    finalColor = vColor;\n}";