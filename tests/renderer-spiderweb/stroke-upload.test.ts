import { describe, expect, it } from "vitest";
import { DEFAULT_THEME } from "@partitiongraph/renderer";
import { SceneBuilder } from "../../packages/renderer-spiderweb/src/scene.js";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";

/**
 * Regression: the GPU stroke buffer must be uploaded in FULL.
 *
 * There are three places that must agree on the stroke instance size:
 *   1. the vertex layout (`arrayStride: 32` = 8 floats) in webgpu.ts,
 *   2. the writer in scene.ts (`strokeInstance[base + 7]`, stride 8),
 *   3. the upload length in webgpu.ts (`subarray(0, count * N)`).
 *
 * A previous fix corrected (1) and (2) but left the upload at `count * 6`, so the last
 * quarter of the buffer kept the PREVIOUS frame's coordinates and the tail of every
 * outline was drawn from stale data -- visible as detached, floating contour arcs.
 * Pixel-count assertions did not catch it because the frame still painted plenty of
 * pixels; only the geometry was wrong.
 *
 * This test asserts on the numbers the three sites actually use, so a mismatch fails
 * here instead of showing up as ghosting in a browser.
 */
const WEBGPU_SRC = new URL("../../packages/renderer-spiderweb/src/webgpu.ts", import.meta.url);
const SCENE_SRC = new URL("../../packages/renderer-spiderweb/src/scene.ts", import.meta.url);

async function readSource(url: URL): Promise<string> {
  const fs = await import("node:fs/promises");
  return fs.readFile(url, "utf8");
}

describe("stroke buffer contract", () => {
  it("agrees on 8 floats per instance across layout, writer and upload", async () => {
    const webgpu = await readSource(WEBGPU_SRC);
    const scene = await readSource(SCENE_SRC);

    // (1) vertex layout
    const segBlock = webgpu.slice(webgpu.indexOf("const segInstances"), webgpu.indexOf("const edgeInstances"));
    const stride = /arrayStride:\s*(\d+)/.exec(segBlock)?.[1];
    expect(stride).toBe("32");
    const floatsPerInstance = Number(stride) / 4;
    expect(floatsPerInstance).toBe(8);

    // (2) writer allocates and indexes with the same stride
    expect(scene).toMatch(/strokeCount \* 8/);
    expect(scene).toMatch(/base \+ 7\]/);

    // (3) the cull pass must preserve whole instances (never a truncated 6-float prefix).
    // The upload now goes through viewport culling, so assert the cull contract instead of
    // the old literal subarray call.
    expect(webgpu).toMatch(/cullSegmentsInto\(scene\.strokeInstance/);
    expect(webgpu).toMatch(/res\.count \* 8/);
    const frustum = await readSource(new URL("../../packages/renderer-spiderweb/src/frustum.ts", import.meta.url));
    expect(frustum).toMatch(/floatsPerInstance = 8/);
    expect(frustum).toMatch(/for \(let k = 0; k < floatsPerInstance; k\+\+\)/);
  }, 60_000);

  it("the scene buffer really is count * 8 floats", async () => {
    const spec = DATASET_SCALES.small;
    const ds = generateDataset({ scale: "small", nodes: spec.nodes, edges: spec.edges, clusters: spec.clusters, seed: 12345 });
    const engine = new PartitionGraphEngine(ds.graph, { isolationMode: "strict-envelope", minimumSpacing: 24 });
    engine.setViewport({ x: 0, y: 0, zoom: 1, width: 900, height: 700, dpr: 1 });
    const frame = engine.tick();
    const builder = new SceneBuilder();
    const scene = builder.build(
      {
        frame: frame.frame,
        version: frame.snapshot.version,
        nodes: frame.snapshot.nodes,
        edges: frame.snapshot.edges,
        clusters: frame.snapshot.clusters,
        regions: frame.regions,
        viewport: engine.viewport,
        dirty: { nodes: true, edges: true, regions: true, viewport: true, fullRedraw: true },
      } as never,
      DEFAULT_THEME,
      false,
      1,
      0.75,
      0.9
    );
    const count = (scene as { strokeCount: number }).strokeCount;
    const data = (scene as { strokeInstance: Float32Array }).strokeInstance;
    expect(count).toBeGreaterThan(0);
    // The buffer must be large enough for count instances of 8 floats.
    expect(data.length).toBeGreaterThanOrEqual(count * 8);
    console.log("STROKEBUFFER count=" + count + " floats=" + data.length + " required=" + count * 8);
  }, 120_000);
});