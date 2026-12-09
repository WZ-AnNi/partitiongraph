import { describe, expect, it } from "vitest";
import { DEFAULT_THEME } from "@partitiongraph/renderer";
import { SceneBuilder } from "../../packages/renderer-spiderweb/src/scene.js";
import { generateDataset, DATASET_SCALES } from "@partitiongraph/core";
import { PartitionGraphEngine } from "@partitiongraph/engine";

/**
 * Regression: the GPU stroke instance layout must match the vertex-buffer layout.
 *
 * WebGPU binds the segment batch with `arrayStride: 32` (8 floats: vec4 segment,
 * float halfWidth, uint32 colour, then 2 floats of padding). `SceneBuilder` wrote the
 * outline instances with a stride of 6 floats, so every instance after the first read
 * data shifted by 2 floats — which draws as broken, dashed, ghost outlines. That is the
 * "残影" (ghosting) the user reported.
 *
 * This test pins the stride so the writer and the vertex declaration cannot drift apart
 * again without a failure.
 */
describe("stroke instance layout", () => {
  it("packs 8 floats per instance to match arrayStride 32", async () => {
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
      },
      DEFAULT_THEME,
      false,
      1,
      0.75,
      0.9
    );
    expect(scene.strokeCount).toBeGreaterThan(0);
    // Each instance occupies exactly 8 floats (32 bytes).
    expect(scene.strokeInstance.length).toBeGreaterThanOrEqual(scene.strokeCount * 8);
  });

  it("writes each instance at a 32-byte stride", async () => {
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
      },
      DEFAULT_THEME,
      false,
      1,
      0.75,
      0.9
    );
    const contour = frame.regions[0].visualContour;
    // Float64 contour -> Float32 GPU buffer, so allow float32 precision (~1e-5
    // relative on coordinates of order 600). A wrong vertex would be off by whole
    // world units, which this bound still catches.
    const close = (a: number, b: number): void => {
      expect(Math.abs(a - b)).toBeLessThan(1e-3);
    };
    // The first instance must be exactly the first contour segment.
    close(scene.strokeInstance[0], contour[0].x);
    close(scene.strokeInstance[1], contour[0].y);
    close(scene.strokeInstance[2], contour[1].x);
    close(scene.strokeInstance[3], contour[1].y);
    // The SECOND instance must start at float 8, not float 6. Tolerance is float32
    // precision: the contour is Float64 and the GPU buffer is Float32, so ~1e-5 of
    // relative error is expected and correct. Getting the WRONG vertex here would be
    // off by whole world units, not by 2e-5.
    const secondSegmentX = scene.strokeInstance[8];
    const expectedSecondX = contour[1].x;
    expect(Math.abs(secondSegmentX - expectedSecondX)).toBeLessThan(1e-3);
  });
});
