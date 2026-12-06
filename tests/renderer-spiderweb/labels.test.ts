import { describe, expect, it } from "vitest";
import type { ClusterState, Viewport } from "@partitiongraph/core";
import { labelPlacements, DEFAULT_LABEL_OPTIONS } from "../../packages/renderer-spiderweb/src/labels.js";

const viewport: Viewport = { x: 0, y: 0, zoom: 1, width: 800, height: 600, dpr: 1 };

function cluster(id: number, label: string, cx: number, cy: number): ClusterState {
  return {
    id,
    label,
    members: [],
    targetX: cx,
    targetY: cy,
    attraction: 1,
    repulsion: 1,
    padding: 0,
    sigmaScale: 1,
    centroidX: cx,
    centroidY: cy,
    bounds: { minX: cx - 1, minY: cy - 1, maxX: cx + 1, maxY: cy + 1 },
    version: 1,
  };
}

describe("label placements", () => {
  it("maps a cluster centroid through the camera", () => {
    const out = labelPlacements([cluster(7, "Alpha", 0, 0)], viewport);
    expect(out).toEqual([{ text: "Alpha", x: 400, y: 300, clusterId: 7 }]);
  });

  it("skips clusters with an empty label", () => {
    expect(labelPlacements([cluster(1, "", 0, 0), cluster(2, "B", 0, 0)], viewport)).toHaveLength(1);
  });

  it("hides labels when zoomed far out", () => {
    const vp = { ...viewport, zoom: DEFAULT_LABEL_OPTIONS.minZoom / 2 };
    expect(labelPlacements([cluster(1, "A", 0, 0)], vp)).toEqual([]);
  });

  it("culls anchors outside the viewport margin", () => {
    const out = labelPlacements([cluster(1, "far", 100000, 0)], viewport);
    expect(out).toEqual([]);
  });

  it("applies the y offset and honours zoom/pan", () => {
    const vp = { ...viewport, x: 10, y: -20, zoom: 2 };
    const [p] = labelPlacements([cluster(3, "Z", 10, -20)], vp, { offsetY: 4 });
    // Centroid equals the camera centre, so it maps to the middle of the viewport.
    expect(p.x).toBeCloseTo(400, 6);
    expect(p.y).toBeCloseTo(304, 6);
  });
});
