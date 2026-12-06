import { describe, expect, it } from "vitest";
import {
  clipTransformFor,
  panByScreenDelta,
  screenToWorldX,
  screenToWorldY,
  worldToScreenX,
  worldToScreenY,
  zoomAtScreenPoint,
} from "../../packages/renderer-spiderweb/src/camera.js";

const vp = { x: 10, y: -20, zoom: 2, width: 800, height: 600, dpr: 1 };

describe("spiderweb camera", () => {
  it("round-trips world <-> screen", () => {
    for (const [wx, wy] of [[0, 0], [123.5, -77], [-400, 250]]) {
      const sx = worldToScreenX(vp, wx);
      const sy = worldToScreenY(vp, wy);
      expect(screenToWorldX(vp, sx)).toBeCloseTo(wx, 9);
      expect(screenToWorldY(vp, sy)).toBeCloseTo(wy, 9);
    }
  });

  it("puts the camera centre at the viewport centre", () => {
    expect(worldToScreenX(vp, vp.x)).toBeCloseTo(vp.width / 2, 9);
    expect(worldToScreenY(vp, vp.y)).toBeCloseTo(vp.height / 2, 9);
  });

  it("maps world to clip with Y flipped", () => {
    const c = clipTransformFor(vp);
    const clipX = vp.x * c.sx + c.tx;
    const clipY = vp.y * c.sy + c.ty;
    expect(clipX).toBeCloseTo(0, 9);
    expect(clipY).toBeCloseTo(0, 9);
    // Screen Y grows downward, so clip Y is negative for larger world Y.
    expect(c.sy).toBeLessThan(0);
    const right = (vp.x + vp.width / (2 * vp.zoom)) * c.sx + c.tx;
    expect(right).toBeCloseTo(1, 6);
  });

  it("keeps the anchor point fixed while zooming", () => {
    const anchorX = 300;
    const anchorY = 200;
    const wx = screenToWorldX(vp, anchorX);
    const wy = screenToWorldY(vp, anchorY);
    const next = zoomAtScreenPoint(vp, anchorX, anchorY, 5, 0.1, 20);
    expect(next.zoom).toBe(5);
    expect(screenToWorldX(next, anchorX)).toBeCloseTo(wx, 9);
    expect(screenToWorldY(next, anchorY)).toBeCloseTo(wy, 9);
  });

  it("clamps zoom", () => {
    expect(zoomAtScreenPoint(vp, 0, 0, 1e9, 0.1, 8).zoom).toBe(8);
    // An invalid (non-positive) zoom falls back to 1 before clamping, which is the
    // same rule the other adapters use.
    expect(zoomAtScreenPoint(vp, 0, 0, -5, 0.1, 8).zoom).toBe(1);
  });

  it("pans by a screen delta", () => {
    const next = panByScreenDelta(vp, 40, -20);
    expect(next.x).toBeCloseTo(vp.x - 40 / vp.zoom, 9);
    expect(next.y).toBeCloseTo(vp.y + 20 / vp.zoom, 9);
  });
});
