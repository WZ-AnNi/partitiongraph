import { describe, expect, it } from "vitest";
import { packRGBA, parseColor, withAlpha } from "../../packages/renderer-spiderweb/src/colors.js";

describe("spiderweb colors", () => {
  it("parses #rgb and #rrggbb", () => {
    expect(parseColor("#fff")).toEqual({ r: 1, g: 1, b: 1, a: 1 });
    const c = parseColor("#1e3a5f");
    expect(c.r).toBeCloseTo(30 / 255, 6);
    expect(c.g).toBeCloseTo(58 / 255, 6);
    expect(c.b).toBeCloseTo(95 / 255, 6);
    expect(c.a).toBe(1);
  });

  it("parses #rrggbbaa", () => {
    const c = parseColor("#ff000080");
    expect(c.r).toBe(1);
    expect(c.a).toBeCloseTo(128 / 255, 3);
  });

  it("parses rgb()/rgba()", () => {
    const c = parseColor("rgba(10,20,30,0.5)");
    expect(c.r).toBeCloseTo(10 / 255, 6);
    expect(c.a).toBeCloseTo(0.5, 6);
  });

  it("falls back instead of throwing on garbage", () => {
    const c = parseColor("not-a-color");
    expect(c.r).toBe(0.5);
    expect(c.a).toBe(1);
  });

  it("scales alpha and clamps", () => {
    expect(withAlpha({ r: 1, g: 0, b: 0, a: 1 }, 0.3).a).toBeCloseTo(0.3, 6);
    expect(withAlpha({ r: 1, g: 0, b: 0, a: 1 }, 5).a).toBe(1);
    expect(withAlpha({ r: 1, g: 0, b: 0, a: 1 }, -1).a).toBe(0);
  });

  it("packs ABGR (byte order of an RGBA pixel on a little-endian GPU)", () => {
    // 0xFF0000FF => a=0xFF, b=0x00, g=0x00, r=0xFF
    expect(packRGBA({ r: 1, g: 0, b: 0, a: 1 })).toBe(0xff0000ff >>> 0);
    expect(packRGBA({ r: 0, g: 1, b: 0, a: 1 })).toBe(0xff00ff00 >>> 0);
    expect(packRGBA({ r: 0, g: 0, b: 1, a: 1 })).toBe(0xffff0000 >>> 0);
  });
});
