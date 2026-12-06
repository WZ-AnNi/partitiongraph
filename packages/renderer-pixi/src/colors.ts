/**
 * CSS colour parsing for the Pixi adapter, dependency free.
 *
 * The theme hands colours around as CSS strings, which is the right format for a
 * serialisable theme. The GPU needs bytes (for instance buffers) and Pixi needs
 * packed 0xRRGGBB ints (for Graphics fills), so both conversions live here and
 * are unit tested rather than duplicated at call sites.
 */

export interface Rgba {
  readonly r: number; // 0..255
  readonly g: number;
  readonly b: number; // 0..255
  readonly a: number; // 0..255
}

export const TRANSPARENT: Rgba = { r: 0, g: 0, b: 0, a: 0 };

const NAMED: Record<string, string> = {
  transparent: "#00000000",
  black: "#000000",
  white: "#ffffff",
  red: "#ff0000",
  green: "#008000",
  blue: "#0000ff",
};

/**
 * Parse a CSS colour into RGBA bytes.
 *
 * Supports `#rgb`, `#rgba`, `#rrggbb`, `#rrggbbaa`, `rgb()/rgba()` with
 * integer or percentage channels, and a handful of named colours. Unknown or
 * malformed input yields {@link TRANSPARENT} instead of throwing, because a
 * renderer must never crash a frame on a bad theme string.
 */
export function parseColor(css: string | number | undefined): Rgba {
  if (typeof css === "number") {
    const v = css >>> 0;
    return { r: (v >>> 16) & 0xff, g: (v >>> 8) & 0xff, b: v & 0xff, a: 255 };
  }
  if (!css || typeof css !== "string") return TRANSPARENT;
  let s = css.trim().toLowerCase();
  if (s.length === 0) return TRANSPARENT;
  if (NAMED[s]) s = NAMED[s];
  if (s.charCodeAt(0) === 35 /* # */) return parseHex(s);
  if (s.startsWith("rgb")) return parseFunction(s);
  return TRANSPARENT;
}

function parseHex(s: string): Rgba {
  const hex = s.slice(1);
  const nib = (i: number): number => {
    const c = hex.charCodeAt(i);
    if (c >= 48 && c <= 57) return c - 48; // 0-9
    if (c >= 97 && c <= 102) return c - 87; // a-f
    if (c >= 65 && c <= 70) return c - 55; // A-F
    return 0;
  };
  const byte = (i: number): number => (nib(i) << 4) | nib(i + 1);
  if (hex.length === 3 || hex.length === 4) {
    const r = nib(0) * 17;
    const g = nib(1) * 17;
    const b = nib(2) * 17;
    const a = hex.length === 4 ? nib(3) * 17 : 255;
    return { r, g, b, a };
  }
  if (hex.length === 6 || hex.length === 8) {
    return {
      r: byte(0),
      g: byte(2),
      b: byte(4),
      a: hex.length === 8 ? byte(6) : 255,
    };
  }
  return TRANSPARENT;
}

function parseFunction(s: string): Rgba {
  const open = s.indexOf("(");
  const close = s.lastIndexOf(")");
  if (open < 0 || close <= open) return TRANSPARENT;
  const parts = s
    .slice(open + 1, close)
    .split(/[,\s/]+/)
    .filter((p) => p.length > 0);
  if (parts.length < 3) return TRANSPARENT;
  const channel = (raw: string): number => {
    if (raw.endsWith("%")) {
      const pct = Number.parseFloat(raw.slice(0, -1));
      return Number.isFinite(pct) ? Math.round((pct / 100) * 255) : 0;
    }
    const n = Number.parseFloat(raw);
    return Number.isFinite(n) ? Math.round(n) : 0;
  };
  const alpha = (raw: string | undefined): number => {
    if (raw === undefined) return 255;
    const n = raw.endsWith("%") ? Number.parseFloat(raw.slice(0, -1)) / 100 : Number.parseFloat(raw);
    return Number.isFinite(n) ? Math.round(Math.max(0, Math.min(1, n)) * 255) : 255;
  };
  const clampByte = (v: number): number => (v < 0 ? 0 : v > 255 ? 255 : v);
  return {
    r: clampByte(channel(parts[0])),
    g: clampByte(channel(parts[1])),
    b: clampByte(channel(parts[2])),
    a: alpha(parts[3]),
  };
}

/** Pack RGBA bytes into Pixi's 0xRRGGBB integer (alpha is passed separately). */
export function toPixiColor(c: Rgba): number {
  return ((c.r & 0xff) << 16) | ((c.g & 0xff) << 8) | (c.b & 0xff);
}

/** 0..1 normalised alpha from a byte. */
export function toUnitAlpha(a: number): number {
  return a / 255;
}

/** Linear blend of two RGBA colours, `t` in [0,1]. */
export function mix(a: Rgba, b: Rgba, t: number): Rgba {
  const k = t < 0 ? 0 : t > 1 ? 1 : t;
  return {
    r: Math.round(a.r + (b.r - a.r) * k),
    g: Math.round(a.g + (b.g - a.g) * k),
    b: Math.round(a.b + (b.b - a.b) * k),
    a: Math.round(a.a + (b.a - a.a) * k),
  };
}
