/** Parsed RGBA in the 0..1 range the GPU wants. */
export interface Rgba {
  readonly r: number;
  readonly g: number;
  readonly b: number;
  readonly a: number;
}

const cache = new Map<string, Rgba>();

/**
 * Parse "#rgb" | "#rrggbb" | "#rrggbbaa" | "rgb(r,g,b)" | "rgba(r,g,b,a)".
 * Falls back to opaque mid-grey rather than throwing: a bad colour must not kill a
 * render loop.
 */
export function parseColor(input: string, fallback: Rgba = { r: 0.5, g: 0.5, b: 0.5, a: 1 }): Rgba {
  const hit = cache.get(input);
  if (hit) return hit;
  let out = fallback;
  const s = input.trim();
  if (s.startsWith("#")) {
    const hex = s.slice(1);
    if (hex.length === 3) {
      const r = parseInt(hex[0] + hex[0], 16);
      const g = parseInt(hex[1] + hex[1], 16);
      const b = parseInt(hex[2] + hex[2], 16);
      if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) out = { r: r / 255, g: g / 255, b: b / 255, a: 1 };
    } else if (hex.length === 6 || hex.length === 8) {
      const r = parseInt(hex.slice(0, 2), 16);
      const g = parseInt(hex.slice(2, 4), 16);
      const b = parseInt(hex.slice(4, 6), 16);
      const a = hex.length === 8 ? parseInt(hex.slice(6, 8), 16) / 255 : 1;
      if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) out = { r: r / 255, g: g / 255, b: b / 255, a };
    }
  } else if (s.startsWith("rgb")) {
    const parts = s.replace(/[^0-9.,]/g, "").split(",").map(Number);
    if (parts.length >= 3 && parts.every((v) => Number.isFinite(v))) {
      out = { r: parts[0] / 255, g: parts[1] / 255, b: parts[2] / 255, a: parts.length > 3 ? parts[3] : 1 };
    }
  }
  cache.set(input, out);
  return out;
}

/** Scale a colour's alpha (region fill opacity), clamped. */
export function withAlpha(c: Rgba, alpha: number): Rgba {
  const a = Number.isFinite(alpha) ? Math.max(0, Math.min(1, alpha)) : 1;
  return { r: c.r, g: c.g, b: c.b, a: c.a * a };
}

/** Pack to one 32-bit word: ABGR little-endian, i.e. the byte order a Uint8 view of
 *  R,G,B,A pixels has on a little-endian GPU. Used to colour per-vertex data. */
export function packRGBA(c: Rgba): number {
  const r = Math.round(Math.max(0, Math.min(1, c.r)) * 255);
  const g = Math.round(Math.max(0, Math.min(1, c.g)) * 255);
  const b = Math.round(Math.max(0, Math.min(1, c.b)) * 255);
  const a = Math.round(Math.max(0, Math.min(1, c.a)) * 255);
  return ((a << 24) | (b << 16) | (g << 8) | r) >>> 0;
}
