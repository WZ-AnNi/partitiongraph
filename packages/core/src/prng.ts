/**
 * Deterministic PRNG used by the dataset generator and any stochastic algorithm.
 *
 * `Math.random()` is forbidden in benchmark data generation because it makes runs
 * irreproducible. We use xoshiro128** seeded through splitmix64 — fast, tiny,
 * and with a well-studied output quality.
 *
 * Property tests rely on `seed -> identical stream`, so this must never depend on
 * host entropy.
 */
export class Rng {
  private s0: number;
  private s1: number;
  private s2: number;
  private s3: number;

  constructor(seed: number) {
    // splitmix64 expansion into four 32-bit words.
    let x = seed >>> 0;
    x = (x + 0x9e3779b9) >>> 0;
    const next = (): number => {
      x = (x + 0x9e3779b9) >>> 0;
      let z = x;
      z = Math.imul(z ^ (z >>> 16), 0x85ebca6b) >>> 0;
      z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0;
      return (z ^ (z >>> 16)) >>> 0;
    };
    this.s0 = next() || 1;
    this.s1 = next() || 2;
    this.s2 = next() || 3;
    this.s3 = next() || 4;
  }

  /**
   * Raw 32-bit unsigned integer (xoshiro128** reference algorithm).
   *
   * `result = rotl(s1 * 5, 7) * 9`, then the state transition. The rotation must
   * be applied to the *product*, and the state update order matters; getting
   * either wrong degrades the stream's distribution.
   */
  nextUint32(): number {
    let s0 = this.s0;
    let s1 = this.s1;
    let s2 = this.s2;
    let s3 = this.s3;

    const result = Math.imul(this.rotl(Math.imul(s1, 5) >>> 0, 7), 9) >>> 0;
    const t = (s1 << 9) >>> 0;

    s2 = (s2 ^ s0) >>> 0;
    s3 = (s3 ^ s1) >>> 0;
    s1 = (s1 ^ s2) >>> 0;
    s0 = (s0 ^ s3) >>> 0;
    s2 = (s2 ^ t) >>> 0;
    s3 = this.rotl(s3, 11) >>> 0;

    this.s0 = s0;
    this.s1 = s1;
    this.s2 = s2;
    this.s3 = s3;
    return result;
  }

  private rotl(x: number, k: number): number {
    return ((x << k) | (x >>> (32 - k))) >>> 0;
  }

  /** Uniform float in [0, 1). */
  next(): number {
    return this.nextUint32() / 4294967296;
  }

  /** Uniform float in [min, max). */
  range(min: number, max: number): number {
    return min + this.next() * (max - min);
  }

  /** Uniform integer in [min, max] inclusive. */
  int(min: number, max: number): number {
    return min + Math.floor(this.next() * (max - min + 1));
  }

  /** Standard normal via Box-Muller. */
  normal(mean = 0, stdDev = 1): number {
    let u = this.next();
    if (u < 1e-12) u = 1e-12;
    const v = this.next();
    return mean + stdDev * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  /** Uniform point on the unit disc. */
  unitDisc(): { x: number; y: number } {
    const r = Math.sqrt(this.next());
    const theta = this.next() * Math.PI * 2;
    return { x: r * Math.cos(theta), y: r * Math.sin(theta) };
  }

  /** Fisher-Yates shuffle in place. */
  shuffle<T>(arr: T[]): T[] {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = this.int(0, i);
      const t = arr[i];
      arr[i] = arr[j];
      arr[j] = t;
    }
    return arr;
  }

  /** Pick one element deterministically. */
  pick<T>(arr: readonly T[]): T {
    return arr[this.int(0, arr.length - 1)];
  }

  /** True with the given probability. */
  chance(p: number): boolean {
    return this.next() < p;
  }
}

/** Stable 32-bit FNV-1a hash of a string, used for dataset checksums. */
export function hashString(s: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

/**
 * Stable 53-bit checksum over a float array.
 *
 * Uses both 32-bit lanes of every float (so `4` and `4.0000001` differ — they
 * differ in the mantissa's low word) and folds in the index so reordering is
 * detected too. Returns a non-negative integer `< 2^53`, safe to print in JSON
 * and compare for equality.
 */
export function checksumFloats(values: ArrayLike<number>): number {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  const buf = new ArrayBuffer(8);
  const f64 = new Float64Array(buf);
  const u32 = new Uint32Array(buf);
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!Number.isFinite(v)) {
      h1 ^= 0xffffffff;
      h1 = Math.imul(h1, 0x01000193) >>> 0;
      h2 = Math.imul(h2 ^ 0xffffffff, 0x2545f491) >>> 0;
      continue;
    }
    f64[0] = v;
    // Mix both lanes and the index into each accumulator.
    h1 = Math.imul(h1 ^ u32[0] ^ i, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ u32[1] ^ (i << 1), 0x2545f491) >>> 0;
    h2 = (h2 ^ (h2 >>> 13)) >>> 0;
  }
  // 32 + 21 bits = 53 bits, exactly representable in a double.
  return (h1 >>> 0) * 2097152 + (h2 & 0x1fffff);
}
