// Pure-TypeScript Khronos ASTC LDR 2D software decoder supporting all 14 standard
// 2D footprints (4x4 through 12x12), UNORM/sRGB output, void-extent blocks,
// multi-partition (1..4), dual-plane weights, BISE trit/quint decoding, and
// optional NVN channel swizzle.

import { expandUnormToSwizzledRgba8, type NvnSwizzleQuad } from './tegra_swizzle.ts';

interface BiseSpec {
  readonly maxVal: number;
  readonly bits: number;
  readonly trits: number;
  readonly quints: number;
}

// Ordered BISE encoding ranges from maxVal=1 up to maxVal=255.
// Indices 0..11 are valid weight ranges; indices 4..20 are valid color endpoint ranges.
const BISE_RANGES: readonly BiseSpec[] = [
  { maxVal: 1, bits: 1, trits: 0, quints: 0 },   // 0
  { maxVal: 2, bits: 0, trits: 1, quints: 0 },   // 1
  { maxVal: 3, bits: 2, trits: 0, quints: 0 },   // 2
  { maxVal: 4, bits: 0, trits: 0, quints: 1 },   // 3
  { maxVal: 5, bits: 1, trits: 1, quints: 0 },   // 4  (min color range)
  { maxVal: 7, bits: 3, trits: 0, quints: 0 },   // 5
  { maxVal: 9, bits: 1, trits: 0, quints: 1 },   // 6
  { maxVal: 11, bits: 2, trits: 1, quints: 0 },  // 7
  { maxVal: 15, bits: 4, trits: 0, quints: 0 },  // 8
  { maxVal: 19, bits: 2, trits: 0, quints: 1 },  // 9
  { maxVal: 23, bits: 3, trits: 1, quints: 0 },  // 10
  { maxVal: 31, bits: 5, trits: 0, quints: 0 },  // 11 (max weight range)
  { maxVal: 39, bits: 3, trits: 0, quints: 1 },  // 12
  { maxVal: 47, bits: 4, trits: 1, quints: 0 },  // 13
  { maxVal: 63, bits: 6, trits: 0, quints: 0 },  // 14
  { maxVal: 79, bits: 4, trits: 0, quints: 1 },  // 15
  { maxVal: 95, bits: 5, trits: 1, quints: 0 },  // 16
  { maxVal: 127, bits: 7, trits: 0, quints: 0 }, // 17
  { maxVal: 159, bits: 5, trits: 0, quints: 1 }, // 18
  { maxVal: 191, bits: 6, trits: 1, quints: 0 }, // 19
  { maxVal: 255, bits: 8, trits: 0, quints: 0 }, // 20
];

function biseBitCount(count: number, rangeIdx: number): number {
  const spec = BISE_RANGES[rangeIdx]!;
  let bits = count * spec.bits;
  if (spec.trits) {
    bits += Math.ceil((count * 8) / 5);
  } else if (spec.quints) {
    bits += Math.ceil((count * 7) / 3);
  }
  return bits;
}

// Precompute 256-entry 5-trit decode table and 128-entry 3-quint decode table.
const TRIT_TABLE = new Uint8Array(256 * 5);
for (let T = 0; T < 256; T += 1) {
  let C: number;
  let t4: number;
  let t3: number;
  if (((T >>> 2) & 7) === 7) {
    C = (((T >>> 5) & 7) << 2) | (T & 3);
    t4 = 2;
    t3 = 2;
  } else {
    C = T & 0x1f;
    if (((T >>> 5) & 3) === 3) {
      t4 = 2;
      t3 = (T >>> 7) & 1;
    } else {
      t4 = (T >>> 7) & 1;
      t3 = (T >>> 5) & 3;
    }
  }
  let t2: number;
  let t1: number;
  let t0: number;
  if ((C & 3) === 3) {
    t2 = 2;
    t1 = (C >>> 4) & 1;
    const c3 = (C >>> 3) & 1;
    const c2 = (C >>> 2) & 1;
    t0 = (c3 << 1) | (c2 & (1 - c3));
  } else if (((C >>> 2) & 3) === 3) {
    t2 = 2;
    t1 = 2;
    t0 = C & 3;
  } else {
    t2 = (C >>> 4) & 1;
    t1 = (C >>> 2) & 3;
    t0 = C & 3;
  }
  const base = T * 5;
  TRIT_TABLE[base] = t0;
  TRIT_TABLE[base + 1] = t1;
  TRIT_TABLE[base + 2] = t2;
  TRIT_TABLE[base + 3] = t3;
  TRIT_TABLE[base + 4] = t4;
}

const QUINT_TABLE = new Uint8Array(128 * 3);
for (let Q = 0; Q < 128; Q += 1) {
  let q2: number;
  let q1: number;
  let q0: number;
  if (((Q >>> 1) & 3) === 3 && ((Q >>> 5) & 3) === 0) {
    const q0Bit = Q & 1;
    const q4Bit = (Q >>> 4) & 1;
    const q3Bit = (Q >>> 3) & 1;
    q2 = (q0Bit << 2) | ((q4Bit & (1 - q0Bit)) << 1) | (q3Bit & (1 - q0Bit));
    q1 = 4;
    q0 = 4;
  } else {
    let C: number;
    if (((Q >>> 1) & 3) === 3) {
      q2 = 4;
      C = (((Q >>> 3) & 3) << 3) | (((~(Q >>> 5)) & 3) << 1) | (Q & 1);
    } else {
      q2 = (Q >>> 5) & 3;
      C = Q & 0x1f;
    }
    if ((C & 7) === 5) {
      q1 = 4;
      q0 = (C >>> 3) & 3;
    } else {
      q1 = (C >>> 3) & 3;
      q0 = C & 7;
    }
  }
  const base = Q * 3;
  QUINT_TABLE[base] = q0;
  QUINT_TABLE[base + 1] = q1;
  QUINT_TABLE[base + 2] = q2;
}

// Precompute unquantization lookup tables for all color ranges (4..20) and weight ranges (0..11).
const COLOR_UNQUANT: Uint8Array[] = [];
for (let r = 0; r < BISE_RANGES.length; r += 1) {
  const spec = BISE_RANGES[r]!;
  const lut = new Uint8Array(spec.maxVal + 1);
  if (r >= 4) {
    for (let v = 0; v <= spec.maxVal; v += 1) {
      if (spec.trits === 0 && spec.quints === 0) {
        switch (spec.bits) {
          case 3: lut[v] = (v << 5) | (v << 2) | (v >>> 1); break;
          case 4: lut[v] = (v << 4) | v; break;
          case 5: lut[v] = (v << 3) | (v >>> 2); break;
          case 6: lut[v] = (v << 2) | (v >>> 4); break;
          case 7: lut[v] = (v << 1) | (v >>> 6); break;
          case 8: lut[v] = v; break;
          default: lut[v] = 0; break;
        }
      } else {
        const bCount = spec.bits;
        const m = v & ((1 << bCount) - 1);
        const D = v >>> bCount;
        const a = m & 1;
        const A = a ? 0x1ff : 0;
        const b = (m >>> 1) & 1;
        const c = (m >>> 2) & 1;
        const d = (m >>> 3) & 1;
        const e = (m >>> 4) & 1;
        const f = (m >>> 5) & 1;
        let B = 0;
        let C = 0;
        if (spec.trits) {
          switch (bCount) {
            case 1: C = 204; B = 0; break;
            case 2: C = 93; B = (b << 8) | (b << 4) | (b << 2) | (b << 1); break;
            case 3: C = 44; B = (c << 8) | (b << 7) | (c << 3) | (b << 2) | (c << 1) | b; break;
            case 4: C = 22; B = (d << 8) | (c << 7) | (b << 6) | (d << 2) | (c << 1) | b; break;
            case 5: C = 11; B = (e << 8) | (d << 7) | (c << 6) | (b << 5) | (e << 1) | d; break;
            case 6: C = 5; B = (f << 8) | (e << 7) | (d << 6) | (c << 5) | (b << 4) | f; break;
            default: break;
          }
        } else {
          switch (bCount) {
            case 1: C = 113; B = 0; break;
            case 2: C = 54; B = (b << 8) | (b << 3) | (b << 2); break;
            case 3: C = 26; B = (c << 8) | (b << 7) | (c << 2) | (b << 1) | c; break;
            case 4: C = 13; B = (d << 8) | (c << 7) | (b << 6) | (d << 1) | c; break;
            case 5: C = 6; B = (e << 8) | (d << 7) | (c << 6) | (b << 5) | e; break;
            default: break;
          }
        }
        const T = (D * C + B) ^ A;
        lut[v] = (A & 0x80) | ((T >>> 2) & 0x7f);
      }
    }
  }
  COLOR_UNQUANT.push(lut);
}

const WEIGHT_UNQUANT: Uint8Array[] = [];
for (let r = 0; r <= 11; r += 1) {
  const spec = BISE_RANGES[r]!;
  const lut = new Uint8Array(spec.maxVal + 1);
  for (let v = 0; v <= spec.maxVal; v += 1) {
    let w = 0;
    if (spec.trits === 0 && spec.quints === 0) {
      switch (spec.bits) {
        case 1: w = v ? 63 : 0; break;
        case 2: w = (v << 4) | (v << 2) | v; break;
        case 3: w = (v << 3) | v; break;
        case 4: w = (v << 2) | (v >>> 2); break;
        case 5: w = (v << 1) | (v >>> 4); break;
        default: break;
      }
    } else if (spec.bits === 0) {
      if (spec.trits) {
        w = v === 0 ? 0 : v === 1 ? 32 : 63;
      } else {
        w = v === 0 ? 0 : v === 1 ? 16 : v === 2 ? 32 : v === 3 ? 47 : 63;
      }
    } else {
      const bCount = spec.bits;
      const m = v & ((1 << bCount) - 1);
      const D = v >>> bCount;
      const a = m & 1;
      const A = a ? 0x7f : 0;
      const b = (m >>> 1) & 1;
      const c = (m >>> 2) & 1;
      let B = 0;
      let C = 0;
      if (spec.trits) {
        if (bCount === 1) {
          C = 50; B = 0;
        } else if (bCount === 2) {
          C = 23; B = (b << 6) | (b << 2) | b;
        } else {
          C = 11; B = (c << 6) | (b << 5) | (c << 1) | b;
        }
      } else {
        if (bCount === 1) {
          C = 28; B = 0;
        } else {
          C = 13; B = (b << 6) | (b << 1);
        }
      }
      const T = (D * C + B) ^ A;
      w = (A & 0x20) | ((T >>> 2) & 0x1f);
    }
    if (w > 32) {
      w += 1;
    }
    lut[v] = w;
  }
  WEIGHT_UNQUANT.push(lut);
}

// 128-bit block bit reader (stored in 4 little-endian u32 words).
function readBitsLE(w0: number, w1: number, w2: number, w3: number, bitPos: number, count: number): number {
  if (count <= 0) return 0;
  const wordIdx = bitPos >>> 5;
  const shift = bitPos & 31;
  const mask = count === 32 ? 0xffffffff : (1 << count) - 1;
  const lo = wordIdx === 0 ? w0 : wordIdx === 1 ? w1 : wordIdx === 2 ? w2 : w3;
  if (shift + count <= 32) {
    return (lo >>> shift) & mask;
  }
  const hi = wordIdx === 0 ? w1 : wordIdx === 1 ? w2 : wordIdx === 2 ? w3 : 0;
  return ((lo >>> shift) | (hi << (32 - shift))) & mask;
}

// Reverse all 32 bits of a u32 word.
function reverseBits32(v: number): number {
  v = ((v >>> 1) & 0x55555555) | ((v & 0x55555555) << 1);
  v = ((v >>> 2) & 0x33333333) | ((v & 0x33333333) << 2);
  v = ((v >>> 4) & 0x0f0f0f0f) | ((v & 0x0f0f0f0f) << 4);
  v = ((v >>> 8) & 0x00ff00ff) | ((v & 0x00ff00ff) << 8);
  return ((v >>> 16) | (v << 16)) >>> 0;
}

function decodeBiseSequence(
  w0: number,
  w1: number,
  w2: number,
  w3: number,
  startBit: number,
  count: number,
  rangeIdx: number,
  out: Uint8Array,
): void {
  const spec = BISE_RANGES[rangeIdx]!;
  const b = spec.bits;
  let pos = startBit;

  if (spec.trits === 0 && spec.quints === 0) {
    for (let i = 0; i < count; i += 1) {
      out[i] = readBitsLE(w0, w1, w2, w3, pos, b);
      pos += b;
    }
    return;
  }

  if (spec.trits) {
    let i = 0;
    while (i < count) {
      const m0 = readBitsLE(w0, w1, w2, w3, pos, b); pos += b;
      const t01 = readBitsLE(w0, w1, w2, w3, pos, 2); pos += 2;
      const m1 = i + 1 < count ? readBitsLE(w0, w1, w2, w3, pos, b) : 0; pos += b;
      const t23 = readBitsLE(w0, w1, w2, w3, pos, 2); pos += 2;
      const m2 = i + 2 < count ? readBitsLE(w0, w1, w2, w3, pos, b) : 0; pos += b;
      const t4 = readBitsLE(w0, w1, w2, w3, pos, 1); pos += 1;
      const m3 = i + 3 < count ? readBitsLE(w0, w1, w2, w3, pos, b) : 0; pos += b;
      const t56 = readBitsLE(w0, w1, w2, w3, pos, 2); pos += 2;
      const m4 = i + 4 < count ? readBitsLE(w0, w1, w2, w3, pos, b) : 0; pos += b;
      const t7 = readBitsLE(w0, w1, w2, w3, pos, 1); pos += 1;

      const T = (t7 << 7) | (t56 << 5) | (t4 << 4) | (t23 << 2) | t01;
      const tb = T * 5;
      out[i] = (TRIT_TABLE[tb]! << b) | m0;
      if (i + 1 < count) out[i + 1] = (TRIT_TABLE[tb + 1]! << b) | m1;
      if (i + 2 < count) out[i + 2] = (TRIT_TABLE[tb + 2]! << b) | m2;
      if (i + 3 < count) out[i + 3] = (TRIT_TABLE[tb + 3]! << b) | m3;
      if (i + 4 < count) out[i + 4] = (TRIT_TABLE[tb + 4]! << b) | m4;
      i += 5;
    }
    return;
  }

  // Quints: groups of 3 values packed into 7 + 3*b bits.
  let i = 0;
  while (i < count) {
    const m0 = readBitsLE(w0, w1, w2, w3, pos, b); pos += b;
    const q02 = readBitsLE(w0, w1, w2, w3, pos, 3); pos += 3;
    const m1 = i + 1 < count ? readBitsLE(w0, w1, w2, w3, pos, b) : 0; pos += b;
    const q34 = readBitsLE(w0, w1, w2, w3, pos, 2); pos += 2;
    const m2 = i + 2 < count ? readBitsLE(w0, w1, w2, w3, pos, b) : 0; pos += b;
    const q56 = readBitsLE(w0, w1, w2, w3, pos, 2); pos += 2;

    const Q = (q56 << 5) | (q34 << 3) | q02;
    const qb = Q * 3;
    out[i] = (QUINT_TABLE[qb]! << b) | m0;
    if (i + 1 < count) out[i + 1] = (QUINT_TABLE[qb + 1]! << b) | m1;
    if (i + 2 < count) out[i + 2] = (QUINT_TABLE[qb + 2]! << b) | m2;
    i += 3;
  }
}

function hash52(p: number): number {
  p >>>= 0;
  p = (p ^ (p >>> 15)) >>> 0;
  p = (p - ((p << 17) >>> 0)) >>> 0;
  p = (p + ((p << 7) >>> 0)) >>> 0;
  p = (p + ((p << 4) >>> 0)) >>> 0;
  p = (p ^ (p >>> 5)) >>> 0;
  p = (p + ((p << 16) >>> 0)) >>> 0;
  p = (p ^ (p >>> 7)) >>> 0;
  p = (p ^ (p >>> 3)) >>> 0;
  p = (p ^ ((p << 6) >>> 0)) >>> 0;
  p = (p ^ (p >>> 17)) >>> 0;
  return p >>> 0;
}

function selectPartition2D(
  seed: number,
  x: number,
  y: number,
  partitionCount: number,
  smallBlock: boolean,
): number {
  if (smallBlock) {
    x <<= 1;
    y <<= 1;
  }
  seed += (partitionCount - 1) * 1024;
  const rnum = hash52(seed);
  let seed1 = rnum & 0xf;
  let seed2 = (rnum >>> 4) & 0xf;
  let seed3 = (rnum >>> 8) & 0xf;
  let seed4 = (rnum >>> 12) & 0xf;
  let seed5 = (rnum >>> 16) & 0xf;
  let seed6 = (rnum >>> 20) & 0xf;
  let seed7 = (rnum >>> 24) & 0xf;
  let seed8 = (rnum >>> 28) & 0xf;

  seed1 *= seed1;
  seed2 *= seed2;
  seed3 *= seed3;
  seed4 *= seed4;
  seed5 *= seed5;
  seed6 *= seed6;
  seed7 *= seed7;
  seed8 *= seed8;

  let sh1: number;
  let sh2: number;
  if (seed & 1) {
    sh1 = seed & 2 ? 4 : 5;
    sh2 = partitionCount === 3 ? 6 : 5;
  } else {
    sh1 = partitionCount === 3 ? 6 : 5;
    sh2 = seed & 2 ? 4 : 5;
  }

  seed1 >>>= sh1;
  seed2 >>>= sh2;
  seed3 >>>= sh1;
  seed4 >>>= sh2;
  seed5 >>>= sh1;
  seed6 >>>= sh2;
  seed7 >>>= sh1;
  seed8 >>>= sh2;

  const a = (seed1 * x + seed2 * y + (rnum >>> 14)) & 0x3f;
  const b = (seed3 * x + seed4 * y + (rnum >>> 10)) & 0x3f;
  const c = partitionCount >= 3 ? (seed5 * x + seed6 * y + (rnum >>> 6)) & 0x3f : 0;
  const d = partitionCount >= 4 ? (seed7 * x + seed8 * y + (rnum >>> 2)) & 0x3f : 0;

  if (a >= b && a >= c && a >= d) return 0;
  if (b >= c && b >= d) return 1;
  if (c >= d) return 2;
  return 3;
}

function clampByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : v;
}

function decodeEndpoints(
  cem: number,
  vals: Uint8Array,
  off: number,
  e0: Uint8Array,
  e1: Uint8Array,
  partIdx: number,
): number {
  const p = partIdx * 4;
  const v0 = vals[off]!;
  const v1 = vals[off + 1]!;

  const setE0 = (r: number, g: number, b: number, a: number): void => {
    e0[p] = clampByte(r);
    e0[p + 1] = clampByte(g);
    e0[p + 2] = clampByte(b);
    e0[p + 3] = clampByte(a);
  };
  const setE1 = (r: number, g: number, b: number, a: number): void => {
    e1[p] = clampByte(r);
    e1[p + 1] = clampByte(g);
    e1[p + 2] = clampByte(b);
    e1[p + 3] = clampByte(a);
  };

  switch (cem) {
    case 0: {
      // LDR Luminance, direct
      setE0(v0, v0, v0, 255);
      setE1(v1, v1, v1, 255);
      return 2;
    }
    case 1: {
      // LDR Luminance, base+offset
      const l0 = (v0 >>> 2) | (v1 & 0xc0);
      const l1 = Math.min(255, l0 + (v1 & 0x3f));
      setE0(l0, l0, l0, 255);
      setE1(l1, l1, l1, 255);
      return 2;
    }
    case 4: {
      // LDR Luminance+Alpha, direct
      const v2 = vals[off + 2]!;
      const v3 = vals[off + 3]!;
      setE0(v0, v0, v0, v2);
      setE1(v1, v1, v1, v3);
      return 4;
    }
    case 5: {
      // LDR Luminance+Alpha, base+offset
      let a0 = v0;
      let a1 = v1;
      let a2 = vals[off + 2]!;
      let a3 = vals[off + 3]!;
      a0 = (a0 >>> 1) | (a1 & 0x80);
      a1 = (a1 >>> 1) & 0x3f;
      if (a1 & 0x20) a1 -= 0x40;
      a2 = (a2 >>> 1) | (a3 & 0x80);
      a3 = (a3 >>> 1) & 0x3f;
      if (a3 & 0x20) a3 -= 0x40;
      setE0(a0, a0, a0, a2);
      setE1(a0 + a1, a0 + a1, a0 + a1, a2 + a3);
      return 4;
    }
    case 6: {
      // LDR RGB, base+scale
      const v2 = vals[off + 2]!;
      const v3 = vals[off + 3]!;
      setE0((v0 * v3) >>> 8, (v1 * v3) >>> 8, (v2 * v3) >>> 8, 255);
      setE1(v0, v1, v2, 255);
      return 4;
    }
    case 8: {
      // LDR RGB, direct
      const v2 = vals[off + 2]!;
      const v3 = vals[off + 3]!;
      const v4 = vals[off + 4]!;
      const v5 = vals[off + 5]!;
      if (v1 + v3 + v5 >= v0 + v2 + v4) {
        setE0(v0, v2, v4, 255);
        setE1(v1, v3, v5, 255);
      } else {
        setE0((v1 + v5) >> 1, (v3 + v5) >> 1, v5, 255);
        setE1((v0 + v4) >> 1, (v2 + v4) >> 1, v4, 255);
      }
      return 6;
    }
    case 9: {
      // LDR RGB, base+offset
      let a0 = v0;
      let a1 = v1;
      let a2 = vals[off + 2]!;
      let a3 = vals[off + 3]!;
      let a4 = vals[off + 4]!;
      let a5 = vals[off + 5]!;
      a0 = (a0 >>> 1) | (a1 & 0x80);
      a1 = (a1 >>> 1) & 0x3f;
      if (a1 & 0x20) a1 -= 0x40;
      a2 = (a2 >>> 1) | (a3 & 0x80);
      a3 = (a3 >>> 1) & 0x3f;
      if (a3 & 0x20) a3 -= 0x40;
      a4 = (a4 >>> 1) | (a5 & 0x80);
      a5 = (a5 >>> 1) & 0x3f;
      if (a5 & 0x20) a5 -= 0x40;
      if (a1 + a3 + a5 >= 0) {
        setE0(a0, a2, a4, 255);
        setE1(a0 + a1, a2 + a3, a4 + a5, 255);
      } else {
        setE0(
          (a0 + a1 + a4 + a5) >> 1,
          (a2 + a3 + a4 + a5) >> 1,
          a4 + a5,
          255,
        );
        setE1((a0 + a4) >> 1, (a2 + a4) >> 1, a4, 255);
      }
      return 6;
    }
    case 10: {
      // LDR RGB, base+scale + two A
      const v2 = vals[off + 2]!;
      const v3 = vals[off + 3]!;
      const v4 = vals[off + 4]!;
      const v5 = vals[off + 5]!;
      setE0((v0 * v3) >>> 8, (v1 * v3) >>> 8, (v2 * v3) >>> 8, v4);
      setE1(v0, v1, v2, v5);
      return 6;
    }
    case 12: {
      // LDR RGBA, direct
      const v2 = vals[off + 2]!;
      const v3 = vals[off + 3]!;
      const v4 = vals[off + 4]!;
      const v5 = vals[off + 5]!;
      const v6 = vals[off + 6]!;
      const v7 = vals[off + 7]!;
      if (v1 + v3 + v5 >= v0 + v2 + v4) {
        setE0(v0, v2, v4, v6);
        setE1(v1, v3, v5, v7);
      } else {
        setE0((v1 + v5) >> 1, (v3 + v5) >> 1, v5, v7);
        setE1((v0 + v4) >> 1, (v2 + v4) >> 1, v4, v6);
      }
      return 8;
    }
    case 13: {
      // LDR RGBA, base+offset
      let a0 = v0;
      let a1 = v1;
      let a2 = vals[off + 2]!;
      let a3 = vals[off + 3]!;
      let a4 = vals[off + 4]!;
      let a5 = vals[off + 5]!;
      let a6 = vals[off + 6]!;
      let a7 = vals[off + 7]!;
      a0 = (a0 >>> 1) | (a1 & 0x80);
      a1 = (a1 >>> 1) & 0x3f;
      if (a1 & 0x20) a1 -= 0x40;
      a2 = (a2 >>> 1) | (a3 & 0x80);
      a3 = (a3 >>> 1) & 0x3f;
      if (a3 & 0x20) a3 -= 0x40;
      a4 = (a4 >>> 1) | (a5 & 0x80);
      a5 = (a5 >>> 1) & 0x3f;
      if (a5 & 0x20) a5 -= 0x40;
      a6 = (a6 >>> 1) | (a7 & 0x80);
      a7 = (a7 >>> 1) & 0x3f;
      if (a7 & 0x20) a7 -= 0x40;
      if (a1 + a3 + a5 >= 0) {
        setE0(a0, a2, a4, a6);
        setE1(a0 + a1, a2 + a3, a4 + a5, a6 + a7);
      } else {
        setE0(
          (a0 + a1 + a4 + a5) >> 1,
          (a2 + a3 + a4 + a5) >> 1,
          a4 + a5,
          a6 + a7,
        );
        setE1((a0 + a4) >> 1, (a2 + a4) >> 1, a4, a6);
      }
      return 8;
    }
    default: {
      // HDR modes (2, 3, 7, 11, 14, 15) are not valid in LDR profile; output magenta error color.
      setE0(255, 0, 255, 255);
      setE1(255, 0, 255, 255);
      return 2 * ((cem >>> 2) + 1);
    }
  }
}

// Scratch buffers reused per block decode call (single-threaded JS main thread).
const scratchWeightsRaw = new Uint8Array(64);
const scratchWeights = new Uint8Array(64);
const scratchColorsRaw = new Uint8Array(24);
const scratchColors = new Uint8Array(24);
const scratchE0 = new Uint8Array(16);
const scratchE1 = new Uint8Array(16);
const scratchCem = new Uint8Array(4);

function fillBlockSolid(
  out: Uint8Array,
  width: number,
  height: number,
  bx: number,
  by: number,
  blockW: number,
  blockH: number,
  r: number,
  g: number,
  b: number,
  a: number,
): void {
  const x0 = bx * blockW;
  const y0 = by * blockH;
  const maxY = Math.min(blockH, height - y0);
  const maxX = Math.min(blockW, width - x0);
  for (let ty = 0; ty < maxY; ty += 1) {
    let dst = ((y0 + ty) * width + x0) * 4;
    for (let tx = 0; tx < maxX; tx += 1, dst += 4) {
      out[dst] = r;
      out[dst + 1] = g;
      out[dst + 2] = b;
      out[dst + 3] = a;
    }
  }
}

function decodeAstcBlock2D(
  src: Uint8Array,
  blockOff: number,
  out: Uint8Array,
  width: number,
  height: number,
  bx: number,
  by: number,
  blockW: number,
  blockH: number,
  isSrgb: boolean,
): void {
  if (blockOff + 16 > src.byteLength) {
    fillBlockSolid(out, width, height, bx, by, blockW, blockH, 0, 0, 0, 0);
    return;
  }

  const w0 =
    (src[blockOff]! |
      (src[blockOff + 1]! << 8) |
      (src[blockOff + 2]! << 16) |
      (src[blockOff + 3]! << 24)) >>>
    0;
  const w1 =
    (src[blockOff + 4]! |
      (src[blockOff + 5]! << 8) |
      (src[blockOff + 6]! << 16) |
      (src[blockOff + 7]! << 24)) >>>
    0;
  const w2 =
    (src[blockOff + 8]! |
      (src[blockOff + 9]! << 8) |
      (src[blockOff + 10]! << 16) |
      (src[blockOff + 11]! << 24)) >>>
    0;
  const w3 =
    (src[blockOff + 12]! |
      (src[blockOff + 13]! << 8) |
      (src[blockOff + 14]! << 16) |
      (src[blockOff + 15]! << 24)) >>>
    0;

  // Void-extent block: bits[0..8] == 0x1FC.
  if ((w0 & 0x1ff) === 0x1fc) {
    // Bit 9 must be 0 (2D void-extent) and bits[10..11] must be 3.
    if ((w0 & 0x200) !== 0 || (w0 & 0xc00) !== 0xc00) {
      fillBlockSolid(out, width, height, bx, by, blockW, blockH, 255, 0, 255, 255);
      return;
    }
    const minS = readBitsLE(w0, w1, w2, w3, 12, 13);
    const maxS = readBitsLE(w0, w1, w2, w3, 25, 13);
    const minT = readBitsLE(w0, w1, w2, w3, 38, 13);
    const maxT = readBitsLE(w0, w1, w2, w3, 51, 13);
    const allOnes = minS === 0x1fff && maxS === 0x1fff && minT === 0x1fff && maxT === 0x1fff;
    if (!allOnes && (minS >= maxS || minT >= maxT)) {
      fillBlockSolid(out, width, height, bx, by, blockW, blockH, 255, 0, 255, 255);
      return;
    }
    const r = (w2 >>> 8) & 0xff;
    const g = (w2 >>> 24) & 0xff;
    const b = (w3 >>> 8) & 0xff;
    const a = (w3 >>> 24) & 0xff;
    fillBlockSolid(out, width, height, bx, by, blockW, blockH, r, g, b, a);
    return;
  }

  // Decode block mode (bits 0..10).
  const mode = w0 & 0x7ff;
  if ((mode & 0x0f) === 0) {
    fillBlockSolid(out, width, height, bx, by, blockW, blockH, 255, 0, 255, 255);
    return;
  }

  let dualPlane = (mode >>> 10) & 1;
  let highPrecision = (mode >>> 9) & 1;
  let gridW = 0;
  let gridH = 0;
  let R = 0;

  if ((mode & 3) !== 0) {
    R = ((mode & 3) << 1) | ((mode >>> 4) & 1);
    const a = (mode >>> 5) & 3;
    const b = (mode >>> 7) & 3;
    const c = (mode >>> 2) & 3;
    if (c === 0) {
      gridW = b + 4;
      gridH = a + 2;
    } else if (c === 1) {
      gridW = b + 8;
      gridH = a + 2;
    } else if (c === 2) {
      gridW = a + 2;
      gridH = b + 8;
    } else if ((b & 2) === 0) {
      gridW = a + 2;
      gridH = (b & 1) + 6;
    } else {
      gridW = (b & 1) + 2;
      gridH = a + 2;
    }
  } else {
    R = (((mode >>> 2) & 3) << 1) | ((mode >>> 4) & 1);
    const layout = (mode >>> 7) & 3;
    if (layout === 0) {
      gridW = 12;
      gridH = ((mode >>> 5) & 3) + 2;
    } else if (layout === 1) {
      gridW = ((mode >>> 5) & 3) + 2;
      gridH = 12;
    } else if (layout === 2) {
      gridW = ((mode >>> 5) & 3) + 6;
      gridH = ((mode >>> 9) & 3) + 6;
      dualPlane = 0;
      highPrecision = 0;
    } else if ((mode & 0x40) === 0) {
      gridW = 6;
      gridH = 10;
    } else {
      gridW = 10;
      gridH = 6;
    }
  }

  if (R < 2 || gridW > blockW || gridH > blockH) {
    fillBlockSolid(out, width, height, bx, by, blockW, blockH, 255, 0, 255, 255);
    return;
  }

  const weightRange = (highPrecision ? 6 : 0) + (R - 2);
  const numWeights = gridW * gridH * (dualPlane ? 2 : 1);
  if (numWeights > 64) {
    fillBlockSolid(out, width, height, bx, by, blockW, blockH, 255, 0, 255, 255);
    return;
  }
  const weightBits = biseBitCount(numWeights, weightRange);
  if (weightBits < 24 || weightBits > 96) {
    fillBlockSolid(out, width, height, bx, by, blockW, blockH, 255, 0, 255, 255);
    return;
  }

  // Decode partitions and CEMs.
  const numPartitions = ((w0 >>> 11) & 3) + 1;
  if (dualPlane && numPartitions === 4) {
    fillBlockSolid(out, width, height, bx, by, blockW, blockH, 255, 0, 255, 255);
    return;
  }

  let partitionSeed = 0;
  let configBits = 17;
  let extraCemBits = 0;
  let numColorVals = 0;

  if (numPartitions === 1) {
    const cem0 = (w0 >>> 13) & 0xf;
    scratchCem[0] = cem0;
    numColorVals = 2 * ((cem0 >>> 2) + 1);
    configBits = 17;
  } else {
    partitionSeed = (w0 >>> 13) & 0x3ff;
    const cemPacked = (w0 >>> 23) & 0x3f;
    configBits = 29;
    if ((cemPacked & 3) === 0) {
      const sharedCem = cemPacked >>> 2;
      for (let p = 0; p < numPartitions; p += 1) {
        scratchCem[p] = sharedCem;
      }
      numColorVals = numPartitions * 2 * ((sharedCem >>> 2) + 1);
    } else {
      const baseClass = (cemPacked & 3) - 1;
      extraCemBits = 3 * numPartitions - 4;
      const extraStart = 128 - weightBits - extraCemBits;
      const extraWord = readBitsLE(w0, w1, w2, w3, extraStart, extraCemBits);
      const cemWord = (cemPacked >>> 2) | (extraWord << 4);
      for (let p = 0; p < numPartitions; p += 1) {
        const cls = baseClass + ((cemWord >>> p) & 1);
        const m = (cemWord >>> (numPartitions + p * 2)) & 3;
        const cem = (cls << 2) | m;
        scratchCem[p] = cem;
        numColorVals += 2 * (cls + 1);
      }
    }
  }

  if (numColorVals > 18) {
    fillBlockSolid(out, width, height, bx, by, blockW, blockH, 255, 0, 255, 255);
    return;
  }

  const ccsBits = dualPlane ? 2 : 0;
  const availColorBits = 128 - weightBits - configBits - extraCemBits - ccsBits;
  if (availColorBits < 13) {
    fillBlockSolid(out, width, height, bx, by, blockW, blockH, 255, 0, 255, 255);
    return;
  }

  // Pick largest BISE range (index 4..20) whose encoded color bits fit in availColorBits.
  let colorRange = -1;
  for (let r = BISE_RANGES.length - 1; r >= 4; r -= 1) {
    if (biseBitCount(numColorVals, r) <= availColorBits) {
      colorRange = r;
      break;
    }
  }
  if (colorRange < 0) {
    fillBlockSolid(out, width, height, bx, by, blockW, blockH, 255, 0, 255, 255);
    return;
  }

  const ccs = dualPlane
    ? readBitsLE(w0, w1, w2, w3, 128 - weightBits - extraCemBits - 2, 2)
    : -1;

  // Decode and unquantize color endpoint integers.
  decodeBiseSequence(w0, w1, w2, w3, configBits, numColorVals, colorRange, scratchColorsRaw);
  const colorLut = COLOR_UNQUANT[colorRange]!;
  for (let i = 0; i < numColorVals; i += 1) {
    scratchColors[i] = colorLut[scratchColorsRaw[i]!]!;
  }

  let colorOff = 0;
  for (let p = 0; p < numPartitions; p += 1) {
    colorOff += decodeEndpoints(scratchCem[p]!, scratchColors, colorOff, scratchE0, scratchE1, p);
  }

  // Decode and unquantize weights from the bit-reversed top of the 128-bit block.
  const rw0 = reverseBits32(w3);
  const rw1 = reverseBits32(w2);
  const rw2 = reverseBits32(w1);
  const rw3 = reverseBits32(w0);
  decodeBiseSequence(rw0, rw1, rw2, rw3, 0, numWeights, weightRange, scratchWeightsRaw);
  const weightLut = WEIGHT_UNQUANT[weightRange]!;
  for (let i = 0; i < numWeights; i += 1) {
    scratchWeights[i] = weightLut[scratchWeightsRaw[i]!]!;
  }

  // Infill weight grid & interpolate texel RGBA values.
  const x0 = bx * blockW;
  const y0 = by * blockH;
  const maxY = Math.min(blockH, height - y0);
  const maxX = Math.min(blockW, width - x0);
  const smallBlock = blockW * blockH < 31;
  const ds = Math.floor((1024 + (blockW >>> 1)) / (blockW - 1));
  const dt = Math.floor((1024 + (blockH >>> 1)) / (blockH - 1));
  const planeStride = dualPlane ? 2 : 1;
  const needInfill = gridW !== blockW || gridH !== blockH;

  for (let ty = 0; ty < maxY; ty += 1) {
    const gt = needInfill ? ((dt * ty * (gridH - 1) + 32) >>> 6) : ty << 4;
    const jt = gt >>> 4;
    const ft = gt & 15;
    let dst = ((y0 + ty) * width + x0) * 4;

    for (let tx = 0; tx < maxX; tx += 1, dst += 4) {
      let wPlane0: number;
      let wPlane1 = 0;
      if (!needInfill) {
        const idx = (ty * gridW + tx) * planeStride;
        wPlane0 = scratchWeights[idx]!;
        if (dualPlane) {
          wPlane1 = scratchWeights[idx + 1]!;
        }
      } else {
        const gs = (ds * tx * (gridW - 1) + 32) >>> 6;
        const js = gs >>> 4;
        const fs = gs & 15;
        const w11 = (fs * ft + 8) >>> 4;
        const w10 = ft - w11;
        const w01 = fs - w11;
        const w00 = 16 - fs - ft + w11;
        const v0 = jt * gridW + js;
        const v1 = js + 1 < gridW ? v0 + 1 : v0;
        const v2 = jt + 1 < gridH ? v0 + gridW : v0;
        const v3 = jt + 1 < gridH ? (js + 1 < gridW ? v0 + gridW + 1 : v0 + gridW) : v1;
        if (!dualPlane) {
          wPlane0 =
            (scratchWeights[v0]! * w00 +
              scratchWeights[v1]! * w01 +
              scratchWeights[v2]! * w10 +
              scratchWeights[v3]! * w11 +
              8) >>>
            4;
        } else {
          const i0 = v0 * 2;
          const i1 = v1 * 2;
          const i2 = v2 * 2;
          const i3 = v3 * 2;
          wPlane0 =
            (scratchWeights[i0]! * w00 +
              scratchWeights[i1]! * w01 +
              scratchWeights[i2]! * w10 +
              scratchWeights[i3]! * w11 +
              8) >>>
            4;
          wPlane1 =
            (scratchWeights[i0 + 1]! * w00 +
              scratchWeights[i1 + 1]! * w01 +
              scratchWeights[i2 + 1]! * w10 +
              scratchWeights[i3 + 1]! * w11 +
              8) >>>
            4;
        }
      }

      const part =
        numPartitions === 1
          ? 0
          : selectPartition2D(partitionSeed, tx, ty, numPartitions, smallBlock);
      const po = part * 4;

      for (let ch = 0; ch < 4; ch += 1) {
        const w = ch === ccs ? wPlane1 : wPlane0;
        const e0Byte = scratchE0[po + ch]!;
        const e1Byte = scratchE1[po + ch]!;
        const c0 = isSrgb && ch < 3 ? (e0Byte << 8) | 0x80 : (e0Byte << 8) | e0Byte;
        const c1 = isSrgb && ch < 3 ? (e1Byte << 8) | 0x80 : (e1Byte << 8) | e1Byte;
        const c = (c0 * (64 - w) + c1 * w + 32) >>> 6;
        out[dst + ch] = c >>> 8;
      }
    }
  }
}

export function decodeAstcToRgba8(
  src: Uint8Array,
  width: number,
  height: number,
  blockWidth: number,
  blockHeight: number,
  isSrgb = false,
  swizzle: NvnSwizzleQuad | null = null,
  srcBytesPerRow = 0,
): Uint8Array {
  const w = Math.max(1, width);
  const h = Math.max(1, height);
  const bw = Math.max(4, blockWidth);
  const bh = Math.max(4, blockHeight);
  const blocksX = Math.ceil(w / bw);
  const blocksY = Math.ceil(h / bh);
  const rowStride = srcBytesPerRow >= blocksX * 16 ? srcBytesPerRow : blocksX * 16;

  let out: Uint8Array = new Uint8Array(w * h * 4);
  for (let by = 0; by < blocksY; by += 1) {
    const rowOff = by * rowStride;
    for (let bx = 0; bx < blocksX; bx += 1) {
      decodeAstcBlock2D(src, rowOff + bx * 16, out, w, h, bx, by, bw, bh, isSrgb);
    }
  }

  if (swizzle) {
    out = expandUnormToSwizzledRgba8(out, w, h, w * 4, 4, false, swizzle);
  }
  return out;
}
