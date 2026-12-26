// Tegra X1 block-linear GOB deswizzling and 16-bit packed pixel conversion.

const GOB_WIDTH_BYTES = 64;
const GOB_HEIGHT_ROWS = 8;
const GOB_SIZE_BYTES = GOB_WIDTH_BYTES * GOB_HEIGHT_ROWS;

/** Writes to `target` if it has room, which spares a large allocation per texture. */
export function deswizzleTegraBlockLinear(
  src: Uint8Array,
  widthBlocks: number,
  heightBlocks: number,
  bytesPerBlock: number,
  gobHeightLog2: number,
  target?: Uint8Array,
): Uint8Array {
  const rowBytes = widthBlocks * bytesPerBlock;
  const outBytes = rowBytes * heightBlocks;
  const reused = target !== undefined && target.byteLength >= outBytes;
  const out = reused ? target.subarray(0, outBytes) : new Uint8Array(outBytes);
  if (reused) out.fill(0);

  const clampedGobLog2 = Math.min(Math.max(gobHeightLog2, 0), 5);
  let blockHeightGobs = 1 << clampedGobLog2;
  while (blockHeightGobs > 1 && (blockHeightGobs >> 1) * GOB_HEIGHT_ROWS >= heightBlocks) {
    blockHeightGobs >>= 1;
  }

  const gobsX = Math.ceil(rowBytes / GOB_WIDTH_BYTES);
  const blockHeightRows = blockHeightGobs * GOB_HEIGHT_ROWS;
  const blockSizeBytes = blockHeightGobs * GOB_SIZE_BYTES;
  const rowOfBlocksBytes = gobsX * blockSizeBytes;

  for (let y = 0; y < heightBlocks; y += 1) {
    const blockY = Math.floor(y / blockHeightRows);
    const inBlockY = y % blockHeightRows;
    const gobY = inBlockY >> 3;
    const yInGob = y & 7;
    const rowDstOffset = y * rowBytes;

    for (let x = 0; x < widthBlocks; x += 1) {
      const byteX = x * bytesPerBlock;
      const gobX = byteX >> 6;
      const xInGob = byteX & 63;

      const intraGob =
        ((xInGob & 0x3f) >> 5) * 256 +
        ((yInGob & 7) >> 1) * 64 +
        ((xInGob & 0x1f) >> 4) * 32 +
        (yInGob & 1) * 16 +
        (xInGob & 0x0f);

      const srcOffset =
        blockY * rowOfBlocksBytes + gobX * blockSizeBytes + gobY * GOB_SIZE_BYTES + intraGob;
      const dstOffset = rowDstOffset + byteX;

      if (srcOffset + bytesPerBlock <= src.byteLength) {
        for (let b = 0; b < bytesPerBlock; b += 1) {
          out[dstOffset + b] = src[srcOffset + b]!;
        }
      }
    }
  }

  return out;
}

export function swizzleTegraBlockLinear(
  linear: Uint8Array,
  widthBlocks: number,
  heightBlocks: number,
  bytesPerBlock: number,
  gobHeightLog2: number,
  srcRowStride = widthBlocks * bytesPerBlock,
): Uint8Array {
  const rowBytes = widthBlocks * bytesPerBlock;
  const clampedGobLog2 = Math.min(Math.max(gobHeightLog2, 0), 5);
  let blockHeightGobs = 1 << clampedGobLog2;
  while (blockHeightGobs > 1 && (blockHeightGobs >> 1) * GOB_HEIGHT_ROWS >= heightBlocks) {
    blockHeightGobs >>= 1;
  }

  const gobsX = Math.ceil(rowBytes / GOB_WIDTH_BYTES);
  const blockHeightRows = blockHeightGobs * GOB_HEIGHT_ROWS;
  const blocksY = Math.ceil(heightBlocks / blockHeightRows);
  const blockSizeBytes = blockHeightGobs * GOB_SIZE_BYTES;
  const rowOfBlocksBytes = gobsX * blockSizeBytes;
  const out = new Uint8Array(blocksY * rowOfBlocksBytes);

  for (let y = 0; y < heightBlocks; y += 1) {
    const blockY = Math.floor(y / blockHeightRows);
    const inBlockY = y % blockHeightRows;
    const gobY = inBlockY >> 3;
    const yInGob = y & 7;
    const rowSrcOffset = y * srcRowStride;

    for (let x = 0; x < widthBlocks; x += 1) {
      const byteX = x * bytesPerBlock;
      const gobX = byteX >> 6;
      const xInGob = byteX & 63;

      const intraGob =
        ((xInGob & 0x3f) >> 5) * 256 +
        ((yInGob & 7) >> 1) * 64 +
        ((xInGob & 0x1f) >> 4) * 32 +
        (yInGob & 1) * 16 +
        (xInGob & 0x0f);

      const dstOffset =
        blockY * rowOfBlocksBytes + gobX * blockSizeBytes + gobY * GOB_SIZE_BYTES + intraGob;
      const srcOffset = rowSrcOffset + byteX;

      if (srcOffset + bytesPerBlock <= linear.byteLength && dstOffset + bytesPerBlock <= out.byteLength) {
        for (let b = 0; b < bytesPerBlock; b += 1) {
          out[dstOffset + b] = linear[srcOffset + b]!;
        }
      }
    }
  }

  return out;
}

export function convert16BitToRgba8(
  src: Uint8Array,
  pixelCount: number,
  mode: 'rgb565' | 'bgr565' | 'rgba4' | 'abgr4' | 'rgb5a1' | 'bgr5a1' | 'a1bgr5',
): Uint8Array {
  const out = new Uint8Array(pixelCount * 4);
  const view = new DataView(src.buffer, src.byteOffset, src.byteLength);

  for (let i = 0; i < pixelCount; i += 1) {
    const byteOff = i * 2;
    if (byteOff + 2 > src.byteLength) {
      break;
    }
    const v = view.getUint16(byteOff, true);
    const d = i * 4;
    if (mode === 'rgb565') {
      const r5 = (v >> 11) & 0x1f;
      const g6 = (v >> 5) & 0x3f;
      const b5 = v & 0x1f;
      out[d] = (r5 << 3) | (r5 >> 2);
      out[d + 1] = (g6 << 2) | (g6 >> 4);
      out[d + 2] = (b5 << 3) | (b5 >> 2);
      out[d + 3] = 255;
    } else if (mode === 'bgr565') {
      const b5 = (v >> 11) & 0x1f;
      const g6 = (v >> 5) & 0x3f;
      const r5 = v & 0x1f;
      out[d] = (r5 << 3) | (r5 >> 2);
      out[d + 1] = (g6 << 2) | (g6 >> 4);
      out[d + 2] = (b5 << 3) | (b5 >> 2);
      out[d + 3] = 255;
    } else if (mode === 'rgba4') {
      const r4 = (v >> 12) & 0xf;
      const g4 = (v >> 8) & 0xf;
      const b4 = (v >> 4) & 0xf;
      const a4 = v & 0xf;
      out[d] = (r4 << 4) | r4;
      out[d + 1] = (g4 << 4) | g4;
      out[d + 2] = (b4 << 4) | b4;
      out[d + 3] = (a4 << 4) | a4;
    } else if (mode === 'abgr4') {
      const a4 = (v >> 12) & 0xf;
      const b4 = (v >> 8) & 0xf;
      const g4 = (v >> 4) & 0xf;
      const r4 = v & 0xf;
      out[d] = (r4 << 4) | r4;
      out[d + 1] = (g4 << 4) | g4;
      out[d + 2] = (b4 << 4) | b4;
      out[d + 3] = (a4 << 4) | a4;
    } else if (mode === 'bgr5a1') {
      // NVN BGR5A1 (LSB->MSB: B5 G5 R5 A1 = VK_FORMAT_A1R5G5B5_UNORM_PACK16)
      const a1 = (v >> 15) & 1;
      const r5 = (v >> 10) & 0x1f;
      const g5 = (v >> 5) & 0x1f;
      const b5 = v & 0x1f;
      out[d] = (r5 << 3) | (r5 >> 2);
      out[d + 1] = (g5 << 3) | (g5 >> 2);
      out[d + 2] = (b5 << 3) | (b5 >> 2);
      out[d + 3] = a1 ? 255 : 0;
    } else if (mode === 'a1bgr5') {
      // NVN RGB5A1 (LSB->MSB: R5 G5 B5 A1 = VK_FORMAT_A1B5G5R5_UNORM_PACK16)
      const a1 = (v >> 15) & 1;
      const b5 = (v >> 10) & 0x1f;
      const g5 = (v >> 5) & 0x1f;
      const r5 = v & 0x1f;
      out[d] = (r5 << 3) | (r5 >> 2);
      out[d + 1] = (g5 << 3) | (g5 >> 2);
      out[d + 2] = (b5 << 3) | (b5 >> 2);
      out[d + 3] = a1 ? 255 : 0;
    } else {
      const r5 = (v >> 11) & 0x1f;
      const g5 = (v >> 6) & 0x1f;
      const b5 = (v >> 1) & 0x1f;
      const a1 = v & 1;
      out[d] = (r5 << 3) | (r5 >> 2);
      out[d + 1] = (g5 << 3) | (g5 >> 2);
      out[d + 2] = (b5 << 3) | (b5 >> 2);
      out[d + 3] = a1 ? 255 : 0;
    }
  }

  return out;
}

// Bit-exact unpack of packed 32-bit R11G11B10_UFLOAT (e5m6/e5m6/e5m5) to 64-bit RGBA16F (e5m10).
export function convertRg11b10FloatToRgba16Float(src: Uint8Array, pixelCount: number): Uint8Array {
  const out = new Uint8Array(pixelCount * 8);
  const srcView = new DataView(src.buffer, src.byteOffset, src.byteLength);
  const dstView = new DataView(out.buffer, out.byteOffset, out.byteLength);

  for (let i = 0; i < pixelCount; i += 1) {
    const byteOff = i * 4;
    if (byteOff + 4 > src.byteLength) {
      break;
    }
    const packed = srcView.getUint32(byteOff, true);
    const r16 = (packed & 0x7ff) << 4;
    const g16 = ((packed >>> 11) & 0x7ff) << 4;
    const b16 = ((packed >>> 22) & 0x3ff) << 5;
    const d = i * 8;
    dstView.setUint16(d, r16, true);
    dstView.setUint16(d + 2, g16, true);
    dstView.setUint16(d + 4, b16, true);
    dstView.setUint16(d + 6, 0x3c00, true);
  }

  return out;
}

const f32Scratch = new Float32Array(1);
const u32Scratch = new Uint32Array(f32Scratch.buffer);

export function float32ToFloat16Bits(val: number): number {
  f32Scratch[0] = val;
  const x = u32Scratch[0]!;
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x007fffff;
  if (((x >>> 23) & 0xff) === 0xff) {
    // Inf or NaN
    return sign | 0x7c00 | (mant !== 0 ? Math.max(1, mant >>> 13) : 0);
  }
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x00800000) >>> (1 - exp);
    return sign | ((mant + 0x00001000) >>> 13);
  }
  if (exp >= 31) {
    return sign | 0x7c00;
  }
  return sign | (exp << 10) | ((mant + 0x00001000) >>> 13);
}

export type FloatSwizzleSourceKind =
  | 'r16f'
  | 'rg16f'
  | 'rgba16f'
  | 'r16unorm'
  | 'rg16unorm'
  | 'r32f'
  | 'rg32f';

function pickSwizzleHalf(code: number, r: number, g: number, b: number, a: number): number {
  switch (code) {
    case 0:
      return 0x0000;
    case 1:
      return 0x3c00;
    case 2:
      return r;
    case 3:
      return g;
    case 4:
      return b;
    case 5:
      return a;
    default:
      return 0x0000;
  }
}

export function expandFloatToSwizzledRgba16f(
  src: Uint8Array,
  width: number,
  height: number,
  bytesPerRow: number,
  kind: FloatSwizzleSourceKind,
  swizzle: NvnSwizzleQuad,
): Uint8Array {
  const out = new Uint8Array(width * height * 8);
  const srcView = new DataView(src.buffer, src.byteOffset, src.byteLength);
  const dstView = new DataView(out.buffer, out.byteOffset, out.byteLength);
  const [sr, sg, sb, sa] = swizzle;
  const srcBpp =
    kind === 'r16f' || kind === 'r16unorm'
      ? 2
      : kind === 'rg16f' || kind === 'rg16unorm' || kind === 'r32f'
        ? 4
        : 8;

  for (let y = 0; y < height; y += 1) {
    const rowOff = y * bytesPerRow;
    let d = y * width * 8;
    for (let x = 0; x < width; x += 1, d += 8) {
      const s = rowOff + x * srcBpp;
      let r = 0x0000;
      let g = 0x0000;
      let b = 0x0000;
      let a = 0x3c00;
      if (s + srcBpp <= src.byteLength) {
        if (kind === 'r16f') {
          r = srcView.getUint16(s, true);
        } else if (kind === 'rg16f') {
          r = srcView.getUint16(s, true);
          g = srcView.getUint16(s + 2, true);
        } else if (kind === 'rgba16f') {
          r = srcView.getUint16(s, true);
          g = srcView.getUint16(s + 2, true);
          b = srcView.getUint16(s + 4, true);
          a = srcView.getUint16(s + 6, true);
        } else if (kind === 'r16unorm') {
          r = float32ToFloat16Bits(srcView.getUint16(s, true) / 65535);
        } else if (kind === 'rg16unorm') {
          r = float32ToFloat16Bits(srcView.getUint16(s, true) / 65535);
          g = float32ToFloat16Bits(srcView.getUint16(s + 2, true) / 65535);
        } else if (kind === 'r32f') {
          r = float32ToFloat16Bits(srcView.getFloat32(s, true));
        } else {
          r = float32ToFloat16Bits(srcView.getFloat32(s, true));
          g = float32ToFloat16Bits(srcView.getFloat32(s + 4, true));
        }
      }
      dstView.setUint16(d, pickSwizzleHalf(sr, r, g, b, a), true);
      dstView.setUint16(d + 2, pickSwizzleHalf(sg, r, g, b, a), true);
      dstView.setUint16(d + 4, pickSwizzleHalf(sb, r, g, b, a), true);
      dstView.setUint16(d + 6, pickSwizzleHalf(sa, r, g, b, a), true);
    }
  }
  return out;
}

export type NvnSwizzleQuad = readonly [number, number, number, number];

// Unpack NVN texture swizzle packed into GpuCmdCreateTexture.flags:
// bit 31 = has non-identity swizzle; bits 16..18=R, 19..21=G, 22..24=B, 25..27=A
// Values: 0=Zero, 1=One, 2=R, 3=G, 4=B, 5=A.
export function unpackNvnSwizzle(flags: number): NvnSwizzleQuad | null {
  if (((flags >>> 31) & 1) === 0) {
    return null;
  }
  const r = (flags >>> 16) & 7;
  const g = (flags >>> 19) & 7;
  const b = (flags >>> 22) & 7;
  const a = (flags >>> 25) & 7;
  if (r === 2 && g === 3 && b === 4 && a === 5) {
    return null;
  }
  return [r, g, b, a];
}

function pickSwizzleByte(code: number, r: number, g: number, b: number, a: number): number {
  switch (code) {
    case 0:
      return 0;
    case 1:
      return 255;
    case 2:
      return r;
    case 3:
      return g;
    case 4:
      return b;
    case 5:
      return a;
    default:
      return 0;
  }
}

export function decodeBc4ToRgba8(
  src: Uint8Array,
  width: number,
  height: number,
  swizzle: NvnSwizzleQuad | null,
): Uint8Array {
  const out = new Uint8Array(width * height * 4);
  const blocksX = Math.ceil(width / 4);
  const blocksY = Math.ceil(height / 4);
  const pal = new Uint8Array(8);
  const sr = swizzle ? swizzle[0] : 2;
  const sg = swizzle ? swizzle[1] : 3;
  const sb = swizzle ? swizzle[2] : 4;
  const sa = swizzle ? swizzle[3] : 5;

  for (let by = 0; by < blocksY; by += 1) {
    for (let bx = 0; bx < blocksX; bx += 1) {
      const off = (by * blocksX + bx) * 8;
      if (off + 8 > src.byteLength) {
        continue;
      }
      const r0 = src[off]!;
      const r1 = src[off + 1]!;
      pal[0] = r0;
      pal[1] = r1;
      if (r0 > r1) {
        pal[2] = Math.round((6 * r0 + 1 * r1) / 7);
        pal[3] = Math.round((5 * r0 + 2 * r1) / 7);
        pal[4] = Math.round((4 * r0 + 3 * r1) / 7);
        pal[5] = Math.round((3 * r0 + 4 * r1) / 7);
        pal[6] = Math.round((2 * r0 + 5 * r1) / 7);
        pal[7] = Math.round((1 * r0 + 6 * r1) / 7);
      } else {
        pal[2] = Math.round((4 * r0 + 1 * r1) / 5);
        pal[3] = Math.round((3 * r0 + 2 * r1) / 5);
        pal[4] = Math.round((2 * r0 + 3 * r1) / 5);
        pal[5] = Math.round((1 * r0 + 4 * r1) / 5);
        pal[6] = 0;
        pal[7] = 255;
      }
      const bitsLo =
        src[off + 2]! | (src[off + 3]! << 8) | (src[off + 4]! << 16);
      const bitsHi =
        src[off + 5]! | (src[off + 6]! << 8) | (src[off + 7]! << 16);

      for (let py = 0; py < 4; py += 1) {
        const y = by * 4 + py;
        if (y >= height) break;
        for (let px = 0; px < 4; px += 1) {
          const x = bx * 4 + px;
          if (x >= width) break;
          const idx = py * 4 + px;
          const sel =
            idx < 8
              ? (bitsLo >>> (idx * 3)) & 7
              : (bitsHi >>> ((idx - 8) * 3)) & 7;
          const rv = pal[sel]!;
          const d = (y * width + x) * 4;
          out[d] = pickSwizzleByte(sr, rv, 0, 0, 255);
          out[d + 1] = pickSwizzleByte(sg, rv, 0, 0, 255);
          out[d + 2] = pickSwizzleByte(sb, rv, 0, 0, 255);
          out[d + 3] = pickSwizzleByte(sa, rv, 0, 0, 255);
        }
      }
    }
  }
  return out;
}

function decodeBc4ChannelPalette(r0: number, r1: number, pal: Uint8Array): void {
  pal[0] = r0;
  pal[1] = r1;
  if (r0 > r1) {
    pal[2] = Math.round((6 * r0 + 1 * r1) / 7);
    pal[3] = Math.round((5 * r0 + 2 * r1) / 7);
    pal[4] = Math.round((4 * r0 + 3 * r1) / 7);
    pal[5] = Math.round((3 * r0 + 4 * r1) / 7);
    pal[6] = Math.round((2 * r0 + 5 * r1) / 7);
    pal[7] = Math.round((1 * r0 + 6 * r1) / 7);
  } else {
    pal[2] = Math.round((4 * r0 + 1 * r1) / 5);
    pal[3] = Math.round((3 * r0 + 2 * r1) / 5);
    pal[4] = Math.round((2 * r0 + 3 * r1) / 5);
    pal[5] = Math.round((1 * r0 + 4 * r1) / 5);
    pal[6] = 0;
    pal[7] = 255;
  }
}

export function decodeBc5ToRgba8(
  src: Uint8Array,
  width: number,
  height: number,
  swizzle: NvnSwizzleQuad | null,
): Uint8Array {
  const out = new Uint8Array(width * height * 4);
  const blocksX = Math.ceil(width / 4);
  const blocksY = Math.ceil(height / 4);
  const palR = new Uint8Array(8);
  const palG = new Uint8Array(8);
  const sr = swizzle ? swizzle[0] : 2;
  const sg = swizzle ? swizzle[1] : 3;
  const sb = swizzle ? swizzle[2] : 4;
  const sa = swizzle ? swizzle[3] : 5;

  for (let by = 0; by < blocksY; by += 1) {
    for (let bx = 0; bx < blocksX; bx += 1) {
      const off = (by * blocksX + bx) * 16;
      if (off + 16 > src.byteLength) {
        continue;
      }
      decodeBc4ChannelPalette(src[off]!, src[off + 1]!, palR);
      const rLo = src[off + 2]! | (src[off + 3]! << 8) | (src[off + 4]! << 16);
      const rHi = src[off + 5]! | (src[off + 6]! << 8) | (src[off + 7]! << 16);

      decodeBc4ChannelPalette(src[off + 8]!, src[off + 9]!, palG);
      const gLo = src[off + 10]! | (src[off + 11]! << 8) | (src[off + 12]! << 16);
      const gHi = src[off + 13]! | (src[off + 14]! << 8) | (src[off + 15]! << 16);

      for (let py = 0; py < 4; py += 1) {
        const y = by * 4 + py;
        if (y >= height) break;
        for (let px = 0; px < 4; px += 1) {
          const x = bx * 4 + px;
          if (x >= width) break;
          const idx = py * 4 + px;
          const rSel = idx < 8 ? (rLo >>> (idx * 3)) & 7 : (rHi >>> ((idx - 8) * 3)) & 7;
          const gSel = idx < 8 ? (gLo >>> (idx * 3)) & 7 : (gHi >>> ((idx - 8) * 3)) & 7;
          const rv = palR[rSel]!;
          const gv = palG[gSel]!;
          const d = (y * width + x) * 4;
          out[d] = pickSwizzleByte(sr, rv, gv, 0, 255);
          out[d + 1] = pickSwizzleByte(sg, rv, gv, 0, 255);
          out[d + 2] = pickSwizzleByte(sb, rv, gv, 0, 255);
          out[d + 3] = pickSwizzleByte(sa, rv, gv, 0, 255);
        }
      }
    }
  }
  return out;
}

export function expandUnormToSwizzledRgba8(
  src: Uint8Array,
  width: number,
  height: number,
  bytesPerRow: number,
  channels: 1 | 2 | 4,
  isBgra: boolean,
  swizzle: NvnSwizzleQuad,
): Uint8Array {
  const out = new Uint8Array(width * height * 4);
  const [sr, sg, sb, sa] = swizzle;
  const srcLen = src.byteLength;
  const rowSpan = width * channels;

  // Fast path for 4-channel RGBA/BGRA swizzles (e.g. RGBX/BGRX framebuffer uploads every frame)
  if (channels === 4) {
    // Common case: R/G/B pass-through (or B/G/R swap) with constant opaque alpha (sa === 1) or alpha pass-through (sa === 5)
    const fastRgbaOpaque = !isBgra && sr === 2 && sg === 3 && sb === 4 && (sa === 1 || sa === 5);
    const fastBgraOpaque = isBgra && sr === 2 && sg === 3 && sb === 4 && (sa === 1 || sa === 5);
    if (fastRgbaOpaque || fastBgraOpaque) {
      const forceAlpha = sa === 1;
      for (let y = 0; y < height; y += 1) {
        const rowOff = y * bytesPerRow;
        if (rowOff + rowSpan > srcLen) break;
        let s = rowOff;
        let d = y * width * 4;
        const dEnd = d + width * 4;
        if (fastRgbaOpaque) {
          if (forceAlpha) {
            for (; d < dEnd; d += 4, s += 4) {
              out[d] = src[s]!;
              out[d + 1] = src[s + 1]!;
              out[d + 2] = src[s + 2]!;
              out[d + 3] = 255;
            }
          } else {
            out.set(src.subarray(rowOff, rowOff + width * 4), d);
          }
        } else {
          if (forceAlpha) {
            for (; d < dEnd; d += 4, s += 4) {
              out[d] = src[s + 2]!;
              out[d + 1] = src[s + 1]!;
              out[d + 2] = src[s]!;
              out[d + 3] = 255;
            }
          } else {
            for (; d < dEnd; d += 4, s += 4) {
              out[d] = src[s + 2]!;
              out[d + 1] = src[s + 1]!;
              out[d + 2] = src[s]!;
              out[d + 3] = src[s + 3]!;
            }
          }
        }
      }
      return out;
    }

    // General 4-channel swizzle with pre-mapped channel indices (-1 = 0, -2 = 255, 0..3 = src offset)
    const mapIdx = (sel: number): number => {
      if (sel === 0) return -1;
      if (sel === 1) return -2;
      if (isBgra) {
        if (sel === 2) return 2;
        if (sel === 3) return 1;
        if (sel === 4) return 0;
        return 3;
      }
      return sel - 2;
    };
    const ir = mapIdx(sr);
    const ig = mapIdx(sg);
    const ib = mapIdx(sb);
    const ia = mapIdx(sa);
    for (let y = 0; y < height; y += 1) {
      const rowOff = y * bytesPerRow;
      if (rowOff + rowSpan > srcLen) break;
      let s = rowOff;
      let d = y * width * 4;
      const dEnd = d + width * 4;
      for (; d < dEnd; d += 4, s += 4) {
        out[d] = ir >= 0 ? src[s + ir]! : ir === -2 ? 255 : 0;
        out[d + 1] = ig >= 0 ? src[s + ig]! : ig === -2 ? 255 : 0;
        out[d + 2] = ib >= 0 ? src[s + ib]! : ib === -2 ? 255 : 0;
        out[d + 3] = ia >= 0 ? src[s + ia]! : ia === -2 ? 255 : 0;
      }
    }
    return out;
  }

  for (let y = 0; y < height; y += 1) {
    const rowOff = y * bytesPerRow;
    for (let x = 0; x < width; x += 1) {
      const s = rowOff + x * channels;
      let r = 0;
      let g = 0;
      const b = 0;
      const a = 255;
      if (s + channels <= srcLen) {
        if (channels === 1) {
          r = src[s]!;
        } else {
          r = src[s]!;
          g = src[s + 1]!;
        }
      }
      const d = (y * width + x) * 4;
      out[d] = pickSwizzleByte(sr, r, g, b, a);
      out[d + 1] = pickSwizzleByte(sg, r, g, b, a);
      out[d + 2] = pickSwizzleByte(sb, r, g, b, a);
      out[d + 3] = pickSwizzleByte(sa, r, g, b, a);
    }
  }
  return out;
}

const SNORM8_TO_F16_LUT = (() => {
  const lut = new Uint16Array(256);
  for (let i = 0; i < 256; i += 1) {
    const s = i >= 128 ? i - 256 : i;
    const f = Math.max(-1.0, s / 127.0);
    lut[i] = float32ToFloat16Bits(f);
  }
  return lut;
})();

/** Returns tightly packed rows. Texels missing from `src` are 0. */
export function convertFloat32ToFloat16(
  src: Uint8Array,
  width: number,
  height: number,
  bytesPerRow: number,
  channels: 1 | 2 | 4,
): Uint8Array {
  const perRow = width * channels;
  const out = new Uint16Array(perRow * height);
  const view = new DataView(src.buffer, src.byteOffset, src.byteLength);
  for (let y = 0; y < height; y += 1) {
    const rowStart = y * bytesPerRow;
    const available = Math.min(perRow, Math.floor((src.byteLength - rowStart) / 4));
    for (let i = 0; i < available; i += 1) {
      out[y * perRow + i] = float32ToFloat16Bits(view.getFloat32(rowStart + i * 4, true));
    }
  }
  return new Uint8Array(out.buffer);
}

export function convertSnorm8ToFloat16(
  src: Uint8Array,
  width: number,
  height: number,
  bytesPerRow: number,
  channels: 1 | 2 | 4,
  swizzle: NvnSwizzleQuad | null = null,
): Uint8Array {
  const outChannels = swizzle ? 4 : channels;
  const out = new Uint8Array(width * height * outChannels * 2);
  const dstView = new DataView(out.buffer, out.byteOffset, out.byteLength);
  const srcLen = src.byteLength;
  if (!swizzle) {
    for (let y = 0; y < height; y += 1) {
      const rowOff = y * bytesPerRow;
      let d = y * width * channels * 2;
      for (let x = 0; x < width; x += 1) {
        const s = rowOff + x * channels;
        for (let c = 0; c < channels; c += 1) {
          const half = s + c < srcLen ? SNORM8_TO_F16_LUT[src[s + c]!]! : 0x0000;
          dstView.setUint16(d, half, true);
          d += 2;
        }
      }
    }
    return out;
  }
  const [sr, sg, sb, sa] = swizzle;
  for (let y = 0; y < height; y += 1) {
    const rowOff = y * bytesPerRow;
    let d = y * width * 8;
    for (let x = 0; x < width; x += 1, d += 8) {
      const s = rowOff + x * channels;
      const r = s < srcLen ? SNORM8_TO_F16_LUT[src[s]!]! : 0x0000;
      const g = channels >= 2 && s + 1 < srcLen ? SNORM8_TO_F16_LUT[src[s + 1]!]! : 0x0000;
      const b = channels === 4 && s + 2 < srcLen ? SNORM8_TO_F16_LUT[src[s + 2]!]! : 0x0000;
      const a = channels === 4 && s + 3 < srcLen ? SNORM8_TO_F16_LUT[src[s + 3]!]! : 0x3c00;
      dstView.setUint16(d, pickSwizzleHalf(sr, r, g, b, a), true);
      dstView.setUint16(d + 2, pickSwizzleHalf(sg, r, g, b, a), true);
      dstView.setUint16(d + 4, pickSwizzleHalf(sb, r, g, b, a), true);
      dstView.setUint16(d + 6, pickSwizzleHalf(sa, r, g, b, a), true);
    }
  }
  return out;
}
