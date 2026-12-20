// Tegra X1 block-linear GOB deswizzling and 16-bit packed pixel conversion.

const GOB_WIDTH_BYTES = 64;
const GOB_HEIGHT_ROWS = 8;
const GOB_SIZE_BYTES = GOB_WIDTH_BYTES * GOB_HEIGHT_ROWS;

export function deswizzleTegraBlockLinear(
  src: Uint8Array,
  widthBlocks: number,
  heightBlocks: number,
  bytesPerBlock: number,
  gobHeightLog2: number,
): Uint8Array {
  const rowBytes = widthBlocks * bytesPerBlock;
  const out = new Uint8Array(rowBytes * heightBlocks);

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
  mode: 'rgb565' | 'rgba4' | 'rgb5a1',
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
    } else if (mode === 'rgba4') {
      const r4 = (v >> 12) & 0xf;
      const g4 = (v >> 8) & 0xf;
      const b4 = (v >> 4) & 0xf;
      const a4 = v & 0xf;
      out[d] = (r4 << 4) | r4;
      out[d + 1] = (g4 << 4) | g4;
      out[d + 2] = (b4 << 4) | b4;
      out[d + 3] = (a4 << 4) | a4;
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
