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
