import { GpuFormat } from './gpu_cmd_types.ts';
import type { BcStorage } from './gpu_executor.ts';
import type { NvnSwizzleQuad } from './tegra_swizzle.ts';

const ASTC_SOURCES: Partial<Record<GpuFormat, 1 | 2 | 3 | 4 | 7>> = {
  [GpuFormat.BC1RgbaUnorm]: 1,
  [GpuFormat.BC1RgbaSrgb]: 1,
  [GpuFormat.BC2RgbaUnorm]: 2,
  [GpuFormat.BC2RgbaSrgb]: 2,
  [GpuFormat.BC3RgbaUnorm]: 3,
  [GpuFormat.BC3RgbaSrgb]: 3,
  [GpuFormat.BC4RUnorm]: 4,
  [GpuFormat.BC7RgbaUnorm]: 7,
  [GpuFormat.BC7RgbaSrgb]: 7,
};

/** How to store a BC texture on a GPU without BC support, or null if it can't be converted. */
export function bcStorageFor(
  format: GpuFormat,
  swizzle: NvnSwizzleQuad | null,
  supportsAstc: boolean,
): BcStorage | null {
  // Two independent channels don't fit into an ASTC block well enough for normal maps
  if (format === GpuFormat.BC5RGSnorm) return { kind: 'unpacked', channels: 2, signed: true };
  if (format === GpuFormat.BC4RSnorm) return { kind: 'unpacked', channels: 1, signed: true };
  if (format === GpuFormat.BC5RGUnorm && !swizzle) return { kind: 'unpacked', channels: 2, signed: false };
  if (format === GpuFormat.BC4RUnorm && !swizzle) return { kind: 'unpacked', channels: 1, signed: false };
  const source = ASTC_SOURCES[format];
  return source !== undefined && supportsAstc ? { kind: 'astc', format: source } : null;
}

export function bcStorageTextureFormat(storage: BcStorage, srgb: boolean): GPUTextureFormat {
  if (storage.kind === 'rgba8') return srgb ? 'rgba8unorm-srgb' : 'rgba8unorm';
  if (storage.kind === 'astc') return srgb ? 'astc-4x4-unorm-srgb' : 'astc-4x4-unorm';
  if (storage.channels === 2) return storage.signed ? 'rg8snorm' : 'rg8unorm';
  return storage.signed ? 'r8snorm' : 'r8unorm';
}

/** Four 3-bit component selectors, red first. */
export function packSwizzle(swizzle: NvnSwizzleQuad): number {
  return swizzle[0] | (swizzle[1] << 3) | (swizzle[2] << 6) | (swizzle[3] << 9);
}
