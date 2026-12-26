import assert from 'node:assert/strict';
import test from 'node:test';
import { bcStorageFor, bcStorageTextureFormat, packSwizzle } from '../src/gpu/bc_storage.ts';
import { GpuFormat } from '../src/gpu/gpu_cmd_types.ts';

test('BC textures keep one byte per texel on GPUs with ASTC', () => {
  const color = bcStorageFor(GpuFormat.BC1RgbaSrgb, null, true);
  assert.deepEqual(color, { kind: 'astc', format: 1 });
  assert.equal(bcStorageTextureFormat(color, true), 'astc-4x4-unorm-srgb');
  assert.equal(bcStorageTextureFormat(color, false), 'astc-4x4-unorm');
  assert.equal(bcStorageFor(GpuFormat.BC1RgbaSrgb, null, false), null);
});

test('normal maps are unpacked without ASTC', () => {
  const normal = bcStorageFor(GpuFormat.BC5RGSnorm, null, false);
  assert.equal(bcStorageTextureFormat(normal, false), 'rg8snorm');
  assert.equal(bcStorageFor(GpuFormat.BC5RGUnorm, [2, 3, 1, 1], true), null);
});

test('a swizzled BC4 texture stays compressed', () => {
  assert.deepEqual(bcStorageFor(GpuFormat.BC4RUnorm, [2, 2, 2, 1], true), { kind: 'astc', format: 4 });
  assert.equal(packSwizzle([2, 2, 2, 1]), 2 | (2 << 3) | (2 << 6) | (1 << 9));
});
