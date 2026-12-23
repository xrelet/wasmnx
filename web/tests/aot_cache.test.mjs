import assert from 'node:assert/strict';
import test from 'node:test';

import { AotCache, aotModuleId } from '../src/runtime/aot_cache.ts';
import { CODE_REGION_BASE, nextModuleBase } from '../src/runtime/memory_layout.ts';

const BUILD_ID = 'ab12'.repeat(16);

test('has finds a program under the id it was stored with', async () => {
  const cache = new AotCache();
  await cache.put(aotModuleId(BUILD_ID, '0x8000000'), new Uint8Array([1, 2, 3]), 'main', 'v1', '{}');

  assert.equal(await cache.has(aotModuleId(BUILD_ID, '0x8000000'), 'v1'), true);
  assert.equal(await cache.has(aotModuleId(BUILD_ID, '0x8000000'), 'v2'), false);
  assert.equal(await cache.has(aotModuleId(BUILD_ID, '0x9000000'), 'v1'), false);
  assert.equal(await cache.has(BUILD_ID, 'v1'), false);
});

test('aotModuleId tells load addresses and parts of a program apart', () => {
  assert.equal(aotModuleId('ab', '0x8000000'), 'ab8000000');
  assert.equal(aotModuleId('ab', '0x800A000', 1, 3), 'ab800a000s1of3');
});

test('nextModuleBase leaves one page free after the last segment', () => {
  const header = {
    text: { memoryOffset: 0, decompressedSize: 0x1234 },
    ro: { memoryOffset: 0x2000, decompressedSize: 0x800 },
    data: { memoryOffset: 0x3000, decompressedSize: 0x10 },
    bssSize: 0x2000,
  };
  assert.equal(nextModuleBase(CODE_REGION_BASE, header), CODE_REGION_BASE + 0x7000n);
  assert.equal(nextModuleBase(CODE_REGION_BASE, { ...header, bssSize: 0xff0 }), CODE_REGION_BASE + 0x5000n);
});
