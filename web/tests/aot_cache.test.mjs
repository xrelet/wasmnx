import assert from 'node:assert/strict';
import test from 'node:test';

import { AotCache, aotModuleId } from '../src/runtime/aot_cache.ts';

const BUILD_ID = 'ab12'.repeat(16);

test('AotCache finds a program only under the id and version it was stored with', async () => {
  const cache = new AotCache();
  const id = aotModuleId(BUILD_ID, '0x8000000');
  await cache.put(id, new Uint8Array([1, 2, 3]), 'main', 'v1', '{}');

  assert.deepEqual([...(await cache.get(id, 'v1')).wasmBytes], [1, 2, 3]);
  assert.equal(await cache.get(id, 'v2'), null);
  assert.equal(await cache.get(aotModuleId(BUILD_ID, '0x9000000'), 'v1'), null);
});

test('aotModuleId tells load addresses and parts of a program apart', () => {
  assert.equal(aotModuleId('ab', '0x8000000'), 'ab8000000');
  assert.equal(aotModuleId('ab', '0x800A000', 1, 3), 'ab800a000s1of3');
});
