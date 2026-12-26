import assert from 'node:assert/strict';
import test from 'node:test';

import { PipelineCache } from '../src/gpu/pipeline_cache.ts';
import { concatBytes, packChunk, splitChunks, unpackChunk } from '../src/runtime/shader_cache.ts';

const recipe = (vertexWgsl, fragmentWgsl, cullMode = 'none') => ({
  vertexWgsl,
  fragmentWgsl,
  buffers: [{ arrayStride: 16, stepMode: 'vertex', attributes: [] }],
  targets: [null, { format: 'rgba8unorm', writeMask: 15 }],
  primitive: { topology: 'triangle-list', cullMode, frontFace: 'ccw' },
  depthStencil: undefined,
});

function fakeDevice() {
  const compiled = [];
  let modules = 0;
  return {
    compiled,
    get modules() {
      return modules;
    },
    createShaderModule({ code }) {
      modules += 1;
      return { code };
    },
    async createRenderPipelineAsync(desc) {
      if (desc.vertex.module.code === 'bad') throw new Error('unsupported');
      compiled.push(desc);
      return { desc };
    },
  };
}

test('pipelines of one run are compiled ahead in the next', async () => {
  const first = new PipelineCache();
  for (const r of [recipe('v1\n|', 'f1'), recipe('v1\n|', null), recipe('bad', 'f1')]) {
    first.record(first.key(r));
  }
  const early = first.takePending();
  assert.equal(first.takePending(), '');
  first.record(first.key(recipe('v2', 'f1', 'back')));
  first.record(first.key(recipe('v2', 'f1', 'back')));

  const next = new PipelineCache();
  next.load(early + first.takePending());
  assert.equal(next.size, 4);
  const device = fakeDevice();
  assert.equal(await next.warm(device), 3);
  assert.equal(device.modules, 4);

  const hit = next.take(next.key(recipe('v2', 'f1', 'back')));
  assert.equal(hit.desc.vertex.module.code, 'v2');
  assert.equal(hit.desc.fragment.module.code, 'f1');
  assert.deepEqual(hit.desc.fragment.targets, recipe('', '').targets);
  assert.equal(next.take(next.key(recipe('v1\n|', null))).desc.fragment, undefined);
  assert.equal(next.take(next.key(recipe('bad', 'f1'))), null);
  assert.equal(next.take(next.key(recipe('v2', 'f1', 'front'))), null);
});

test('a pipeline the game already asked for is not compiled ahead', async () => {
  const cache = new PipelineCache();
  cache.load('s"v"\ns"f"\n');
  const key = cache.key(recipe('v', 'f'));
  cache.load(`p${key}\n`);
  assert.equal(cache.take(key), null);
  assert.equal(await cache.warm(fakeDevice()), 0);
});

test('shader cache chunks survive packing and reject damage', async () => {
  const parts = [new Uint8Array([1, 2, 3]), new Uint8Array(70000).fill(9)];
  const file = concatBytes(await Promise.all(parts.map(packChunk)));
  assert.deepEqual(await Promise.all(splitChunks(file).map(unpackChunk)), parts);
  assert.throws(() => splitChunks(file.subarray(0, file.byteLength - 1)));
});
