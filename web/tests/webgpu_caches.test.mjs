import assert from 'node:assert/strict';
import test from 'node:test';

import {
  GpuCmdOp,
  GpuCmdStreamBuilder,
  GpuFormat,
  GpuShaderStage,
  GpuTextureTarget,
  GpuTopology,
} from '../src/gpu/gpu_cmd_types.ts';
import { VertexRepackCache } from '../src/gpu/vertex_repack_cache.ts';
import { WebGpuExecutor } from '../src/gpu/webgpu_executor.ts';

globalThis.GPUBufferUsage ??= {
  MAP_READ: 0x1, MAP_WRITE: 0x2, COPY_SRC: 0x4, COPY_DST: 0x8, INDEX: 0x10,
  VERTEX: 0x20, UNIFORM: 0x40, STORAGE: 0x80, INDIRECT: 0x100, QUERY_RESOLVE: 0x200,
};
globalThis.GPUTextureUsage ??= {
  COPY_SRC: 0x1, COPY_DST: 0x2, TEXTURE_BINDING: 0x4, STORAGE_BINDING: 0x8, RENDER_ATTACHMENT: 0x10,
};
globalThis.GPUShaderStage ??= { VERTEX: 0x1, FRAGMENT: 0x2, COMPUTE: 0x4 };
globalThis.GPUColorWrite ??= { RED: 0x1, GREEN: 0x2, BLUE: 0x4, ALPHA: 0x8, ALL: 0xf };
globalThis.GPUMapMode ??= { READ: 0x1, WRITE: 0x2 };

const VS = `
  @vertex
  fn main(@location(0) pos: vec4<f32>) -> @builtin(position) vec4<f32> { return pos; }
`;
const FS = `
  @group(0) @binding(3) var<uniform> cb: array<vec4<u32>, 4096>;
  @group(1) @binding(0) var tex0: texture_2d<f32>;
  @group(1) @binding(1) var samp0: sampler;
  @fragment
  fn main() -> @location(0) vec4<f32> { return textureSample(tex0, samp0, vec2<f32>(f32(cb[0].x))); }
`;

function createHarness() {
  const counts = { dispatch: 0, renderPass: 0, sampler: 0, bindGroup: 0, stagingCopy: 0, failNextSubmit: false };
  const draws = [];
  const destroyed = new Set();
  const makePass = () => {
    const vertexBuffers = [];
    const bindGroups = [];
    return {
      setPipeline() {},
      setBindGroup(i, group) { bindGroups[i] = group; },
      setVertexBuffer(i, buffer, offset) { vertexBuffers[i] = { buffer, offset }; },
      setIndexBuffer() {},
      setViewport() {},
      setScissorRect() {},
      setBlendConstant() {},
      setStencilReference() {},
      draw() { draws.push({ vertex: vertexBuffers[0], bindGroups: bindGroups.slice() }); },
      drawIndexed() {},
      dispatchWorkgroups() { counts.dispatch += 1; },
      end() {},
    };
  };
  const makePipeline = () => ({ getBindGroupLayout: (group) => ({ group }) });
  const device = {
    limits: {},
    features: new Set(['texture-compression-bc']),
    lost: new Promise(() => {}),
    addEventListener() {},
    removeEventListener() {},
    createBuffer: (desc) => {
      const buffer = {
        ...desc,
        getMappedRange: () => new ArrayBuffer(desc.size),
        unmap() {},
        destroy() { destroyed.add(buffer); },
      };
      return buffer;
    },
    createTexture: (desc) => ({
      ...desc,
      width: desc.size.width,
      height: desc.size.height,
      createView: (view) => ({ label: desc.label, ...view }),
      destroy() {},
    }),
    createSampler: (desc) => {
      counts.sampler += 1;
      return { ...desc };
    },
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createPipelineLayout: () => ({}),
    createBindGroupLayout: () => ({}),
    createBindGroup: (desc) => {
      counts.bindGroup += 1;
      return desc;
    },
    createRenderPipeline: makePipeline,
    createComputePipeline: makePipeline,
    createCommandEncoder: () => ({
      beginRenderPass() { counts.renderPass += 1; return makePass(); },
      beginComputePass: makePass,
      copyBufferToBuffer(src, srcOffset, dst) {
        if (dst.label === 'wasmnx-uniform-staging') counts.stagingCopy += 1;
      },
      copyTextureToTexture() {},
      copyBufferToTexture() {},
      finish: () => ({}),
    }),
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {
        if (!counts.failNextSubmit) return;
        counts.failNextSubmit = false;
        throw new Error('submit failed');
      },
      onSubmittedWorkDone: () => Promise.resolve(),
    },
  };
  const context = {
    configure() {},
    unconfigure() {},
    getCurrentTexture: () => device.createTexture({ size: { width: 64, height: 64 } }),
  };
  const executor = new WebGpuExecutor();
  executor.initializeWithDevice(device, context, 'bgra8unorm');
  const ram = new Uint8Array(1 << 20);
  const run = (build) => {
    const builder = new GpuCmdStreamBuilder(16384, true);
    build(builder);
    const stream = builder.finish();
    executor.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);
  };
  return { counts, draws, destroyed, executor, run };
}

/** One triangle whose vertices start at an odd offset, so every draw needs converted vertices. */
function setupScene(run) {
  run((b) =>
    b
      .createBufferPool(1, 0n, 4096n, 0)
      .createBufferPool(2, 4096n, 4096n, 0)
      .uploadBufferData(1, 0n, 4096n, 0n)
      .uploadBufferData(2, 0n, 4096n, 4096n)
      .createTexture({
        texId: 1, poolId: 2, poolOffset: 0n, width: 64, height: 64,
        format: GpuFormat.RGBA8Unorm, target: GpuTextureTarget.Tex2D,
      })
      .createTexture({
        texId: 2, poolId: 2, poolOffset: 0n, width: 64, height: 64,
        format: GpuFormat.RGBA8Unorm, target: GpuTextureTarget.Tex2D,
      })
      .createSampler({ samplerId: 1 })
      .createShaderModule(1, GpuShaderStage.Vertex, VS)
      .createShaderModule(2, GpuShaderStage.Fragment, FS)
      .setRenderTargets([1], 0, 64, 64)
      .setViewport(0, 0, 64, 64, 0, 1)
      .setVertexFormat(
        [{ location: 0, stream: 0, offset: 0, format: GpuFormat.RGBA32Float }],
        [{ stride: 16, divisor: 0 }],
      )
      .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 0, 1, 258n, 48n)
      .bindBuffer(GpuCmdOp.BindUniformBuffer, GpuShaderStage.Fragment, 3, 2, 3840n, 64n)
      .bindTextureSampler(GpuShaderStage.Fragment, 0, 2, 1)
      .bindTextureSampler(GpuShaderStage.Fragment, 1, 2, 1)
      .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleList }),
  );
}

const draw = (b) => b.drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1);

test('converted vertices are reused until something writes their source', () => {
  const { counts, draws, executor, run } = createHarness();
  setupScene(run);
  const conversionsFor = (build) => {
    const before = counts.dispatch;
    run(build);
    return counts.dispatch - before;
  };

  // The second sighting fills a buffer of its own; later draws read it.
  assert.equal(conversionsFor((b) => { draw(b); draw(b); draw(b); draw(b); }), 2);
  assert.equal(conversionsFor(draw), 0);
  assert.equal(draws.at(-1).vertex.buffer.label, 'wasmnx-vb-repack');

  assert.equal(conversionsFor((b) => draw(b.uploadBufferData(1, 1024n, 256n, 0n))), 0, 'unrelated bytes');
  assert.equal(conversionsFor((b) => draw(b.uploadBufferData(1, 300n, 4n, 0n))), 1, 'upload into the source');
  assert.equal(conversionsFor(draw), 0);
  assert.equal(
    conversionsFor((b) => draw(b.copyBufferToBuffer(2, 0n, 1, 256n, 64n))), 1, 'copy into the source',
  );
  assert.equal(
    conversionsFor((b) => draw(b.copyBufferToBuffer(1, 256n, 2, 0n, 64n))), 0, 'copy out of the source',
  );
  assert.equal(
    conversionsFor((b) => draw(b.bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 0, 1, 514n, 48n))), 1, 'rebinding',
  );
  executor.destroy();
});

test('converted vertices do not outlive their pool, a failed submit, or the title', () => {
  const { counts, destroyed, draws, executor, run } = createHarness();
  setupScene(run);
  run((b) => { draw(b); draw(b); draw(b); });
  const old = draws.at(-1).vertex.buffer;
  assert.equal(old.label, 'wasmnx-vb-repack');

  let before = counts.dispatch;
  run((b) => draw(b.createBufferPool(1, 0n, 4096n, 0).uploadBufferData(1, 0n, 4096n, 0n)));
  assert.equal(counts.dispatch - before, 1, 'a recreated pool id must not hit the old entry');
  assert.ok(destroyed.has(old));

  run((b) => { draw(b); draw(b); });
  before = counts.dispatch;
  counts.failNextSubmit = true;
  assert.throws(() => run((b) => { draw(b.uploadBufferData(1, 300n, 4n, 0n)); b.present(1, 0, 0, 64, 64, 1, 0); }));
  run(draw);
  assert.equal(counts.dispatch - before, 2, 'conversions lost with the submit are redone');

  executor.resetGuestResources();
  setupScene(run);
  before = counts.dispatch;
  run(draw);
  assert.equal(counts.dispatch - before, 1);
  executor.destroy();
});

test('samplers with equal state share bind groups, changed state does not', () => {
  const { counts, draws, executor, run } = createHarness();
  setupScene(run);
  run((b) => { draw(b); draw(b); });
  const samplerOf = (d) => d.bindGroups[1].entries.find((e) => e.binding === 1).resource;
  const first = samplerOf(draws.at(-1));
  const created = { ...counts };

  run((b) => draw(b.destroySampler(1).createSampler({ samplerId: 1 })
    .bindTextureSampler(GpuShaderStage.Fragment, 1, 2, 1)));
  assert.equal(counts.sampler, created.sampler);
  assert.equal(counts.bindGroup, created.bindGroup);
  assert.equal(samplerOf(draws.at(-1)), first);

  run((b) => draw(b.createSampler({ samplerId: 1, minFilter: 0 })));
  assert.equal(samplerOf(draws.at(-1)).minFilter, 'nearest');
  executor.destroy();
});

test('a 64 KiB uniform block near the end of a pool binds without a staging copy', () => {
  const { counts, draws, executor, run } = createHarness();
  setupScene(run);
  run(draw);
  const { resource } = draws.at(-1).bindGroups[0].entries.find((e) => e.binding === 3);
  assert.equal(counts.stagingCopy, 0);
  assert.equal(resource.offset, 3840);
  assert.equal(resource.size, 65536);
  assert.ok(resource.buffer.size >= resource.offset + resource.size);
  executor.destroy();
});

test('VertexRepackCache evicts least recently used buffers within its byte budget', () => {
  const retired = [];
  const cache = new VertexRepackCache((buffer) => retired.push(buffer), 100, 8);
  const fill = (key, bytes, poolUid) => {
    const sources = [{ poolUid, start: 0, end: 16 }];
    cache.prepare(key, bytes, sources, () => key);
    return cache.prepare(key, bytes, sources, () => key);
  };
  assert.equal(fill('a', 40, 1), 'a');
  assert.equal(fill('b', 40, 2), 'b');
  assert.equal(cache.lookup('a'), 'a');
  assert.equal(fill('c', 40, 2), 'c');
  assert.deepEqual(retired, ['b']);
  assert.equal(cache.byteSize, 80);

  cache.invalidateRange(1, 16, 32);
  assert.equal(cache.lookup('a'), 'a');
  cache.invalidateRange(1, 15, 16);
  assert.equal(cache.lookup('a'), null);
  cache.dropPool(2);
  assert.equal(cache.lookup('c'), null);
  cache.clear();
  assert.deepEqual(retired, ['b', 'c', 'a']);
  assert.equal(cache.byteSize, 0);
  assert.equal(fill('huge', 101, 1), null);
});
