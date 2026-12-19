// Run the emitted modules in Chrome's WebGPU implementation. The browser has
// a temporary profile, a blank local page and a private DevTools pipe.
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

async function exercise(sources) {
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const modules = {};
  device.pushErrorScope('validation');
  for (const [name, code] of Object.entries(sources)) {
    const module = device.createShaderModule({ code, label: name });
    const { messages } = await module.getCompilationInfo();
    const errors = messages.filter(m => m.type === 'error');
    if (errors.length) throw new Error(name + ' ' + errors.map(x => x.message).join('\n'));
    modules[name] = module;
  }

  function upload(values, usage) {
    const buffer = device.createBuffer({ size: values.byteLength, usage: usage | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buffer, 0, values);
    return buffer;
  }

  async function read(encoder, copy, Type) {
    const dst = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    copy(dst);
    device.queue.submit([encoder.finish()]);
    await dst.mapAsync(GPUMapMode.READ);
    const data = new Type(dst.getMappedRange().slice(0));
    dst.unmap();
    return data;
  }

  async function dispatch(name, expected, groups = 1) {
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto', compute: { module: modules[name], entryPoint: 'main' },
    });
    const initial = new Uint32Array(64);
    if (name === 'sparse') initial[0] = 0x1234fedc;
    const storage = upload(initial, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const descriptors = new Uint32Array(256);
    const entries = [{ binding: name === 'sparse' ? 23 : 16, resource: { buffer: storage } }];
    if (name === 'local') {
      descriptors[0x310 / 4] = 0x12340108; // Eight bytes past the aligned storage binding.
      const uniform = new Uint32Array(16384);
      for (let i = 0; i < 32; ++i) uniform[4 + i] = ((0x8100 + i) << 16) | 0x1234;
      entries.push({ binding: 1, resource: { buffer: upload(uniform, GPUBufferUsage.UNIFORM) } });
    }
    entries.push({ binding: 0, resource: { buffer: upload(descriptors, GPUBufferUsage.UNIFORM) } });
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(groups);
    pass.end();
    const data = await read(encoder, dst => encoder.copyBufferToBuffer(storage, 0, dst, 0, 256), Uint32Array);
    // Each lane gets a distinct ticket. Allocation order is unspecified.
    if (name === 'shared_atomic') data.subarray(0, 32).sort();
    if (!expected.every((value, i) => data[i] === value)) {
      throw new Error(name + ' unexpected storage values ' + data);
    }
  }

  const range = n => Array.from({ length: n }, (_, i) => i);
  await dispatch('compute', range(64), 2);
  await dispatch('loop', range(32).map(i => i * (i - 1) / 2));
  await dispatch('local', [0, 0, ...range(32).map(i => 0xffff8100 + i)]);
  await dispatch('shared', range(32).map(i => i ^ 1));
  await dispatch('atomic', [32]);
  await dispatch('shared_atomic', range(32));
  await dispatch('warp', range(48).map(i => ((i % 32) ^ 1) + 15));
  await dispatch('sparse', [0xfffefedc]);

  const pipeline = await device.createRenderPipelineAsync({
    layout: 'auto',
    vertex: {
      module: modules.vertex,
      entryPoint: 'main',
      buffers: [{ arrayStride: 32, attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x4' },
        { shaderLocation: 1, offset: 16, format: 'float32x4' },
      ] }],
    },
    fragment: { module: modules.fragment, entryPoint: 'main', targets: [{ format: 'rgba8unorm' }] },
  });
  function texel(rgba) {
    const texture = device.createTexture({
      size: [1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
    });
    device.queue.writeTexture({ texture }, new Uint8Array(rgba), {}, [1, 1]);
    return texture.createView();
  }
  const scale = upload(new Float32Array([0, 0, 0, 0, 2, 0, 0, 0]), GPUBufferUsage.UNIFORM);
  const buffers = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 3, resource: { buffer: scale } }],
  });
  const textures = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(1),
    entries: [
      { binding: 0, resource: texel([255, 128, 64, 255]) }, { binding: 1, resource: device.createSampler() },
      { binding: 2, resource: texel([32, 255, 255, 255]) }, { binding: 3, resource: device.createSampler() },
    ],
  });
  const target = device.createTexture({
    size: [1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginRenderPass({ colorAttachments: [{
    view: target.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0],
  }] });
  pass.setPipeline(pipeline);
  pass.setVertexBuffer(0, upload(new Float32Array([
    -0.5, -1, 0, 1, 0, 0, 0, 0,
     1.5, -1, 0, 1, 1, 0, 0, 0,
    -0.5,  3, 0, 1, 0, 1, 0, 0,
  ]), GPUBufferUsage.VERTEX));
  pass.setBindGroup(0, buffers);
  pass.setBindGroup(1, textures);
  pass.draw(3);
  pass.end();
  const pixel = await read(encoder, dst => encoder.copyTextureToBuffer(
    { texture: target }, { buffer: dst, bytesPerRow: 256 }, [1, 1]), Uint8Array);
  const error = await device.popErrorScope();
  if (error) throw new Error(error.message);
  if (pixel.slice(0, 4).join() !== '32,128,64,255') throw new Error('Wrong pixel ' + pixel.slice(0, 4));
  return 'WebGPU passed on ' + adapter.info.architecture;
}

const sources = Object.fromEntries(readdirSync('.').filter(name => name.endsWith('.wgsl'))
  .map(name => [name.slice(0, -5), readFileSync(name, 'utf8')]));
const profile = mkdtempSync(join(tmpdir(), 'shader-wgsl-'));
const page = join(profile, 'blank.html');
writeFileSync(page, '<!doctype html><meta charset="utf-8"><title>WGSL</title>');
const browser = spawn(process.argv[2], [
  '--headless', '--no-first-run', '--no-default-browser-check', '--disable-background-networking',
  '--disable-sync', '--disable-extensions', '--enable-unsafe-webgpu', '--use-angle=swiftshader',
  '--enable-unsafe-swiftshader', '--remote-debugging-pipe', '--user-data-dir=' + profile, 'about:blank',
], { stdio: ['ignore', 'ignore', 'inherit', 'pipe', 'pipe'] });
const closed = once(browser, 'exit');
const timer = setTimeout(() => browser.kill(), 30000);
try {
  // DevTools pipe frames are NUL-delimited JSON. Issue one command at a time.
  const reader = browser.stdio[4].setEncoding('utf8')[Symbol.asyncIterator]();
  let buffer = '';
  let id = 0;
  async function send(method, params, sessionId) {
    browser.stdio[3].write(JSON.stringify({ id: ++id, method, params, sessionId }) + '\0');
    for (;;) {
      const end = buffer.indexOf('\0');
      if (end < 0) {
        const { done, value } = await reader.next();
        if (done) throw new Error('Chrome closed during ' + method);
        buffer += value;
        continue;
      }
      const response = JSON.parse(buffer.slice(0, end));
      buffer = buffer.slice(end + 1);
      if (response.id !== id) continue;
      if (response.error) throw new Error(response.error.message);
      return response.result;
    }
  }
  const url = pathToFileURL(page).href;
  const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
  await send('Page.navigate', { url }, sessionId);
  for (;;) {
    const { result } = await send('Runtime.evaluate', { expression: 'location.href' }, sessionId);
    if (result.value === url) break;
  }
  const reply = await send('Runtime.evaluate', {
    expression: '(' + exercise.toString() + ')(' + JSON.stringify(sources) + ')',
    awaitPromise: true, returnByValue: true,
  }, sessionId);
  if (reply.exceptionDetails) throw new Error(reply.exceptionDetails.exception?.description);
  console.log(reply.result.value);
} finally {
  clearTimeout(timer);
  browser.kill();
  await closed;
  browser.stdio[3].destroy();
  browser.stdio[4].destroy();
  rmSync(profile, { recursive: true, force: true, maxRetries: 3 });
}
