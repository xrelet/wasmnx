import assert from 'node:assert/strict';
import test from 'node:test';
import { bcStorageFor, bcStorageTextureFormat, packSwizzle } from '../src/gpu/bc_storage.ts';
import {
  GPU_CMD_OFFSETS,
  GPU_CMD_SIZES,
  GpuCmdOp,
  GpuCmdStreamBuilder,
  GpuFormat,
  GpuTextureTarget,
} from '../src/gpu/gpu_cmd_types.ts';
import { convertFloat32ToFloat16 } from '../src/gpu/tegra_swizzle.ts';
import { WebGpuExecutor } from '../src/gpu/webgpu_executor.ts';

globalThis.GPUBufferUsage ??= {
  COPY_SRC: 4,
  COPY_DST: 8,
  INDEX: 16,
  VERTEX: 32,
  UNIFORM: 64,
  STORAGE: 128,
  INDIRECT: 256,
};
globalThis.GPUTextureUsage ??= { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 };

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

test('a texture that is rendered to in blocks is stored uncompressed', () => {
  assert.equal(bcStorageTextureFormat({ kind: 'rgba8', format: 3 }, false), 'rgba8unorm');
  assert.equal(bcStorageTextureFormat({ kind: 'rgba8', format: 3 }, true), 'rgba8unorm-srgb');
});

test('32-bit floats are halved row by row', () => {
  const src = new Float32Array([1, -2, 99, 0.5, 0, 99]);
  const out = convertFloat32ToFloat16(new Uint8Array(src.buffer), 2, 2, 12, 1);
  assert.deepEqual([...new Uint16Array(out.buffer)], [0x3c00, 0xc000, 0x3800, 0]);
});

test('a partly written texture has black blocks instead of invalid ones around the data', () => {
  const writes = [];
  const device = {
    features: new Set(['texture-compression-astc']),
    createBuffer: (desc) => ({ ...desc, destroy() {} }),
    createTexture: (desc) => ({ ...desc, createView: () => ({}), destroy() {} }),
    createSampler: (desc) => ({ ...desc }),
    createShaderModule: (desc) => ({ ...desc }),
    createRenderPipeline: (desc) => ({ ...desc, getBindGroupLayout: () => ({}) }),
    createBindGroup: (desc) => ({ ...desc }),
    createCommandEncoder: () => ({ finish: () => ({}) }),
    queue: {
      writeBuffer() {},
      writeTexture(dst, data, layout, size) {
        if (dst.texture.format.startsWith('astc')) writes.push({ origin: dst.origin, bytes: [...data], size });
      },
      submit() {},
    },
  };
  const canvas = { getContext: () => ({ configure() {} }) };
  const exec = new WebGpuExecutor(canvas);
  exec.initializeWithDevice(device, canvas.getContext(), 'bgra8unorm');
  // Stands in for the converter: every block becomes its first byte plus one
  exec.setBcTranscoder((_storage, data, _rowBytes, blocksX, blocksY) =>
    new Uint8Array(blocksX * blocksY * 16).fill(data[0] + 1),
  );
  const ram = new Uint8Array(4096).fill(7);
  const setup = new GpuCmdStreamBuilder(2048, false)
    .createBufferPool(1, 0n, 4096n, 0)
    .createTexture({
      texId: 5,
      poolId: 0,
      poolOffset: 0n,
      width: 8,
      height: 8,
      format: GpuFormat.BC1RgbaUnorm,
      target: GpuTextureTarget.Tex2D,
    })
    .finish();
  const stream = new Uint8Array(setup.byteLength + GPU_CMD_SIZES.CopyBufferToTexture);
  stream.set(setup);
  const packet = new DataView(stream.buffer, setup.byteLength);
  packet.setUint16(0, GpuCmdOp.CopyBufferToTexture, true);
  packet.setUint32(4, GPU_CMD_SIZES.CopyBufferToTexture, true);
  const fields = { srcPool: 1, dstTex: 5, x: 4, y: 4, w: 4, h: 4, d: 1 };
  for (const [name, value] of Object.entries(fields)) {
    packet.setUint32(GPU_CMD_OFFSETS.CopyBufferToTexture[name], value, true);
  }
  exec.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);
  assert.equal(writes.length, 2);
  assert.deepEqual(writes[0].size, { width: 8, height: 8, depthOrArrayLayers: 1 });
  assert.deepEqual(writes[0].bytes, Array(64).fill(1));
  assert.deepEqual(writes[1].origin, { x: 4, y: 4, z: 0 });
  assert.deepEqual(writes[1].bytes, Array(16).fill(8));
  exec.destroy();
});
