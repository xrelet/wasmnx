import assert from 'node:assert/strict';
import test from 'node:test';

import { decodeAstcToRgba8 } from '../src/gpu/astc_decode.ts';
import {
  GpuCmdStreamBuilder,
  GpuFormat,
  GpuTextureTarget,
} from '../src/gpu/gpu_cmd_types.ts';
import { WebGpuExecutor } from '../src/gpu/webgpu_executor.ts';

if (typeof globalThis.GPUBufferUsage === 'undefined') {
  globalThis.GPUBufferUsage = {
    MAP_READ: 0x0001,
    MAP_WRITE: 0x0002,
    COPY_SRC: 0x0004,
    COPY_DST: 0x0008,
    INDEX: 0x0010,
    VERTEX: 0x0020,
    UNIFORM: 0x0040,
    STORAGE: 0x0080,
    INDIRECT: 0x0100,
    QUERY_RESOLVE: 0x0200,
  };
}
if (typeof globalThis.GPUTextureUsage === 'undefined') {
  globalThis.GPUTextureUsage = {
    COPY_SRC: 0x01,
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08,
    RENDER_ATTACHMENT: 0x10,
  };
}
if (typeof globalThis.GPUShaderStage === 'undefined') {
  globalThis.GPUShaderStage = {
    VERTEX: 0x1,
    FRAGMENT: 0x2,
    COMPUTE: 0x4,
  };
}

function writeBitsLE(buf, bitPos, count, value) {
  for (let i = 0; i < count; i += 1) {
    const bit = (value >>> i) & 1;
    const p = bitPos + i;
    if (bit) {
      buf[p >>> 3] |= 1 << (p & 7);
    } else {
      buf[p >>> 3] &= ~(1 << (p & 7));
    }
  }
}

function writeWeightBitsReversed(buf, bitIndexFromTop, count, value) {
  for (let i = 0; i < count; i += 1) {
    const bit = (value >>> i) & 1;
    const p = 127 - (bitIndexFromTop + i);
    if (bit) {
      buf[p >>> 3] |= 1 << (p & 7);
    } else {
      buf[p >>> 3] &= ~(1 << (p & 7));
    }
  }
}

test('decodeAstcToRgba8 decodes 2D void-extent blocks cleanly', () => {
  const block = new Uint8Array(16);
  // Void-extent header: bits[0..8]=0x1FC, bit 9=0 (2D), bits[10..11]=3
  writeBitsLE(block, 0, 9, 0x1fc);
  writeBitsLE(block, 9, 1, 0);
  writeBitsLE(block, 10, 2, 3);
  // Coords = all 1s (no extent)
  writeBitsLE(block, 12, 13, 0x1fff);
  writeBitsLE(block, 25, 13, 0x1fff);
  writeBitsLE(block, 38, 13, 0x1fff);
  writeBitsLE(block, 51, 13, 0x1fff);
  // RGBA16 constant color: R=0xAB00, G=0xCD00, B=0xEF00, A=0x8000
  const dv = new DataView(block.buffer);
  dv.setUint16(8, 0xab00, true);
  dv.setUint16(10, 0xcd00, true);
  dv.setUint16(12, 0xef00, true);
  dv.setUint16(14, 0x8000, true);

  const rgba = decodeAstcToRgba8(block, 4, 4, 4, 4, false, null);
  assert.equal(rgba.byteLength, 4 * 4 * 4);
  for (let i = 0; i < 16; i += 1) {
    assert.equal(rgba[i * 4 + 0], 0xab);
    assert.equal(rgba[i * 4 + 1], 0xcd);
    assert.equal(rgba[i * 4 + 2], 0xef);
    assert.equal(rgba[i * 4 + 3], 0x80);
  }
});

test('decodeAstcToRgba8 decodes coded CEM 12 (LDR RGBA direct) 4x4 block with 2-bit weights', () => {
  const block = new Uint8Array(16);
  // Block mode: W=4 (b=0), H=4 (a=2), c=0, R=4 (rangeIdx 2 => 2-bit weights, 16*2=32 bits), H=0, D=0
  // (mode & 3) != 0: R = ((mode&3)<<1) | ((mode>>4)&1) = 4 => mode[1:0]=2, mode[4]=0
  // mode[3:2]=c=0, mode[6:5]=a=2, mode[8:7]=b=0, mode[9]=0 (H=0), mode[10]=0 (D=0)
  const mode = (2 << 0) | (0 << 2) | (0 << 4) | (2 << 5) | (0 << 7);
  writeBitsLE(block, 0, 11, mode);
  // 1 partition => bits[11..12] = 0
  writeBitsLE(block, 11, 2, 0);
  // CEM 12 (LDR RGBA direct => 8 color values, 128 - 32 - 17 = 79 avail bits => 8*8=64 bits fits range 20 (8-bit))
  writeBitsLE(block, 13, 4, 12);
  // 8 endpoint bytes: e0=(20, 40, 60, 100), e1=(220, 200, 180, 255)
  // Order for CEM 12: v0=R0, v1=R1, v2=G0, v3=G1, v4=B0, v5=B1, v6=A0, v7=A1
  const endpoints = [20, 220, 40, 200, 60, 180, 100, 255];
  for (let i = 0; i < 8; i += 1) {
    writeBitsLE(block, 17 + i * 8, 8, endpoints[i]);
  }
  // 16 2-bit weights (0 -> e0, 3 -> e1): checkerboard of 0 and 3
  for (let i = 0; i < 16; i += 1) {
    const wVal = (i & 1) === 0 ? 0 : 3;
    writeWeightBitsReversed(block, i * 2, 2, wVal);
  }

  const rgba = decodeAstcToRgba8(block, 4, 4, 4, 4, false, null);
  // Even texels => e0, odd texels => e1
  assert.deepEqual(Array.from(rgba.subarray(0, 4)), [20, 40, 60, 100]);
  assert.deepEqual(Array.from(rgba.subarray(4, 8)), [220, 200, 180, 255]);
  assert.deepEqual(Array.from(rgba.subarray(8, 12)), [20, 40, 60, 100]);
  assert.deepEqual(Array.from(rgba.subarray(12, 16)), [220, 200, 180, 255]);
});

test('decodeAstcToRgba8 decodes dual-plane block (decoupled alpha) and 6x6 bilinear weight infill', () => {
  const block = new Uint8Array(16);
  // 6x6 block with 4x4 weight grid, dual-plane (D=1), 1-bit weights (R=2 => 4*4*2 = 32 weight bits)
  // mode[1:0]=1, mode[4]=0 => R=2; c=0, a=2 (H=4), b=0 (W=4), H=0, D=1
  const mode = (1 << 0) | (0 << 2) | (0 << 4) | (2 << 5) | (0 << 7) | (1 << 10);
  writeBitsLE(block, 0, 11, mode);
  writeBitsLE(block, 11, 2, 0); // 1 partition
  writeBitsLE(block, 13, 4, 12); // CEM 12 (8 values; avail = 128 - 32 - 17 - 2 = 77 => 8-bit fits!)
  const endpoints = [0, 200, 0, 100, 0, 50, 0, 255];
  for (let i = 0; i < 8; i += 1) {
    writeBitsLE(block, 17 + i * 8, 8, endpoints[i]);
  }
  // Dual-plane CCS at bit 128 - 32 - 2 = 94: select Alpha (ccs = 3)
  writeBitsLE(block, 94, 2, 3);
  // Set plane 0 (RGB) = 1 (weight 64 -> e1), plane 1 (Alpha) = 0 (weight 0 -> e0)
  for (let i = 0; i < 16; i += 1) {
    writeWeightBitsReversed(block, i * 2, 1, 1);
    writeWeightBitsReversed(block, i * 2 + 1, 1, 0);
  }

  const rgba = decodeAstcToRgba8(block, 6, 6, 6, 6, false, null);
  assert.equal(rgba.byteLength, 6 * 6 * 4);
  for (let i = 0; i < 36; i += 1) {
    assert.deepEqual(Array.from(rgba.subarray(i * 4, i * 4 + 4)), [200, 100, 50, 0]);
  }
});

test('WebGpuExecutor software-decodes ASTC4x4Unorm/Srgb when texture-compression-astc is unavailable', () => {
  const createdTextures = [];
  const writtenTextures = [];
  const mockDevice = {
    features: new Set(['texture-compression-bc']), // no texture-compression-astc
    createBuffer: (desc) => ({ label: desc.label ?? '', size: desc.size, destroy() {} }),
    createTexture(desc) {
      createdTextures.push(desc);
      return {
        label: desc.label ?? '',
        format: desc.format,
        usage: desc.usage,
        createView: (vd = {}) => ({ textureLabel: desc.label ?? '', ...vd }),
        destroy() {},
      };
    },
    createSampler: (desc) => ({ ...desc }),
    createShaderModule: (desc) => ({ label: desc.label ?? '', code: desc.code }),
    createRenderPipeline: (desc) => ({ ...desc, getBindGroupLayout: () => ({}) }),
    createBindGroup: (desc) => ({ ...desc }),
    createCommandEncoder: () => ({ finish: () => ({}) }),
    queue: {
      writeBuffer() {},
      writeTexture(dst, data, layout, size) {
        writtenTextures.push({
          label: dst.texture.label,
          data: new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice(),
          layout,
          size,
        });
      },
      submit() {},
    },
  };
  const mockCanvas = {
    width: 1280,
    height: 720,
    getContext: () => ({
      configure() {},
      getCurrentTexture: () => ({ createView: () => ({}) }),
    }),
  };

  const exec = new WebGpuExecutor(mockCanvas);
  exec.initializeWithDevice(mockDevice, mockCanvas.getContext(), 'bgra8unorm');

  // Put a 4x4 ASTC void-extent block (RGBA = 0x12, 0x34, 0x56, 0x78) into guest RAM at offset 0.
  const ram = new Uint8Array(4096);
  writeBitsLE(ram, 0, 9, 0x1fc);
  writeBitsLE(ram, 10, 2, 3);
  writeBitsLE(ram, 12, 13, 0x1fff);
  writeBitsLE(ram, 25, 13, 0x1fff);
  writeBitsLE(ram, 38, 13, 0x1fff);
  writeBitsLE(ram, 51, 13, 0x1fff);
  const dv = new DataView(ram.buffer);
  dv.setUint16(8, 0x1200, true);
  dv.setUint16(10, 0x3400, true);
  dv.setUint16(12, 0x5600, true);
  dv.setUint16(14, 0x7800, true);

  const stream = new GpuCmdStreamBuilder(2048, true)
    .createTexture({
      texId: 77,
      poolId: 0,
      poolOffset: 0n,
      width: 4,
      height: 4,
      format: GpuFormat.ASTC4x4Srgb,
      target: GpuTextureTarget.Tex2D,
    })
    .uploadTexture({
      texId: 77,
      mipLevel: 0,
      arrayLayer: 0,
      isBlockLinear: false,
      gobHeightLog2: 0,
      rowStride: 16,
      guestRamOffset: 0n,
      byteSize: 16n,
    })
    .finish();

  exec.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  const tex = createdTextures.find((t) => t.label === 'tex-77');
  assert.ok(tex);
  assert.equal(tex.format, 'rgba8unorm-srgb');
  const upload = writtenTextures.find((w) => w.label === 'tex-77');
  assert.ok(upload, 'ASTC texture must be software-decoded and uploaded, not skipped');
  assert.deepEqual(Array.from(upload.data.subarray(0, 4)), [0x12, 0x34, 0x56, 0x78]);
  exec.destroy();
});

test('WebGpuExecutor recompresses ASTC to BC7/BC3 when encoder and BC feature are available', () => {
  const createdTextures = [];
  const writtenTextures = [];
  const encoderCalls = [];
  const mockDevice = {
    features: new Set(['texture-compression-bc']),
    createBuffer: (desc) => ({ label: desc.label ?? '', size: desc.size, destroy() {} }),
    createTexture(desc) {
      createdTextures.push(desc);
      return {
        label: desc.label ?? '',
        format: desc.format,
        usage: desc.usage,
        createView: (vd = {}) => ({ textureLabel: desc.label ?? '', ...vd }),
        destroy() {},
      };
    },
    createSampler: (desc) => ({ ...desc }),
    createShaderModule: (desc) => ({ label: desc.label ?? '', code: desc.code }),
    createRenderPipeline: (desc) => ({ ...desc, getBindGroupLayout: () => ({}) }),
    createBindGroup: (desc) => ({ ...desc }),
    createCommandEncoder: () => ({ finish: () => ({}) }),
    queue: {
      writeBuffer() {},
      writeTexture(dst, data, layout, size) {
        writtenTextures.push({
          label: dst.texture.label,
          data: new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice(),
          layout,
          size,
        });
      },
      submit() {},
    },
  };
  const mockCanvas = {
    width: 1280,
    height: 720,
    getContext: () => ({
      configure() {},
      getCurrentTexture: () => ({ createView: () => ({}) }),
    }),
  };

  const exec = new WebGpuExecutor(mockCanvas);
  exec.initializeWithDevice(mockDevice, mockCanvas.getContext(), 'bgra8unorm');
  exec.setAstcRecompression('bc7', (mode, rgba, w, h) => {
    encoderCalls.push({ mode, w, h, rgbaBytes: rgba.byteLength });
    const out = new Uint8Array(Math.ceil(w / 4) * Math.ceil(h / 4) * 16);
    out.fill(mode === 'bc7' ? 0x77 : 0x33);
    return out;
  });

  const ram = new Uint8Array(4096);
  writeBitsLE(ram, 0, 9, 0x1fc);
  writeBitsLE(ram, 10, 2, 3);
  writeBitsLE(ram, 12, 13, 0x1fff);
  writeBitsLE(ram, 25, 13, 0x1fff);
  writeBitsLE(ram, 38, 13, 0x1fff);
  writeBitsLE(ram, 51, 13, 0x1fff);

  const stream = new GpuCmdStreamBuilder(2048, true)
    .createTexture({
      texId: 88,
      poolId: 0,
      poolOffset: 0n,
      width: 8,
      height: 8,
      format: GpuFormat.ASTC4x4Srgb,
      target: GpuTextureTarget.Tex2D,
    })
    .uploadTexture({
      texId: 88,
      mipLevel: 0,
      arrayLayer: 0,
      isBlockLinear: false,
      gobHeightLog2: 0,
      rowStride: 32,
      guestRamOffset: 0n,
      byteSize: 64n,
    })
    .finish();

  exec.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  const tex = createdTextures.find((t) => t.label === 'tex-88');
  assert.ok(tex);
  assert.equal(tex.format, 'bc7-rgba-unorm-srgb');
  assert.equal(encoderCalls.length, 1);
  assert.deepEqual(encoderCalls[0], { mode: 'bc7', w: 8, h: 8, rgbaBytes: 256 });
  const upload = writtenTextures.find((w) => w.label === 'tex-88');
  assert.ok(upload);
  assert.equal(upload.data.byteLength, 64); // 4x smaller than 256B RGBA8!
  assert.equal(upload.layout.bytesPerRow, 32);
  assert.equal(upload.data[0], 0x77);
  exec.destroy();
});
