import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import {
  GPU_CMD_OFFSETS,
  GPU_CMD_SIZES,
  GPU_CMD_STREAM_HEADER_SIZE,
  GPU_CMD_STREAM_MAGIC,
  GPU_CMD_STREAM_VERSION,
  GPU_PRESENT_FLAG_FLIP_Y,
  GpuCmdOp,
  GpuCmdStreamBuilder,
  GpuCmdStreamReader,
  GpuFormat,
  GpuIndexType,
  GpuShaderStage,
  GpuTextureTarget,
  GpuTopology,
  getGpuFormatInfo,
  gpuFormatToVertexFormat,
} from '../src/gpu/gpu_cmd_types.ts';
import {
  convert16BitToRgba8,
  convertRg11b10FloatToRgba16Float,
  decodeBc4ToRgba8,
  decodeBc5ToRgba8,
  deswizzleTegraBlockLinear,
  expandFloatToSwizzledRgba16f,
} from '../src/gpu/tegra_swizzle.ts';
import {
  WebGpuExecutor,
  parseWgslBindings,
  parseWgslVertexInputs,
  patchVertexShaderForFragmentInputs,
  patchFragmentShaderForIntegerTargets,
  patchVertexShaderForVertexFormats,
} from '../src/gpu/webgpu_executor.ts';
import { WebGl2Executor } from '../src/gpu/webgl2_executor.ts';
import {
  ALIAS_REGION_BASE,
  CODE_REGION_BASE,
  CPU_CONTEXT_POOL_BASE,
  CPU_CONTEXT_STRIDE,
  CPU_CTX_OFFSETS,
  FpHelperOp,
  GUEST_PHYS_ALLOC_BASE,
  GuestMemorySpace,
  HEAP_REGION_BASE,
  HOST_IMPORT_NAMES,
  HaltReason,
  HostImport,
  INTERPOSE_REGION_BASE,
  MAX_THREADS,
  MOD0_MAGIC,
  NSO_HEADER_SIZE,
  NSO_MAGIC,
  PAGE_MASK,
  PAGE_SHIFT,
  PAGE_SIZE,
  PAGE_TABLE_BYTES,
  PAGE_TABLE_ENTRIES,
  PFS0_MAGIC,
  PTE_ADDR_MASK,
  PTE_EXEC,
  PTE_READ,
  PTE_VALID,
  PTE_WRITE,
  STACK_REGION_BASE,
  TLS_REGION_BASE,
  VA_BITS,
  VA_SIZE,
  parseNsoHeader,
  parsePfs0Header,
} from '../src/runtime/memory_layout.ts';
import { probeWasm64SharedMemory, probeWasmSimd } from '../src/runtime/wasm_feature_probes.ts';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(HERE, '..', '..');

function readHeader(relPath) {
  return readFileSync(resolve(REPO_ROOT, relPath), 'utf8');
}

test('gpu_cmd.hpp enum and constant parity', () => {
  const header = readHeader('src/common/gpu_cmd.hpp');
  assert.match(header, /kGpuCmdStreamMagic\s*=\s*0x574E5847u/);
  assert.equal(GPU_CMD_STREAM_MAGIC, 0x574e5847);
  assert.equal(GPU_CMD_STREAM_VERSION, 1);

  const opMatches = [...header.matchAll(/^\s+([A-Za-z0-9_]+)\s*=\s*(\d+),/gm)];
  const opEnumBlock = header.slice(header.indexOf('enum class GpuCmdOp'), header.indexOf('struct GpuCmdHeader'));
  for (const [, name, num] of opEnumBlock.matchAll(/^\s+([A-Za-z0-9_]+)\s*=\s*(\d+),/gm)) {
    assert.equal(GpuCmdOp[name], Number(num), `GpuCmdOp.${name} mismatch`);
  }

  const fmtBlock = header.slice(header.indexOf('enum class GpuFormat'), header.indexOf('enum class GpuTopology'));
  for (const [, name, num] of fmtBlock.matchAll(/^\s+([A-Za-z0-9_]+)\s*=\s*(\d+),/gm)) {
    assert.equal(GpuFormat[name], Number(num), `GpuFormat.${name} mismatch`);
    if (Number(num) > 0) {
      const info = getGpuFormatInfo(Number(num));
      assert.ok(info.bytesPerBlock > 0, `GpuFormat.${name} missing format info`);
    }
  }

  const topoBlock = header.slice(header.indexOf('enum class GpuTopology'), header.indexOf('struct GpuVertexAttrib'));
  for (const [, name, num] of topoBlock.matchAll(/^\s+([A-Za-z0-9_]+)\s*=\s*(\d+),/gm)) {
    assert.equal(GpuTopology[name], Number(num), `GpuTopology.${name} mismatch`);
  }
  assert.ok(opMatches.length > 50);
});

test('gpu_cmd.hpp struct sizes and field byte offsets match C++ ABI', () => {
  assert.equal(GPU_CMD_SIZES.Header, 8);
  assert.equal(GPU_CMD_SIZES.VertexAttrib, 16);
  assert.equal(GPU_CMD_SIZES.VertexStream, 8);
  assert.equal(GPU_CMD_SIZES.CreateBufferPool, 32);
  assert.equal(GPU_CMD_SIZES.CreateTexture, 56);
  assert.equal(GPU_CMD_SIZES.UploadTexture, 48);
  assert.equal(GPU_CMD_SIZES.SetRenderTargets, 96);
  assert.equal(GPU_CMD_SIZES.SetViewport, 32);
  assert.equal(GPU_CMD_SIZES.SetScissor, 24);
  assert.equal(GPU_CMD_SIZES.SetPipelineState, 88);
  assert.equal(GPU_CMD_SIZES.BindBuffer, 40);
  assert.equal(GPU_CMD_SIZES.BindTextureSampler, 24);
  assert.equal(GPU_CMD_SIZES.ClearColor, 32);
  assert.equal(GPU_CMD_SIZES.ClearDepthStencil, 24);
  assert.equal(GPU_CMD_SIZES.DrawArrays, 32);
  assert.equal(GPU_CMD_SIZES.DrawElements, 40);
  assert.equal(GPU_CMD_SIZES.CopyBufferToTexture, 56);
  assert.equal(GPU_CMD_SIZES.CopyTextureToTexture, 72);
  assert.equal(GPU_CMD_SIZES.Present, 32);
  assert.equal(GPU_CMD_SIZES.SignalSync, 24);

  assert.equal(GPU_CMD_OFFSETS.CreateTexture.poolOffset, 0x10);
  assert.equal(GPU_CMD_OFFSETS.CreateTexture.format, 0x2c);
  assert.equal(GPU_CMD_OFFSETS.CreateTexture.flags, 0x34);
  assert.equal(GPU_CMD_OFFSETS.UploadTexture.guestRamOffset, 0x20);
  assert.equal(GPU_CMD_OFFSETS.UploadTexture.byteSize, 0x28);
  assert.equal(GPU_CMD_OFFSETS.SetRenderTargets.colorTexIds, 0x18);
  assert.equal(GPU_CMD_OFFSETS.SetRenderTargets.colorViewFormats, 0x38);
  assert.equal(GPU_CMD_OFFSETS.SetRenderTargets.colorViewMips, 0x40);
  assert.equal(GPU_CMD_OFFSETS.SetRenderTargets.colorViewLayers, 0x48);
  assert.equal(GPU_CMD_OFFSETS.SetRenderTargets.depthViewMip, 0x58);
  assert.equal(GPU_CMD_OFFSETS.SetRenderTargets.depthViewLayer, 0x5a);
  assert.equal(GPU_CMD_OFFSETS.SetPipelineState.colorWriteMask, 0x44);
  assert.equal(GPU_CMD_OFFSETS.SetPipelineState.depthBias, 0x48);
  assert.equal(GPU_CMD_OFFSETS.SetPipelineState.depthBiasSlope, 0x4c);
  assert.equal(GPU_CMD_OFFSETS.SetPipelineState.depthBiasClamp, 0x50);
  assert.equal(GPU_CMD_OFFSETS.BindBuffer.offset, 0x18);
  assert.equal(GPU_CMD_OFFSETS.BindBuffer.size, 0x20);
  assert.equal(GPU_CMD_OFFSETS.ClearColor.mask, 0x0c);
  assert.equal(GPU_CMD_OFFSETS.ClearColor.r, 0x10);
  assert.equal(GPU_CMD_OFFSETS.DrawElements.indexOffset, 0x20);
  assert.equal(GPU_CMD_OFFSETS.CopyTextureToTexture.srcTex, 0x08);
  assert.equal(GPU_CMD_OFFSETS.CopyTextureToTexture.dstTex, 0x0c);
  assert.equal(GPU_CMD_OFFSETS.CopyTextureToTexture.srcX, 0x10);
  assert.equal(GPU_CMD_OFFSETS.CopyTextureToTexture.srcY, 0x14);
  assert.equal(GPU_CMD_OFFSETS.CopyTextureToTexture.srcZ, 0x18);
  assert.equal(GPU_CMD_OFFSETS.CopyTextureToTexture.srcMip, 0x1c);
  assert.equal(GPU_CMD_OFFSETS.CopyTextureToTexture.srcLayer, 0x20);
  assert.equal(GPU_CMD_OFFSETS.CopyTextureToTexture.dstX, 0x24);
  assert.equal(GPU_CMD_OFFSETS.CopyTextureToTexture.dstY, 0x28);
  assert.equal(GPU_CMD_OFFSETS.CopyTextureToTexture.dstZ, 0x2c);
  assert.equal(GPU_CMD_OFFSETS.CopyTextureToTexture.dstMip, 0x30);
  assert.equal(GPU_CMD_OFFSETS.CopyTextureToTexture.dstLayer, 0x34);
  assert.equal(GPU_CMD_OFFSETS.CopyTextureToTexture.w, 0x38);
  assert.equal(GPU_CMD_OFFSETS.CopyTextureToTexture.h, 0x3c);
  assert.equal(GPU_CMD_OFFSETS.CopyTextureToTexture.d, 0x40);
  assert.equal(GPU_CMD_OFFSETS.Present.cropX, 0x10);
  assert.equal(GPU_CMD_OFFSETS.SignalSync.value, 0x10);

  assert.equal(gpuFormatToVertexFormat(GpuFormat.R32Float), 'float32');
  assert.equal(gpuFormatToVertexFormat(GpuFormat.RG32Float), 'float32x2');
  assert.equal(gpuFormatToVertexFormat(GpuFormat.RGB32Float), 'float32x3');
  assert.equal(gpuFormatToVertexFormat(GpuFormat.RGBA32Float), 'float32x4');
  assert.equal(gpuFormatToVertexFormat(GpuFormat.RGBA8Unorm), 'unorm8x4');
  assert.equal(gpuFormatToVertexFormat(GpuFormat.RGBA16Float), 'float16x4');
  assert.equal(gpuFormatToVertexFormat(GpuFormat.RGB10A2Unorm), 'unorm10-10-10-2');
  assert.equal(gpuFormatToVertexFormat(GpuFormat.RGB10A2Snorm), 'uint32');
  assert.equal(gpuFormatToVertexFormat(GpuFormat.Unknown), 'float32x3');
});

test('GpuCmdStreamBuilder and GpuCmdStreamReader decode complete binary stream byte-for-byte', () => {
  const wgsl = '@vertex fn main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }';
  const builder = new GpuCmdStreamBuilder(1024, true);

  builder
    .createBufferPool(1, 0x10_0000n, 4096n, 3)
    .uploadBufferData(1, 64n, 256n, 0x10_0040n)
    .createTexture({
      texId: 7,
      poolId: 1,
      poolOffset: 512n,
      width: 1280,
      height: 720,
      depth: 1,
      levels: 1,
      layers: 1,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
      flags: 0x11,
    })
    .uploadTexture({
      texId: 7,
      mipLevel: 0,
      arrayLayer: 0,
      isBlockLinear: true,
      gobHeightLog2: 4,
      rowStride: 5120,
      guestRamOffset: 0x20_0000n,
      byteSize: 1280n * 720n * 4n,
    })
    .createSampler({ samplerId: 3, minFilter: 1, magFilter: 0, wrapS: 0, wrapT: 2, maxAniso: 4 })
    .createShaderModule(11, GpuShaderStage.Vertex, wgsl)
    .setRenderTargets([7], 0, 1280, 720)
    .setViewport(10, 20, 1260, 700, 0, 1)
    .setScissor(0, 0, 1280, 720)
    .setVertexFormat(
      [
        { location: 0, stream: 0, offset: 0, format: GpuFormat.RG32Float },
        { location: 1, stream: 0, offset: 8, format: GpuFormat.RGBA8Unorm },
      ],
      [{ stride: 12, divisor: 0 }],
    )
    .setPipelineState({
      vsId: 11,
      fsId: 12,
      topology: GpuTopology.TriangleList,
      cullMode: 2,
      frontFace: 1,
      depthTest: 1,
      depthWrite: 1,
      depthFunc: 3,
      blendEnable: 1,
      colorWriteMask: 0xf,
    })
    .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 0, 1, 0n, 120n)
    .bindBuffer(GpuCmdOp.BindIndexBuffer, 0, 0, 1, 256n, 64n, GpuIndexType.Uint16)
    .bindBuffer(GpuCmdOp.BindUniformBuffer, 0, 1, 1, 512n, 64n)
    .bindTextureSampler(1, 0, 7, 3)
    .clearColor(0, 0.25, 0.5, 0.75, 1.0)
    .clearDepthStencil(1.0, 0, 1)
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1)
    .drawElements(GpuTopology.TriangleList, GpuIndexType.Uint16, 6, 16n, -2, 0, 2)
    .dispatchCompute(99, 4, 2, 1)
    .present(7, 16, 8, 1248, 704, 1)
    .signalSync(42, 0x1234_5678_9abc_def0n);

  const bytes = builder.finish();
  const headerView = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  assert.equal(headerView.getUint32(0, true), GPU_CMD_STREAM_MAGIC);
  assert.equal(headerView.getUint32(4, true), GPU_CMD_STREAM_VERSION);
  assert.equal(headerView.getUint32(8, true), 22);
  assert.equal(headerView.getUint32(12, true), bytes.byteLength);

  const reader = new GpuCmdStreamReader(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const view = reader.view;
  const pkt = { op: 0, flags: 0, byteSize: 0, offset: 0 };
  const decodedOps = [];

  while (reader.next(pkt)) {
    decodedOps.push(pkt.op);
    assert.equal(pkt.byteSize & 7, 0, `packet op=${pkt.op} must be 8-byte aligned`);

    if (pkt.op === GpuCmdOp.CreateBufferPool) {
      assert.equal(view.getUint32(pkt.offset + 0x08, true), 1);
      assert.equal(view.getBigUint64(pkt.offset + 0x10, true), 0x10_0000n);
      assert.equal(view.getBigUint64(pkt.offset + 0x18, true), 4096n);
    } else if (pkt.op === GpuCmdOp.CreateTexture) {
      assert.equal(view.getUint32(pkt.offset + 0x08, true), 7);
      assert.equal(view.getBigUint64(pkt.offset + 0x10, true), 512n);
      assert.equal(view.getUint32(pkt.offset + 0x18, true), 1280);
      assert.equal(view.getUint32(pkt.offset + 0x1c, true), 720);
      assert.equal(view.getUint32(pkt.offset + 0x2c, true), GpuFormat.RGBA8Unorm);
    } else if (pkt.op === GpuCmdOp.CreateShaderModule) {
      const len = view.getUint32(pkt.offset + 0x10, true);
      const raw = new Uint8Array(view.buffer, pkt.offset + 0x18, len);
      assert.equal(new TextDecoder().decode(raw), wgsl);
    } else if (pkt.op === GpuCmdOp.DrawElements) {
      assert.equal(view.getInt32(pkt.offset + 0x14, true), -2);
      assert.equal(view.getBigUint64(pkt.offset + 0x20, true), 16n);
    } else if (pkt.op === GpuCmdOp.Present) {
      assert.equal(view.getUint32(pkt.offset + 0x08, true), 7);
      assert.equal(view.getInt32(pkt.offset + 0x10, true), 16);
      assert.equal(view.getInt32(pkt.offset + 0x14, true), 8);
      assert.equal(view.getInt32(pkt.offset + 0x18, true), 1248);
      assert.equal(view.getInt32(pkt.offset + 0x1c, true), 704);
    } else if (pkt.op === GpuCmdOp.SignalSync) {
      assert.equal(view.getUint32(pkt.offset + 0x08, true), 42);
      assert.equal(view.getBigUint64(pkt.offset + 0x10, true), 0x1234_5678_9abc_def0n);
    }
  }

  assert.equal(reader.packetCount, 22);
  assert.equal(decodedOps[0], GpuCmdOp.CreateBufferPool);
  assert.equal(decodedOps[decodedOps.length - 1], GpuCmdOp.SignalSync);

  // Also test raw headerless packet slice AND 8-byte stream header slice.
  const rawPayload = bytes.subarray(GPU_CMD_STREAM_HEADER_SIZE);
  const rawReader = new GpuCmdStreamReader(rawPayload.buffer, rawPayload.byteOffset, rawPayload.byteLength);
  let rawCount = 0;
  while (rawReader.next(pkt)) {
    rawCount += 1;
  }
  assert.equal(rawCount, 22);

  const hdr8 = new Uint8Array(8 + rawPayload.byteLength);
  const hdr8View = new DataView(hdr8.buffer);
  hdr8View.setUint32(0, GPU_CMD_STREAM_MAGIC, true);
  hdr8View.setUint32(4, GPU_CMD_STREAM_VERSION, true);
  hdr8.set(rawPayload, 8);
  const reader8 = new GpuCmdStreamReader(hdr8.buffer, 0, hdr8.byteLength);
  let count8 = 0;
  while (reader8.next(pkt)) {
    count8 += 1;
  }
  assert.equal(count8, 22);
});

test('GpuCmdStreamReader decodes raw C++ GpuCmdStreamHeader with >=16 packets without truncation', () => {
  // Exact C++ GpuCmdStreamHeader layout: +0 magic, +4 version, +8 packet_count, +12 total_bytes.
  const pktCount = 24;
  const pktSize = GPU_CMD_SIZES.CreateBufferPool; // 32 bytes
  const totalBytes = GPU_CMD_STREAM_HEADER_SIZE + pktCount * pktSize;
  const buf = new ArrayBuffer(totalBytes);
  const dv = new DataView(buf);
  dv.setUint32(0, GPU_CMD_STREAM_MAGIC, true);
  dv.setUint32(4, GPU_CMD_STREAM_VERSION, true);
  dv.setUint32(8, pktCount, true);
  dv.setUint32(12, totalBytes, true);

  for (let i = 0; i < pktCount; i += 1) {
    const off = GPU_CMD_STREAM_HEADER_SIZE + i * pktSize;
    dv.setUint16(off + 0, GpuCmdOp.CreateBufferPool, true);
    dv.setUint16(off + 2, 0, true);
    dv.setUint32(off + 4, pktSize, true);
    dv.setUint32(off + 8, i + 1, true);
    dv.setUint32(off + 12, 0, true);
    dv.setBigUint64(off + 16, BigInt(i * 4096), true);
    dv.setBigUint64(off + 24, 4096n, true);
  }

  const reader = new GpuCmdStreamReader(buf, 0, totalBytes);
  const pkt = { op: 0, flags: 0, byteSize: 0, offset: 0 };
  const poolIds = [];
  while (reader.next(pkt)) {
    assert.equal(pkt.op, GpuCmdOp.CreateBufferPool);
    assert.equal(pkt.byteSize, 32);
    poolIds.push(reader.view.getUint32(pkt.offset + 8, true));
  }
  assert.equal(reader.packetCount, pktCount);
  assert.equal(poolIds.length, pktCount);
  assert.equal(poolIds[0], 1);
  assert.equal(poolIds[pktCount - 1], pktCount);
});

test('parseWgslBindings extracts uniforms, storage buffers, textures, and samplers accurately', () => {
  const wgsl = `
    diagnostic(off, derivative_uniformity);
    // @group(0) @binding(9) var<uniform> commented_out: array<vec4<u32>, 1>;
    /* @group(0) @binding(10) var<uniform> block_commented: array<vec4<u32>, 1>; */
    @group(0) @binding(1) var<uniform> cb1: array<vec4<u32>, 1>;
    @group(0) @binding(3) var<uniform> cb3: array<vec4<u32>, 2>;
    @binding(16) @group(0) var<storage, read> sb0: array<u32>;
    @group(0) @binding(17) var<storage, read_write> sb1: array<atomic<u32>>;
    @group(1) @binding(0) var tex0: texture_2d<f32>;
    @group(1) @binding(1) var samp0: sampler;
    @group(1) @binding(2) var tex1: texture_depth_2d;
    @group(1) @binding(3) var samp1: sampler_comparison;
    @group(1) @binding(4) var tex2: texture_cube<f32>;
    @group(1) @binding(5) var samp2: sampler;
  `;
  const parsed = parseWgslBindings(wgsl);
  assert.deepEqual(parsed, [
    { group: 0, binding: 1, kind: 'uniform', minBytes: 16 },
    { group: 0, binding: 3, kind: 'uniform', minBytes: 32 },
    { group: 0, binding: 16, kind: 'storage', minBytes: 16, writable: false },
    { group: 0, binding: 17, kind: 'storage', minBytes: 16, writable: true },
    {
      group: 1,
      binding: 0,
      kind: 'texture',
      minBytes: 0,
      textureDimension: '2d',
      isDepthTexture: false,
      isMultisampled: false,
    },
    { group: 1, binding: 1, kind: 'sampler', minBytes: 0 },
    {
      group: 1,
      binding: 2,
      kind: 'texture',
      minBytes: 0,
      textureDimension: '2d',
      isDepthTexture: true,
      isMultisampled: false,
    },
    { group: 1, binding: 3, kind: 'sampler-comparison', minBytes: 0 },
    {
      group: 1,
      binding: 4,
      kind: 'texture',
      minBytes: 0,
      textureDimension: 'cube',
      isDepthTexture: false,
      isMultisampled: false,
    },
    { group: 1, binding: 5, kind: 'sampler', minBytes: 0 },
  ]);
});

test('WebGpuExecutor validates cb1/cb3 reflection, 28->32 padding, unaligned UBO staging, and Present flipY', () => {
  // Install WebGPU usage flag globals for Node headless test execution.
  globalThis.GPUBufferUsage ??= {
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
  globalThis.GPUTextureUsage ??= {
    COPY_SRC: 0x01,
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08,
    RENDER_ATTACHMENT: 0x10,
  };

  const events = [];
  const bindGroupCalls = [];
  const bufferWrites = [];
  const copyB2BCalls = [];
  const copyT2TCalls = [];
  const errorListeners = [];
  let inRenderPass = false;

  const mockDevice = {
    lost: new Promise(() => {}),
    addEventListener(type, fn) {
      if (type === 'uncapturederror') errorListeners.push(fn);
    },
    createBuffer(desc) {
      return { label: desc.label ?? 'buf', size: desc.size, usage: desc.usage, destroy() {} };
    },
    createTexture(desc) {
      return {
        label: desc.label ?? 'tex',
        size: desc.size,
        format: desc.format,
        usage: desc.usage,
        createView(viewDesc = {}) {
          return { textureLabel: desc.label ?? 'tex', dimension: viewDesc.dimension ?? '2d' };
        },
        destroy() {},
      };
    },
    createSampler(desc) {
      return { label: desc.label ?? 'samp', compare: desc.compare };
    },
    createShaderModule(desc) {
      return { label: desc.label ?? 'sm', code: desc.code };
    },
    createRenderPipeline(desc) {
      return {
        label: desc.label ?? 'rp',
        desc,
        getBindGroupLayout(group) {
          return { pipelineLabel: desc.label ?? 'rp', group };
        },
      };
    },
    createComputePipeline(desc) {
      return {
        label: desc.label ?? 'cp',
        getBindGroupLayout(group) {
          return { pipelineLabel: desc.label ?? 'cp', group };
        },
      };
    },
    createBindGroup(desc) {
      // Strictly validate uniform/storage offset 256B alignment and no duplicate bindings!
      const seen = new Set();
      for (const entry of desc.entries) {
        assert.equal(seen.has(entry.binding), false, `duplicate @binding(${entry.binding})`);
        seen.add(entry.binding);
        if (entry.resource && typeof entry.resource === 'object' && 'buffer' in entry.resource) {
          const off = entry.resource.offset ?? 0;
          assert.equal(off % 256, 0, `unaligned buffer offset ${off} at @binding(${entry.binding})`);
          if (entry.resource.size !== undefined) {
            assert.ok(
              off + entry.resource.size <= entry.resource.buffer.size,
              `binding range [${off}, ${off + entry.resource.size}) exceeds buffer size ${entry.resource.buffer.size}`,
            );
          }
        }
      }
      bindGroupCalls.push(desc);
      return { layout: desc.layout, entries: desc.entries };
    },
    createCommandEncoder() {
      return {
        clearBuffer(buf, offset, size) {
          assert.equal(inRenderPass, false, 'clearBuffer called inside render pass');
          events.push({ op: 'clearBuffer', label: buf.label, offset, size });
        },
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          assert.equal(inRenderPass, false, 'copyBufferToBuffer called inside render pass');
          copyB2BCalls.push({ src: src.label, srcOff, dst: dst.label, dstOff, size });
          events.push({ op: 'copyBufferToBuffer', src: src.label, srcOff, dst: dst.label, dstOff, size });
        },
        copyTextureToTexture(src, dst, size) {
          assert.equal(inRenderPass, false, 'copyTextureToTexture called inside render pass');
          copyT2TCalls.push({ src, dst, size });
        },
        beginRenderPass(desc) {
          assert.equal(inRenderPass, false, 'nested beginRenderPass');
          inRenderPass = true;
          events.push({ op: 'beginRenderPass', attachments: desc.colorAttachments.length });
          return {
            setViewport() {},
            setScissorRect() {},
            setPipeline() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            setBindGroup(group, bg) {
              events.push({ op: 'setBindGroup', group, bindings: bg.entries.map((e) => e.binding) });
            },
            draw(count) {
              events.push({ op: 'draw', count });
            },
            drawIndexed(count) {
              events.push({ op: 'drawIndexed', count });
            },
            end() {
              inRenderPass = false;
              events.push({ op: 'endRenderPass' });
            },
          };
        },
        finish() {
          assert.equal(inRenderPass, false, 'encoder finished with open render pass');
          return {};
        },
      };
    },
    queue: {
      writeBuffer(buf, offset, data) {
        const bytes =
          data instanceof ArrayBuffer
            ? new Uint8Array(data)
            : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        bufferWrites.push({ label: buf.label, offset, data: new Float32Array(bytes.slice().buffer) });
      },
      writeTexture() {},
      submit() {},
    },
  };

  const mockContext = {
    getCurrentTexture() {
      return { createView: () => ({ textureLabel: 'swapchain' }) };
    },
  };

  const loggedErrors = [];
  const executor = new WebGpuExecutor(
    {},
    undefined,
    (msg) => loggedErrors.push(msg),
  );
  executor.initializeWithDevice(mockDevice, mockContext, 'bgra8unorm', 'MockGPU');

  // Verify uncapturederror callback forwarding
  assert.equal(errorListeners.length, 1);
  errorListeners[0]({ error: { message: 'mock validation boom' } });
  assert.deepEqual(loggedErrors, ['mock validation boom']);

  const vsWgsl = `
    @vertex
    fn main(@location(0) attr0: vec4<f32>, @location(1) attr1: vec4<f32>) -> @builtin(position) vec4<f32> {
      return attr0 + attr1;
    }
  `;
  // Sonic Mania-like FS #4: declares ONLY cb3 (minBytes=32) + tex0/samp0 (even when cb1 is also bound!)
  const fsSubsetWgsl = `
    diagnostic(off, derivative_uniformity);
    @group(0) @binding(3) var<uniform> cb3: array<vec4<u32>, 2>;
    @group(1) @binding(0) var tex0: texture_2d<f32>;
    @group(1) @binding(1) var samp0: sampler;
    @fragment
    fn main() -> @location(0) vec4<f32> {
      return textureSample(tex0, samp0, vec2<f32>(f32(cb3[0].x), f32(cb3[1].x)));
    }
  `;
  // Sonic Mania CRT-like FS: declares BOTH cb1 (16B) and cb3 (32B)
  const fsCrtWgsl = `
    @group(0) @binding(1) var<uniform> cb1: array<vec4<u32>, 1>;
    @group(0) @binding(3) var<uniform> cb3: array<vec4<u32>, 2>;
    @group(1) @binding(0) var tex0: texture_2d<f32>;
    @group(1) @binding(1) var samp0: sampler;
    @fragment
    fn main() -> @location(0) vec4<f32> {
      return textureSample(tex0, samp0, vec2<f32>(f32(cb1[0].x), f32(cb3[0].x)));
    }
  `;

  const ram = new Uint8Array(65536);
  const builder = new GpuCmdStreamBuilder(4096, true);
  builder
    .createBufferPool(1, 0n, 4096n, 0) // shader const pool (cb1 at unaligned offset 64!)
    .createBufferPool(2, 0n, 4096n, 0) // vertex buffer pool
    .createBufferPool(3, 0n, 4096n, 0) // UBO pool (cb3 at offset 0, size 28!)
    .createTexture({
      texId: 1,
      poolId: 1,
      poolOffset: 0n,
      width: 1920,
      height: 1080,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createTexture({
      texId: 3,
      poolId: 1,
      poolOffset: 0n,
      width: 512,
      height: 256,
      levels: 2,
      format: GpuFormat.RGB565Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createSampler({ samplerId: 1 })
    .createShaderModule(1, GpuShaderStage.Vertex, vsWgsl)
    .createShaderModule(2, GpuShaderStage.Fragment, fsSubsetWgsl)
    .createShaderModule(3, GpuShaderStage.Fragment, fsCrtWgsl)
    .setRenderTargets([1], 0, 1920, 1080)
    .setViewport(0, 0, 1920, 1080, 0, 1)
    .setVertexFormat(
      [
        { location: 0, stream: 0, offset: 0, format: GpuFormat.RGB32Float },
        { location: 1, stream: 0, offset: 12, format: GpuFormat.RG32Float },
      ],
      [{ stride: 24, divisor: 0 }],
    )
    .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 0, 2, 0n, 144n)
    // Bind BOTH cb1 (unaligned offset 64!) AND cb3 (offset 0, size=28 < 32!)
    .bindBuffer(GpuCmdOp.BindUniformBuffer, GpuShaderStage.Fragment, 1, 1, 64n, 16n)
    .bindBuffer(GpuCmdOp.BindUniformBuffer, GpuShaderStage.Fragment, 3, 3, 0n, 28n)
    .bindTextureSampler(GpuShaderStage.Fragment, 0, 3, 1)
    // Draw 1: FS #2 declares ONLY cb3 (NOT cb1) -> ZERO staging copy, cb3 padded 28 -> 32 directly on pool-3!
    .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleList })
    .drawArrays(GpuTopology.TriangleList, 0, 6, 0, 1)
    // Draw 2: FS #3 declares cb1 (unaligned off=64!) + cb3 (off=0, sz=28) -> stages cb1 to 256-aligned staging buffer BEFORE pass!
    .setPipelineState({ vsId: 1, fsId: 3, topology: GpuTopology.TriangleList })
    .drawArrays(GpuTopology.TriangleList, 0, 6, 0, 1)
    // CopyTextureToTexture verification with exact C++ offsets
    .copyTextureToTexture({
      srcTex: 3,
      dstTex: 1,
      srcX: 4,
      srcY: 8,
      srcZ: 0,
      srcMip: 1,
      srcLayer: 0,
      dstX: 16,
      dstY: 24,
      dstZ: 0,
      dstMip: 0,
      dstLayer: 0,
      w: 64,
      h: 32,
      d: 1,
    })
    // Reaches outside texture 3, so it must be skipped instead of invalidating the whole submit
    .copyTextureToTexture({ srcTex: 3, dstTex: 1, w: 1280, h: 720 })
    // Present with FLIP_Y flag (NVN LowerLeft mode)
    .present(1, 0, 0, 1920, 1080, 1, GPU_PRESENT_FLAG_FLIP_Y);

  const stream = builder.finish();
  const count = executor.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);
  assert.ok(count >= 18);

  // Verify Draw 1 group(0) has ONLY @binding(3) directly on pool-3 with size padded from 28 -> 32 (zero copy!).
  const draw1Bg0 = bindGroupCalls.find((bg) => bg.layout.pipelineLabel === 'rp-v1-f2' && bg.layout.group === 0);
  assert.ok(draw1Bg0, 'missing Draw 1 group(0) bind group');
  assert.deepEqual(draw1Bg0.entries.map((e) => e.binding), [3]);
  assert.equal(draw1Bg0.entries[0].resource.buffer.label, 'pool-3');
  assert.equal(draw1Bg0.entries[0].resource.offset, 0);
  assert.equal(draw1Bg0.entries[0].resource.size, 32);

  // Verify Draw 2 group(0) has BOTH @binding(1) (staged to 256-aligned offset 0) and @binding(3) (direct on pool-3, size=32)!
  const draw2Bg0 = bindGroupCalls.find((bg) => bg.layout.pipelineLabel === 'rp-v1-f3' && bg.layout.group === 0);
  assert.ok(draw2Bg0, 'missing Draw 2 group(0) bind group');
  assert.deepEqual(draw2Bg0.entries.map((e) => e.binding), [1, 3]);
  assert.equal(draw2Bg0.entries[0].resource.buffer.label, 'wasmnx-uniform-staging');
  assert.equal(draw2Bg0.entries[0].resource.offset, 0);
  assert.equal(draw2Bg0.entries[0].resource.size, 16);
  assert.equal(draw2Bg0.entries[1].resource.buffer.label, 'pool-3');
  assert.equal(draw2Bg0.entries[1].resource.offset, 0);
  assert.equal(draw2Bg0.entries[1].resource.size, 32);

  // Verify copyBufferToBuffer staged pool-1 offset 64 -> wasmnx-uniform-staging offset 0 outside render pass!
  assert.equal(copyB2BCalls.length, 1);
  assert.equal(copyB2BCalls[0].src, 'pool-1');
  assert.equal(copyB2BCalls[0].srcOff, 64);
  assert.equal(copyB2BCalls[0].dst, 'wasmnx-uniform-staging');
  assert.equal(copyB2BCalls[0].dstOff, 0);
  assert.equal(copyB2BCalls[0].size, 16);

  // Verify CopyTextureToTexture decoded exact C++ fields!
  assert.equal(copyT2TCalls.length, 1);
  assert.equal(copyT2TCalls[0].src.mipLevel, 1);
  assert.deepEqual(copyT2TCalls[0].src.origin, { x: 4, y: 8, z: 0 });
  assert.equal(copyT2TCalls[0].dst.mipLevel, 0);
  assert.deepEqual(copyT2TCalls[0].dst.origin, { x: 16, y: 24, z: 0 });
  assert.deepEqual(copyT2TCalls[0].size, { width: 64, height: 32, depthOrArrayLayers: 1 });

  // Verify Present FLIP_Y wrote uv_rect = [0, 1, 1, -1]!
  const blitWrite = bufferWrites.find((w) => w.label === 'wasmnx-blit-params');
  assert.ok(blitWrite, 'missing blit params write');
  assert.deepEqual([...blitWrite.data], [0, 1, 1, -1]);
  assert.equal(executor.getStats().frameCount, 1);
  assert.equal(executor.getStats().totalDraws, 2);

  // Verify unbound cb0 + unbound tex1/samp1 safely fall back to dummy GPU resources without error!
  const fsUnboundWgsl = `
    @group(0) @binding(0) var<uniform> cb0: array<vec4<u32>, 1>;
    @group(1) @binding(2) var tex1: texture_depth_2d;
    @group(1) @binding(3) var samp1: sampler_comparison;
    @fragment
    fn main() -> @location(0) vec4<f32> {
      return vec4<f32>(f32(cb0[0].x), textureSampleCompare(tex1, samp1, vec2<f32>(0.5), 0.5), 0.0, 1.0);
    }
  `;
  const b2 = new GpuCmdStreamBuilder(1024, true);
  b2.createShaderModule(4, GpuShaderStage.Fragment, fsUnboundWgsl)
    .setPipelineState({ vsId: 1, fsId: 4, topology: GpuTopology.TriangleList })
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1);
  const s2 = b2.finish();
  executor.executeStream(s2.buffer, ram, s2.byteOffset, s2.byteLength);

  const unboundBg0 = bindGroupCalls.find((bg) => bg.layout.pipelineLabel === 'rp-v1-f4' && bg.layout.group === 0);
  const unboundBg1 = bindGroupCalls.find((bg) => bg.layout.pipelineLabel === 'rp-v1-f4' && bg.layout.group === 1);
  assert.ok(unboundBg0 && unboundBg1, 'missing fallback bind groups for unbound resources');
  assert.equal(unboundBg0.entries[0].resource.buffer.label, 'wasmnx-dummy-uniform');
  assert.equal(unboundBg0.entries[0].resource.size, 16);
  assert.equal(unboundBg1.entries[0].resource.textureLabel, 'wasmnx-dummy-tex-2d:d');
  assert.equal(unboundBg1.entries[1].resource.compare, 'less');

  executor.destroy();
});

test('parseWgslVertexInputs parses direct @location params and input structs while ignoring output structs', () => {
  const directWgsl = `
    struct ShaderOutput {
      @builtin(position) position: vec4<f32>,
      @location(0) out0: vec4<f32>,
      @location(5) out5: vec4<f32>,
    }
    @vertex
    fn main(
      @builtin(vertex_index) vid: u32,
      @location(0) pos: vec4<f32>,
      @location(2) idx: vec4<u32>,
      @location(4) signedVal: i32,
    ) -> ShaderOutput {
      var out: ShaderOutput;
      return out;
    }
  `;
  assert.deepEqual(parseWgslVertexInputs(directWgsl), [
    { location: 0, wgslType: 'vec4<f32>', vertexFormat: 'float32x4' },
    { location: 2, wgslType: 'vec4<u32>', vertexFormat: 'uint32x4' },
    { location: 4, wgslType: 'i32', vertexFormat: 'sint32x4' },
  ]);

  const structWgsl = `
    struct VertexIn {
      @builtin(instance_index) inst: u32,
      @location(0) attr0: vec3<f32>,
      @location(1) attr1: vec4<u32>,
    };
    struct VertexOut {
      @builtin(position) position: vec4<f32>,
      @location(0) v0: vec4<f32>,
      @location(7) v7: vec4<f32>,
    };
    @vertex
    fn main(in: VertexIn) -> VertexOut {
      var out: VertexOut;
      return out;
    }
  `;
  assert.deepEqual(parseWgslVertexInputs(structWgsl), [
    { location: 0, wgslType: 'vec3<f32>', vertexFormat: 'float32x4' },
    { location: 1, wgslType: 'vec4<u32>', vertexFormat: 'uint32x4' },
  ]);
});

test('WebGpuExecutor hardens vertex compaction, dummy VS slots, attachmentView, stripIndexFormat, anisotropy, and shader stages', () => {
  globalThis.GPUBufferUsage ??= {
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
  globalThis.GPUTextureUsage ??= {
    COPY_SRC: 0x01,
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08,
    RENDER_ATTACHMENT: 0x10,
  };

  const createdTextures = [];
  const createdSamplers = [];
  const createdShaders = [];
  const createdPipelines = [];
  const renderPasses = [];
  const vertexBufferBinds = [];
  const viewports = [];
  const scissors = [];
  const writeTextureCalls = [];

  const mockDevice = {
    limits: {
      maxVertexBuffers: 8,
      maxVertexAttributes: 16,
      maxVertexBufferArrayStride: 2048,
    },
    features: new Set(['texture-compression-bc']),
    lost: new Promise(() => {}),
    addEventListener() {},
    createBuffer(desc) {
      return { label: desc.label ?? 'buf', size: desc.size, usage: desc.usage, destroy() {} };
    },
    createTexture(desc) {
      const texObj = {
        label: desc.label ?? 'tex',
        size: desc.size,
        mipLevelCount: desc.mipLevelCount ?? 1,
        dimension: desc.dimension ?? '2d',
        format: desc.format,
        usage: desc.usage,
        views: [],
        createView(viewDesc = {}) {
          const v = { textureLabel: desc.label ?? 'tex', ...viewDesc };
          texObj.views.push(v);
          return v;
        },
        destroy() {},
      };
      createdTextures.push(texObj);
      return texObj;
    },
    createSampler(desc) {
      createdSamplers.push(desc);
      return { label: desc.label ?? 'samp', ...desc };
    },
    createShaderModule(desc) {
      const sm = { label: desc.label ?? 'sm', code: desc.code };
      createdShaders.push(sm);
      return sm;
    },
    createRenderPipeline(desc) {
      const maxVB = mockDevice.limits.maxVertexBuffers;
      const buffers = desc.vertex?.buffers ?? [];
      assert.ok(
        buffers.length <= maxVB,
        `Vertex buffer count (${buffers.length}) exceeds maxVertexBuffers (${maxVB})`,
      );
      createdPipelines.push(desc);
      return {
        label: desc.label ?? 'rp',
        desc,
        getBindGroupLayout(group) {
          return { pipelineLabel: desc.label ?? 'rp', group };
        },
      };
    },
    createComputePipeline(desc) {
      return {
        label: desc.label ?? 'cp',
        getBindGroupLayout(group) {
          return { pipelineLabel: desc.label ?? 'cp', group };
        },
      };
    },
    createBindGroup(desc) {
      return { layout: desc.layout, entries: desc.entries };
    },
    createCommandEncoder() {
      return {
        clearBuffer() {},
        copyBufferToBuffer() {},
        copyTextureToTexture() {},
        beginRenderPass(desc) {
          renderPasses.push(desc);
          return {
            setViewport(x, y, w, h, z0, z1) {
              viewports.push({ x, y, w, h, z0, z1 });
            },
            setScissorRect(x, y, w, h) {
              scissors.push({ x, y, w, h });
            },
            setPipeline() {},
            setVertexBuffer(slot, buffer, offset, size) {
              vertexBufferBinds.push({ slot, label: buffer.label, offset, size });
            },
            setIndexBuffer() {},
            setBindGroup() {},
            draw() {},
            drawIndexed() {},
            end() {},
          };
        },
        finish() {
          return {};
        },
      };
    },
    queue: {
      writeBuffer() {},
      writeTexture(dst, data, layout, size) {
        writeTextureCalls.push({ dst, layout, size });
      },
      submit() {},
    },
  };

  const mockContext = {
    getCurrentTexture() {
      return { createView: () => ({ textureLabel: 'swapchain' }) };
    },
  };

  const executor = new WebGpuExecutor({});
  executor.initializeWithDevice(mockDevice, mockContext, 'bgra8unorm', 'StrictMockGPU');

  const vsTwoInputs = `
    struct ShaderOutput {
      @builtin(position) position: vec4<f32>,
      @location(1) out1: vec4<f32>,
    }
    @vertex
    fn main(@location(0) attr0: vec4<f32>, @location(1) attr1: vec4<f32>, @location(2) attr2: vec4<u32>) -> ShaderOutput {
      var result: ShaderOutput;
      result.position = attr0 + attr1 + vec4<f32>(f32(attr2.x), 0.0, 0.0, 0.0);
      result.out1 = attr0;
      return result;
    }
  `;
  const fsNeedsExtraVarying = `
    @group(1) @binding(0) var tex0: texture_2d<f32>;
    @group(1) @binding(1) var samp0: sampler;
    struct FragmentIn {
      @builtin(position) pos: vec4<f32>,
      @location(1) v1: vec4<f32>,
      @location(5) v5: vec4<f32>,
    }
    @fragment
    fn main(in: FragmentIn) -> @location(0) vec4<f32> {
      return textureSample(tex0, samp0, in.v1.xy + in.v5.xy);
    }
  `;

  const sixteenStreams = Array.from({ length: 16 }, (_, idx) => ({
    stride: idx === 12 ? 12 : 16,
    divisor: 0,
  }));

  const ram = new Uint8Array(65536);
  const b = new GpuCmdStreamBuilder(8192, true);
  b.createBufferPool(10, 0n, 4096n, 0)
    .createBufferPool(11, 0n, 4096n, 0)
    .createBufferPool(12, 0n, 4096n, 0)
    // Mipmapped 64x64 RT with excessive mip count (12 -> clamped to 7)
    .createTexture({
      texId: 100,
      poolId: 10,
      poolOffset: 0n,
      width: 64,
      height: 64,
      levels: 12,
      layers: 2,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2DArray,
    })
    // Mismatched 32x32 color and depth targets (must be skipped in 64x64 render pass)
    .createTexture({
      texId: 101,
      poolId: 10,
      poolOffset: 0n,
      width: 32,
      height: 32,
      levels: 1,
      layers: 1,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createTexture({
      texId: 102,
      poolId: 10,
      poolOffset: 0n,
      width: 32,
      height: 32,
      levels: 1,
      layers: 1,
      format: GpuFormat.D32Float,
      target: GpuTextureTarget.Tex2D,
    })
    // Unsupported ASTC texture on device without texture-compression-astc
    .createTexture({
      texId: 103,
      poolId: 10,
      poolOffset: 0n,
      width: 32,
      height: 32,
      levels: 1,
      layers: 1,
      format: GpuFormat.ASTC4x4Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    // Out-of-range mip upload and fallback-compressed upload must be safely ignored
    .uploadTexture({ texId: 100, mipLevel: 9, arrayLayer: 0, guestRamOffset: 0n, byteSize: 64n })
    .uploadTexture({ texId: 103, mipLevel: 0, arrayLayer: 0, guestRamOffset: 0n, byteSize: 64n })
    // Samplers: nearest mip must force maxAnisotropy=1, linear mip keeps maxAnisotropy=8
    .createSampler({ samplerId: 1, minFilter: 1, magFilter: 1, mipFilter: 0, maxAniso: 8 })
    .createSampler({ samplerId: 2, minFilter: 1, magFilter: 1, mipFilter: 1, maxAniso: 8 })
    // Non-WebGPU shader stages must be skipped cleanly
    .createShaderModule(50, GpuShaderStage.Geometry, 'invalid geometry wgsl {{{')
    .createShaderModule(51, GpuShaderStage.TessControl, 'invalid tess control {{{')
    .createShaderModule(52, GpuShaderStage.TessEval, 'invalid tess eval {{{')
    .createShaderModule(1, GpuShaderStage.Vertex, vsTwoInputs)
    .createShaderModule(2, GpuShaderStage.Fragment, fsNeedsExtraVarying)
    .setRenderTargets([100, 101], 102, 1280, 720)
    .setViewport(0, 0, 1280, 720, 0, 1)
    .setScissor(0, 0, 1280, 720)
    // 16 NVN streams, only stream 0 (@location 0) and stream 12 (@location 1, offset 8 + 8B > stride 12 -> widened to 16),
    // while @location 2 is missing and must be synthesized in a dummy vertex buffer slot!
    .setVertexFormat(
      [
        { location: 0, stream: 0, offset: 0, format: GpuFormat.RGBA32Float },
        { location: 0, stream: 0, offset: 0, format: GpuFormat.RGBA32Float }, // duplicate location ignored
        { location: 1, stream: 12, offset: 8, format: GpuFormat.RG32Float },
        { location: 20, stream: 15, offset: 0, format: GpuFormat.RGBA32Float }, // >= maxVertexAttributes ignored
      ],
      sixteenStreams,
    )
    .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 0, 10, 0n, 256n)
    .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 12, 11, 0n, 256n)
    .bindBuffer(GpuCmdOp.BindIndexBuffer, 0, 0, 12, 0n, 256n, GpuIndexType.Uint16)
    .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleStrip })
    // Indexed TriangleStrip uint16
    .drawElements(GpuTopology.TriangleStrip, GpuIndexType.Uint16, 4, 0n, 0, 0, 1)
    // Indexed TriangleStrip uint32 (must create distinct pipeline with stripIndexFormat='uint32')
    .drawElements(GpuTopology.TriangleStrip, GpuIndexType.Uint32, 4, 0n, 0, 0, 1)
    // Non-indexed TriangleStrip (must omit stripIndexFormat)
    .drawArrays(GpuTopology.TriangleStrip, 0, 4, 0, 1);

  const stream = b.finish();
  executor.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  // 1. Mip level clamping + single-mip attachmentView on mipmapped render target
  const tex100 = createdTextures.find((t) => t.label === 'tex-100');
  assert.ok(tex100, 'missing tex-100');
  assert.equal(tex100.mipLevelCount, 7, '64x64 mipLevelCount should be clamped from 12 to 7');
  assert.equal(renderPasses.length, 1);
  assert.equal(renderPasses[0].colorAttachments.length, 1, 'mismatched 32x32 color target should be skipped');
  assert.deepEqual(renderPasses[0].depthStencilAttachment?.view, {
    textureLabel: 'depth-proxy-102-64x64',
    dimension: '2d',
    baseMipLevel: 0,
    mipLevelCount: 1,
    baseArrayLayer: 0,
    arrayLayerCount: 1,
  }, 'mismatched 32x32 depth target should bind a 64x64 depth proxy');
  assert.deepEqual(renderPasses[0].colorAttachments[0].view, {
    textureLabel: 'tex-100',
    dimension: '2d',
    baseMipLevel: 0,
    mipLevelCount: 1,
    baseArrayLayer: 0,
    arrayLayerCount: 1,
  });
  // Viewport and scissor must clamp to actual active pass size (64x64), not rtState header (1280x720)
  assert.equal(viewports[0].w, 64);
  assert.equal(viewports[0].h, 64);
  assert.equal(scissors[0].w, 64);
  assert.equal(scissors[0].h, 64);

  // 2. UploadTexture skipped out-of-range mip on tex-100, and software-decoded ASTC on tex-103
  assert.equal(
    writeTextureCalls.filter((c) => c.dst.texture.label === 'tex-100').length,
    0,
  );
  assert.equal(
    writeTextureCalls.filter((c) => c.dst.texture.label === 'tex-103').length,
    1,
  );

  // 3. Sampler anisotropy check: nearest mip forces 1, linear mip keeps 8
  const samp1 = createdSamplers.find((s) => s.mipmapFilter === 'nearest' && s.maxAnisotropy === 1);
  const samp2 = createdSamplers.find((s) => s.maxAnisotropy === 8);
  assert.ok(samp1 && samp2);
  assert.equal(samp1.mipmapFilter, 'nearest');
  assert.equal(samp1.maxAnisotropy, 1);
  assert.equal(samp2.mipmapFilter, 'linear');
  assert.equal(samp2.maxAnisotropy, 8);

  // 4. Non-WebGPU stages skipped + fragment derivative_uniformity injected + VS inter-stage output patched
  assert.equal(
    createdShaders.some((s) => s.label.startsWith('shader-50') || s.label.startsWith('shader-51') || s.label.startsWith('shader-52')),
    false,
  );
  const fs2Mod = createdShaders.find((s) => s.label === 'shader-2-s1');
  assert.ok(fs2Mod && fs2Mod.code.startsWith('diagnostic(off, derivative_uniformity);'));

  // 5. Vertex compaction (16 NVN streams -> 3 compacted WebGPU slots: stream 0, stream 12, dummy slot for @location 2)
  const stripPipelines = createdPipelines.filter((p) => p.label === 'rp-v1-f2');
  assert.equal(stripPipelines.length, 3, 'expected uint16 strip, uint32 strip, and non-indexed strip pipelines');
  assert.equal(stripPipelines[0].primitive.topology, 'triangle-strip');
  assert.equal(stripPipelines[0].primitive.stripIndexFormat, 'uint16');
  assert.equal(stripPipelines[1].primitive.stripIndexFormat, 'uint32');
  assert.equal(stripPipelines[2].primitive.stripIndexFormat, undefined);

  const vbLayouts = stripPipelines[0].vertex.buffers;
  assert.equal(vbLayouts.length, 3);
  assert.equal(vbLayouts[0].arrayStride, 16);
  assert.deepEqual(vbLayouts[0].attributes, [{ shaderLocation: 0, offset: 0, format: 'float32x4' }]);
  assert.equal(vbLayouts[1].arrayStride, 16, 'stream 12 stride 12 should widen to 16 for offset 8 + 8B');
  assert.deepEqual(vbLayouts[1].attributes, [{ shaderLocation: 1, offset: 8, format: 'float32x2' }]);
  assert.equal(vbLayouts[2].arrayStride, 0);
  assert.equal(vbLayouts[2].stepMode, 'vertex');
  assert.deepEqual(vbLayouts[2].attributes, [{ shaderLocation: 2, offset: 0, format: 'uint32x4' }]);

  // Patched VS module adds @location(5) to satisfy FS FragmentIn
  assert.match(stripPipelines[0].vertex.module.code, /@location\(5\)\s+wasmnx_pad_out_5:\s*vec4<f32>/);

  // Verify vertex buffer slot remapping + dummy uniform buffer binding on draw 1
  const firstDrawVbs = vertexBufferBinds.slice(0, 3);
  assert.deepEqual(
    firstDrawVbs.map((v) => ({ slot: v.slot, label: v.label })),
    [
      { slot: 0, label: 'pool-10' },
      { slot: 1, label: 'pool-11' },
      { slot: 2, label: 'wasmnx-dummy-uniform' },
    ],
  );

  executor.destroy();
});

test('abi.hpp constants, CpuContext offsets, and WASM64 shared memory parity', () => {
  const abiHeader = readHeader('src/common/abi.hpp');
  assert.equal(VA_BITS, 35);
  assert.equal(VA_SIZE, 1n << 35n);
  assert.equal(PAGE_SHIFT, 12);
  assert.equal(PAGE_SIZE, 0x1000n);
  assert.equal(PAGE_MASK, 0xfffn);
  assert.equal(PAGE_TABLE_ENTRIES, 8_388_608n);
  assert.equal(PAGE_TABLE_BYTES, 64n * 1024n * 1024n);

  assert.equal(CODE_REGION_BASE, 0x0000_0000_0800_0000n);
  assert.equal(ALIAS_REGION_BASE, 0x0000_0002_0000_0000n);
  assert.equal(HEAP_REGION_BASE, 0x0000_0004_0000_0000n);
  assert.equal(STACK_REGION_BASE, 0x0000_0006_0000_0000n);
  assert.equal(TLS_REGION_BASE, 0x0000_0007_0000_0000n);
  assert.equal(INTERPOSE_REGION_BASE, 0x0000_0007_ff00_0000n);
  assert.equal(CPU_CONTEXT_POOL_BASE, 0x10000n);
  assert.equal(CPU_CONTEXT_STRIDE, 0x400n);
  assert.equal(MAX_THREADS, 256);
  assert.equal(GUEST_PHYS_ALLOC_BASE, 0x100000n);

  assert.equal(PTE_READ, 1n);
  assert.equal(PTE_WRITE, 2n);
  assert.equal(PTE_EXEC, 4n);
  assert.equal(PTE_VALID, 8n);
  assert.equal(PTE_ADDR_MASK, ~0xfffn);

  const offsetChecks = [
    ['kOffX', CPU_CTX_OFFSETS.X],
    ['kOffSp', CPU_CTX_OFFSETS.SP],
    ['kOffPc', CPU_CTX_OFFSETS.PC],
    ['kOffNzcv', CPU_CTX_OFFSETS.NZCV],
    ['kOffFpcr', CPU_CTX_OFFSETS.FPCR],
    ['kOffFpsr', CPU_CTX_OFFSETS.FPSR],
    ['kOffHaltReason', CPU_CTX_OFFSETS.HALT_REASON],
    ['kOffTpidr', CPU_CTX_OFFSETS.TPIDR],
    ['kOffTpidrro', CPU_CTX_OFFSETS.TPIDRRO],
    ['kOffExclAddr', CPU_CTX_OFFSETS.EXCL_ADDR],
    ['kOffExclValLo', CPU_CTX_OFFSETS.EXCL_VAL_LO],
    ['kOffExclValHi', CPU_CTX_OFFSETS.EXCL_VAL_HI],
    ['kOffExclState', CPU_CTX_OFFSETS.EXCL_STATE],
    ['kOffThreadId', CPU_CTX_OFFSETS.THREAD_ID],
    ['kOffDczid', CPU_CTX_OFFSETS.DCZID],
    ['kOffV', CPU_CTX_OFFSETS.V],
  ];

  for (const [cppName, tsVal] of offsetChecks) {
    const rx = new RegExp(`${cppName}\\s*=\\s*0x([0-9A-Fa-f]+)`);
    const match = abiHeader.match(rx);
    assert.ok(match, `Missing ${cppName} in abi.hpp`);
    assert.equal(tsVal, Number.parseInt(match[1], 16), `${cppName} offset mismatch`);
  }
  assert.match(abiHeader, /sizeof\(CpuContext\)\s*==\s*0x350/);
  assert.equal(CPU_CTX_OFFSETS.SIZE, 0x350);
  assert.equal(HostImport.Count, 18);
  assert.equal(HOST_IMPORT_NAMES.length, 18);
  assert.equal(HaltReason.MemFault, 4);
  assert.equal(FpHelperOp.F64MinNumeric, 45);

  // Node 24 supports both WASM64 shared memory and SIMD128 natively.
  assert.equal(probeWasm64SharedMemory(), true);
  assert.equal(probeWasmSimd(), true);

  const mem = new GuestMemorySpace(4, 16);
  assert.equal(mem.isWasm64, true);
  assert.equal(mem.isShared, true);
  assert.equal(mem.ptMemory.buffer.byteLength, Number(PAGE_TABLE_BYTES));

  const phys = mem.allocPhysicalPages(0x2000);
  mem.mapRange(CODE_REGION_BASE, phys, 0x2000n, PTE_READ | PTE_EXEC);
  const translated = mem.translate(CODE_REGION_BASE + 0x1234n);
  assert.ok(translated);
  assert.equal(translated.physAddr, phys + 0x1234n);
  assert.equal(translated.flags, PTE_READ | PTE_EXEC | PTE_VALID);

  const ctxOff = mem.initThreadContext(2, CODE_REGION_BASE, STACK_REGION_BASE + 0x10000n, TLS_REGION_BASE);
  assert.equal(ctxOff, CPU_CONTEXT_POOL_BASE + 2n * CPU_CONTEXT_STRIDE);
  const ramView = new DataView(mem.ramMemory.buffer);
  assert.equal(ramView.getBigUint64(Number(ctxOff) + CPU_CTX_OFFSETS.PC, true), CODE_REGION_BASE);
  assert.equal(ramView.getUint32(Number(ctxOff) + CPU_CTX_OFFSETS.THREAD_ID, true), 2);
  assert.equal(ramView.getBigUint64(Number(ctxOff) + CPU_CTX_OFFSETS.DCZID, true), 4n);
});

test('nso_format.hpp NSO0 and PFS0 header parsing', () => {
  assert.equal(NSO_MAGIC, 0x304f534e);
  assert.equal(MOD0_MAGIC, 0x30444f4d);
  assert.equal(PFS0_MAGIC, 0x30534650);

  const nso = new Uint8Array(NSO_HEADER_SIZE);
  const view = new DataView(nso.buffer);
  view.setUint32(0x00, NSO_MAGIC, true);
  view.setUint32(0x0c, 0x7, true);
  view.setUint32(0x10, 0x100, true);
  view.setUint32(0x14, 0x0, true);
  view.setUint32(0x18, 0x4000, true);
  view.setUint32(0x3c, 0x800, true);
  for (let i = 0; i < 0x20; i += 1) {
    nso[0x40 + i] = i;
  }

  const parsed = parseNsoHeader(nso);
  assert.ok(parsed);
  assert.equal(parsed.text.decompressedSize, 0x4000);
  assert.equal(parsed.text.compressed, true);
  assert.equal(parsed.bssSize, 0x800);
  assert.equal(parsed.buildIdHex.length, 64);
  assert.ok(parsed.buildIdHex.startsWith('0001020304050607'));

  // Minimal PFS0 container with 1 file "main.nca".
  const nameBytes = new TextEncoder().encode('main.nca\0');
  const pfs0 = new Uint8Array(16 + 24 + nameBytes.length + 16);
  const pView = new DataView(pfs0.buffer);
  pView.setUint32(0, PFS0_MAGIC, true);
  pView.setUint32(4, 1, true);
  pView.setUint32(8, nameBytes.length, true);
  pView.setBigUint64(16, 0n, true);
  pView.setBigUint64(24, 16n, true);
  pView.setUint32(32, 0, true);
  pfs0.set(nameBytes, 40);

  const entries = parsePfs0Header(pfs0);
  assert.ok(entries);
  assert.equal(entries.length, 1);
  assert.equal(entries[0].name, 'main.nca');
  assert.equal(entries[0].size, 16);
});

test('Tegra block-linear GOB deswizzle and 16-bit pixel conversion', () => {
  // Single 16x8 RGBA8 GOB (64 bytes wide x 8 rows = 512 bytes).
  const gob = new Uint8Array(512);
  // Intra-GOB mapping for x=0,y=0 -> byte offset 0; x=1 (byteX=4),y=0 -> offset 4; x=0,y=1 -> offset 16.
  gob.set([10, 20, 30, 40], 0);
  gob.set([50, 60, 70, 80], 4);
  gob.set([90, 100, 110, 120], 16);

  const linear = deswizzleTegraBlockLinear(gob, 16, 8, 4, 0);
  assert.deepEqual([...linear.subarray(0, 4)], [10, 20, 30, 40]);
  assert.deepEqual([...linear.subarray(4, 8)], [50, 60, 70, 80]);
  assert.deepEqual([...linear.subarray(64, 68)], [90, 100, 110, 120]);

  const rgb565 = new Uint8Array(4);
  const dv = new DataView(rgb565.buffer);
  dv.setUint16(0, 0xf800, true); // pure red
  dv.setUint16(2, 0x07e0, true); // pure green
  const rgba = convert16BitToRgba8(rgb565, 2, 'rgb565');
  assert.deepEqual([...rgba], [255, 0, 0, 255, 0, 255, 0, 255]);
});

test('WebGpuExecutor defers pool buffers, ignores multi-GiB virtual/physical pools, clamps huge textures, and frees VRAM on resetGuestResources', () => {
  globalThis.GPUBufferUsage ??= {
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
  globalThis.GPUTextureUsage ??= {
    COPY_SRC: 0x01,
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08,
    RENDER_ATTACHMENT: 0x10,
  };

  const createdBuffers = [];
  const destroyedBuffers = [];
  const createdTextures = [];
  const destroyedTextures = [];

  const mockDevice = {
    limits: {
      maxVertexBuffers: 8,
      maxVertexAttributes: 16,
      maxVertexBufferArrayStride: 2048,
      maxBufferSize: 256 * 1024 * 1024,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
      maxTextureDimension1D: 8192,
      maxTextureDimension2D: 8192,
      maxTextureDimension3D: 2048,
      maxTextureArrayLayers: 256,
    },
    features: new Set(),
    lost: new Promise(() => {}),
    addEventListener() {},
    createBuffer(desc) {
      const b = {
        label: desc.label ?? 'buf',
        size: desc.size,
        destroy() {
          destroyedBuffers.push(b.label);
        },
      };
      createdBuffers.push(b);
      return b;
    },
    createTexture(desc) {
      const t = {
        label: desc.label ?? 'tex',
        size: desc.size,
        createView() {
          return {};
        },
        destroy() {
          destroyedTextures.push(t.label);
        },
      };
      createdTextures.push(t);
      return t;
    },
    createSampler() {
      return {};
    },
    createShaderModule() {
      return {};
    },
    createRenderPipeline() {
      return { getBindGroupLayout: () => ({}) };
    },
    createCommandEncoder() {
      return {
        finish() {
          return {};
        },
      };
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {},
    },
  };

  const mockCtx = { getCurrentTexture: () => ({ createView: () => ({}) }) };
  const exec = new WebGpuExecutor({}, undefined, undefined);
  exec.initializeWithDevice(mockDevice, mockCtx, 'rgba8unorm', 'MockGPU');
  const baselineBufs = createdBuffers.length;

  const b = new GpuCmdStreamBuilder(2048, true);
  // 2 GiB NVN virtual pool (0x200), 512 MiB physical pool (0x100), 64 MiB texture-only pool (unused as buffer)
  b.createBufferPool(10, 0n, 2n * 1024n * 1024n * 1024n, 0x200)
    .createBufferPool(11, 0n, 512n * 1024n * 1024n, 0x100)
    .createBufferPool(12, 0n, 64n * 1024n * 1024n, 0x0)
    .createTexture({
      texId: 50,
      poolId: 12,
      poolOffset: 0n,
      width: 32768,
      height: 32768,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    });

  const ram = new Uint8Array(65536);
  const stream = b.finish();
  exec.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  // Zero guest GPUBuffers should have been allocated for virtual/physical/texture-only pools!
  assert.equal(createdBuffers.length, baselineBufs);

  // Huge texture should be clamped cleanly to <= 8192 and <= 128 MiB uncompressed footprint
  const tex50 = createdTextures.find((t) => t.label === 'tex-50');
  assert.ok(tex50);
  assert.ok(tex50.size.width <= 8192 && tex50.size.height <= 8192);
  assert.ok(tex50.size.width * tex50.size.height * 4 <= 128 * 1024 * 1024);

  // Now upload to a normal pool (triggers lazy allocation), then verify resetGuestResources destroys it + tex-50
  const b2 = new GpuCmdStreamBuilder(512, true);
  b2.uploadBufferData(12, 0n, 256n, 0n);
  const s2 = b2.finish();
  exec.executeStream(s2.buffer, ram, s2.byteOffset, s2.byteLength);
  assert.equal(createdBuffers.length, baselineBufs + 1);
  assert.equal(createdBuffers[baselineBufs].label, 'pool-12');

  exec.resetGuestResources();
  assert.ok(destroyedBuffers.includes('pool-12'));
  assert.ok(destroyedTextures.includes('tex-50'));
  assert.equal(exec.getStats().bufferPools, 0);
  assert.equal(exec.getStats().textures, 0);
  assert.equal(exec.isReady, true);
});

test('WebGpuExecutor remaps colliding VS/FS @group(0) bindings and decodes swizzled BC4/BC5', () => {
  globalThis.GPUBufferUsage ??= {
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
  globalThis.GPUTextureUsage ??= {
    COPY_SRC: 0x01,
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08,
    RENDER_ATTACHMENT: 0x10,
  };

  const shaderModules = [];
  const bindGroupCalls = [];
  const mockDevice = {
    lost: new Promise(() => {}),
    addEventListener() {},
    createBuffer(desc) {
      return { label: desc.label ?? 'buf', size: desc.size, usage: desc.usage, destroy() {} };
    },
    createTexture(desc) {
      return {
        label: desc.label ?? 'tex',
        size: desc.size,
        format: desc.format,
        usage: desc.usage,
        createView(vd = {}) {
          return { textureLabel: desc.label, dimension: vd.dimension ?? '2d' };
        },
        destroy() {},
      };
    },
    createSampler(desc) {
      return { label: desc.label ?? 'samp' };
    },
    createShaderModule(desc) {
      shaderModules.push(desc);
      return { label: desc.label ?? 'sm', code: desc.code };
    },
    createRenderPipeline(desc) {
      return {
        label: desc.label ?? 'rp',
        getBindGroupLayout(group) {
          return { pipelineLabel: desc.label ?? 'rp', group };
        },
      };
    },
    createComputePipeline(desc) {
      return { label: desc.label ?? 'cp', getBindGroupLayout: () => ({}) };
    },
    createBindGroup(desc) {
      bindGroupCalls.push(desc);
      return { layout: desc.layout, entries: desc.entries };
    },
    createCommandEncoder() {
      return {
        clearBuffer() {},
        copyBufferToBuffer() {},
        beginRenderPass() {
          return {
            setViewport() {},
            setScissorRect() {},
            setPipeline() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            setBindGroup() {},
            draw() {},
            drawIndexed() {},
            end() {},
          };
        },
        finish() {
          return {};
        },
      };
    },
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };

  const mockCtx = { getCurrentTexture: () => ({ createView: () => ({}) }) };
  const exec = new WebGpuExecutor({}, undefined, undefined);
  exec.initializeWithDevice(mockDevice, mockCtx, 'rgba8unorm', 'MockGPU');

  const vsWgsl = `
    @group(0) @binding(3) var<uniform> cb3: array<vec4<u32>, 16>;
    @vertex
    fn main(@location(0) pos: vec4<f32>) -> @builtin(position) vec4<f32> {
      return pos + vec4<f32>(f32(cb3[0].x), 0.0, 0.0, 0.0);
    }
  `;
  const fsWgsl = `
    @group(0) @binding(3) var<uniform> cb3: array<vec4<u32>, 2>;
    @fragment
    fn main() -> @location(0) vec4<f32> {
      return vec4<f32>(f32(cb3[0].x), 0.0, 0.0, 1.0);
    }
  `;

  const b = new GpuCmdStreamBuilder(2048, true);
  b.createBufferPool(1, 0n, 4096n, 0)
    .createBufferPool(2, 0n, 4096n, 0)
    .createTexture({
      texId: 1,
      poolId: 1,
      poolOffset: 0n,
      width: 1280,
      height: 720,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createShaderModule(1, GpuShaderStage.Vertex, vsWgsl)
    .createShaderModule(2, GpuShaderStage.Fragment, fsWgsl)
    .setRenderTargets([1], 0, 1280, 720)
    .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleList })
    .bindBuffer(GpuCmdOp.BindUniformBuffer, GpuShaderStage.Vertex, 3, 1, 0n, 256n)
    .bindBuffer(GpuCmdOp.BindUniformBuffer, GpuShaderStage.Fragment, 3, 2, 0n, 32n)
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1);

  const ram = new Uint8Array(65536);
  const s = b.finish();
  exec.executeStream(s.buffer, ram, s.byteOffset, s.byteLength);

  // Fragment shader should be remapped to @binding(67) so VS cb3 (pool-1) and FS cb3 (pool-2) do not collide!
  const remappedFs = shaderModules.find((m) => m.label.includes('remap'));
  assert.ok(remappedFs, 'expected remapped FS shader module for colliding cb3');
  assert.ok(remappedFs.code.includes('@group(0) @binding(67)'));

  const bg0 = bindGroupCalls.find((bg) => bg.layout.pipelineLabel === 'rp-v1-f2' && bg.layout.group === 0);
  assert.ok(bg0, 'expected group(0) bind group for rp-v1-f2');
  assert.deepEqual(bg0.entries.map((e) => e.binding), [3, 67]);
  assert.equal(bg0.entries[0].resource.buffer.label, 'pool-1');
  assert.equal(bg0.entries[1].resource.buffer.label, 'pool-2');

  // Verify BC4 and BC5 swizzle decoders (solid block: r0=200, r1=200 -> all pixels 200; g0=80, g1=80 -> 80)
  const bc4 = new Uint8Array([200, 200, 0, 0, 0, 0, 0, 0]);
  const rgba4 = decodeBc4ToRgba8(bc4, 4, 4, [1, 1, 1, 2]); // [One, One, One, R]
  assert.deepEqual([...rgba4.subarray(0, 4)], [255, 255, 255, 200]);

  const bc5 = new Uint8Array([200, 200, 0, 0, 0, 0, 0, 0, 80, 80, 0, 0, 0, 0, 0, 0]);
  const rgba5 = decodeBc5ToRgba8(bc5, 4, 4, [2, 2, 2, 3]); // [R, R, R, G]
  assert.deepEqual([...rgba5.subarray(0, 4)], [200, 200, 200, 80]);
});

test('WebGpuExecutor and WebGl2Executor isolate multi-process slots and composite alpha-blended overlay in one pass', () => {
  globalThis.GPUBufferUsage ??= {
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
  globalThis.GPUTextureUsage ??= {
    COPY_SRC: 0x01,
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08,
    RENDER_ATTACHMENT: 0x10,
  };

  const destroyedBuffers = [];
  const destroyedTextures = [];
  const createdPipelines = new Map();
  const bufferWrites = [];
  const swapPasses = [];

  const mockDevice = {
    lost: new Promise(() => {}),
    addEventListener() {},
    createBuffer(desc) {
      const buf = {
        label: desc.label ?? 'buf',
        size: desc.size,
        usage: desc.usage,
        destroy() {
          destroyedBuffers.push(buf.label);
        },
      };
      return buf;
    },
    createTexture(desc) {
      const tex = {
        label: desc.label ?? 'tex',
        size: desc.size,
        format: desc.format,
        usage: desc.usage,
        createView(vd = {}) {
          return { textureLabel: tex.label, dimension: vd.dimension ?? '2d' };
        },
        destroy() {
          destroyedTextures.push(tex.label);
        },
      };
      return tex;
    },
    createSampler(desc) {
      return { label: desc.label ?? 'samp' };
    },
    createShaderModule(desc) {
      return { label: desc.label ?? 'sm', code: desc.code };
    },
    createRenderPipeline(desc) {
      const rp = {
        label: desc.label ?? 'rp',
        desc,
        getBindGroupLayout(group) {
          return { pipelineLabel: rp.label, group };
        },
      };
      createdPipelines.set(rp.label, desc);
      return rp;
    },
    createComputePipeline(desc) {
      return { label: desc.label ?? 'cp', getBindGroupLayout: () => ({}) };
    },
    createBindGroup(desc) {
      return { layout: desc.layout, entries: desc.entries };
    },
    createCommandEncoder() {
      return {
        clearBuffer() {},
        copyBufferToBuffer() {},
        beginRenderPass(desc) {
          const isSwap = desc.colorAttachments?.[0]?.view?.textureLabel === 'swapchain';
          const record = {
            loadOp: desc.colorAttachments?.[0]?.loadOp,
            draws: [],
          };
          let curPipeline = null;
          let curBg0 = null;
          if (isSwap) {
            swapPasses.push(record);
          }
          return {
            setViewport() {},
            setScissorRect() {},
            setPipeline(p) {
              curPipeline = p.label;
            },
            setVertexBuffer() {},
            setIndexBuffer() {},
            setBindGroup(g, bg) {
              if (g === 0) curBg0 = bg;
            },
            draw(count) {
              if (isSwap) {
                record.draws.push({
                  pipeline: curPipeline,
                  count,
                  uniformLabel: curBg0?.entries?.[0]?.resource?.buffer?.label,
                  textureLabel: curBg0?.entries?.[1]?.resource?.textureLabel,
                });
              }
            },
            drawIndexed() {},
            end() {},
          };
        },
        finish() {
          return {};
        },
      };
    },
    queue: {
      writeBuffer(buf, offset, data) {
        const bytes =
          data instanceof ArrayBuffer
            ? new Uint8Array(data)
            : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        bufferWrites.push({ label: buf.label, offset, data: new Float32Array(bytes.slice().buffer) });
      },
      writeTexture() {},
      submit() {},
    },
  };

  const mockCtx = {
    getCurrentTexture() {
      return { createView: () => ({ textureLabel: 'swapchain' }) };
    },
  };

  const gpu = new WebGpuExecutor({});
  gpu.initializeWithDevice(mockDevice, mockCtx, 'bgra8unorm', 'MockGPU');

  // Verify alpha blit pipeline blend state is configured for Horizon premultiplied alpha compositing
  const alphaDesc = createdPipelines.get('wasmnx-present-blit-alpha-pipeline');
  assert.ok(alphaDesc, 'missing wasmnx-present-blit-alpha-pipeline');
  assert.deepEqual(alphaDesc.fragment.targets[0].blend, {
    color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
  });

  const ram = new Uint8Array(4096);
  const makeSlotFrameStream = (flipY) => {
    const b = new GpuCmdStreamBuilder(1024, true);
    b.createBufferPool(1, 0n, 1024n, 0)
      .uploadBufferData(1, 0n, 64n, 0n)
      .createTexture({
        texId: 1,
        poolId: 1,
        poolOffset: 0n,
        width: 1280,
        height: 720,
        format: GpuFormat.RGBA8Unorm,
        target: GpuTextureTarget.Tex2D,
      })
      .present(1, 0, 0, 1280, 720, 1, flipY ? GPU_PRESENT_FLAG_FLIP_Y : 0);
    return b.finish();
  };

  gpu.setForegroundSlot('qlaunch');
  gpu.setOverlaySlot('overlay', true);

  // 1. qlaunch creates poolId=1, texId=1 and presents (no flipY)
  gpu.setActiveSlot('qlaunch');
  const qStream = makeSlotFrameStream(false);
  gpu.executeStream(qStream.buffer, ram, qStream.byteOffset, qStream.byteLength);
  assert.equal(swapPasses.length, 1);
  assert.equal(swapPasses[0].draws.length, 1);
  assert.equal(swapPasses[0].draws[0].pipeline, 'wasmnx-present-blit-pipeline');
  assert.equal(swapPasses[0].draws[0].textureLabel, 'qlaunch:tex-1');

  // 2. overlay creates colliding poolId=1, texId=1 and presents (with FLIP_Y) -> single pass composites BOTH!
  gpu.setActiveSlot('overlay');
  const ovStream = makeSlotFrameStream(true);
  gpu.executeStream(ovStream.buffer, ram, ovStream.byteOffset, ovStream.byteLength);
  assert.equal(swapPasses.length, 2);
  assert.equal(swapPasses[1].loadOp, 'clear');
  assert.deepEqual(swapPasses[1].draws, [
    {
      pipeline: 'wasmnx-present-blit-pipeline',
      count: 3,
      uniformLabel: 'wasmnx-blit-params',
      textureLabel: 'qlaunch:tex-1',
    },
    {
      pipeline: 'wasmnx-present-blit-alpha-pipeline',
      count: 3,
      uniformLabel: 'wasmnx-overlay-blit-params',
      textureLabel: 'overlay:tex-1',
    },
  ]);

  // Verify separate uniform buffers preserved qlaunch flipY=false and overlay flipY=true without clobbering
  const fgWrite = bufferWrites.filter((w) => w.label === 'wasmnx-blit-params').at(-1);
  const ovWrite = bufferWrites.filter((w) => w.label === 'wasmnx-overlay-blit-params').at(-1);
  assert.deepEqual([...fgWrite.data], [0, 0, 1, 1]);
  assert.deepEqual([...ovWrite.data], [0, 1, 1, -1]);

  // 3. Backgrounded 'game' slot emits stray Present -> recorded without touching canvas swapchain
  gpu.setActiveSlot('game');
  const gStream = makeSlotFrameStream(false);
  gpu.executeStream(gStream.buffer, ram, gStream.byteOffset, gStream.byteLength);
  assert.equal(swapPasses.length, 2, 'backgrounded slot Present must not touch swapchain');

  // 4. Switching foreground to 'game' + compositeNow() composites game + visible overlay immediately
  gpu.setForegroundSlot('game');
  gpu.compositeNow();
  assert.equal(swapPasses.length, 3);
  assert.equal(swapPasses[2].draws.length, 2);
  assert.equal(swapPasses[2].draws[0].textureLabel, 'game:tex-1');
  assert.equal(swapPasses[2].draws[1].textureLabel, 'overlay:tex-1');

  // 5. resetSlot('overlay') destroys ONLY overlay resources and preserves qlaunch & game textures
  gpu.resetSlot('overlay');
  assert.ok(destroyedBuffers.includes('overlay:pool-1'));
  assert.ok(destroyedTextures.includes('overlay:tex-1'));
  assert.equal(destroyedBuffers.includes('qlaunch:pool-1'), false);
  assert.equal(destroyedTextures.includes('qlaunch:tex-1'), false);
  assert.equal(destroyedTextures.includes('game:tex-1'), false);
  assert.equal(gpu.getStats().textures, 2);

  // Switching foreground back to qlaunch + compositeNow() still renders qlaunch:tex-1 cleanly
  gpu.setForegroundSlot('qlaunch');
  gpu.compositeNow();
  assert.equal(swapPasses.length, 4);
  assert.equal(swapPasses[3].draws.length, 1);
  assert.equal(swapPasses[3].draws[0].textureLabel, 'qlaunch:tex-1');
  gpu.destroy();

  // Verify matching WebGl2Executor slot isolation and alpha-blended overlay compositing
  let nextGlId = 1;
  const glDeletedTextures = new Set();
  const glDeletedBuffers = new Set();
  const glBlitDraws = [];
  let glBlendEnabled = false;
  let glBoundTex = null;
  const glBlendFuncs = [];
  const mockGl = {
    drawingBufferWidth: 1280,
    drawingBufferHeight: 720,
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    RENDERER: 0x1f01,
    UNIFORM_BUFFER_OFFSET_ALIGNMENT: 0x8a34,
    MAX_TEXTURE_SIZE: 0x0d33,
    MAX_COLOR_ATTACHMENTS: 0x8cdf,
    MAX_VERTEX_ATTRIBS: 0x8869,
    MAX_COMBINED_TEXTURE_IMAGE_UNITS: 0x8b4d,
    MAX_UNIFORM_BUFFER_BINDINGS: 0x8a2f,
    UNIFORM_BUFFER: 0x8a11,
    COPY_WRITE_BUFFER: 0x8f37,
    ELEMENT_ARRAY_BUFFER: 0x8893,
    STATIC_DRAW: 0x88e4,
    DYNAMIC_DRAW: 0x88e8,
    DYNAMIC_COPY: 0x88ea,
    TEXTURE0: 0x84c0,
    TEXTURE_2D: 0x0de1,
    TEXTURE_CUBE_MAP: 0x8513,
    TEXTURE_2D_ARRAY: 0x8c1a,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    TEXTURE_WRAP_R: 0x8072,
    TEXTURE_MAX_LEVEL: 0x813d,
    TEXTURE_COMPARE_MODE: 0x884c,
    TEXTURE_COMPARE_FUNC: 0x884d,
    COMPARE_REF_TO_TEXTURE: 0x884e,
    NEAREST: 0x2600,
    LINEAR: 0x2601,
    CLAMP_TO_EDGE: 0x812f,
    RGBA: 0x1908,
    RGBA8: 0x8058,
    UNSIGNED_BYTE: 0x1401,
    DEPTH_COMPONENT16: 0x81a5,
    FRAMEBUFFER: 0x8d40,
    COLOR_BUFFER_BIT: 0x4000,
    SCISSOR_TEST: 0x0c11,
    DEPTH_TEST: 0x0b71,
    CULL_FACE: 0x0b44,
    BLEND: 0x0be2,
    LESS: 0x0201,
    ONE: 1,
    SRC_ALPHA: 0x0302,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    FUNC_ADD: 0x8006,
    TRIANGLES: 4,
    getExtension: () => null,
    getParameter: (p) => (p === 0x8a34 ? 256 : 16),
    createBuffer: () => ({ id: nextGlId++ }),
    deleteBuffer: (b) => { if (b) glDeletedBuffers.add(b.id); },
    bindBuffer() {},
    bufferData() {},
    bufferSubData() {},
    createTexture: () => ({ id: nextGlId++ }),
    deleteTexture: (t) => { if (t) glDeletedTextures.add(t.id); },
    activeTexture() {},
    bindTexture(_target, tex) {
      glBoundTex = tex;
    },
    texStorage2D() {},
    texStorage3D() {},
    texSubImage2D() {},
    texParameteri() {},
    createSampler: () => ({ id: nextGlId++ }),
    deleteSampler() {},
    bindSampler() {},
    samplerParameteri() {},
    createShader: () => ({ id: nextGlId++ }),
    deleteShader() {},
    shaderSource() {},
    compileShader() {},
    getShaderParameter: () => true,
    createProgram: () => ({ id: nextGlId++ }),
    deleteProgram() {},
    attachShader() {},
    linkProgram() {},
    getProgramParameter: () => true,
    useProgram() {},
    getUniformLocation: (_p, name) => ({ name }),
    uniform1i() {},
    uniform4f() {},
    createFramebuffer: () => ({ id: nextGlId++ }),
    deleteFramebuffer() {},
    bindFramebuffer() {},
    createVertexArray: () => ({ id: nextGlId++ }),
    deleteVertexArray() {},
    bindVertexArray() {},
    viewport() {},
    colorMask() {},
    clearColor() {},
    clear() {},
    enable(cap) {
      if (cap === mockGl.BLEND) glBlendEnabled = true;
    },
    disable(cap) {
      if (cap === mockGl.BLEND) glBlendEnabled = false;
    },
    blendFuncSeparate(...args) {
      glBlendFuncs.push(args);
    },
    blendEquationSeparate() {},
    drawArrays() {
      glBlitDraws.push({ texId: glBoundTex?.id ?? null, blend: glBlendEnabled });
    },
  };

  const glExec = new WebGl2Executor({ width: 1280, height: 720 });
  glExec.initializeWithContext(mockGl, 'MockGL2');
  glExec.setForegroundSlot('qlaunch');
  glExec.setOverlaySlot('overlay', true);

  glExec.setActiveSlot('qlaunch');
  glExec.executeStream(qStream.buffer, ram, qStream.byteOffset, qStream.byteLength);
  assert.equal(glBlitDraws.length, 1);
  const qGlTexId = glBlitDraws[0].texId;
  assert.equal(glBlitDraws[0].blend, false);

  glExec.setActiveSlot('overlay');
  glExec.executeStream(ovStream.buffer, ram, ovStream.byteOffset, ovStream.byteLength);
  assert.equal(glBlitDraws.length, 3);
  assert.equal(glBlitDraws[1].texId, qGlTexId);
  assert.equal(glBlitDraws[1].blend, false);
  const ovGlTexId = glBlitDraws[2].texId;
  assert.notEqual(ovGlTexId, qGlTexId);
  assert.equal(glBlitDraws[2].blend, true);
  assert.deepEqual(glBlendFuncs.at(-1), [
    mockGl.ONE,
    mockGl.ONE_MINUS_SRC_ALPHA,
    mockGl.ONE,
    mockGl.ONE_MINUS_SRC_ALPHA,
  ]);

  glExec.resetSlot('overlay');
  assert.equal(glDeletedTextures.has(ovGlTexId), true);
  assert.equal(glDeletedTextures.has(qGlTexId), false);
  assert.equal(glExec.getStats().textures, 1);
  glExec.compositeNow();
  assert.equal(glBlitDraws.length, 4);
  assert.equal(glBlitDraws[3].texId, qGlTexId);
  assert.equal(glBlitDraws[3].blend, false);
  glExec.destroy();
});

test('patchFragmentShaderForIntegerTargets bitcasts untyped colour outputs for integer targets', () => {
  const wgsl = [
    'struct ShaderOutput {',
    '  @location(0) color0: vec4<f32>,',
    '  @location(1) color1: vec4<f32>,',
    '  @builtin(frag_depth) depth: f32,',
    '}',
    'fn helper(result: f32) -> f32 { return result; }',
    '@fragment',
    'fn main(@builtin(position) frag_pos: vec4<f32>, @location(0) @interpolate(flat) attr0: vec4<f32>) -> ShaderOutput {',
    '  var result: ShaderOutput;',
    '  if (attr0.x > 0.0f) { result.color0 = vec4<f32>(1.0f); return result; }',
    '  result.color1 = frag_pos;',
    '  return result;',
    '}',
  ].join('\n');
  const patched = patchFragmentShaderForIntegerTargets(wgsl, 'ShaderOutput', new Map([[0, 'u32']]));
  assert.ok(patched);
  assert.match(patched, /struct ShaderOutput \{\n {2}color0: vec4<f32>,\n {2}color1: vec4<f32>,\n {2}depth: f32,\n\}/);
  assert.match(patched, /struct ShaderOutputWasmnxInt \{\n {2}@location\(0\) color0: vec4<u32>,\n {2}@location\(1\) color1: vec4<f32>,\n {2}@builtin\(frag_depth\) depth: f32,/);
  assert.match(patched, /o\.color0 = bitcast<vec4<u32>>\(r\.color0\);/);
  assert.match(patched, /o\.color1 = r\.color1;/);
  assert.match(patched, /\) -> ShaderOutputWasmnxInt \{/);
  assert.equal(patched.match(/return wasmnx_int_outputs\(result\);/g)?.length, 2);
  // Functions other than the entry point keep their own returns.
  assert.match(patched, /fn helper\(result: f32\) -> f32 \{ return result; \}/);
  assert.equal(patchFragmentShaderForIntegerTargets(wgsl, 'ShaderOutput', new Map()), null);
  assert.equal(patchFragmentShaderForIntegerTargets(wgsl, 'ShaderOutput', new Map([[3, 'i32']])), null);
});

test('patchVertexShaderForFragmentInputs reconciles @interpolate attributes and missing outputs', () => {
  const vsWgsl = `
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) attr0: vec4<f32>,
  @interpolate(flat) @location(1) attr1: vec4<f32>,
};
@vertex fn main() -> VsOut {
  var out: VsOut;
  return out;
}
`;
  const patched = patchVertexShaderForFragmentInputs(
    vsWgsl,
    'VsOut',
    [{ location: 2, wgslType: 'vec4<f32>', interpolateAttr: '@interpolate(linear)' }],
    [
      { location: 0, interpolateAttr: '@interpolate(linear)' },
      { location: 1, interpolateAttr: '' },
    ],
  );
  assert.ok(patched);
  assert.match(patched, /@location\(0\)\s+@interpolate\(linear\)\s+attr0:\s*vec4<f32>/);
  assert.match(patched, /@location\(1\)\s+attr1:\s*vec4<f32>/);
  assert.doesNotMatch(patched, /@interpolate\(flat\)/);
  assert.match(patched, /@location\(2\)\s+@interpolate\(linear\)\s+wasmnx_pad_out_2:\s*vec4<f32>/);
});

test('WebGpuExecutor clamps min/max blend factors to one, resolves TextureBinding|RenderAttachment feedback, and handles sRGB present & swizzled sub-rect copies', () => {
  globalThis.GPUBufferUsage ??= {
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
  globalThis.GPUTextureUsage ??= {
    COPY_SRC: 0x01,
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08,
    RENDER_ATTACHMENT: 0x10,
  };

  const createdTextures = [];
  const destroyedTextures = [];
  const createdPipelines = [];
  const copyTexCalls = [];
  const writeTextureCalls = [];
  const renderPassLog = [];
  let inRenderPass = false;

  const mockDevice = {
    lost: new Promise(() => {}),
    addEventListener() {},
    createBuffer(desc) {
      return { label: desc.label ?? 'buf', size: desc.size, usage: desc.usage, destroy() {} };
    },
    createTexture(desc) {
      const tex = {
        label: desc.label ?? 'tex',
        size: desc.size,
        mipLevelCount: desc.mipLevelCount ?? 1,
        format: desc.format,
        viewFormats: desc.viewFormats ?? [],
        usage: desc.usage,
        views: [],
        createView(vd = {}) {
          const v = { textureLabel: tex.label, format: vd.format ?? tex.format, ...vd };
          tex.views.push(v);
          return v;
        },
        destroy() {
          destroyedTextures.push(tex.label);
        },
      };
      createdTextures.push(tex);
      return tex;
    },
    createSampler(desc) {
      return { label: desc.label ?? 'samp' };
    },
    createShaderModule(desc) {
      return { label: desc.label ?? 'sm', code: desc.code };
    },
    createRenderPipeline(desc) {
      // Enforce WebGPU validation: min/max blend ops MUST use srcFactor='one' and dstFactor='one'
      for (const t of desc.fragment?.targets ?? []) {
        if (!t?.blend) continue;
        for (const comp of [t.blend.color, t.blend.alpha]) {
          if (comp.operation === 'min' || comp.operation === 'max') {
            assert.equal(comp.srcFactor, 'one', `blend op ${comp.operation} requires srcFactor='one'`);
            assert.equal(comp.dstFactor, 'one', `blend op ${comp.operation} requires dstFactor='one'`);
          }
        }
      }
      createdPipelines.push(desc);
      return {
        label: desc.label ?? 'rp',
        getBindGroupLayout(group) {
          return { pipelineLabel: desc.label ?? 'rp', group };
        },
      };
    },
    createComputePipeline(desc) {
      return { label: desc.label ?? 'cp', getBindGroupLayout: () => ({}) };
    },
    createBindGroup(desc) {
      return { layout: desc.layout, entries: desc.entries };
    },
    createCommandEncoder() {
      return {
        clearBuffer() {},
        copyBufferToBuffer() {},
        copyBufferToTexture() {},
        copyTextureToTexture(src, dst, size) {
          assert.equal(inRenderPass, false, 'copyTextureToTexture MUST run outside any render pass');
          copyTexCalls.push({
            src: src.texture.label,
            dst: dst.texture.label,
            srcMip: src.mipLevel ?? 0,
            dstMip: dst.mipLevel ?? 0,
            size,
          });
        },
        beginRenderPass(desc) {
          assert.equal(inRenderPass, false, 'nested render pass');
          inRenderPass = true;
          const colorTargets = (desc.colorAttachments ?? []).map((a) => ({
            textureLabel: a?.view?.textureLabel ?? null,
            loadOp: a?.loadOp ?? null,
          }));
          const depthTarget = desc.depthStencilAttachment
            ? {
                textureLabel: desc.depthStencilAttachment.view?.textureLabel ?? null,
                depthLoadOp: desc.depthStencilAttachment.depthLoadOp ?? null,
              }
            : null;
          const passRec = { colorTargets, depthTarget, draws: [] };
          renderPassLog.push(passRec);
          let curBg0 = null;
          let curBg1 = null;
          return {
            setViewport() {},
            setScissorRect() {},
            setPipeline() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            setBindGroup(group, bg) {
              if (group === 0) curBg0 = bg;
              if (group === 1) curBg1 = bg;
            },
            draw(count) {
              const sampledTexLabels = (curBg1?.entries ?? [])
                .map((e) => e.resource?.textureLabel)
                .filter(Boolean);
              const blitTexView = curBg0?.entries?.[1]?.resource ?? null;
              // Enforce WebGPU synchronization scope hazard rule: sampled texture != active render attachment
              for (const st of sampledTexLabels) {
                for (const ct of colorTargets) {
                  assert.notEqual(
                    st,
                    ct.textureLabel,
                    `TextureBinding|RenderAttachment hazard on color attachment ${st}`,
                  );
                }
                if (depthTarget) {
                  assert.notEqual(
                    st,
                    depthTarget.textureLabel,
                    `TextureBinding|RenderAttachment hazard on depth attachment ${st}`,
                  );
                }
              }
              passRec.draws.push({ kind: 'draw', count, sampledTexLabels, blitTexView });
            },
            drawIndexed(count) {
              const sampledTexLabels = (curBg1?.entries ?? [])
                .map((e) => e.resource?.textureLabel)
                .filter(Boolean);
              for (const st of sampledTexLabels) {
                for (const ct of colorTargets) {
                  assert.notEqual(
                    st,
                    ct.textureLabel,
                    `TextureBinding|RenderAttachment hazard on color attachment ${st}`,
                  );
                }
                if (depthTarget) {
                  assert.notEqual(
                    st,
                    depthTarget.textureLabel,
                    `TextureBinding|RenderAttachment hazard on depth attachment ${st}`,
                  );
                }
              }
              passRec.draws.push({ kind: 'drawIndexed', count, sampledTexLabels });
            },
            end() {
              inRenderPass = false;
            },
          };
        },
        finish() {
          return {};
        },
      };
    },
    queue: {
      writeBuffer() {},
      writeTexture(dst, data, layout, size) {
        writeTextureCalls.push({
          texLabel: dst.texture.label,
          origin: dst.origin,
          mipLevel: dst.mipLevel ?? 0,
          bytes: new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice(),
          layout,
          size,
        });
      },
      submit() {},
    },
  };

  const mockCtx = { getCurrentTexture: () => ({ createView: () => ({ textureLabel: 'swapchain' }) }) };
  const exec = new WebGpuExecutor({});
  exec.initializeWithDevice(mockDevice, mockCtx, 'bgra8unorm', 'StrictHazardGPU');
  exec.setActiveSlot('applet');
  exec.setForegroundSlot('applet');

  const vsWgsl = `
    @vertex
    fn main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
      return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
  `;
  const fsColorSampleWgsl = `
    @group(1) @binding(0) var srcTex: texture_2d<f32>;
    @group(1) @binding(1) var srcSamp: sampler;
    @fragment
    fn main() -> @location(0) vec4<f32> {
      return textureSample(srcTex, srcSamp, vec2<f32>(0.5, 0.5));
    }
  `;
  const fsDepthSampleWgsl = `
    @group(1) @binding(0) var depthTex: texture_depth_2d;
    @group(1) @binding(1) var depthSamp: sampler_comparison;
    @fragment
    fn main() -> @location(0) vec4<f32> {
      let d = textureSampleCompare(depthTex, depthSamp, vec2<f32>(0.5, 0.5), 0.5);
      return vec4<f32>(d, d, d, 1.0);
    }
  `;

  // Pack NVN swizzle [One, One, One, R] (1, 1, 1, 2) for R8 font glyph atlas
  const a8SwizzleFlags = ((1 << 31) | (1 << 16) | (1 << 19) | (1 << 22) | (2 << 25)) >>> 0;

  const ram = new Uint8Array(65536);
  // 2x2 R8 glyph sub-rect pixels: [0x10, 0x80, 0xc0, 0xff]
  ram.set([0x10, 0x80, 0xc0, 0xff], 256);

  const b = new GpuCmdStreamBuilder(8192, true);
  b.createBufferPool(1, 0n, 4096n, 0)
    .createTexture({
      texId: 27,
      poolId: 1,
      poolOffset: 0n,
      width: 256,
      height: 256,
      format: GpuFormat.RGBA8UnormSrgb,
      target: GpuTextureTarget.Tex2D,
    })
    .createTexture({
      texId: 28,
      poolId: 1,
      poolOffset: 0n,
      width: 256,
      height: 256,
      levels: 5,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createTexture({
      texId: 29,
      poolId: 1,
      poolOffset: 0n,
      width: 256,
      height: 256,
      format: GpuFormat.D24UnormS8Uint,
      target: GpuTextureTarget.Tex2D,
    })
    .createTexture({
      texId: 30,
      poolId: 1,
      poolOffset: 0n,
      width: 256,
      height: 256,
      format: GpuFormat.D32Float,
      target: GpuTextureTarget.Tex2D,
    })
    .createTexture({
      texId: 31,
      poolId: 1,
      poolOffset: 0n,
      width: 16,
      height: 16,
      format: GpuFormat.R8Unorm,
      target: GpuTextureTarget.Tex2D,
      flags: a8SwizzleFlags,
    })
    .createSampler({ samplerId: 1 })
    .createSampler({ samplerId: 2, compareMode: 1, compareFunc: 1 })
    .createShaderModule(1, GpuShaderStage.Vertex, vsWgsl)
    .createShaderModule(2, GpuShaderStage.Fragment, fsColorSampleWgsl)
    .createShaderModule(3, GpuShaderStage.Fragment, fsDepthSampleWgsl)
    .bindBuffer(GpuCmdOp.BindIndexBuffer, 0, 0, 1, 0n, 64n, GpuIndexType.Uint16)
    // 1. Test nn::ui2d alpha=Max(SrcAlpha, OneMinusSrcAlpha) and color=Add(SrcAlpha, OneMinusSrcAlpha)
    .setRenderTargets([27], 29, 256, 256)
    .clearColor(0, 0.1, 0.2, 0.3, 1.0)
    .setPipelineState({
      vsId: 1,
      fsId: 2,
      topology: GpuTopology.TriangleList,
      blendEnable: 1,
      blendSrcRgb: 4, // src-alpha
      blendDstRgb: 5, // one-minus-src-alpha
      blendOpRgb: 0, // add
      blendSrcA: 4, // src-alpha -> MUST clamp to 'one' for 'max'
      blendDstA: 5, // one-minus-src-alpha -> MUST clamp to 'one' for 'max'
      blendOpA: 4, // max
    })
    // Draw 1: normal sampling of tex-28 into tex-27
    .bindTextureSampler(GpuShaderStage.Fragment, 0, 28, 1)
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1)
    // Draw 2 (DrawArrays feedback hazard): sample tex-27 while tex-27 is active color RT!
    .bindTextureSampler(GpuShaderStage.Fragment, 0, 27, 1)
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1)
    // Draw 3 (DrawElements feedback hazard + color=Min clamp): sample tex-27 again -> reuses feedback copy!
    .setPipelineState({
      vsId: 1,
      fsId: 2,
      topology: GpuTopology.TriangleList,
      blendEnable: 1,
      blendSrcRgb: 4, // src-alpha -> MUST clamp to 'one' for 'min'
      blendDstRgb: 6, // dst-alpha -> MUST clamp to 'one' for 'min'
      blendOpRgb: 3, // min
      blendSrcA: 1, // one
      blendDstA: 5, // one-minus-src-alpha
      blendOpA: 0, // add
    })
    .drawElements(GpuTopology.TriangleList, GpuIndexType.Uint16, 3, 0n, 0, 0, 1)
    // Draw 4 (D24S8 depth attachment feedback): sample depth tex-29 while bound -> binds dummy depth view!
    .setPipelineState({ vsId: 1, fsId: 3, topology: GpuTopology.TriangleList })
    .bindTextureSampler(GpuShaderStage.Fragment, 0, 29, 2)
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1)
    // Draw 5 (D32F depth attachment feedback): sample depth tex-30 while bound -> copies to feedbackCopy!
    .setRenderTargets([27], 30, 256, 256)
    .bindTextureSampler(GpuShaderStage.Fragment, 0, 30, 2)
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1)
    // Draw 6: switch RT to tex-28 and sample tex-27 normally -> must bind tex-27 directly (not stale feedback)!
    .setRenderTargets([28], 0, 256, 256)
    .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleList })
    .bindTextureSampler(GpuShaderStage.Fragment, 0, 27, 1)
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1)
    // Present sRGB tex-27 -> must bind non-sRGB presentView ('rgba8unorm') to 'bgra8unorm' swapchain!
    .present(27, 0, 0, 256, 256, 1, 0);

  const stream = b.finish();
  exec.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  // Test swizzled R8 CopyBufferToTexture sub-rect into tex-31 at (4, 6) in one stream with UploadBufferData
  const upBuf = new GpuCmdStreamBuilder(256, false)
    .uploadBufferData(1, 256n, 4n, 256n)
    .finish();
  const cpyPkt = new Uint8Array(GPU_CMD_SIZES.CopyBufferToTexture);
  const cpyView = new DataView(cpyPkt.buffer);
  cpyView.setUint16(0, GpuCmdOp.CopyBufferToTexture, true);
  cpyView.setUint32(4, GPU_CMD_SIZES.CopyBufferToTexture, true);
  const co = GPU_CMD_OFFSETS.CopyBufferToTexture;
  cpyView.setUint32(co.srcPool, 1, true);
  cpyView.setUint32(co.dstTex, 31, true);
  cpyView.setBigUint64(co.srcOff, 256n, true);
  cpyView.setUint32(co.x, 4, true);
  cpyView.setUint32(co.y, 6, true);
  cpyView.setUint32(co.z, 0, true);
  cpyView.setUint32(co.w, 2, true);
  cpyView.setUint32(co.h, 2, true);
  cpyView.setUint32(co.d, 1, true);
  cpyView.setUint32(co.mip, 0, true);
  cpyView.setUint32(co.layer, 0, true);
  const cpyStream = new Uint8Array(upBuf.byteLength + cpyPkt.byteLength);
  cpyStream.set(upBuf, 0);
  cpyStream.set(cpyPkt, upBuf.byteLength);
  exec.executeStream(cpyStream.buffer, ram, cpyStream.byteOffset, cpyStream.byteLength);

  // 1. Verify min/max blend pipelines were clamped cleanly
  const maxAlphaPipe = createdPipelines.find(
    (p) => p.fragment?.targets?.[0]?.blend?.alpha?.operation === 'max',
  );
  assert.ok(maxAlphaPipe, 'expected max alpha blend pipeline');
  assert.deepEqual(maxAlphaPipe.fragment.targets[0].blend, {
    color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'max' },
  });
  const minColorPipe = createdPipelines.find(
    (p) => p.fragment?.targets?.[0]?.blend?.color?.operation === 'min',
  );
  assert.ok(minColorPipe, 'expected min color blend pipeline');
  assert.deepEqual(minColorPipe.fragment.targets[0].blend, {
    color: { srcFactor: 'one', dstFactor: 'one', operation: 'min' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
  });

  // 2. Verify feedback copy allocation, reuse, copy timing, loadOp='load', and cache isolation
  const fbTextures27 = createdTextures.filter((t) => t.label === 'applet:tex-27-feedback');
  assert.equal(fbTextures27.length, 1, 'tex-27 feedbackCopy must be lazily created once and reused');
  assert.equal(
    fbTextures27[0].usage,
    GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  );
  assert.equal(
    copyTexCalls.filter((c) => c.src === 'applet:tex-27' && c.dst === 'applet:tex-27-feedback').length,
    2,
    'expected feedback copy before both DrawArrays and DrawElements feedback draws',
  );
  // Pass 0: initial ClearColor + Draw 1 (loadOp='clear'); Pass 1 & 2: feedback draws re-opened with loadOp='load'
  assert.equal(renderPassLog[0].colorTargets[0].loadOp, 'clear');
  assert.deepEqual(renderPassLog[0].draws[0].sampledTexLabels, ['applet:tex-28']);
  assert.equal(renderPassLog[1].colorTargets[0].loadOp, 'load');
  assert.deepEqual(renderPassLog[1].draws[0].sampledTexLabels, ['applet:tex-27-feedback']);
  assert.equal(renderPassLog[2].colorTargets[0].loadOp, 'load');
  assert.deepEqual(renderPassLog[2].draws[0].sampledTexLabels, ['applet:tex-27-feedback']);
  // Draw 4 (D24S8 feedback) bound dummy depth texture without copying
  assert.equal(renderPassLog[2].draws[1].sampledTexLabels[0], 'wasmnx-dummy-tex-2d:d');
  // Draw 5 (D32F feedback) copied depth tex-30 to applet:tex-30-feedback
  assert.equal(
    copyTexCalls.filter((c) => c.src === 'applet:tex-30' && c.dst === 'applet:tex-30-feedback').length,
    1,
  );
  assert.deepEqual(renderPassLog[3].draws[0].sampledTexLabels, ['applet:tex-30-feedback']);
  // Draw 6 (normal sampling of tex-27 into tex-28) bound applet:tex-27 directly
  assert.deepEqual(renderPassLog[4].draws[0].sampledTexLabels, ['applet:tex-27']);

  // 3. Verify sRGB texture created with viewFormats=['rgba8unorm'] and Present used non-sRGB presentView
  const tex27 = createdTextures.find((t) => t.label === 'applet:tex-27');
  assert.deepEqual(tex27.viewFormats, ['rgba8unorm']);
  const swapPass = renderPassLog.find((p) => p.colorTargets[0]?.textureLabel === 'swapchain');
  assert.ok(swapPass, 'expected swapchain present pass');
  assert.equal(swapPass.draws[0].blitTexView.textureLabel, 'applet:tex-27');
  assert.equal(swapPass.draws[0].blitTexView.format, 'rgba8unorm');

  // 4. Verify mipmapped texture tex-28 (levels=5) restricts initial sampling view to mipLevelCount=1
  const tex28 = createdTextures.find((t) => t.label === 'applet:tex-28');
  assert.equal(tex28.mipLevelCount, 5);
  const tex28SamplingView = tex28.views.find((v) => v.baseArrayLayer === undefined);
  assert.equal(tex28SamplingView.mipLevelCount, 1);

  // 5. Verify swizzled R8 CopyBufferToTexture sub-rect expanded to RGBA8 [255,255,255,r] at (4, 6)
  const glyphWrite = writeTextureCalls.find((w) => w.texLabel === 'applet:tex-31');
  assert.ok(glyphWrite, 'expected CPU-expanded writeTexture for swizzled R8 CopyBufferToTexture');
  assert.deepEqual(glyphWrite.origin, { x: 4, y: 6, z: 0 });
  assert.deepEqual(glyphWrite.size, { width: 2, height: 2, depthOrArrayLayers: 1 });
  assert.deepEqual(
    [...glyphWrite.bytes.subarray(0, 16)],
    [255, 255, 255, 0x10, 255, 255, 255, 0x80, 255, 255, 255, 0xc0, 255, 255, 255, 0xff],
  );

  // 6. Verify DestroyTexture cleans up feedbackCopy cleanly
  const bDestroy = new GpuCmdStreamBuilder(256, true);
  bDestroy.destroyTexture(27);
  const sDestroy = bDestroy.finish();
  exec.executeStream(sDestroy.buffer, ram, sDestroy.byteOffset, sDestroy.byteLength);
  assert.ok(destroyedTextures.includes('applet:tex-27'));
  assert.ok(destroyedTextures.includes('applet:tex-27-feedback'));

  exec.resetGuestResources();
  assert.ok(destroyedTextures.includes('applet:tex-30-feedback'));
  exec.destroy();
});

test('WebGpuExecutor.readbackTexture unpads 256-byte aligned rows and cleans up staging buffer', async () => {
  globalThis.GPUBufferUsage = {
    MAP_READ: 0x0001,
    COPY_SRC: 0x0004,
    COPY_DST: 0x0008,
    INDEX: 0x0010,
    VERTEX: 0x0020,
    UNIFORM: 0x0040,
    STORAGE: 0x0080,
  };
  globalThis.GPUTextureUsage = {
    COPY_SRC: 0x01,
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    RENDER_ATTACHMENT: 0x10,
  };
  globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
  globalThis.GPUMapMode = { READ: 1, WRITE: 2 };

  let readbackCopies = [];
  let stagingUnmapped = 0;
  let stagingDestroyed = 0;

  const mockDevice = {
    features: new Set(),
    limits: { maxTextureDimension2D: 8192 },
    createBuffer(desc) {
      const storage = new Uint8Array(desc.size);
      return {
        label: desc.label,
        size: desc.size,
        usage: desc.usage,
        _storage: storage,
        async mapAsync() {},
        getMappedRange(offset = 0, size = desc.size) {
          return storage.buffer.slice(offset, offset + size);
        },
        unmap() {
          stagingUnmapped += 1;
        },
        destroy() {
          if (desc.label?.includes('readback-tex-')) {
            stagingDestroyed += 1;
          }
        },
      };
    },
    createTexture(desc) {
      return {
        label: desc.label,
        width: desc.size.width,
        height: desc.size.height,
        format: desc.format,
        usage: desc.usage,
        createView() {
          return { textureLabel: desc.label };
        },
        destroy() {},
      };
    },
    createSampler() {
      return {};
    },
    createShaderModule() {
      return {};
    },
    createRenderPipeline() {
      return { getBindGroupLayout: () => ({}) };
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return {
            setPipeline() {},
            setViewport() {},
            setScissorRect() {},
            setBindGroup() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            draw() {},
            drawIndexed() {},
            end() {},
          };
        },
        copyTextureToBuffer(src, dst, copySize) {
          readbackCopies.push({ src, dst, copySize });
          const bpr = dst.bytesPerRow;
          for (let r = 0; r < copySize.height; r += 1) {
            for (let c = 0; c < copySize.width; c += 1) {
              const off = r * bpr + c * 4;
              dst.buffer._storage[off + 0] = r * 10 + c;
              dst.buffer._storage[off + 1] = 0x55;
              dst.buffer._storage[off + 2] = 0xaa;
              dst.buffer._storage[off + 3] = 0xff;
            }
          }
        },
        finish() {
          return {};
        },
      };
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {},
    },
  };

  const mockCanvas = {
    width: 1280,
    height: 720,
    getContext() {
      return {
        configure() {},
        getCurrentTexture() {
          return { createView: () => ({}) };
        },
      };
    },
  };

  const exec = new WebGpuExecutor(mockCanvas);
  exec.initializeWithDevice(mockDevice, mockCanvas.getContext(), 'bgra8unorm');
  exec.setActiveSlot('applet');

  const ram = new Uint8Array(64 * 1024);
  const stream = new GpuCmdStreamBuilder(512, true)
    .createTexture({
      texId: 42,
      poolId: 0,
      poolOffset: 0n,
      width: 4,
      height: 3,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .finish();
  exec.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  // Switch active slot away to verify readbackTexture resolves by slotId independently
  exec.setActiveSlot('game');
  const pixels = await exec.readbackTexture('applet', 42, 0, 0, 4, 3, 0, 0);
  assert.ok(pixels instanceof Uint8Array);
  assert.equal(pixels.byteLength, 4 * 3 * 4);
  assert.equal(readbackCopies.length, 1);
  assert.equal(readbackCopies[0].dst.bytesPerRow, 256);
  // Row 0, col 0 -> [0, 0x55, 0xaa, 0xff]; Row 2, col 3 -> [23, 0x55, 0xaa, 0xff]
  assert.deepEqual([...pixels.subarray(0, 4)], [0, 0x55, 0xaa, 0xff]);
  assert.deepEqual([...pixels.subarray((2 * 4 + 3) * 4, (2 * 4 + 4) * 4)], [23, 0x55, 0xaa, 0xff]);
  assert.equal(stagingUnmapped, 1);
  assert.equal(stagingDestroyed, 1);
  exec.destroy();
});

test('WebGpuExecutor bounces same-buffer CopyBufferToBuffer through scratch buffer', () => {
  globalThis.GPUBufferUsage ??= {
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
  globalThis.GPUTextureUsage ??= {
    COPY_SRC: 0x01,
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08,
    RENDER_ATTACHMENT: 0x10,
  };

  const copies = [];
  const destroyedLabels = [];
  const mockDevice = {
    lost: new Promise(() => {}),
    addEventListener() {},
    createBuffer(desc) {
      const buf = {
        label: desc.label ?? 'buf',
        size: desc.size,
        usage: desc.usage,
        destroy() {
          destroyedLabels.push(buf.label);
        },
      };
      return buf;
    },
    createTexture(desc) {
      return {
        label: desc.label,
        createView() {
          return { textureLabel: desc.label };
        },
        destroy() {},
      };
    },
    createSampler() {
      return {};
    },
    createShaderModule() {
      return {};
    },
    createRenderPipeline() {
      return { getBindGroupLayout: () => ({}) };
    },
    createCommandEncoder() {
      return {
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          assert.notEqual(src, dst, 'WebGPU forbids copyBufferToBuffer with src === dst');
          copies.push({ src: src.label, srcOff, dst: dst.label, dstOff, size });
        },
        finish() {
          return {};
        },
      };
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {},
    },
  };

  const mockCanvas = {
    width: 1280,
    height: 720,
    getContext() {
      return {
        configure() {},
        getCurrentTexture() {
          return { createView: () => ({}) };
        },
      };
    },
  };

  const exec = new WebGpuExecutor(mockCanvas);
  exec.initializeWithDevice(mockDevice, mockCanvas.getContext(), 'bgra8unorm');

  const ram = new Uint8Array(64 * 1024);
  const stream = new GpuCmdStreamBuilder(512, true)
    .createBufferPool(1, 0n, 4096n, 0)
    .createBufferPool(2, 4096n, 4096n, 0)
    // Same-pool copy (different offsets): must bounce via scratch buffer
    .copyBufferToBuffer(1, 512n, 1, 256n, 112n)
    // Same-pool identical-offset no-op: must emit zero copies
    .copyBufferToBuffer(1, 256n, 1, 256n, 112n)
    // Cross-pool copy: direct single copyBufferToBuffer
    .copyBufferToBuffer(1, 0n, 2, 128n, 64n)
    .finish();

  exec.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  assert.equal(copies.length, 3);
  assert.deepEqual(copies[0], {
    src: 'pool-1',
    srcOff: 512,
    dst: 'wasmnx-copy-buffer-scratch',
    dstOff: 0,
    size: 112,
  });
  assert.deepEqual(copies[1], {
    src: 'wasmnx-copy-buffer-scratch',
    srcOff: 0,
    dst: 'pool-1',
    dstOff: 256,
    size: 112,
  });
  assert.deepEqual(copies[2], {
    src: 'pool-1',
    srcOff: 0,
    dst: 'pool-2',
    dstOff: 128,
    size: 64,
  });

  exec.destroy();
  assert.ok(destroyedLabels.includes('wasmnx-copy-buffer-scratch'));
});

test('WebGpuExecutor patches integer vertex attributes and isolates RW compute storage with writeback', () => {
  globalThis.GPUBufferUsage ??= {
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
  globalThis.GPUTextureUsage ??= {
    COPY_SRC: 0x01,
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08,
    RENDER_ATTACHMENT: 0x10,
  };

  // 1. Direct unit check of patchVertexShaderForVertexFormats
  const skinnedVs = `
struct ShaderOutput { @builtin(position) pos: vec4<f32>, }
@vertex
fn main(@location(0) attr0: vec4<f32>, @location(7) attr7: vec4<f32>, @location(11) attr11: vec4<f32>) -> ShaderOutput {
  var result: ShaderOutput;
  let bone = bitcast<u32>(attr11.x);
  result.pos = attr0 + vec4<f32>(f32(bone));
  return result;
}
`;
  const patchedVs = patchVertexShaderForVertexFormats(skinnedVs, [
    { location: 7, targetScalar: 'u32' },
    { location: 11, targetScalar: 'u32' },
  ]);
  assert.ok(patchedVs);
  assert.match(patchedVs, /@location\(7\)\s+wasmnx_vi_7:\s*vec4<u32>/);
  assert.match(patchedVs, /@location\(11\)\s+wasmnx_vi_11:\s*vec4<u32>/);
  assert.match(patchedVs, /let attr7: vec4<f32> = bitcast<vec4<f32>>\(wasmnx_vi_7\);/);
  assert.match(patchedVs, /let attr11: vec4<f32> = bitcast<vec4<f32>>\(wasmnx_vi_11\);/);

  // 2. End-to-end WebGpuExecutor test:
  //    (a) Depth-only draw (fsId=0) with RGBA8Uint bound to @location(11) vec4<f32>
  //    (b) Compute pass sharing pool-1 across Uniform, Storage(read), and Storage(read_write)
  const csWgsl = `
@group(0) @binding(0) var<uniform> cb0: array<vec4<u32>, 16>;
@group(0) @binding(16) var<storage, read_write> sb0: array<u32>;
@group(0) @binding(19) var<storage, read> sb3: array<u32>;
@compute @workgroup_size(32, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  sb0[gid.x] = sb3[gid.x] + cb0[0u].x;
}
`;
  const bindings = parseWgslBindings(csWgsl);
  assert.equal(bindings.find((b) => b.binding === 16)?.writable, true);
  assert.equal(bindings.find((b) => b.binding === 19)?.writable, false);

  const createdShaderCodes = [];
  const createdPipelines = [];
  const computeBindGroups = [];
  const copies = [];
  const destroyedLabels = [];
  const mockDevice = {
    lost: new Promise(() => {}),
    addEventListener() {},
    createBuffer(desc) {
      const buf = {
        label: desc.label ?? 'buf',
        size: desc.size,
        usage: desc.usage,
        destroy() {
          destroyedLabels.push(buf.label);
        },
      };
      return buf;
    },
    createTexture(desc) {
      return {
        label: desc.label,
        createView() {
          return { textureLabel: desc.label };
        },
        destroy() {},
      };
    },
    createSampler() {
      return {};
    },
    createShaderModule(desc) {
      createdShaderCodes.push({ label: desc.label, code: desc.code });
      return { label: desc.label, code: desc.code };
    },
    createRenderPipeline(desc) {
      createdPipelines.push(desc);
      return { label: desc.label, getBindGroupLayout: () => ({}) };
    },
    createComputePipeline(desc) {
      return { label: desc.label, getBindGroupLayout: () => ({}) };
    },
    createBindGroup(desc) {
      return { layout: desc.layout, entries: desc.entries };
    },
    createCommandEncoder() {
      return {
        clearBuffer() {},
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          assert.notEqual(src, dst);
          copies.push({ src: src.label, srcOff, dst: dst.label, dstOff, size });
        },
        beginRenderPass() {
          return {
            setPipeline() {},
            setViewport() {},
            setScissorRect() {},
            setBindGroup() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            draw() {},
            drawIndexed() {},
            end() {},
          };
        },
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup(group, bg) {
              if (group === 0) computeBindGroups.push(bg);
            },
            dispatchWorkgroups() {},
            end() {},
          };
        },
        finish() {
          return {};
        },
      };
    },
    queue: {
      writeBuffer() {},
      writeTexture() {},
      submit() {},
    },
  };

  const mockCanvas = {
    width: 1280,
    height: 720,
    getContext() {
      return {
        configure() {},
        getCurrentTexture() {
          return { createView: () => ({}) };
        },
      };
    },
  };

  const exec = new WebGpuExecutor(mockCanvas);
  exec.initializeWithDevice(mockDevice, mockCanvas.getContext(), 'bgra8unorm');

  const ram = new Uint8Array(64 * 1024);
  const stream = new GpuCmdStreamBuilder(4096, true)
    .createBufferPool(1, 0n, 8192n, 0)
    .createTexture({
      texId: 10,
      poolId: 0,
      poolOffset: 0n,
      width: 64,
      height: 64,
      format: GpuFormat.D32Float,
      target: GpuTextureTarget.Tex2D,
    })
    .createShaderModule(78, GpuShaderStage.Vertex, skinnedVs)
    .createShaderModule(68, GpuShaderStage.Compute, csWgsl)
    // (a) Depth-only draw with RGBA8Uint at location 11
    .setRenderTargets([], 10, 64, 64)
    .setVertexFormat(
      [
        { location: 0, stream: 0, offset: 0, format: GpuFormat.RGBA32Float },
        { location: 7, stream: 0, offset: 16, format: GpuFormat.RGBA8Uint },
        { location: 11, stream: 0, offset: 20, format: GpuFormat.RGBA8Uint },
      ],
      [{ stride: 24, divisor: 0 }],
    )
    .setPipelineState({ vsId: 78, fsId: 0, topology: GpuTopology.TriangleList })
    .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 0, 1, 0n, 256n)
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1)
    // (b) Compute pass binding cb0 (unaligned), sb3 (read, pool-1), sb0 (read_write, pool-1)
    .bindBuffer(GpuCmdOp.BindUniformBuffer, GpuShaderStage.Compute, 0, 1, 16n, 256n)
    .bindBuffer(GpuCmdOp.BindStorageBuffer, GpuShaderStage.Compute, 0, 1, 512n, 128n)
    .bindBuffer(GpuCmdOp.BindStorageBuffer, GpuShaderStage.Compute, 3, 1, 1024n, 128n)
    .dispatchCompute(68, 1, 1, 1)
    .finish();

  exec.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  // Verify patched VS module was used in depth-only pipeline rp-v78-f0
  const rp78 = createdPipelines.find((p) => p.label === 'rp-v78-f0');
  assert.ok(rp78);
  assert.match(rp78.vertex.module.code, /@location\(11\)\s+wasmnx_vi_11:\s*vec4<u32>/);

  // Verify compute pass isolated RW binding 16 onto its own scratch buffer (no aliasing with pool-1 or uniform-staging!)
  assert.equal(computeBindGroups.length, 1);
  const g0 = computeBindGroups[0].entries;
  const eCb0 = g0.find((e) => e.binding === 0);
  const eSb0 = g0.find((e) => e.binding === 16);
  const eSb3 = g0.find((e) => e.binding === 19);
  assert.ok(eCb0 && eSb0 && eSb3);
  assert.equal(eSb0.resource.buffer.label, 'wasmnx-rw-storage-scratch-16');
  assert.notEqual(eSb0.resource.buffer, eCb0.resource.buffer);
  assert.notEqual(eSb0.resource.buffer, eSb3.resource.buffer);

  // Verify pre-dispatch copy (pool-1 -> scratch-16) AND post-dispatch writeback (scratch-16 -> pool-1)
  const toScratch = copies.find(
    (c) => c.src === 'pool-1' && c.srcOff === 512 && c.dst === 'wasmnx-rw-storage-scratch-16' && c.size === 128,
  );
  const fromScratch = copies.find(
    (c) => c.src === 'wasmnx-rw-storage-scratch-16' && c.dst === 'pool-1' && c.dstOff === 512 && c.size === 128,
  );
  assert.ok(toScratch, 'expected pre-compute copy into RW scratch buffer');
  assert.ok(fromScratch, 'expected post-compute writeback from RW scratch buffer to pool-1');

  exec.destroy();
  assert.ok(destroyedLabels.includes('wasmnx-rw-storage-scratch-16'));
});

test('WebGpuExecutor attaches noop writeMask:0 fragment state for depth-only draws on color render passes', () => {
  globalThis.GPUBufferUsage ??= {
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
  globalThis.GPUTextureUsage ??= {
    COPY_SRC: 0x01,
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08,
    RENDER_ATTACHMENT: 0x10,
  };

  const createdPipelines = [];
  const mockDevice = {
    lost: new Promise(() => {}),
    addEventListener() {},
    createBuffer(desc) {
      return { label: desc.label ?? 'buf', size: desc.size, usage: desc.usage, destroy() {} };
    },
    createTexture(desc) {
      return {
        label: desc.label,
        createView: () => ({ textureLabel: desc.label }),
        destroy() {},
      };
    },
    createSampler: () => ({}),
    createShaderModule(desc) {
      return { label: desc.label, code: desc.code };
    },
    createRenderPipeline(desc) {
      createdPipelines.push(desc);
      return { label: desc.label, getBindGroupLayout: () => ({}) };
    },
    createBindGroup(desc) {
      return { layout: desc.layout, entries: desc.entries };
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return {
            setPipeline() {},
            setViewport() {},
            setScissorRect() {},
            setBindGroup() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            draw() {},
            end() {},
          };
        },
        finish: () => ({}),
      };
    },
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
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

  const vsWgsl = `
@vertex
fn main(@location(0) pos: vec4<f32>) -> @builtin(position) vec4<f32> {
  return pos;
}
`;
  const ram = new Uint8Array(64 * 1024);
  const stream = new GpuCmdStreamBuilder(2048, true)
    .createBufferPool(1, 0n, 4096n, 0)
    .createTexture({
      texId: 1,
      poolId: 0,
      poolOffset: 0n,
      width: 128,
      height: 128,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createTexture({
      texId: 2,
      poolId: 0,
      poolOffset: 0n,
      width: 128,
      height: 128,
      format: GpuFormat.D24UnormS8Uint,
      target: GpuTextureTarget.Tex2D,
    })
    .createShaderModule(1, GpuShaderStage.Vertex, vsWgsl)
    .setRenderTargets([1], 2, 128, 128)
    .setVertexFormat(
      [{ location: 0, stream: 0, offset: 0, format: GpuFormat.RGBA32Float }],
      [{ stride: 16, divisor: 0 }],
    )
    .setPipelineState({ vsId: 1, fsId: 0, topology: GpuTopology.TriangleList, depthTest: 1, depthWrite: 1 })
    .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 0, 1, 0n, 64n)
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1)
    .finish();

  exec.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  const rp = createdPipelines.find((p) => p.label === 'rp-v1-f0');
  assert.ok(rp);
  assert.ok(rp.fragment, 'depth-only draw on a color render pass must include noop fragment state');
  assert.equal(rp.fragment.module.label, 'wasmnx-noop-fs');
  assert.deepEqual(rp.fragment.targets, [{ format: 'rgba8unorm', writeMask: 0 }]);
  exec.destroy();
});

test('RG11B10Float HDR render targets stay renderable with or without rg11b10ufloat-renderable', () => {
  // Verify bit-exact R11G11B10F -> RGBA16F unpacking: R=1.0 (0x3c0), G=2.0 (0x400), B=0.5 (0x1c0).
  const src = new Uint8Array(4);
  new DataView(src.buffer).setUint32(0, 0x3c0 | (0x400 << 11) | (0x1c0 << 22), true);
  const dst = convertRg11b10FloatToRgba16Float(src, 1);
  const dv = new DataView(dst.buffer);
  assert.equal(dv.getUint16(0, true), 0x3c00); // R = 1.0f16
  assert.equal(dv.getUint16(2, true), 0x4000); // G = 2.0f16
  assert.equal(dv.getUint16(4, true), 0x3800); // B = 0.5f16
  assert.equal(dv.getUint16(6, true), 0x3c00); // A = 1.0f16

  for (const hasFeature of [false, true]) {
    const createdTextures = [];
    const renderPasses = [];
    const mockDevice = {
      features: new Set(hasFeature ? ['rg11b10ufloat-renderable'] : []),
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
      createCommandEncoder() {
        return {
          beginRenderPass(desc) {
            renderPasses.push(desc);
            return {
              setPipeline() {},
              setViewport() {},
              setScissorRect() {},
              setBindGroup() {},
              setVertexBuffer() {},
              draw() {},
              end() {},
            };
          },
          finish: () => ({}),
        };
      },
      queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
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
    const ram = new Uint8Array(64 * 1024);
    const stream = new GpuCmdStreamBuilder(2048, true)
      .createTexture({
        texId: 50,
        poolId: 0,
        poolOffset: 0n,
        width: 320,
        height: 180,
        format: GpuFormat.RG11B10Float,
        target: GpuTextureTarget.Tex2D,
      })
      .setRenderTargets([50], 0, 320, 180)
      .clearColor(0, 0.1, 0.2, 0.3, 1.0)
      .finish();
    exec.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

    const tex = createdTextures.find((t) => t.label === 'tex-50');
    assert.ok(tex);
    assert.equal(tex.format, hasFeature ? 'rg11b10ufloat' : 'rgba16float');
    assert.ok((tex.usage & GPUTextureUsage.RENDER_ATTACHMENT) !== 0);
    assert.equal(renderPasses.length, 1);
    assert.equal(renderPasses[0].colorAttachments.length, 1);
    assert.ok(renderPasses[0].colorAttachments[0]?.view);
    exec.destroy();
  }
});

test('WebGpuExecutor swizzles R16Float textures to rgba16float and resolves depth-as-color views', () => {
  // 1. Verify expandFloatToSwizzledRgba16f maps R16F with NVN swizzle (R, R, R, R) -> (0x3c00 x 4).
  const r16Src = new Uint8Array(2);
  new DataView(r16Src.buffer).setUint16(0, 0x3c00, true); // 1.0f16
  const expanded = expandFloatToSwizzledRgba16f(r16Src, 1, 1, 2, 'r16f', [2, 2, 2, 2]);
  const dv = new DataView(expanded.buffer);
  assert.equal(dv.getUint16(0, true), 0x3c00);
  assert.equal(dv.getUint16(2, true), 0x3c00);
  assert.equal(dv.getUint16(4, true), 0x3c00);
  assert.equal(dv.getUint16(6, true), 0x3c00);

  // 2. Verify CreateTexture promotes swizzled R16Float to rgba16float AND depth bound to texture_2d<f32>
  //    resolves into a filterable r32float texture rather than binding wasmnx-dummy-tex2d.
  const createdTextures = [];
  const createdPipelines = [];
  const boundGroup1Views = [];
  const mockDevice = {
    features: new Set(['float32-filterable']),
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
    createRenderPipeline(desc) {
      createdPipelines.push(desc);
      return { ...desc, getBindGroupLayout: () => ({}) };
    },
    createBindGroup(desc) {
      return { layout: desc.layout, entries: desc.entries };
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return {
            setPipeline() {},
            setViewport() {},
            setScissorRect() {},
            setBindGroup(idx, bg) {
              if (idx === 1) {
                for (const e of bg.entries) {
                  if (e.resource?.textureLabel) {
                    boundGroup1Views.push({ binding: e.binding, label: e.resource.textureLabel });
                  }
                }
              }
            },
            setVertexBuffer() {},
            draw() {},
            end() {},
          };
        },
        finish: () => ({}),
      };
    },
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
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

  const vsWgsl = `
@vertex
fn main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}
`;
  const fsWgsl = `
@group(1) @binding(0) var tex0: texture_2d<f32>;
@group(1) @binding(1) var samp0: sampler;
@fragment
fn main() -> @location(0) vec4<f32> {
  return textureSample(tex0, samp0, vec2<f32>(0.5, 0.5));
}
`;
  const ram = new Uint8Array(64 * 1024);
  // Pack NVN swizzle (R, R, R, R) = (2, 2, 2, 2) with bit 31 set
  const swizzleRRRR = ((1 << 31) | (2 << 16) | (2 << 19) | (2 << 22) | (2 << 25)) >>> 0;
  const stream = new GpuCmdStreamBuilder(4096, true)
    .createTexture({
      texId: 10,
      poolId: 0,
      poolOffset: 0n,
      width: 16,
      height: 16,
      format: GpuFormat.R16Float,
      target: GpuTextureTarget.Tex2D,
      flags: swizzleRRRR,
    })
    .createTexture({
      texId: 11,
      poolId: 0,
      poolOffset: 0n,
      width: 64,
      height: 64,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createTexture({
      texId: 12,
      poolId: 0,
      poolOffset: 0n,
      width: 64,
      height: 64,
      format: GpuFormat.D24UnormS8Uint,
      target: GpuTextureTarget.Tex2D,
    })
    .createSampler(1, 1, 1, 2, 2, 2, 0, 0, 1000, 0, 0)
    .createShaderModule(1, GpuShaderStage.Vertex, vsWgsl)
    .createShaderModule(2, GpuShaderStage.Fragment, fsWgsl)
    .setRenderTargets([11], 12, 64, 64)
    .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleList })
    .bindTextureSampler(GpuShaderStage.Fragment, 0, 12, 1)
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1)
    .finish();

  exec.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  const swizzledR16 = createdTextures.find((t) => t.label === 'tex-10');
  assert.ok(swizzledR16);
  assert.equal(swizzledR16.format, 'rgba16float');

  const depthColorTex = createdTextures.find((t) => t.label === 'tex-12-depth-color');
  assert.ok(depthColorTex, 'depth texture sampled via texture_2d<f32> must resolve into depth-color texture');
  assert.equal(depthColorTex.format, 'r32float');
  assert.ok(
    createdPipelines.some((p) => p.label === 'wasmnx-depth-to-color-r32float'),
    'must create depth-to-color resolve pipeline',
  );
  assert.ok(
    boundGroup1Views.some((b) => b.binding === 0 && b.label === 'tex-12-depth-color'),
    'bind group 1 binding 0 must bind resolved depth-color texture instead of dummy',
  );
  exec.destroy();
});

test('WebGpuExecutor honors SetRenderTargets sRGB/UNORM color view format overrides', () => {
  const createdTextures = [];
  const createdPipelines = [];
  const boundPipelines = [];
  const renderPasses = [];
  const mockDevice = {
    features: new Set(),
    createBuffer: (desc) => ({ label: desc.label ?? '', size: desc.size, destroy() {} }),
    createTexture(desc) {
      createdTextures.push(desc);
      return {
        label: desc.label ?? '',
        format: desc.format,
        usage: desc.usage,
        createView: (vd = {}) => ({
          textureLabel: desc.label ?? '',
          format: vd.format ?? desc.format,
          ...vd,
        }),
        destroy() {},
      };
    },
    createSampler: (desc) => ({ ...desc }),
    createShaderModule: (desc) => ({ label: desc.label ?? '', code: desc.code }),
    createRenderPipeline(desc) {
      createdPipelines.push(desc);
      return { ...desc, getBindGroupLayout: () => ({}) };
    },
    createBindGroup: (desc) => ({ layout: desc.layout, entries: desc.entries }),
    createCommandEncoder() {
      return {
        beginRenderPass(desc) {
          renderPasses.push(desc);
          return {
            setPipeline(p) {
              boundPipelines.push(p);
            },
            setViewport() {},
            setScissorRect() {},
            setBindGroup() {},
            setVertexBuffer() {},
            draw() {},
            end() {},
          };
        },
        finish: () => ({}),
      };
    },
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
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

  const vsWgsl = `
@vertex
fn main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}
`;
  const fsWgsl = `
@fragment
fn main() -> @location(0) vec4<f32> {
  return vec4<f32>(0.2, 0.3, 0.9, 1.0);
}
`;
  const ram = new Uint8Array(4096);
  const stream = new GpuCmdStreamBuilder(4096, true)
    .createTexture({
      texId: 27,
      poolId: 0,
      poolOffset: 0n,
      width: 1280,
      height: 720,
      format: GpuFormat.RGBA8UnormSrgb,
      target: GpuTextureTarget.Tex2D,
    })
    .createTexture({
      texId: 28,
      poolId: 0,
      poolOffset: 0n,
      width: 1280,
      height: 720,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createShaderModule(1, GpuShaderStage.Vertex, vsWgsl)
    .createShaderModule(2, GpuShaderStage.Fragment, fsWgsl)
    .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleList })
    // Pass 1: 3D draw into sRGB texture with default sRGB format
    .setRenderTargets([27], 0, 1280, 720)
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1)
    // Pass 2: 2D UI draw into same sRGB texture with UNORM view format override
    .setRenderTargets([27], 0, 1280, 720, [GpuFormat.RGBA8Unorm])
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1)
    // Pass 3: UNORM texture with sRGB view format override
    .setRenderTargets([28], 0, 1280, 720, [GpuFormat.RGBA8UnormSrgb])
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1)
    .finish();

  exec.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  const srgbTex = createdTextures.find((t) => t.label === 'tex-27');
  assert.deepEqual(srgbTex?.viewFormats, ['rgba8unorm']);
  const unormTex = createdTextures.find((t) => t.label === 'tex-28');
  assert.deepEqual(unormTex?.viewFormats, ['rgba8unorm-srgb']);

  assert.equal(renderPasses.length, 3, 'view format switch must start a new render pass');
  assert.equal(renderPasses[0].colorAttachments[0]?.view?.format, 'rgba8unorm-srgb');
  assert.equal(renderPasses[1].colorAttachments[0]?.view?.format, 'rgba8unorm');
  assert.equal(renderPasses[2].colorAttachments[0]?.view?.format, 'rgba8unorm-srgb');

  const drawPipelines = createdPipelines.filter(
    (p) => p.label?.includes('rp-v1-f2') && p.fragment?.targets?.[0]?.format,
  );
  assert.equal(drawPipelines.length, 2, 'Pass 3 should reuse the cached rgba8unorm-srgb pipeline');
  assert.equal(drawPipelines[0].fragment.targets[0].format, 'rgba8unorm-srgb');
  assert.equal(drawPipelines[1].fragment.targets[0].format, 'rgba8unorm');
  assert.deepEqual(
    boundPipelines.map((p) => p.fragment?.targets?.[0]?.format),
    ['rgba8unorm-srgb', 'rgba8unorm', 'rgba8unorm-srgb'],
  );
  exec.destroy();
});

test('WebGpuExecutor batches disjoint UploadBufferData without splitting render pass and splits on WAR overlap', () => {
  let renderPassCount = 0;
  let stagingWrites = 0;
  const submittedBatches = [];

  const mockDevice = {
    features: new Set(),
    limits: { maxStorageBufferBindingSize: 128 * 1024 * 1024, maxVertexBuffers: 16 },
    addEventListener() {},
    createBuffer(desc) {
      return { label: desc.label ?? '', size: desc.size, usage: desc.usage, destroy() {} };
    },
    createTexture(desc) {
      return {
        label: desc.label ?? '',
        width: desc.size.width,
        height: desc.size.height,
        format: desc.format,
        createView: () => ({}),
        destroy() {},
      };
    },
    createSampler() {
      return {};
    },
    createShaderModule() {
      return {};
    },
    createRenderPipeline(desc) {
      return {
        label: desc.label,
        getBindGroupLayout: () => ({}),
      };
    },
    createBindGroup() {
      return {};
    },
    createCommandEncoder(desc) {
      const label = desc?.label ?? '';
      const ops = [];
      return {
        label,
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          ops.push({ op: 'copyB2B', src: src.label, srcOff, dst: dst.label, dstOff, size });
        },
        beginRenderPass() {
          renderPassCount += 1;
          ops.push({ op: 'beginRenderPass' });
          return {
            setViewport() {},
            setScissorRect() {},
            setPipeline() {},
            setVertexBuffer() {},
            setIndexBuffer() {},
            setBindGroup() {},
            draw() { ops.push({ op: 'draw' }); },
            drawIndexed() { ops.push({ op: 'drawIndexed' }); },
            end() { ops.push({ op: 'endRenderPass' }); },
          };
        },
        finish() {
          return { label, ops };
        },
      };
    },
    queue: {
      writeBuffer(buf) {
        if (buf.label === 'wasmnx-buffer-upload-staging') {
          stagingWrites += 1;
        }
      },
      writeTexture() {},
      submit(cmdBufs) {
        submittedBatches.push(cmdBufs);
      },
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

  const vsWgsl = `
struct Ubo { color: vec4<f32> };
@group(0) @binding(3) var<uniform> ubo: Ubo;
@vertex
fn main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  return vec4<f32>(ubo.color.x, 0.0, 0.0, 1.0);
}
`;
  const fsWgsl = `
@fragment
fn main() -> @location(0) vec4<f32> {
  return vec4<f32>(0.2, 0.8, 0.4, 1.0);
}
`;
  const ram = new Uint8Array(16384);
  const b = new GpuCmdStreamBuilder(16384, true)
    .createBufferPool(1, 0n, 4096n, 0)
    .createTexture({
      texId: 10,
      poolId: 0,
      poolOffset: 0n,
      width: 640,
      height: 360,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createShaderModule(1, GpuShaderStage.Vertex, vsWgsl)
    .createShaderModule(2, GpuShaderStage.Fragment, fsWgsl)
    .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleList })
    .setRenderTargets([10], 0, 640, 360);

  // 10 draws reading 10 disjoint 256-byte UBO slices in pool 1 -> MUST stay in 1 render pass!
  for (let i = 0; i < 10; i += 1) {
    const off = BigInt(i * 256);
    b.uploadBufferData(1, off, 64n, off)
      .bindBuffer(GpuCmdOp.BindUniformBuffer, GpuShaderStage.Vertex, 3, 1, off, 64n)
      .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1);
  }
  const stream1 = b.finish();
  exec.executeStream(stream1.buffer, ram, stream1.byteOffset, stream1.byteLength);

  assert.equal(renderPassCount, 1, '10 disjoint UploadBufferData draws must not split render pass');
  assert.equal(stagingWrites, 1, '10 disjoint uploads must coalesce into 1 queue.writeBuffer');
  assert.equal(submittedBatches.length, 1);
  assert.equal(submittedBatches[0].length, 2, 'must submit [uploadEncoder, renderEncoder]');
  assert.equal(submittedBatches[0][0].label, 'wasmnx-upload');
  assert.equal(submittedBatches[0][0].ops.length, 10);

  // Now verify WAR hazard: overwriting offset 0 after Draw 0 read offset 0 MUST split the pass!
  renderPassCount = 0;
  stagingWrites = 0;
  submittedBatches.length = 0;
  const b2 = new GpuCmdStreamBuilder(4096, true)
    .setRenderTargets([10], 0, 640, 360)
    .uploadBufferData(1, 0n, 64n, 0n)
    .bindBuffer(GpuCmdOp.BindUniformBuffer, GpuShaderStage.Vertex, 3, 1, 0n, 64n)
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1)
    .uploadBufferData(1, 0n, 64n, 256n)
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1);
  const stream2 = b2.finish();
  exec.executeStream(stream2.buffer, ram, stream2.byteOffset, stream2.byteLength);

  assert.equal(renderPassCount, 2, 'overlapping WAR upload must split render pass for exact ordering');
  assert.equal(stagingWrites, 1, 'both uploads still coalesce into 1 staging writeBuffer');
  exec.destroy();
});

test('WebGpuExecutor pads undersized instanced vertex buffers and expands divisor > 1 via compute', () => {
  globalThis.GPUBufferUsage ??= {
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
  globalThis.GPUTextureUsage ??= {
    COPY_SRC: 0x01,
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08,
    RENDER_ATTACHMENT: 0x10,
  };

  const boundVbs = [];
  const copies = [];
  let computeDispatches = 0;
  const destroyedLabels = [];

  const mockDevice = {
    lost: new Promise(() => {}),
    addEventListener() {},
    createBuffer(desc) {
      return {
        label: desc.label ?? 'buf',
        size: desc.size,
        usage: desc.usage,
        destroy() {
          destroyedLabels.push(desc.label ?? 'buf');
        },
      };
    },
    createTexture(desc) {
      return {
        label: desc.label,
        createView: () => ({ textureLabel: desc.label }),
        destroy() {},
      };
    },
    createSampler: () => ({}),
    createShaderModule: (desc) => ({ label: desc.label, code: desc.code }),
    createRenderPipeline: (desc) => ({ label: desc.label, getBindGroupLayout: () => ({}) }),
    createComputePipeline: (desc) => ({ label: desc.label, getBindGroupLayout: () => ({}) }),
    createBindGroup: (desc) => ({ layout: desc.layout, entries: desc.entries }),
    createCommandEncoder() {
      return {
        clearBuffer() {},
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          copies.push({ src: src.label, srcOff, dst: dst.label, dstOff, size });
        },
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {
              computeDispatches += 1;
            },
            end() {},
          };
        },
        beginRenderPass() {
          return {
            setPipeline() {},
            setViewport() {},
            setScissorRect() {},
            setBindGroup() {},
            setVertexBuffer(slot, buf, off, size) {
              boundVbs.push({ slot, label: buf.label, off, size });
            },
            draw() {},
            end() {},
          };
        },
        finish: () => ({}),
      };
    },
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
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

  const vsWgsl = `
@vertex
fn main(@location(0) inst: vec4<f32>) -> @builtin(position) vec4<f32> {
  return inst;
}
`;
  const fsWgsl = `
@fragment
fn main() -> @location(0) vec4<f32> {
  return vec4<f32>(1.0);
}
`;
  const ram = new Uint8Array(64 * 1024);
  const stream = new GpuCmdStreamBuilder(4096, true)
    .createBufferPool(1, 0n, 4096n, 0)
    .createTexture({
      texId: 10,
      poolId: 0,
      poolOffset: 0n,
      width: 640,
      height: 360,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createShaderModule(1, GpuShaderStage.Vertex, vsWgsl)
    .createShaderModule(2, GpuShaderStage.Fragment, fsWgsl)
    .setRenderTargets([10], 0, 640, 360)
    .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleStrip })
    // Case 1: MK8DX undersized instanced VB (bound size 208, Draw(4, 3620, 0, 0) needs 57920)
    .setVertexFormat(
      [{ location: 0, stream: 0, offset: 0, format: GpuFormat.RGBA32Float }],
      [{ stride: 16, divisor: 1 }],
    )
    .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 0, 1, 0n, 208n)
    .drawArrays(GpuTopology.TriangleStrip, 0, 4, 0, 3620)
    // Case 2: divisor > 1 (bound size 16, divisor=13, Draw(4, 13, 0, 0) needs 208 expanded via compute)
    .setVertexFormat(
      [{ location: 0, stream: 0, offset: 0, format: GpuFormat.RGBA32Float }],
      [{ stride: 16, divisor: 13 }],
    )
    .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 0, 1, 0n, 16n)
    .drawArrays(GpuTopology.TriangleStrip, 0, 4, 0, 13)
    .finish();

  exec.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  assert.equal(boundVbs.length, 2);
  assert.equal(boundVbs[0].label, 'wasmnx-vb-scratch-0');
  assert.equal(boundVbs[0].size, 3620 * 16);
  assert.ok(
    copies.some((c) => c.src === 'pool-1' && c.dst === 'wasmnx-vb-scratch-0' && c.size === 208),
    'undersized instanced VB must copy valid prefix into zero-padded scratch buffer',
  );
  assert.equal(boundVbs[1].label, 'wasmnx-vb-scratch-0');
  assert.equal(boundVbs[1].size, 13 * 16);
  assert.equal(computeDispatches, 1, 'divisor > 1 must dispatch GPU divisor expansion compute shader');

  exec.destroy();
  assert.ok(destroyedLabels.includes('wasmnx-vb-scratch-0'));
});

test('WebGpuExecutor widens uint8 index buffers and packs > maxVertexBuffers streams cleanly', () => {
  globalThis.GPUBufferUsage ??= {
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
  globalThis.GPUTextureUsage ??= {
    COPY_SRC: 0x01,
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08,
    RENDER_ATTACHMENT: 0x10,
  };

  const createdPipelines = [];
  const boundIndexBuffers = [];
  const boundVertexSlots = [];
  const computePipelineLabels = [];
  const destroyedLabels = [];

  const mockDevice = {
    limits: { maxVertexBuffers: 8, maxVertexAttributes: 16, maxVertexBufferArrayStride: 2048 },
    lost: new Promise(() => {}),
    addEventListener() {},
    createBuffer(desc) {
      return {
        label: desc.label ?? 'buf',
        size: desc.size,
        usage: desc.usage,
        destroy() {
          destroyedLabels.push(desc.label ?? 'buf');
        },
      };
    },
    createTexture(desc) {
      return {
        label: desc.label,
        createView: () => ({ textureLabel: desc.label }),
        destroy() {},
      };
    },
    createSampler: () => ({}),
    createShaderModule: (desc) => ({ label: desc.label, code: desc.code }),
    createRenderPipeline(desc) {
      createdPipelines.push(desc);
      return { label: desc.label, getBindGroupLayout: () => ({}) };
    },
    createComputePipeline(desc) {
      return { label: desc.label, getBindGroupLayout: () => ({}) };
    },
    createBindGroup: (desc) => ({ layout: desc.layout, entries: desc.entries }),
    createCommandEncoder() {
      return {
        clearBuffer() {},
        copyBufferToBuffer() {},
        beginComputePass() {
          let curLabel = '';
          return {
            setPipeline(p) {
              curLabel = p.label ?? '';
            },
            setBindGroup() {},
            dispatchWorkgroups() {
              computePipelineLabels.push(curLabel);
            },
            end() {},
          };
        },
        beginRenderPass() {
          return {
            setPipeline() {},
            setViewport() {},
            setScissorRect() {},
            setBindGroup() {},
            setVertexBuffer(slot, buf, off, size) {
              boundVertexSlots.push({ slot, label: buf.label, off, size });
            },
            setIndexBuffer(buf, format, off, size) {
              boundIndexBuffers.push({ label: buf.label, format, off, size });
            },
            draw() {},
            drawIndexed() {},
            end() {},
          };
        },
        finish: () => ({}),
      };
    },
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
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

  // 9 streams (1 vertex + 8 instance) exceeding maxVertexBuffers=8 + uint8 indexed draw at odd byte offset
  const vsWgsl = `
@vertex
fn main(
  @location(0) a0: vec4<f32>,
  @location(1) a1: vec4<f32>,
  @location(2) a2: vec4<f32>,
  @location(3) a3: vec4<f32>,
  @location(4) a4: vec4<f32>,
  @location(5) a5: vec4<f32>,
  @location(6) a6: vec4<f32>,
  @location(7) a7: vec4<f32>,
  @location(11) a11: vec4<f32>,
) -> @builtin(position) vec4<f32> {
  return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a11;
}
`;
  const fsWgsl = `@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }`;
  const ram = new Uint8Array(64 * 1024);
  const b = new GpuCmdStreamBuilder(8192, true)
    .createBufferPool(1, 0n, 8192n, 0)
    .createTexture({
      texId: 10,
      poolId: 0,
      poolOffset: 0n,
      width: 640,
      height: 360,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createShaderModule(1, GpuShaderStage.Vertex, vsWgsl)
    .createShaderModule(2, GpuShaderStage.Fragment, fsWgsl)
    .setRenderTargets([10], 0, 640, 360)
    .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleStrip })
    .setVertexFormat(
      [
        { location: 0, stream: 0, offset: 0, format: GpuFormat.RGBA32Float },
        { location: 1, stream: 1, offset: 0, format: GpuFormat.RGBA32Float },
        { location: 2, stream: 2, offset: 0, format: GpuFormat.RGBA32Float },
        { location: 3, stream: 3, offset: 0, format: GpuFormat.RGBA32Float },
        { location: 4, stream: 4, offset: 0, format: GpuFormat.RGBA32Float },
        { location: 5, stream: 5, offset: 0, format: GpuFormat.RGBA32Float },
        { location: 6, stream: 6, offset: 0, format: GpuFormat.RGBA32Float },
        { location: 7, stream: 7, offset: 0, format: GpuFormat.RGBA32Float },
        { location: 11, stream: 8, offset: 0, format: GpuFormat.RGBA32Float },
      ],
      [
        { stride: 16, divisor: 0 },
        { stride: 16, divisor: 1 },
        { stride: 16, divisor: 1 },
        { stride: 16, divisor: 1 },
        { stride: 16, divisor: 1 },
        { stride: 16, divisor: 1 },
        { stride: 16, divisor: 1 },
        { stride: 16, divisor: 1 },
        { stride: 16, divisor: 1 },
      ],
    );
  for (let s = 0; s < 9; s += 1) {
    b.bindBuffer(GpuCmdOp.BindVertexBuffer, 0, s, 1, BigInt(s * 256), 256n);
  }
  const stream = b
    .bindBuffer(GpuCmdOp.BindIndexBuffer, 0, 0, 1, 4097n, 114n, GpuIndexType.Uint8)
    .drawElements(GpuTopology.TriangleStrip, GpuIndexType.Uint8, 114, 0n, 0, 0, 4)
    .finish();

  exec.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  const drawPipelines = createdPipelines.filter((p) => p.label?.startsWith('rp-'));
  assert.equal(drawPipelines.length, 1);
  const vbs = drawPipelines[0].vertex.buffers;
  assert.equal(vbs.length, 8, '9 streams must pack cleanly into maxVertexBuffers=8');
  assert.equal(
    vbs[0].attributes.length,
    1,
    'vertexBuffers[0] must NOT be polluted by overflow @location(11)',
  );
  const packedSlot = vbs[7];
  assert.equal(packedSlot.arrayStride, 32, 'merged streams 7+8 must have combined stride 32');
  assert.deepEqual(
    packedSlot.attributes.map((a) => ({ loc: a.shaderLocation, off: a.offset })),
    [
      { loc: 7, off: 0 },
      { loc: 11, off: 16 },
    ],
  );
  assert.equal(
    computePipelineLabels.filter((l) => l === 'wasmnx-vb-stride-scatter-pipe').length,
    2,
    'packed slot must scatter both source streams via compute',
  );
  assert.equal(
    computePipelineLabels.filter((l) => l === 'wasmnx-index-u8-expand-pipe').length,
    1,
    'uint8 indexed draw must dispatch uint8->uint16 index widening compute pass',
  );
  assert.equal(boundIndexBuffers.length, 1);
  assert.equal(boundIndexBuffers[0].label, 'wasmnx-index-u8-scratch');
  assert.equal(boundIndexBuffers[0].format, 'uint16');
  assert.equal(boundIndexBuffers[0].size, 114 * 2);
  assert.ok(
    boundVertexSlots.some((v) => v.slot === 7 && v.label === 'wasmnx-vb-scratch-7' && v.size === 4 * 32),
  );

  exec.destroy();
  assert.ok(destroyedLabels.includes('wasmnx-index-u8-scratch'));
  assert.ok(destroyedLabels.includes('wasmnx-vb-scratch-7'));
});

test('WebGpuExecutor honors ClearColor mask/scissor, guards empty RTs, promotes snorm RTs, and resolves RT mip/layer', () => {
  globalThis.GPUBufferUsage ??= {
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
  globalThis.GPUTextureUsage ??= {
    COPY_SRC: 0x01,
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08,
    RENDER_ATTACHMENT: 0x10,
  };

  const createdTextures = [];
  const createdViews = [];
  const createdPipelines = [];
  const renderPasses = [];
  const scissorCalls = [];

  const mockDevice = {
    lost: new Promise(() => {}),
    addEventListener() {},
    createBuffer: (desc) => ({ label: desc.label ?? 'buf', size: desc.size, destroy() {} }),
    createTexture(desc) {
      createdTextures.push(desc);
      return {
        label: desc.label,
        createView(vdesc) {
          createdViews.push({ texLabel: desc.label, desc: vdesc });
          return { texLabel: desc.label, vdesc };
        },
        destroy() {},
      };
    },
    createSampler: () => ({}),
    createShaderModule: (desc) => ({ label: desc.label, code: desc.code }),
    createRenderPipeline(desc) {
      createdPipelines.push(desc);
      return { label: desc.label, getBindGroupLayout: () => ({}) };
    },
    createBindGroup: (desc) => ({ layout: desc.layout, entries: desc.entries }),
    createCommandEncoder() {
      return {
        clearBuffer() {},
        copyBufferToBuffer() {},
        beginRenderPass(desc) {
          const draws = [];
          const rec = { desc, draws };
          renderPasses.push(rec);
          return {
            setPipeline(p) {
              rec.lastPipeline = p.label;
            },
            setViewport() {},
            setScissorRect(x, y, w, h) {
              scissorCalls.push({ x, y, w, h });
            },
            setBindGroup() {},
            setVertexBuffer() {},
            draw(count) {
              draws.push({ pipeline: rec.lastPipeline, count });
            },
            end() {},
          };
        },
        finish: () => ({}),
      };
    },
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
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

  const vsWgsl = `@vertex fn main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }`;
  const fsWgsl = `@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }`;
  const ram = new Uint8Array(64 * 1024);

  // 1. Empty RT draw must NOT call createRenderPipeline ("No attachment was specified.")
  // 1b. ClearColor on an empty/invalid RT must NOT leak loadOp='clear' across SetRenderTargets onto tex-20
  // 2. RGBA8Snorm 2D RT must promote to renderable rgba16float
  // 3. ClearColor with mask=0x8 (alpha-only) must use loadOp='load' + masked draw (writeMask=0x8)
  // 4. ClearColor with full mask=0xF under partial scissor must use loadOp='load' + scissored draw
  // 5. SetRenderTargets with mip=2, layer=1 must create mip-2/layer-1 view
  const stream = new GpuCmdStreamBuilder(8192, true)
    .createShaderModule(1, GpuShaderStage.Vertex, vsWgsl)
    .createShaderModule(2, GpuShaderStage.Fragment, fsWgsl)
    .setRenderTargets([], 0, 1280, 720)
    .clearColor(0, 0, 0, 0, 0, 0xf)
    .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleList })
    .drawArrays(GpuTopology.TriangleList, 0, 3)
    .createTexture({
      texId: 20,
      poolId: 0,
      poolOffset: 0n,
      width: 480,
      height: 272,
      levels: 4,
      layers: 2,
      format: GpuFormat.RGBA8Snorm,
      target: GpuTextureTarget.Tex2DArray,
    })
    .setRenderTargets([20], 0, 0, 0, [0], [2], [1])
    .clearColor(0, 0, 0, 0, 1, 0x8)
    .setScissor(10, 12, 40, 30)
    .clearColor(0, 1, 0, 0, 1, 0xf)
    .drawArrays(GpuTopology.TriangleList, 0, 3)
    .finish();

  exec.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  const snormTex = createdTextures.find((t) => t.label === 'tex-20');
  assert.ok(snormTex, 'tex-20 must be created');
  assert.equal(snormTex.format, 'rgba16float', '2D RGBA8Snorm must promote to renderable rgba16float');
  assert.ok(
    (snormTex.usage & globalThis.GPUTextureUsage.RENDER_ATTACHMENT) !== 0,
    'promoted snorm texture must have RENDER_ATTACHMENT usage',
  );
  assert.ok(
    createdViews.some(
      (v) =>
        v.texLabel === 'tex-20' &&
        v.desc?.dimension === '2d' &&
        v.desc?.baseMipLevel === 2 &&
        v.desc?.baseArrayLayer === 1,
    ),
    'SetRenderTargets mip=2/layer=1 must create subresource attachment view',
  );
  const drawPipelines2 = createdPipelines.filter((p) => p.label?.startsWith('rp-'));
  assert.equal(drawPipelines2.length, 1, 'empty RT draw must be skipped; only valid snorm RT draw creates a pipeline');
  assert.ok(
    drawPipelines2.every((p) => (p.fragment?.targets?.length ?? 0) > 0 || p.depthStencil),
    'empty RT draw must never call createRenderPipeline with zero attachments',
  );
  const alphaClearPipe = createdPipelines.find((p) => p.label === 'wasmnx-clear-pipe-0-m8');
  assert.ok(alphaClearPipe, 'alpha-only ClearColor must build writeMask=0x8 clear pipeline');
  assert.equal(alphaClearPipe.fragment.targets[0].writeMask, 0x8);
  const scissorClearPipe = createdPipelines.find((p) => p.label === 'wasmnx-clear-pipe-0-m15');
  assert.ok(scissorClearPipe, 'scissored ClearColor must build partial clear pipeline');
  assert.equal(renderPasses.length, 1, 'alpha clear + scissored clear + draw stay in 1 load pass');
  assert.equal(
    renderPasses[0].desc.colorAttachments[0].loadOp,
    'load',
    'partial ClearColor must preserve existing framebuffer contents via loadOp=load',
  );
  assert.ok(
    scissorCalls.some((s) => s.x === 10 && s.y === 12 && s.w === 40 && s.h === 30),
    'scissored ClearColor must apply clamped scissor rect',
  );

  exec.destroy();
});

test('WebGpuExecutor clears depth only inside the scissor', () => {
  globalThis.GPUBufferUsage ??= { COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, MAP_READ: 1 };
  globalThis.GPUTextureUsage ??= { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
  const passes = [];
  const pipelines = [];
  const mockDevice = {
    lost: new Promise(() => {}),
    addEventListener() {},
    createBuffer: (desc) => ({ label: desc.label ?? 'buf', size: desc.size, destroy() {} }),
    createTexture: (desc) => ({ label: desc.label, createView: () => ({}), destroy() {} }),
    createSampler: () => ({}),
    createShaderModule: (desc) => desc,
    createRenderPipeline(desc) {
      pipelines.push(desc);
      return { label: desc.label, getBindGroupLayout: () => ({}) };
    },
    createBindGroup: (desc) => desc,
    createCommandEncoder: () => ({
      clearBuffer() {},
      copyBufferToBuffer() {},
      beginRenderPass(desc) {
        const pass = { desc, draws: 0, scissors: [] };
        passes.push(pass);
        return {
          setPipeline() {},
          setViewport() {},
          setScissorRect: (...rect) => pass.scissors.push(rect),
          setBindGroup() {},
          setVertexBuffer() {},
          setStencilReference() {},
          draw: () => (pass.draws += 1),
          end() {},
        };
      },
      finish: () => ({}),
    }),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
  };
  const context = { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) };
  const canvas = { width: 1280, height: 720, getContext: () => context };
  const exec = new WebGpuExecutor(canvas);
  exec.initializeWithDevice(mockDevice, context, 'bgra8unorm');
  const run = (build) => {
    passes.length = 0;
    const stream = build(new GpuCmdStreamBuilder(4096, true)).finish();
    exec.executeStream(stream.buffer, new Uint8Array(1024), stream.byteOffset, stream.byteLength);
  };

  run((s) =>
    s
      .createTexture({
        texId: 30,
        poolId: 0,
        poolOffset: 0n,
        width: 64,
        height: 64,
        levels: 1,
        layers: 1,
        format: GpuFormat.D32Float,
        target: GpuTextureTarget.Tex2D,
      })
      .setRenderTargets([], 30, 64, 64)
      .setScissor(0, 0, 16384, 16384)
      .clearDepthStencil(1, 0, 1),
  );
  assert.equal(passes.at(-1).desc.depthStencilAttachment.depthLoadOp, 'clear');
  assert.equal(passes.at(-1).draws, 0);

  run((s) => s.setRenderTargets([], 30, 64, 64).setScissor(32, 0, 32, 32).clearDepthStencil(0.5, 0, 1));
  assert.equal(passes.length, 1);
  assert.equal(passes[0].desc.depthStencilAttachment.depthLoadOp, 'load', 'depth outside the scissor stays');
  assert.equal(passes[0].draws, 1);
  assert.deepEqual(passes[0].scissors[0], [32, 0, 32, 32]);
  const pipeline = pipelines.find((p) => p.label === 'wasmnx-clear-depth-pipe');
  assert.equal(pipeline.depthStencil.depthWriteEnabled, true);
  assert.equal(pipeline.depthStencil.depthCompare, 'always');

  run((s) => s.setRenderTargets([], 30, 64, 64).setScissor(64, 64, 8, 8).clearDepthStencil(1, 0, 1));
  assert.equal(passes.length, 0, 'a scissor outside the target clears nothing');
  exec.destroy();
});

test('WebGpuExecutor unpacks RGB10A2Snorm vertex attributes to signed [-1, 1] normals in VS', () => {
  globalThis.GPUBufferUsage ??= {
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
  globalThis.GPUTextureUsage ??= {
    COPY_SRC: 0x01,
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08,
    RENDER_ATTACHMENT: 0x10,
  };

  const createdModules = [];
  const createdPipelines = [];

  const mockDevice = {
    lost: new Promise(() => {}),
    addEventListener() {},
    createBuffer: (desc) => ({ label: desc.label ?? 'buf', size: desc.size, destroy() {} }),
    createTexture: (desc) => ({ label: desc.label, createView: () => ({}), destroy() {} }),
    createSampler: () => ({}),
    createShaderModule(desc) {
      createdModules.push(desc);
      return { label: desc.label, code: desc.code };
    },
    createRenderPipeline(desc) {
      createdPipelines.push(desc);
      return { label: desc.label, getBindGroupLayout: () => ({}) };
    },
    createBindGroup: (desc) => ({ layout: desc.layout, entries: desc.entries }),
    createCommandEncoder: () => ({
      clearBuffer() {},
      copyBufferToBuffer() {},
      beginRenderPass: () => ({
        setPipeline() {},
        setViewport() {},
        setScissorRect() {},
        setBindGroup() {},
        setVertexBuffer() {},
        draw() {},
        end() {},
      }),
      finish: () => ({}),
    }),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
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

  const vsWgsl = `
@vertex
fn main(@location(0) pos: vec4<f32>, @location(1) nrm: vec4<f32>) -> @builtin(position) vec4<f32> {
  return pos + nrm;
}
`;
  const fsWgsl = `@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }`;
  const ram = new Uint8Array(64 * 1024);
  const stream = new GpuCmdStreamBuilder(4096, true)
    .createBufferPool(1, 0n, 4096n, 0)
    .createTexture({
      texId: 10,
      poolId: 0,
      poolOffset: 0n,
      width: 640,
      height: 360,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createShaderModule(1, GpuShaderStage.Vertex, vsWgsl)
    .createShaderModule(2, GpuShaderStage.Fragment, fsWgsl)
    .setRenderTargets([10], 0, 640, 360)
    .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleList })
    .setVertexFormat(
      [
        { location: 0, stream: 0, offset: 0, format: GpuFormat.RGBA16Float },
        { location: 1, stream: 0, offset: 8, format: GpuFormat.RGB10A2Snorm },
      ],
      [{ stride: 16, divisor: 0 }],
    )
    .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 0, 1, 0n, 256n)
    .drawArrays(GpuTopology.TriangleList, 0, 3)
    .finish();

  exec.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  const drawPipe = createdPipelines.find((p) => p.label?.startsWith('rp-'));
  assert.ok(drawPipe, 'render pipeline must be created');
  assert.equal(drawPipe.vertex.buffers[0].attributes[1].format, 'uint32');
  const patchedVs = createdModules.find((m) => m.label?.includes('u1:snorm10x3a2'));
  assert.ok(patchedVs, 'VS must be patched to unpack RGB10A2Snorm');
  assert.ok(patchedVs.code.includes('@location(1) wasmnx_vi_1: u32'));
  assert.ok(patchedVs.code.includes('extractBits(wasmnx_vi_s_1, 0u, 10u)) / 511.0f'));
  assert.ok(patchedVs.code.includes('extractBits(wasmnx_vi_s_1, 20u, 10u)) / 511.0f'));
  assert.ok(patchedVs.code.includes('let nrm: vec4<f32> = wasmnx_vi_u_1;'));

  exec.destroy();
});

test('WebGpuExecutor repacks non-4-byte strides, converts scaled vertex formats, honors per-RT masks, and reinterprets cube as cube-array', () => {
  globalThis.GPUBufferUsage ??= {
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
  globalThis.GPUTextureUsage ??= {
    COPY_SRC: 0x01,
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08,
    RENDER_ATTACHMENT: 0x10,
  };

  const createdModules = [];
  const createdPipelines = [];
  const createdComputePipelines = [];
  const createdTextures = [];
  const createdViews = [];
  let computeDispatches = 0;

  const mockDevice = {
    lost: new Promise(() => {}),
    addEventListener() {},
    createBuffer: (desc) => ({ label: desc.label ?? 'buf', size: desc.size, destroy() {} }),
    createTexture(desc) {
      createdTextures.push(desc);
      return {
        label: desc.label,
        createView(vdesc) {
          createdViews.push({ label: desc.label, desc: vdesc });
          return { label: desc.label, desc: vdesc };
        },
        destroy() {},
      };
    },
    createSampler: () => ({}),
    createShaderModule(desc) {
      createdModules.push(desc);
      return { label: desc.label, code: desc.code };
    },
    createRenderPipeline(desc) {
      createdPipelines.push(desc);
      return { label: desc.label, getBindGroupLayout: () => ({}) };
    },
    createComputePipeline(desc) {
      createdComputePipelines.push(desc);
      return { label: desc.label, getBindGroupLayout: () => ({}) };
    },
    createBindGroup: (desc) => ({ layout: desc.layout, entries: desc.entries }),
    createCommandEncoder: () => ({
      clearBuffer() {},
      copyBufferToBuffer() {},
      beginComputePass: () => ({
        setPipeline() {},
        setBindGroup() {},
        dispatchWorkgroups() {
          computeDispatches += 1;
        },
        end() {},
      }),
      beginRenderPass: () => ({
        setPipeline() {},
        setViewport() {},
        setScissorRect() {},
        setBindGroup() {},
        setVertexBuffer() {},
        draw() {},
        end() {},
      }),
      finish: () => ({}),
    }),
    queue: { writeBuffer() {}, writeTexture() {}, submit() {} },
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

  const vsWgsl = `
@vertex
fn main(@location(0) pos: vec4<f32>, @location(4) wt: vec4<f32>, @location(6) bone: vec4<f32>) -> @builtin(position) vec4<f32> {
  return pos + wt + bone;
}
`;
  const fsWgsl = `
@group(1) @binding(0) var tex0: texture_cube_array<f32>;
@group(1) @binding(1) var samp0: sampler;
struct FsOut { @location(0) c0: vec4<f32>, @location(1) c1: vec4<f32> };
@fragment fn main() -> FsOut {
  var o: FsOut;
  o.c0 = textureSample(tex0, samp0, vec3<f32>(1.0, 0.0, 0.0), 0);
  o.c1 = o.c0;
  return o;
}
`;
  const ram = new Uint8Array(64 * 1024);
  const stream = new GpuCmdStreamBuilder(8192, true)
    .createBufferPool(1, 0n, 4096n, 0)
    .createTexture({
      texId: 10,
      poolId: 0,
      poolOffset: 0n,
      width: 256,
      height: 256,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createTexture({
      texId: 11,
      poolId: 0,
      poolOffset: 0n,
      width: 256,
      height: 256,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createTexture({
      texId: 20,
      poolId: 0,
      poolOffset: 0n,
      width: 32,
      height: 32,
      layers: 6,
      format: GpuFormat.RGB9E5Ufloat,
      target: GpuTextureTarget.TexCube,
    })
    .createSampler({ samplerId: 1 })
    .createShaderModule(1, GpuShaderStage.Vertex, vsWgsl)
    .createShaderModule(2, GpuShaderStage.Fragment, fsWgsl)
    .setRenderTargets([10, 11], 0, 256, 256)
    .setPipelineState({
      vsId: 1,
      fsId: 2,
      topology: GpuTopology.TriangleList,
      colorWriteMask: 0xc3, // RT0 = 0x3 (RG), RT1 = 0xC (BA)
      flags: 1, // GPU_PIPELINE_FLAG_PER_RT_WRITE_MASK
    })
    .setVertexFormat(
      [
        { location: 0, stream: 0, offset: 0, format: GpuFormat.RGB8Uscaled },
        { location: 4, stream: 1, offset: 0, format: GpuFormat.RG8Unorm },
        { location: 6, stream: 2, offset: 0, format: GpuFormat.RG8Uint },
      ],
      [
        { stride: 3, divisor: 0 },
        { stride: 2, divisor: 0 },
        { stride: 2, divisor: 0 },
      ],
    )
    .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 0, 1, 0n, 256n)
    .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 1, 1, 256n, 256n)
    .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 2, 1, 512n, 256n)
    .bindTextureSampler(GpuShaderStage.Fragment, 0, 20, 1)
    .drawArrays(GpuTopology.TriangleList, 0, 6)
    .finish();

  exec.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  // RGB9E5Ufloat must NOT request RENDER_ATTACHMENT usage in WebGPU
  const cubeTexDesc = createdTextures.find((t) => t.format === 'rgb9e5ufloat');
  assert.ok(cubeTexDesc, 'RGB9E5Ufloat texture must use native rgb9e5ufloat');
  assert.equal(cubeTexDesc.usage & globalThis.GPUTextureUsage.RENDER_ATTACHMENT, 0);

  // Cube texture must be reinterpreted as cube-array when shader samples texture_cube_array
  assert.ok(
    createdViews.some((v) => v.label === 'tex-20' && v.desc?.dimension === 'cube-array'),
    'TexCube must create cube-array view for texture_cube_array shader binding',
  );

  // Byte-repack compute pipeline must run for stride=3 and stride=2 streams
  assert.ok(
    createdComputePipelines.some((p) => p.label === 'wasmnx-vb-byte-repack-pipe'),
    'byte-level repack compute pipeline must be created for non-4-byte strides',
  );
  assert.ok(computeDispatches >= 3, 'all 3 non-4-byte streams must dispatch byte repack');

  // Per-RT color write mask must apply RT0=0x3, RT1=0xC independently
  const drawPipe = createdPipelines.find((p) => p.label?.startsWith('rp-'));
  assert.ok(drawPipe);
  assert.equal(drawPipe.fragment.targets[0].writeMask, 0x3);
  assert.equal(drawPipe.fragment.targets[1].writeMask, 0xc);

  // RGB8Uscaled converts via vec4<f32>(wasmnx_vi_0) with .w=1.0f mask; RG8Uint bitcasts
  const patchedVs = createdModules.find((m) => m.label?.includes('v0:u32:float:3'));
  assert.ok(patchedVs, 'VS must patch RGB8Uscaled as float conversion with 3-comp mask');
  assert.ok(patchedVs.code.includes('vec4<f32>(vec4<f32>(wasmnx_vi_0).xyz, 1.0f)'));
  assert.ok(patchedVs.code.includes('let bone: vec4<f32> = bitcast<vec4<f32>>(wasmnx_vi_6);'));

  // 16-bit packed format conversions (NVN LSB-to-MSB vs GLES MSB-to-LSB)
  const bgrBuf = new Uint8Array(6);
  const bgrDv = new DataView(bgrBuf.buffer);
  bgrDv.setUint16(0, 0xf800, true); // bgr565 high 5 bits = blue -> (0,0,255,255)
  bgrDv.setUint16(2, 0x001f, true); // bgr565 low 5 bits = red -> (255,0,0,255)
  assert.deepEqual([...convert16BitToRgba8(bgrBuf.subarray(0, 4), 2, 'bgr565')], [
    0, 0, 255, 255, 255, 0, 0, 255,
  ]);
  // abgr4 (NVN RGBA4): R in [3:0], G in [7:4], B in [11:8], A in [15:12]
  bgrDv.setUint16(0, 0xf00f, true); // red opaque -> (255,0,0,255)
  bgrDv.setUint16(2, 0x0f00, true); // blue transparent -> (0,0,255,0)
  assert.deepEqual([...convert16BitToRgba8(bgrBuf.subarray(0, 4), 2, 'abgr4')], [
    255, 0, 0, 255, 0, 0, 255, 0,
  ]);
  // bgr5a1 (NVN BGR5A1 = A1R5G5B5): A in [15], R in [14:10], G in [9:5], B in [4:0]
  bgrDv.setUint16(0, 0xfc00, true); // red opaque -> (255,0,0,255)
  bgrDv.setUint16(2, 0x801f, true); // blue opaque -> (0,0,255,255)
  assert.deepEqual([...convert16BitToRgba8(bgrBuf.subarray(0, 4), 2, 'bgr5a1')], [
    255, 0, 0, 255, 0, 0, 255, 255,
  ]);

  exec.destroy();
});
