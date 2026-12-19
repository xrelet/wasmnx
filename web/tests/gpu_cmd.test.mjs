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
import { convert16BitToRgba8, deswizzleTegraBlockLinear } from '../src/gpu/tegra_swizzle.ts';
import { WebGpuExecutor, parseWgslBindings } from '../src/gpu/webgpu_executor.ts';
import {
  HID_ATTR_IS_CONNECTED,
  HID_LIFO_ENTRY_COUNT,
  HID_LIFO_ENTRY_STRIDE,
  HID_LIFO_HEADER_SIZE,
  HID_NPAD_ENTRY_STRIDE,
  HID_NPAD_FULLKEY_LIFO_OFFSET,
  HID_NPAD_HANDHELD_INDEX,
  HID_NPAD_HANDHELD_LIFO_OFFSET,
  HID_NPAD_OFFSET,
  HID_NPAD_PLAYER1_INDEX,
  HidButton,
  HidDriver,
} from '../src/input/hid_driver.ts';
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
  HID_SHMEM_OFFSET,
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
  probeWasm64SharedMemory,
  probeWasmSimd,
} from '../src/runtime/memory_layout.ts';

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
  assert.equal(GPU_CMD_SIZES.SetRenderTargets, 56);
  assert.equal(GPU_CMD_SIZES.SetViewport, 32);
  assert.equal(GPU_CMD_SIZES.SetScissor, 24);
  assert.equal(GPU_CMD_SIZES.SetPipelineState, 72);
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
  assert.equal(GPU_CMD_OFFSETS.SetPipelineState.colorWriteMask, 0x44);
  assert.equal(GPU_CMD_OFFSETS.BindBuffer.offset, 0x18);
  assert.equal(GPU_CMD_OFFSETS.BindBuffer.size, 0x20);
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
    { group: 0, binding: 16, kind: 'storage', minBytes: 16 },
    { group: 0, binding: 17, kind: 'storage', minBytes: 16 },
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

test('HidDriver writes Switch SharedMemory LIFO ring buffers and wraps at 17 samples', () => {
  const ram = new SharedArrayBuffer(0x10_0000);
  const driver = new HidDriver();
  driver.bindSharedMemory(ram, HID_SHMEM_OFFSET);
  driver.setKeyStateForTest('KeyX', true);
  driver.setKeyStateForTest('ArrowRight', true);

  for (let i = 0; i < 20; i += 1) {
    driver.poll();
  }

  const view = new DataView(ram);
  const p1Lifo = HID_SHMEM_OFFSET + HID_NPAD_OFFSET + HID_NPAD_PLAYER1_INDEX * HID_NPAD_ENTRY_STRIDE + HID_NPAD_FULLKEY_LIFO_OFFSET;
  const hhLifo = HID_SHMEM_OFFSET + HID_NPAD_OFFSET + HID_NPAD_HANDHELD_INDEX * HID_NPAD_ENTRY_STRIDE + HID_NPAD_HANDHELD_LIFO_OFFSET;

  const expectedTail = BigInt(20 % HID_LIFO_ENTRY_COUNT);
  for (const lifo of [p1Lifo, hhLifo]) {
    assert.equal(view.getBigUint64(lifo + 0x08, true), BigInt(HID_LIFO_ENTRY_COUNT));
    assert.equal(view.getBigUint64(lifo + 0x10, true), expectedTail);
    assert.equal(view.getBigUint64(lifo + 0x18, true), BigInt(HID_LIFO_ENTRY_COUNT));

    const entry = lifo + HID_LIFO_HEADER_SIZE + Number(expectedTail) * HID_LIFO_ENTRY_STRIDE;
    assert.equal(view.getBigUint64(entry + 0x00, true), 20n);
    assert.equal(view.getBigUint64(entry + 0x10, true), BigInt(HidButton.A | HidButton.DpadRight));
    assert.equal(view.getInt32(entry + 0x18, true), 32767);
    assert.equal(view.getUint32(entry + 0x28, true), HID_ATTR_IS_CONNECTED);
  }
});
