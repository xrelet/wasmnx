import assert from 'node:assert/strict';
import test from 'node:test';

import { AudrenSink } from '../src/audio/audren_sink.ts';
import { formatGpuAdapterLabel, formatGpuStatusSummary } from '../src/gpu/adapter_label.ts';
import {
  GpuCmdStreamBuilder,
  GpuFormat,
  GpuTextureTarget,
} from '../src/gpu/gpu_cmd_types.ts';
import { WebGpuExecutor } from '../src/gpu/webgpu_executor.ts';
import {
  probeWasm64SharedMemory,
  probeWasmJspi,
  probeWasmSimd,
} from '../src/runtime/wasm_feature_probes.ts';
import { extractZipSubset, hasCompressedEntries, readZipEntries, writeZipArchive } from '../src/runtime/zip_archive.ts';

test('WebGpuExecutor detaches uncapturederror listener, unconfigures context, and cleans scratch on reset/destroy', () => {
  const prevBufUsage = globalThis.GPUBufferUsage;
  const prevTexUsage = globalThis.GPUTextureUsage;
  const prevShaderStage = globalThis.GPUShaderStage;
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
  globalThis.GPUTextureUsage = {
    COPY_SRC: 0x01,
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08,
    RENDER_ATTACHMENT: 0x10,
  };
  globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

  try {
    const listeners = new Map();
    let unconfigured = 0;
    let deviceDestroyed = 0;
    let destroyedBuffers = 0;
    let destroyedTextures = 0;

    const mockDevice = {
      features: new Set(),
      limits: { maxStorageBufferBindingSize: 128 * 1024 * 1024, maxVertexBuffers: 16 },
      addEventListener(type, fn) {
        listeners.set(type, (listeners.get(type) ?? 0) + 1);
        this._lastHandler = fn;
      },
      removeEventListener(type, fn) {
        if (this._lastHandler === fn) {
          listeners.set(type, Math.max(0, (listeners.get(type) ?? 1) - 1));
        }
      },
      destroy() {
        deviceDestroyed += 1;
      },
      createBuffer(desc) {
        return {
          label: desc.label ?? '',
          size: desc.size,
          usage: desc.usage,
          destroy() {
            destroyedBuffers += 1;
          },
        };
      },
      createTexture(desc) {
        return {
          label: desc.label ?? '',
          width: desc.size.width,
          height: desc.size.height,
          format: desc.format,
          createView: () => ({}),
          destroy() {
            destroyedTextures += 1;
          },
        };
      },
      createSampler() {
        return {};
      },
      createShaderModule() {
        return {};
      },
      createRenderPipeline(desc) {
        return { label: desc.label, getBindGroupLayout: () => ({}) };
      },
      createBindGroup() {
        return {};
      },
      createCommandEncoder() {
        return {
          copyBufferToBuffer() {},
          beginRenderPass() {
            return {
              setViewport() {},
              setScissorRect() {},
              setPipeline() {},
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
    const mockCtx = {
      configure() {},
      unconfigure() {
        unconfigured += 1;
      },
      getCurrentTexture: () => ({ createView: () => ({}) }),
    };
    const mockCanvas = {
      width: 1280,
      height: 720,
      getContext: () => mockCtx,
    };

    const exec = new WebGpuExecutor(mockCanvas);
    exec.initializeWithDevice(mockDevice, mockCtx, 'bgra8unorm');
    assert.equal(listeners.get('uncapturederror'), 1);

    // Allocate a pool + copyBufferToBuffer scratch + texture, then resetGuestResources
    const ram = new Uint8Array(8192);
    const stream = new GpuCmdStreamBuilder(4096, true)
      .createBufferPool(1, 0n, 4096n, 0)
      .createTexture({
        texId: 10,
        poolId: 0,
        poolOffset: 0n,
        width: 64,
        height: 64,
        format: GpuFormat.RGBA8Unorm,
        target: GpuTextureTarget.Tex2D,
      })
      .copyBufferToBuffer(1, 0n, 1, 1024n, 512n)
      .finish();
    exec.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

    const buffersBeforeReset = destroyedBuffers;
    const texturesBeforeReset = destroyedTextures;
    exec.resetGuestResources();
    assert.ok(destroyedBuffers > buffersBeforeReset, 'resetGuestResources must destroy pool and scratch buffers');
    assert.ok(destroyedTextures > texturesBeforeReset, 'resetGuestResources must destroy guest textures');
    assert.equal(exec.getStats().bufferPools, 0);
    assert.equal(exec.getStats().textures, 0);

    exec.destroy();
    assert.equal(listeners.get('uncapturederror'), 0, 'destroy must remove uncapturederror listener');
    assert.equal(unconfigured, 1, 'destroy must unconfigure canvas context');
    assert.equal(deviceDestroyed, 0, 'externally owned device from initializeWithDevice must not be destroyed');
    assert.equal(exec.isReady, false);
  } finally {
    globalThis.GPUBufferUsage = prevBufUsage;
    globalThis.GPUTextureUsage = prevTexUsage;
    globalThis.GPUShaderStage = prevShaderStage;
  }
});

test('AudrenSink deduplicates concurrent start() and closes cancelled AudioContext on stop()', async () => {
  const prevAudioContext = globalThis.AudioContext;
  const prevWorkletNode = globalThis.AudioWorkletNode;
  const createdContexts = [];
  let releaseAddModule = null;

  class FakeGainNode {
    gain = { value: 1 };
    disconnected = 0;
    connect() {}
    disconnect() {
      this.disconnected += 1;
    }
  }

  class FakeAudioContext {
    state = 'running';
    sampleRate = 48000;
    destination = {};
    closed = 0;
    gainNode = new FakeGainNode();
    audioWorklet = {
      addModule() {
        return new Promise((resolve) => {
          releaseAddModule = resolve;
        });
      },
    };
    constructor() {
      createdContexts.push(this);
    }
    createGain() {
      return this.gainNode;
    }
    async resume() {
      this.state = 'running';
    }
    async suspend() {
      this.state = 'suspended';
    }
    async close() {
      this.closed += 1;
      this.state = 'closed';
    }
  }

  class FakeAudioWorkletNode {
    disconnected = 0;
    connect() {}
    disconnect() {
      this.disconnected += 1;
    }
  }

  globalThis.AudioContext = FakeAudioContext;
  globalThis.AudioWorkletNode = FakeAudioWorkletNode;

  try {
    const sink = new AudrenSink();
    const p1 = sink.start();
    const p2 = sink.start();
    assert.equal(createdContexts.length, 1, 'concurrent start() must create only one AudioContext');

    // Stop before worklet finishes loading
    const stopPromise = sink.stop();
    releaseAddModule?.();
    await Promise.all([p1, p2, stopPromise]);

    assert.equal(createdContexts[0].closed, 1, 'cancelled AudioContext must be closed cleanly');
    assert.ok(createdContexts[0].gainNode.disconnected >= 1, 'gain node must be disconnected');
  } finally {
    globalThis.AudioContext = prevAudioContext;
    globalThis.AudioWorkletNode = prevWorkletNode;
  }
});

test('extractZipSubset builds a valid minimal ZIP and reads only the selected entries', async () => {
  const full = await writeZipArchive([
    { name: 'a.nca', data: new Uint8Array([1, 2, 3, 4, 5]) },
    { name: 'nested/b.nca', data: new Uint8Array(4096).fill(0x5a) },
    { name: 'c.nca', data: new Uint8Array([9, 8, 7]) },
  ]);
  // The directory of a large archive can start before the part that is read first
  const padded = await writeZipArchive([
    { name: 'pad.bin', data: crypto.getRandomValues(new Uint8Array(60000)) },
    ...Array.from({ length: 5000 }, (_, i) => ({ name: `${'x'.repeat(60)}${i}`, data: new Uint8Array(1) })),
    { name: 'last.nca', data: new Uint8Array([7, 7]) },
  ]);
  const readSubset = async (subset) => readZipEntries(new Uint8Array(await subset.arrayBuffer()));
  const last = await readSubset(await extractZipSubset(new Blob([padded]), new Set(['last.nca'])));
  assert.deepEqual([...last[0].data], [7, 7]);
  assert.equal(await extractZipSubset(new Blob([padded]), new Set(['missing'])), null);
  assert.equal(await hasCompressedEntries(new Blob([padded]), '.bin'), false);

  const subset = await extractZipSubset(new Blob([full]), new Set(['nested/b.nca']));
  assert.ok(subset !== null && subset.size < full.byteLength);
  const entries = await readSubset(subset);
  assert.equal(entries.length, 1);
  assert.equal(entries[0].name, 'nested/b.nca');
  assert.equal(entries[0].data.byteLength, 4096);
  assert.equal(entries[0].data[0], 0x5a);
  assert.equal(entries[0].data[4095], 0x5a);
});

test('formatGpuAdapterLabel simplifies NVIDIA, keeps AMD RDNA, and truncates WebGL2 ANGLE strings', () => {
  assert.equal(formatGpuAdapterLabel('nvidia / lovelace'), 'NVIDIA');
  assert.equal(formatGpuAdapterLabel('nvidia / ampere / NVIDIA GeForce RTX 3080'), 'NVIDIA');
  assert.equal(
    formatGpuAdapterLabel(
      'Google Inc. (NVIDIA Corporation) / ANGLE (NVIDIA Corporation, NVIDIA GeForce RTX 4070 Laptop GPU PCIe SSE2, OpenGL ES 3.2)',
    ),
    'NVIDIA',
  );
  assert.equal(formatGpuAdapterLabel('amd / rdna-2'), 'AMD RDNA-2');
  assert.equal(formatGpuAdapterLabel('amd / rdna-3'), 'AMD RDNA-3');
  assert.equal(
    formatGpuAdapterLabel(
      'Google Inc. (AMD) / ANGLE (AMD, AMD Radeon 780M Graphics (radeonsi phoenix ACO), OpenGL ES 3.2)',
    ),
    'AMD Radeon 780M',
  );
  assert.equal(
    formatGpuAdapterLabel(
      'Google Inc. (Intel) / ANGLE (Intel, Intel(R) Iris(R) Xe Graphics (0x000046A6) Direct3D11 vs_5_0 ps_5_0, D3D11)',
    ),
    'Intel Iris Xe',
  );
  assert.equal(
    formatGpuAdapterLabel(
      'Google Inc. (Apple) / ANGLE (Apple, ANGLE Metal Renderer: Apple M3 Pro, Unspecified Version)',
    ),
    'Apple M3 Pro',
  );
  assert.equal(
    formatGpuAdapterLabel(
      'Google Inc. (Google) / ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero) (0x0000C0DE)), SwiftShader driver)',
    ),
    'SwiftShader',
  );
  assert.equal(
    formatGpuStatusSummary('webgl2', 'Google Inc. (NVIDIA Corporation) / ANGLE (NVIDIA Corporation, NVIDIA GeForce RTX 4070 Laptop GPU PCIe SSE2, OpenGL ES 3.2)', true),
    'WebGL2 · NVIDIA',
  );
  assert.equal(formatGpuStatusSummary('webgpu', 'amd / rdna-2', true), 'WebGPU · AMD RDNA-2');
  assert.equal(formatGpuStatusSummary('webgpu', 'uninitialized', false), 'WebGPU (not ready)');
  const longLabel = formatGpuAdapterLabel('VendorX / ExtremelyLongRendererNameThatMustNeverOverflowStatusBar');
  assert.ok(longLabel.length <= 26, `expected <= 26 chars, got ${longLabel.length}: ${longLabel}`);
});

test('WASM64, SIMD128, and JSPI probes compile minimal modules cleanly without throwing', () => {
  assert.equal(typeof probeWasm64SharedMemory(), 'boolean');
  assert.equal(probeWasmSimd(), true, 'Node 22 V8 must pass minimal SIMD128 compile+instantiate probe');
  assert.equal(typeof probeWasmJspi(), 'boolean');
});

test('WebGpuExecutor aborts in-flight stream and destroys staging buffers on mid-stream crash reset', () => {
  const prevBufUsage = globalThis.GPUBufferUsage;
  const prevTexUsage = globalThis.GPUTextureUsage;
  const prevShaderStage = globalThis.GPUShaderStage;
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
  globalThis.GPUTextureUsage = {
    COPY_SRC: 0x01,
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08,
    RENDER_ATTACHMENT: 0x10,
  };
  globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

  try {
    const destroyedLabels = [];
    let submitCount = 0;
    let execRef = null;
    let texCreates = 0;

    const mockDevice = {
      features: new Set(),
      limits: { maxStorageBufferBindingSize: 128 * 1024 * 1024, maxVertexBuffers: 16 },
      addEventListener() {},
      removeEventListener() {},
      createBuffer(desc) {
        return {
          label: desc.label ?? '',
          size: desc.size,
          usage: desc.usage,
          destroy() {
            destroyedLabels.push(desc.label ?? '');
          },
        };
      },
      createTexture(desc) {
        texCreates += 1;
        // Simulate fatal OOM callback firing mid-stream during CreateTexture!
        if (desc.label === 'tex-100' || desc.label === 'default:tex-100') {
          execRef?.resetGuestResources();
        }
        return {
          label: desc.label ?? '',
          width: desc.size.width,
          height: desc.size.height,
          format: desc.format,
          createView: () => ({}),
          destroy() {
            destroyedLabels.push(desc.label ?? '');
          },
        };
      },
      createSampler: () => ({}),
      createShaderModule: () => ({}),
      createRenderPipeline: (desc) => ({ label: desc.label, getBindGroupLayout: () => ({}) }),
      createBindGroup: () => ({}),
      createCommandEncoder: () => ({
        copyBufferToBuffer() {},
        beginRenderPass: () => ({
          setViewport() {},
          setScissorRect() {},
          setPipeline() {},
          setBindGroup() {},
          setVertexBuffer() {},
          draw() {},
          end() {},
        }),
        finish: () => ({}),
      }),
      queue: {
        writeBuffer() {},
        writeTexture() {},
        submit() {
          submitCount += 1;
        },
      },
    };
    const mockCtx = {
      configure() {},
      unconfigure() {},
      getCurrentTexture: () => ({ createView: () => ({}) }),
    };

    const exec = new WebGpuExecutor({ width: 1280, height: 720, getContext: () => mockCtx });
    execRef = exec;
    exec.initializeWithDevice(mockDevice, mockCtx, 'bgra8unorm');

    const ram = new Uint8Array(8192);
    const stream = new GpuCmdStreamBuilder(4096, true)
      .createBufferPool(1, 0n, 4096n, 0)
      .uploadBufferData(1, 0n, 64n, 0n)
      .createTexture({
        texId: 100,
        poolId: 0,
        poolOffset: 0n,
        width: 64,
        height: 64,
        format: GpuFormat.RGBA8Unorm,
        target: GpuTextureTarget.Tex2D,
      })
      // Should never be reached after mid-stream resetGuestResources()!
      .createTexture({
        texId: 101,
        poolId: 0,
        poolOffset: 0n,
        width: 64,
        height: 64,
        format: GpuFormat.RGBA8Unorm,
        target: GpuTextureTarget.Tex2D,
      })
      .finish();
    exec.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

    assert.equal(
      destroyedLabels.includes('wasmnx-buffer-upload-staging'),
      true,
      'resetGuestResources must release 16 MiB buffer upload staging buffer',
    );
    assert.equal(
      destroyedLabels.includes('wasmnx-uniform-staging'),
      true,
      'resetGuestResources must release uniform staging buffer',
    );
    assert.equal(
      destroyedLabels.includes('tex-101') || destroyedLabels.includes('default:tex-101'),
      false,
      'mid-stream reset must abort remaining packets',
    );
    assert.equal(texCreates, 2, 'only dummy tex2d + tex-100 should be created before mid-stream abort');
    assert.equal(exec.getStats().textures, 0, 'aborted stream must not leave orphaned textures');
    assert.equal(submitCount, 1, 'only the swapchain clear submit should run, not the aborted stream');

    // Verify lazy staging buffer recreation works on subsequent stream after recovery.
    const nextStream = new GpuCmdStreamBuilder(4096, true)
      .createBufferPool(2, 0n, 4096n, 0)
      .uploadBufferData(2, 0n, 64n, 0n)
      .finish();
    exec.executeStream(nextStream.buffer, ram, nextStream.byteOffset, nextStream.byteLength);
    assert.equal(exec.getStats().bufferPools, 1);

    exec.destroy();
  } finally {
    globalThis.GPUBufferUsage = prevBufUsage;
    globalThis.GPUTextureUsage = prevTexUsage;
    globalThis.GPUShaderStage = prevShaderStage;
  }
});
