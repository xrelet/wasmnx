import assert from 'node:assert/strict';
import test from 'node:test';

import { AudrenSink } from '../src/audio/audren_sink.ts';
import {
  GpuCmdStreamBuilder,
  GpuFormat,
  GpuTextureTarget,
} from '../src/gpu/gpu_cmd_types.ts';
import { WebGpuExecutor } from '../src/gpu/webgpu_executor.ts';
import { extractZipSubset, readZipEntries, writeZipArchive } from '../src/runtime/zip_archive.ts';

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

test('extractZipSubset builds a valid minimal ZIP without decompressing unselected entries', async () => {
  const full = await writeZipArchive([
    { name: 'a.nca', data: new Uint8Array([1, 2, 3, 4, 5]) },
    { name: 'nested/b.nca', data: new Uint8Array(4096).fill(0x5a) },
    { name: 'c.nca', data: new Uint8Array([9, 8, 7]) },
  ]);
  const subset = extractZipSubset(full, new Set(['nested/b.nca']));
  assert.ok(subset !== null && subset.byteLength < full.byteLength);
  const entries = await readZipEntries(subset);
  assert.equal(entries.length, 1);
  assert.equal(entries[0].name, 'nested/b.nca');
  assert.equal(entries[0].data.byteLength, 4096);
  assert.equal(entries[0].data[0], 0x5a);
  assert.equal(entries[0].data[4095], 0x5a);
});
