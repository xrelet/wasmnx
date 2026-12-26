import assert from 'node:assert/strict';
import test from 'node:test';

import { deswizzleTegraBlockLinear } from '../src/gpu/tegra_swizzle.ts';
import { NvdecWebCodecsBridge } from '../src/video/nvdec_webcodecs.ts';

class MockVideoFrame {
  timestamp;
  displayWidth;
  displayHeight;
  codedWidth;
  codedHeight;
  closed = false;
  closeCount = 0;
  #pixels;

  constructor({ timestamp, width, height, tag = 0, pixels = null }) {
    this.timestamp = timestamp;
    this.displayWidth = width;
    this.displayHeight = height;
    this.codedWidth = width;
    this.codedHeight = height;
    this.tag = tag;
    if (pixels) {
      this.#pixels = pixels;
    } else {
      this.#pixels = new Uint8Array(width * height * 4);
      for (let i = 0; i < width * height; i += 1) {
        this.#pixels[i * 4 + 0] = (tag + i) & 0xff;
        this.#pixels[i * 4 + 1] = 0x55;
        this.#pixels[i * 4 + 2] = 0xaa;
        this.#pixels[i * 4 + 3] = 0xff;
      }
    }
  }

  allocationSize() {
    return this.#pixels.byteLength;
  }

  async copyTo(dst) {
    dst.set(this.#pixels.subarray(0, dst.byteLength));
  }

  close() {
    this.closed = true;
    this.closeCount += 1;
  }
}

class MockEncodedVideoChunk {
  type;
  timestamp;
  data;

  constructor(init) {
    this.type = init.type;
    this.timestamp = init.timestamp;
    this.data = new Uint8Array(init.data);
  }
}

function createMockWebCodecsEnv({ deferOrder = null } = {}) {
  const createdDecoders = [];
  const createdFrames = [];

  class MockVideoDecoder {
    state = 'unconfigured';
    configs = [];
    chunks = [];
    flushCount = 0;
    closed = false;
    #output;
    #buffered = [];

    constructor({ output }) {
      this.#output = output;
      createdDecoders.push(this);
    }

    configure(cfg) {
      this.configs.push(cfg);
      this.state = 'configured';
    }

    decode(chunk) {
      this.chunks.push(chunk);
      const cfg = this.configs[this.configs.length - 1];
      const frame = new MockVideoFrame({
        timestamp: chunk.timestamp,
        width: cfg.codedWidth,
        height: cfg.codedHeight,
        tag: chunk.data[0] ?? 0,
      });
      createdFrames.push(frame);
      if (deferOrder) {
        this.#buffered.push(frame);
      } else {
        this.#output(frame);
      }
    }

    async flush() {
      this.flushCount += 1;
      if (this.#buffered.length > 0) {
        const order = deferOrder ? deferOrder(this.#buffered) : this.#buffered;
        this.#buffered = [];
        for (const frame of order) {
          this.#output(frame);
        }
      }
    }

    close() {
      this.closed = true;
      this.state = 'closed';
    }
  }

  return { MockVideoDecoder, createdDecoders, createdFrames };
}

function createMockEmu(jobs) {
  const wasmMemory = new WebAssembly.Memory({ initial: 4 });
  const heap = new Uint8Array(wasmMemory.buffer);
  let allocCursor = 1024;
  const encoder = new TextEncoder();
  const decoder = new TextDecoder();
  const queue = [];
  const guestWrites = [];

  for (const job of jobs) {
    if (job.kind === 'decode' && job.payloadBytes) {
      const ptr = allocCursor;
      heap.set(job.payloadBytes, ptr);
      allocCursor = (allocCursor + job.payloadBytes.byteLength + 15) & ~15;
      queue.push({
        ...job,
        data_ptr: ptr,
        data_size: job.payloadBytes.byteLength,
      });
    } else {
      queue.push(job);
    }
  }

  const emu = {
    wasmMemory,
    guestWrites,
    _malloc(size) {
      const p = allocCursor;
      allocCursor = (allocCursor + size + 15) & ~15;
      return p;
    },
    _free() {},
    UTF8ToString(ptr) {
      let end = ptr;
      while (end < heap.length && heap[end] !== 0) end += 1;
      return decoder.decode(heap.subarray(ptr, end));
    },
    _wasmnx_emu_video_pending_count() {
      return queue.length;
    },
    _wasmnx_emu_video_pop_job_json() {
      if (queue.length === 0) return 0n;
      const next = queue.shift();
      const json = JSON.stringify(next);
      const bytes = encoder.encode(`${json}\0`);
      const ptr = emu._malloc(bytes.length);
      heap.set(bytes, ptr);
      return BigInt(ptr);
    },
    _wasmnx_emu_video_write_guest_bytes(guestVa, srcPtr, size) {
      const copy = heap.slice(Number(srcPtr), Number(srcPtr) + size);
      guestWrites.push({ guestVa, bytes: copy });
      return 1;
    },
  };

  return emu;
}

test('H.264 Annex-B decode + zero-copy GPU VIC blit into NVN texture', async () => {
  const prevDecoder = globalThis.VideoDecoder;
  const prevChunk = globalThis.EncodedVideoChunk;
  const env = createMockWebCodecsEnv();
  globalThis.VideoDecoder = env.MockVideoDecoder;
  globalThis.EncodedVideoChunk = MockEncodedVideoChunk;

  try {
    const blits = [];
    let gpuFlushes = 0;
    const mockGpu = {
      isReady: true,
      blitExternalVideoFrame(dstTexId, frame, crop, dstWidth, dstHeight) {
        blits.push({ dstTexId, frame, crop, dstWidth, dstHeight });
        return true;
      },
    };

    const emu = createMockEmu([
      {
        kind: 'decode',
        codec: 'h264',
        codec_str: 'avc1.64002a',
        is_keyframe: true,
        surface_key: '0x400430000',
        luma_va: '0x400430000',
        chroma_va: '0x400511000',
        width: 1280,
        height: 720,
        output_surface_index: 0,
        frame_index: 1,
        payloadBytes: new Uint8Array([0x00, 0x00, 0x01, 0x67, 0x64, 0x00, 0x2a]),
      },
      {
        kind: 'vic_blit',
        surface_key: '0x400430000',
        src_luma_va: '0x400430000',
        src_chroma_va: '0x400511000',
        src_width: 1280,
        src_height: 720,
        crop_x: 16,
        crop_y: 8,
        crop_w: 1248,
        crop_h: 704,
        dst_tex_id: 7,
        dst_va: '0x400011000',
        dst_chroma_va: '0x0',
        dst_width: 1280,
        dst_height: 720,
        dst_stride: 5120,
        dst_pixel_format: 31,
        dst_block_linear: true,
        dst_gob_height_log2: 4,
      },
    ]);

    const bridge = new NvdecWebCodecsBridge();
    const count = await bridge.drainPending(emu, mockGpu, () => {
      gpuFlushes += 1;
    });

    assert.equal(count, 2);
    assert.equal(env.createdDecoders.length, 1);
    assert.deepEqual(env.createdDecoders[0].configs[0], {
      codec: 'avc1.64002a',
      codedWidth: 1280,
      codedHeight: 720,
      optimizeForLatency: true,
      avc: { format: 'annexb' },
    });
    assert.equal(env.createdDecoders[0].chunks.length, 1);
    assert.equal(env.createdDecoders[0].chunks[0].type, 'key');
    assert.equal(gpuFlushes, 1);
    assert.equal(blits.length, 1);
    assert.equal(blits[0].dstTexId, 7);
    assert.deepEqual(blits[0].crop, { x: 16, y: 8, width: 1248, height: 704 });
    assert.equal(blits[0].dstWidth, 1280);
    assert.equal(blits[0].dstHeight, 720);
    assert.equal(bridge.getStats().gpuBlits, 1);
    assert.equal(bridge.getStats().cpuFallbacks, 0);

    bridge.dispose();
    assert.equal(env.createdFrames[0].closed, true);
    assert.equal(env.createdDecoders[0].closed, true);
  } finally {
    globalThis.VideoDecoder = prevDecoder;
    globalThis.EncodedVideoChunk = prevChunk;
  }
});

test('Out-of-order B-frame timestamp to surfaceKey mapping and VideoFrame.close lifecycle', async () => {
  const prevDecoder = globalThis.VideoDecoder;
  const prevChunk = globalThis.EncodedVideoChunk;
  // Simulate B-frame reordering: decode order [I(slotA), P(slotB), B(slotC)] -> output order [I, B, P]
  const env = createMockWebCodecsEnv({
    deferOrder: (frames) => (frames.length === 3 ? [frames[0], frames[2], frames[1]] : frames),
  });
  globalThis.VideoDecoder = env.MockVideoDecoder;
  globalThis.EncodedVideoChunk = MockEncodedVideoChunk;

  try {
    const blits = [];
    const mockGpu = {
      isReady: true,
      blitExternalVideoFrame(dstTexId, frame) {
        blits.push({ dstTexId, tag: frame.tag, ts: frame.timestamp });
        return true;
      },
    };

    const emu = createMockEmu([
      {
        kind: 'decode',
        codec: 'h264',
        codec_str: 'avc1.64002a',
        is_keyframe: true,
        surface_key: '0x1000',
        luma_va: '0x1000',
        chroma_va: '0x2000',
        width: 320,
        height: 180,
        output_surface_index: 0,
        frame_index: 1,
        payloadBytes: new Uint8Array([0x11]), // tag = 0x11 (I)
      },
      {
        kind: 'decode',
        codec: 'h264',
        codec_str: 'avc1.64002a',
        is_keyframe: false,
        surface_key: '0x3000',
        luma_va: '0x3000',
        chroma_va: '0x4000',
        width: 320,
        height: 180,
        output_surface_index: 1,
        frame_index: 2,
        payloadBytes: new Uint8Array([0x22]), // tag = 0x22 (P)
      },
      {
        kind: 'decode',
        codec: 'h264',
        codec_str: 'avc1.64002a',
        is_keyframe: false,
        surface_key: '0x5000',
        luma_va: '0x5000',
        chroma_va: '0x6000',
        width: 320,
        height: 180,
        output_surface_index: 2,
        frame_index: 3,
        payloadBytes: new Uint8Array([0x33]), // tag = 0x33 (B)
      },
      // VIC blits B-frame (0x5000) first, then P-frame (0x3000)
      {
        kind: 'vic_blit',
        surface_key: '0x5000',
        src_luma_va: '0x5000',
        src_chroma_va: '0x6000',
        src_width: 320,
        src_height: 180,
        crop_x: 0,
        crop_y: 0,
        crop_w: 320,
        crop_h: 180,
        dst_tex_id: 9,
        dst_va: '0x9000',
        dst_chroma_va: '0x0',
        dst_width: 320,
        dst_height: 180,
        dst_stride: 1280,
        dst_pixel_format: 31,
        dst_block_linear: false,
        dst_gob_height_log2: 0,
      },
      {
        kind: 'vic_blit',
        surface_key: '0x3000',
        src_luma_va: '0x3000',
        src_chroma_va: '0x4000',
        src_width: 320,
        src_height: 180,
        crop_x: 0,
        crop_y: 0,
        crop_w: 320,
        crop_h: 180,
        dst_tex_id: 10,
        dst_va: '0xa000',
        dst_chroma_va: '0x0',
        dst_width: 320,
        dst_height: 180,
        dst_stride: 1280,
        dst_pixel_format: 31,
        dst_block_linear: false,
        dst_gob_height_log2: 0,
      },
    ]);

    const bridge = new NvdecWebCodecsBridge();
    await bridge.drainPending(emu, mockGpu);

    // Verify B-frame (0x33) went to tex 9 and P-frame (0x22) went to tex 10!
    assert.equal(blits.length, 2);
    assert.equal(blits[0].dstTexId, 9);
    assert.equal(blits[0].tag, 0x33);
    assert.equal(blits[1].dstTexId, 10);
    assert.equal(blits[1].tag, 0x22);

    // Overwriting an existing surfaceKey must immediately close the replaced VideoFrame
    const prevFrameOn1000 = bridge.getSurfaceFrame('0x1000');
    assert.ok(prevFrameOn1000 && !prevFrameOn1000.closed);

    const replaceEmu = createMockEmu([
      {
        kind: 'decode',
        codec: 'vp8',
        codec_str: 'vp8',
        is_keyframe: true,
        surface_key: '0x1000',
        luma_va: '0x1000',
        chroma_va: '0x2000',
        width: 320,
        height: 180,
        output_surface_index: 3,
        frame_index: 4,
        payloadBytes: new Uint8Array([0x44, 0x00, 0x00, 0x9d, 0x01, 0x2a]),
      },
      {
        kind: 'vic_blit',
        surface_key: '0x1000',
        src_luma_va: '0x1000',
        src_chroma_va: '0x2000',
        src_width: 320,
        src_height: 180,
        crop_x: 0,
        crop_y: 0,
        crop_w: 320,
        crop_h: 180,
        dst_tex_id: 11,
        dst_va: '0xb000',
        dst_chroma_va: '0x0',
        dst_width: 320,
        dst_height: 180,
        dst_stride: 1280,
        dst_pixel_format: 31,
        dst_block_linear: false,
        dst_gob_height_log2: 0,
      },
    ]);
    await bridge.drainPending(replaceEmu, mockGpu);
    assert.equal(prevFrameOn1000.closed, true, 'replaced VideoFrame must be closed');
    assert.equal(blits[2].dstTexId, 11);
    assert.equal(blits[2].tag, 0x44);

    bridge.dispose();
    for (const f of env.createdFrames) {
      assert.equal(f.closed, true, 'every VideoFrame must be closed after dispose()');
    }
  } finally {
    globalThis.VideoDecoder = prevDecoder;
    globalThis.EncodedVideoChunk = prevChunk;
  }
});

test('CPU writeback fallback when dst_tex_id === 0 writes swizzled pixels into guest RAM', async () => {
  const prevDecoder = globalThis.VideoDecoder;
  const prevChunk = globalThis.EncodedVideoChunk;
  const env = createMockWebCodecsEnv();
  globalThis.VideoDecoder = env.MockVideoDecoder;
  globalThis.EncodedVideoChunk = MockEncodedVideoChunk;

  try {
    const width = 16;
    const height = 8;
    const emu = createMockEmu([
      {
        kind: 'decode',
        codec: 'vp8',
        codec_str: 'vp8',
        is_keyframe: true,
        surface_key: '0x500000',
        luma_va: '0x500000',
        chroma_va: '0x510000',
        width,
        height,
        output_surface_index: 3,
        frame_index: 1,
        payloadBytes: new Uint8Array([0x20, 0x00, 0x00, 0x9d, 0x01, 0x2a, 16, 0, 8, 0]),
      },
      {
        kind: 'vic_blit',
        surface_key: '0x500000',
        src_luma_va: '0x500000',
        src_chroma_va: '0x510000',
        src_width: width,
        src_height: height,
        crop_x: 0,
        crop_y: 0,
        crop_w: width,
        crop_h: height,
        dst_tex_id: 0,
        dst_va: '0x400700000',
        dst_chroma_va: '0x0',
        dst_width: width,
        dst_height: height,
        dst_stride: 256,
        dst_pixel_format: 31, // A8B8G8R8 (RGBA8)
        dst_block_linear: true,
        dst_gob_height_log2: 0,
      },
    ]);

    const bridge = new NvdecWebCodecsBridge();
    await bridge.drainPending(emu, null);

    assert.equal(bridge.getStats().cpuFallbacks, 1);
    assert.equal(emu.guestWrites.length, 1);
    assert.equal(emu.guestWrites[0].guestVa, 0x400700000n);
    assert.equal(emu.guestWrites[0].bytes.byteLength, 512);

    // Deswizzle back and verify exact pixel round-trip!
    const linear = deswizzleTegraBlockLinear(emu.guestWrites[0].bytes, width, height, 4, 0);
    assert.deepEqual([...linear.subarray(0, 4)], [0x20, 0x55, 0xaa, 0xff]);
    assert.deepEqual([...linear.subarray(4, 8)], [0x21, 0x55, 0xaa, 0xff]);

    bridge.dispose();
  } finally {
    globalThis.VideoDecoder = prevDecoder;
    globalThis.EncodedVideoChunk = prevChunk;
  }
});

test('Gracefully degrades without throwing when VideoDecoder is unavailable', async () => {
  const prevDecoder = globalThis.VideoDecoder;
  globalThis.VideoDecoder = undefined;
  try {
    const warnings = [];
    const bridge = new NvdecWebCodecsBridge((level, msg) => {
      if (level === 'warn') warnings.push(msg);
    });
    assert.equal(bridge.isAvailable, false);
    const emu = createMockEmu([
      {
        kind: 'decode',
        codec: 'h264',
        codec_str: 'avc1.64002a',
        is_keyframe: true,
        surface_key: '0x1000',
        luma_va: '0x1000',
        chroma_va: '0x2000',
        width: 1280,
        height: 720,
        output_surface_index: 0,
        frame_index: 1,
        payloadBytes: new Uint8Array([0x00, 0x00, 0x01, 0x65]),
      },
    ]);
    await bridge.drainPending(emu, null);
    assert.equal(warnings.length, 1);
    bridge.dispose();
  } finally {
    globalThis.VideoDecoder = prevDecoder;
  }
});

test('Surface cache enforces bounded capacity and closes evicted VideoFrames', async () => {
  const prevDecoder = globalThis.VideoDecoder;
  const prevChunk = globalThis.EncodedVideoChunk;
  const env = createMockWebCodecsEnv();
  globalThis.VideoDecoder = env.MockVideoDecoder;
  globalThis.EncodedVideoChunk = MockEncodedVideoChunk;

  try {
    const jobs = [];
    for (let i = 0; i < 36; i += 1) {
      jobs.push({
        kind: 'decode',
        codec: 'vp8',
        codec_str: 'vp8',
        is_keyframe: i === 0,
        surface_key: `0x${(0x100000 + i * 0x1000).toString(16)}`,
        luma_va: `0x${(0x100000 + i * 0x1000).toString(16)}`,
        chroma_va: '0x0',
        width: 64,
        height: 64,
        output_surface_index: 3,
        frame_index: i + 1,
        payloadBytes: new Uint8Array([i & 0xff, 0x00, 0x00, 0x9d, 0x01, 0x2a]),
      });
    }
    const emu = createMockEmu(jobs);
    const bridge = new NvdecWebCodecsBridge();
    await bridge.drainPending(emu, null);

    assert.equal(bridge.getStats().cachedSurfaces, 32);
    // First 4 frames must have been evicted and closed
    for (let i = 0; i < 4; i += 1) {
      assert.equal(env.createdFrames[i].closed, true, `evicted frame ${i} must be closed`);
    }
    for (let i = 4; i < 36; i += 1) {
      assert.equal(env.createdFrames[i].closed, false, `live frame ${i} must stay open`);
    }

    bridge.dispose();
    for (let i = 0; i < 36; i += 1) {
      assert.equal(env.createdFrames[i].closed, true, `frame ${i} must be closed on dispose`);
    }
  } finally {
    globalThis.VideoDecoder = prevDecoder;
    globalThis.EncodedVideoChunk = prevChunk;
  }
});

test('Async WebCodecs output avoids mid-GOP flush() and never throws keyframe-required errors on delta frames', async () => {
  const prevDecoder = globalThis.VideoDecoder;
  const prevChunk = globalThis.EncodedVideoChunk;
  const errors = [];
  const createdDecoders = [];

  class StrictAsyncVideoDecoder {
    state = 'unconfigured';
    flushCount = 0;
    #needsKey = true;
    #output;

    constructor({ output }) {
      this.#output = output;
      createdDecoders.push(this);
    }

    configure() {
      this.state = 'configured';
      this.#needsKey = true;
    }

    decode(chunk) {
      if (this.#needsKey && chunk.type !== 'key') {
        throw new Error("Failed to execute 'decode' on 'VideoDecoder': A key frame is required after configure() or flush().");
      }
      this.#needsKey = false;
      const frame = new MockVideoFrame({
        timestamp: chunk.timestamp,
        width: 320,
        height: 180,
        tag: chunk.data[0] ?? 0,
      });
      setTimeout(() => this.#output(frame), 2);
    }

    async flush() {
      this.flushCount += 1;
      this.#needsKey = true;
    }

    close() {
      this.state = 'closed';
    }
  }

  globalThis.VideoDecoder = StrictAsyncVideoDecoder;
  globalThis.EncodedVideoChunk = MockEncodedVideoChunk;

  try {
    const blits = [];
    const mockGpu = {
      isReady: true,
      blitExternalVideoFrame(dstTexId, frame) {
        blits.push({ dstTexId, tag: frame.tag });
        return true;
      },
    };

    const emu = createMockEmu([
      {
        kind: 'decode',
        codec: 'h264',
        codec_str: 'avc1.64002a',
        is_keyframe: true,
        surface_key: '0x1000',
        luma_va: '0x1000',
        chroma_va: '0x2000',
        width: 320,
        height: 180,
        output_surface_index: 0,
        frame_index: 1,
        payloadBytes: new Uint8Array([0x11, 0x00, 0x01, 0x65]),
      },
      {
        kind: 'vic_blit',
        surface_key: '0x1000',
        src_luma_va: '0x1000',
        src_chroma_va: '0x2000',
        src_width: 320,
        src_height: 180,
        crop_x: 0,
        crop_y: 0,
        crop_w: 320,
        crop_h: 180,
        dst_tex_id: 1,
        dst_va: '0x9000',
        dst_chroma_va: '0x0',
        dst_width: 320,
        dst_height: 180,
        dst_stride: 1280,
        dst_pixel_format: 31,
        dst_block_linear: false,
        dst_gob_height_log2: 0,
      },
      {
        kind: 'decode',
        codec: 'h264',
        codec_str: 'avc1.64002a',
        is_keyframe: false,
        surface_key: '0x3000',
        luma_va: '0x3000',
        chroma_va: '0x4000',
        width: 320,
        height: 180,
        output_surface_index: 1,
        frame_index: 2,
        payloadBytes: new Uint8Array([0x22, 0x00, 0x01, 0x41]),
      },
      {
        kind: 'vic_blit',
        surface_key: '0x3000',
        src_luma_va: '0x3000',
        src_chroma_va: '0x4000',
        src_width: 320,
        src_height: 180,
        crop_x: 0,
        crop_y: 0,
        crop_w: 320,
        crop_h: 180,
        dst_tex_id: 2,
        dst_va: '0xa000',
        dst_chroma_va: '0x0',
        dst_width: 320,
        dst_height: 180,
        dst_stride: 1280,
        dst_pixel_format: 31,
        dst_block_linear: false,
        dst_gob_height_log2: 0,
      },
    ]);

    const bridge = new NvdecWebCodecsBridge((level, msg) => {
      if (level === 'error') errors.push(msg);
    });
    await bridge.drainPending(emu, mockGpu);

    assert.deepEqual(errors, []);
    assert.equal(createdDecoders.length, 1);
    assert.equal(createdDecoders[0].flushCount, 0, 'async frames must complete without mid-GOP flush()');
    assert.equal(blits.length, 2);
    assert.equal(blits[0].tag, 0x11);
    assert.equal(blits[1].tag, 0x22);

    bridge.dispose();
  } finally {
    globalThis.VideoDecoder = prevDecoder;
    globalThis.EncodedVideoChunk = prevChunk;
  }
});

test('VP9 decode with hidden alt-ref frame and two-plane strided I420->NV12 VIC writeback', async () => {
  const prevDecoder = globalThis.VideoDecoder;
  const prevChunk = globalThis.EncodedVideoChunk;
  const createdDecoders = [];

  class MockVp9Decoder {
    constructor({ output, error }) {
      this._output = output;
      this._error = error;
      this.state = 'unconfigured';
      this.configs = [];
      this.decoded = [];
      this.flushCount = 0;
      createdDecoders.push(this);
    }
    configure(cfg) {
      this.state = 'configured';
      this.configs.push(cfg);
    }
    decode(chunk) {
      this.decoded.push(chunk);
      const marker = chunk.data[0];
      // Simulate VP9 hidden alt-ref: no output frame emitted when marker === 0xFE
      if (marker === 0xfe) {
        return;
      }
      // Emit a 4x4 I420 VideoFrame (Y=16 bytes, U=4 bytes, V=4 bytes)
      const yPlane = new Uint8Array(16).fill(0x40);
      const uPlane = new Uint8Array([0x11, 0x22, 0x33, 0x44]);
      const vPlane = new Uint8Array([0xa1, 0xb2, 0xc3, 0xd4]);
      const i420 = new Uint8Array(24);
      i420.set(yPlane, 0);
      i420.set(uPlane, 16);
      i420.set(vPlane, 20);
      const frame = {
        timestamp: chunk.timestamp,
        format: 'I420',
        codedWidth: 4,
        codedHeight: 4,
        displayWidth: 4,
        displayHeight: 4,
        closed: false,
        allocationSize() {
          return i420.byteLength;
        },
        async copyTo(dst) {
          dst.set(i420, 0);
          return [
            { offset: 0, stride: 4 },
            { offset: 16, stride: 2 },
            { offset: 20, stride: 2 },
          ];
        },
        close() {
          this.closed = true;
        },
      };
      this._output(frame);
    }
    async flush() {
      this.flushCount += 1;
    }
    close() {
      this.state = 'closed';
    }
  }

  globalThis.VideoDecoder = MockVp9Decoder;
  globalThis.EncodedVideoChunk = MockEncodedVideoChunk;

  try {
    const emu = createMockEmu([
      {
        kind: 'decode',
        codec: 'vp9',
        codec_str: 'vp09.00.41.08',
        is_keyframe: true,
        is_hidden: false,
        surface_key: '0x1000',
        luma_va: '0x1000',
        chroma_va: '0x2000',
        width: 4,
        height: 4,
        output_surface_index: 3,
        frame_index: 1,
        payloadBytes: new Uint8Array([0x82, 0x49, 0x83, 0x42]),
      },
      {
        kind: 'decode',
        codec: 'vp9',
        codec_str: 'vp09.00.41.08',
        is_keyframe: false,
        is_hidden: true,
        surface_key: '0x3000',
        luma_va: '0x3000',
        chroma_va: '0x4000',
        width: 4,
        height: 4,
        output_surface_index: 3,
        frame_index: 2,
        payloadBytes: new Uint8Array([0xfe, 0x00, 0x00, 0x00]),
      },
      {
        kind: 'vic_blit',
        surface_key: '0x5000', // presentation-order fallback after hidden alt-ref
        src_luma_va: '0x5000',
        src_chroma_va: '0x6000',
        src_width: 4,
        src_height: 4,
        crop_x: 0,
        crop_y: 0,
        crop_w: 4,
        crop_h: 4,
        dst_tex_id: 99, // must NOT call RGBA GPU blit for NV12!
        dst_va: '0x90000',
        dst_chroma_va: '0x98000',
        dst_width: 4,
        dst_height: 4,
        dst_stride: 16,
        dst_chroma_stride: 16,
        dst_pixel_format: 68, // Y8___V8U8_N420 = standard NV12 (U byte 0, V byte 1)
        dst_block_linear: false,
        dst_gob_height_log2: 0,
      },
    ]);

    let gpuBlitCalled = 0;
    const mockGpu = {
      isReady: true,
      blitExternalVideoFrame() {
        gpuBlitCalled += 1;
        return true;
      },
    };

    const bridge = new NvdecWebCodecsBridge();
    await bridge.drainPending(emu, mockGpu);

    assert.equal(gpuBlitCalled, 0, 'NV12 VIC blit must not route through RGBA blitExternalVideoFrame');
    assert.equal(createdDecoders.length, 1);
    assert.equal(createdDecoders[0].configs[0].codec, 'vp09.00.41.08');
    assert.equal(createdDecoders[0].decoded.length, 2);
    assert.equal(createdDecoders[0].flushCount, 0, 'hidden VP9 frame must never force flush()');

    // Verify two separate guest writes: luma at 0x90000 (stride 16 * 4 = 64B), chroma at 0x98000 (stride 16 * 2 = 32B)
    assert.equal(emu.guestWrites.length, 2);
    assert.equal(emu.guestWrites[0].guestVa, 0x90000n);
    assert.equal(emu.guestWrites[0].bytes.byteLength, 64);
    assert.deepEqual([...emu.guestWrites[0].bytes.subarray(0, 4)], [0x40, 0x40, 0x40, 0x40]);
    assert.deepEqual([...emu.guestWrites[0].bytes.subarray(16, 20)], [0x40, 0x40, 0x40, 0x40]);

    assert.equal(emu.guestWrites[1].guestVa, 0x98000n);
    assert.equal(emu.guestWrites[1].bytes.byteLength, 32);
    // Row 0 interleaved UV: [U0, V0, U1, V1] = [0x11, 0xa1, 0x22, 0xb2]
    assert.deepEqual([...emu.guestWrites[1].bytes.subarray(0, 4)], [0x11, 0xa1, 0x22, 0xb2]);
    // Row 1 at stride 16: [U2, V2, U3, V3] = [0x33, 0xc3, 0x44, 0xd4]
    assert.deepEqual([...emu.guestWrites[1].bytes.subarray(16, 20)], [0x33, 0xc3, 0x44, 0xd4]);

    bridge.dispose();
  } finally {
    globalThis.VideoDecoder = prevDecoder;
    globalThis.EncodedVideoChunk = prevChunk;
  }
});

test('H.264 stream that starts reordering restarts the GOP with the new SPS', async () => {
  const prevDecoder = globalThis.VideoDecoder;
  const prevChunk = globalThis.EncodedVideoChunk;
  const errors = [];
  let decoder = null;

  class StrictVideoDecoder {
    state = 'unconfigured';
    flushCount = 0;
    chunks = [];
    #needsKey = true;
    #output;

    constructor({ output }) {
      this.#output = output;
      decoder = this;
    }

    configure() {
      this.state = 'configured';
    }

    decode(chunk) {
      if (this.#needsKey && chunk.type !== 'key') throw new Error('A key frame is required');
      this.#needsKey = false;
      this.chunks.push(chunk);
      this.#output(
        new MockVideoFrame({ timestamp: chunk.timestamp, width: 64, height: 64, tag: chunk.data.at(-1) }),
      );
    }

    async flush() {
      this.flushCount += 1;
      this.#needsKey = true;
    }

    close() {
      this.state = 'closed';
    }
  }

  globalThis.VideoDecoder = StrictVideoDecoder;
  globalThis.EncodedVideoChunk = MockEncodedVideoChunk;

  try {
    const packet = (sps, slice, tag) => new Uint8Array([0, 0, 1, 0x67, ...sps, 0, 0, 1, slice, tag]);
    const decode = (surface, reorderFrames, payloadBytes) => ({
      kind: 'decode',
      codec: 'h264',
      codec_str: 'avc1.64002a',
      is_keyframe: surface === '0x1000',
      reorder_frames: reorderFrames,
      surface_key: surface,
      width: 64,
      height: 64,
      payloadBytes,
    });
    const emu = createMockEmu([
      decode('0x1000', 0, packet([0xaa], 0x65, 1)),
      decode('0x2000', 0, packet([0xaa], 0x41, 2)),
      decode('0x3000', 2, packet([0xbb, 0xcc], 0x01, 3)),
    ]);
    const bridge = new NvdecWebCodecsBridge((level, msg) => {
      if (level === 'error') errors.push(msg);
    });
    await bridge.drainPending(emu, null);

    assert.deepEqual(errors, []);
    assert.equal(decoder.flushCount, 1);
    assert.deepEqual(
      decoder.chunks.map((chunk) => chunk.data.at(-1)),
      [1, 2, 1, 2, 3],
    );
    assert.deepEqual([...decoder.chunks[2].data], [...packet([0xbb, 0xcc], 0x65, 1)]);
    assert.equal(bridge.getStats().decodedFrames, 3, 'replayed frames are dropped');
    assert.deepEqual(
      ['0x1000', '0x2000', '0x3000'].map((key) => bridge.getSurfaceFrame(key)?.tag),
      [1, 2, 3],
    );
    bridge.dispose();
  } finally {
    globalThis.VideoDecoder = prevDecoder;
    globalThis.EncodedVideoChunk = prevChunk;
  }
});

// Hardware decoding has a few output buffers and stops while all are in use. Software has no such limit.
function createHardwareDecoderEnv(buffers, { software = true } = {}) {
  const env = { modes: [], open: 0, maxOpen: 0, stuck: false, fail: null };

  class HardwareFrame extends MockVideoFrame {
    format = 'RGBA';

    close() {
      if (!this.closed) env.open -= 1;
      super.close();
      env.pump();
    }
  }

  class DetachedFrame extends MockVideoFrame {
    format = 'RGBA';

    constructor(data, { codedWidth, codedHeight, timestamp }) {
      super({ timestamp, width: codedWidth, height: codedHeight, pixels: data });
    }
  }

  class HardwareVideoDecoder {
    state = 'unconfigured';
    #output;
    #error;
    #queue = [];
    #software = false;

    constructor({ output, error }) {
      this.#output = output;
      this.#error = error;
    }

    static async isConfigSupported(config) {
      return { supported: software || config.hardwareAcceleration !== 'prefer-software', config };
    }

    configure(config) {
      this.state = 'configured';
      this.#software = config.hardwareAcceleration === 'prefer-software';
      env.modes.push(config.hardwareAcceleration);
      if (this.#software) return;
      env.pump = () => this.#pump();
      env.fail = (name) => {
        this.close();
        this.#error(new DOMException('Decoder failed', name));
      };
    }

    decode(chunk) {
      this.#queue.push(chunk);
      this.#pump();
    }

    flush() {
      return new Promise((resolve) => {
        this.#queue.push(resolve);
        this.#pump();
      });
    }

    close() {
      this.state = 'closed';
      this.#queue = [];
    }

    #pump() {
      while ((this.#software || !env.stuck) && this.#queue.length > 0) {
        if (typeof this.#queue[0] === 'function') {
          this.#queue.shift()();
          continue;
        }
        if (!this.#software && env.open >= buffers) return;
        const chunk = this.#queue.shift();
        if (this.#software) {
          this.#output(
            new MockVideoFrame({ timestamp: chunk.timestamp, width: 16, height: 16, tag: chunk.data[0] }),
          );
          continue;
        }
        env.open += 1;
        env.maxOpen = Math.max(env.maxOpen, env.open);
        this.#output(
          new HardwareFrame({ timestamp: chunk.timestamp, width: 16, height: 16, tag: chunk.data[0] }),
        );
      }
    }
  }

  return { env, HardwareVideoDecoder, DetachedFrame };
}

async function withVideoGlobals(globals, run) {
  const previous = Object.keys(globals).map((name) => [name, globalThis[name]]);
  Object.assign(globalThis, globals);
  try {
    await run();
  } finally {
    for (const [name, value] of previous) globalThis[name] = value;
  }
}

const hardwareDecodeJob = (index) => ({
  kind: 'decode',
  codec: 'h264',
  codec_str: 'avc1.64002a',
  is_keyframe: index === 0,
  surface_key: `0x${index.toString(16)}000`,
  width: 16,
  height: 16,
  payloadBytes: new Uint8Array([index + 1]),
});

const hardwareBlitJob = (index) => ({
  kind: 'vic_blit',
  surface_key: `0x${index.toString(16)}000`,
  crop_w: 16,
  crop_h: 16,
  dst_tex_id: 1,
  dst_width: 16,
  dst_height: 16,
});

async function runHardwareDecoder({ env, HardwareVideoDecoder, DetachedFrame }, run) {
  const shown = [];
  const warnings = [];
  const gpu = {
    isReady: true,
    blitExternalVideoFrame(_texture, frame) {
      assert.equal(frame.closed, false);
      shown.push(frame);
      return true;
    },
  };
  await withVideoGlobals(
    { VideoDecoder: HardwareVideoDecoder, VideoFrame: DetachedFrame, EncodedVideoChunk: MockEncodedVideoChunk },
    async () => {
      const bridge = new NvdecWebCodecsBridge((level, message) => warnings.push(message));
      const drain = (...jobs) => bridge.drainPending(createMockEmu(jobs), gpu);
      await run({ env, drain, shown, warnings });
      bridge.dispose();
    },
  );
}

const firstPixel = async (frame) => {
  const pixels = new Uint8Array(1);
  await frame.copyTo(pixels);
  return pixels[0];
};

test('More pictures than a hardware decoder has buffers do not stall it', async () => {
  await runHardwareDecoder(createHardwareDecoderEnv(4), async ({ env, drain, shown }) => {
    const indices = Array.from({ length: 12 }, (_, i) => i);
    await drain(...indices.map(hardwareDecodeJob), ...indices.map(hardwareBlitJob));
    assert.deepEqual(await Promise.all(shown.map(firstPixel)), indices.map((i) => i + 1));
    assert.ok(env.open <= 2);
    assert.ok(env.maxOpen <= 4);
    assert.deepEqual(env.modes, ['prefer-hardware']);
  });
});

test('A stuck hardware decoder is replaced by software without losing pictures', async () => {
  await runHardwareDecoder(createHardwareDecoderEnv(4), async ({ env, drain, shown }) => {
    await drain(hardwareDecodeJob(0), hardwareBlitJob(0));
    env.stuck = true;
    await drain(hardwareDecodeJob(1), hardwareDecodeJob(2), hardwareBlitJob(1), hardwareBlitJob(2));
    await drain(hardwareDecodeJob(3), hardwareBlitJob(3));
    assert.deepEqual(await Promise.all(shown.map(firstPixel)), [1, 2, 3, 4]);
    assert.deepEqual(env.modes, ['prefer-hardware', 'prefer-software']);
  });
});

test('A hardware decoder that reports an error is replaced by software', async () => {
  await runHardwareDecoder(createHardwareDecoderEnv(4), async ({ env, drain, shown }) => {
    env.stuck = true;
    await drain(hardwareDecodeJob(0), hardwareDecodeJob(1));
    env.fail('EncodingError');
    await drain(hardwareBlitJob(1), hardwareDecodeJob(2), hardwareBlitJob(2));
    assert.deepEqual(await Promise.all(shown.map(firstPixel)), [2, 3]);
    assert.deepEqual(env.modes, ['prefer-hardware', 'prefer-software']);
  });
});

test('A decoder the browser took away from a background page is started in hardware again', async () => {
  await runHardwareDecoder(createHardwareDecoderEnv(4), async ({ env, drain, shown }) => {
    await drain(hardwareDecodeJob(0));
    env.fail('QuotaExceededError');
    await drain(hardwareDecodeJob(1), hardwareBlitJob(1));
    assert.deepEqual(await Promise.all(shown.map(firstPixel)), [2]);
    assert.deepEqual(env.modes, ['prefer-hardware', 'prefer-hardware']);
  });
});

test('A stuck decoder does not block the game when there is no software decoder', async () => {
  const hardwareOnly = createHardwareDecoderEnv(4, { software: false });
  await runHardwareDecoder(hardwareOnly, async ({ env, drain, shown }) => {
    env.stuck = true;
    await drain(hardwareDecodeJob(0), hardwareBlitJob(0));
    env.stuck = false;
    await drain(hardwareDecodeJob(0), hardwareBlitJob(0));
    assert.deepEqual(await Promise.all(shown.map(firstPixel)), [1]);
    assert.ok(env.modes.every((mode) => mode === 'prefer-hardware'));
  });
});
