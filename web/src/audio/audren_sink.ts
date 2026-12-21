// Web Audio AudioWorklet PCM sink backed by a lock-free SharedArrayBuffer ring buffer,
// with automatic fallback to ScriptProcessorNode when AudioWorklet or SharedArrayBuffer
// is unavailable (e.g. non-secure HTTP origins).

const RING_HEADER_INTS = 4; // [readFrame, writeFrame, capacityFrames, underrunCount]
const DEFAULT_SAMPLE_RATE = 48000;
const DEFAULT_CAPACITY_FRAMES = 32768; // ~682 ms at 48 kHz stereo
const INITIAL_PRIME_FRAMES = 3072; // ~64.0 ms initial jitter cushion before playback starts
const REPRIME_FRAMES = 2560; // ~53.3 ms (>3 full 60 Hz frames) prevents underrun sawtooth
const FADE_IN_FRAMES = 48;

const WORKLET_PROCESSOR_SOURCE = `
const INITIAL_PRIME_FRAMES = ${INITIAL_PRIME_FRAMES};
const REPRIME_FRAMES = ${REPRIME_FRAMES};
const FADE_IN_FRAMES = ${FADE_IN_FRAMES};
class WasmnxAudrenProcessor extends AudioWorkletProcessor {
  #ctrl;
  #pcm;
  #capacity;
  #primed = false;
  #everPrimed = false;
  #fadeInRemaining = 0;
  #lastL = 0;
  #lastR = 0;

  constructor(options) {
    super();
    const opts = options.processorOptions || {};
    this.#ctrl = opts.ctrlBuffer ? new Int32Array(opts.ctrlBuffer) : null;
    this.#pcm = opts.pcmBuffer ? new Float32Array(opts.pcmBuffer) : null;
    this.#capacity = this.#ctrl ? Atomics.load(this.#ctrl, 2) : 0;
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    if (!out || out.length === 0) {
      return true;
    }
    const left = out[0];
    const right = out.length > 1 ? out[1] : null;
    const frames = left.length;

    if (!this.#ctrl || !this.#pcm || this.#capacity <= 0) {
      left.fill(0);
      if (right) right.fill(0);
      return true;
    }

    const readIdx = Atomics.load(this.#ctrl, 0);
    const writeIdx = Atomics.load(this.#ctrl, 1);
    let available = writeIdx - readIdx;
    if (available < 0) {
      available += this.#capacity;
    }

    if (!this.#primed) {
      const target = this.#everPrimed ? REPRIME_FRAMES : INITIAL_PRIME_FRAMES;
      if (available < Math.min(target, this.#capacity >> 1)) {
        left.fill(0);
        if (right) right.fill(0);
        this.#lastL = 0;
        this.#lastR = 0;
        return true;
      }
      this.#primed = true;
      this.#everPrimed = true;
      this.#fadeInRemaining = FADE_IN_FRAMES;
    }

    const mask = this.#capacity - 1;
    const toRead = Math.min(available, frames);
    for (let i = 0; i < toRead; i += 1) {
      const slot = ((readIdx + i) & mask) * 2;
      let l = this.#pcm[slot];
      let r = this.#pcm[slot + 1];
      if (this.#fadeInRemaining > 0) {
        const gain = (FADE_IN_FRAMES - this.#fadeInRemaining + 1) / FADE_IN_FRAMES;
        l *= gain;
        r *= gain;
        this.#fadeInRemaining -= 1;
      }
      left[i] = l;
      if (right) {
        right[i] = r;
      }
      this.#lastL = l;
      this.#lastR = r;
    }
    if (toRead < frames) {
      Atomics.add(this.#ctrl, 3, 1);
      let l = this.#lastL;
      let r = this.#lastR;
      for (let i = toRead; i < frames; i += 1) {
        l *= 0.92;
        r *= 0.92;
        left[i] = l;
        if (right) {
          right[i] = r;
        }
      }
      this.#lastL = 0;
      this.#lastR = 0;
      this.#primed = false;
    }

    Atomics.store(this.#ctrl, 0, (readIdx + toRead) & mask);
    return true;
  }
}
registerProcessor('wasmnx-audren-processor', WasmnxAudrenProcessor);
`;

export interface AudrenStats {
  running: boolean;
  sampleRate: number;
  bufferedFrames: number;
  capacityFrames: number;
  underruns: number;
  sharedRingActive: boolean;
}

export class AudrenSink {
  #context: AudioContext | null = null;
  #startPromise: Promise<void> | null = null;
  #startGeneration = 0;
  #workletNode: AudioWorkletNode | null = null;
  #fallbackNode: ScriptProcessorNode | null = null;
  #gainNode: GainNode | null = null;
  #ctrlBuffer: SharedArrayBuffer | ArrayBuffer;
  #pcmBuffer: SharedArrayBuffer | ArrayBuffer;
  #ctrl: Int32Array;
  #pcm: Float32Array;
  #capacityFrames: number;
  #sharedRingActive: boolean;
  #volume = 0.8;
  #resamplePhase = 0;
  #resamplePrevL = 0;
  #resamplePrevR = 0;

  constructor(capacityFrames = DEFAULT_CAPACITY_FRAMES) {
    // Power-of-two capacity allows cheap bitmask wrapping inside the AudioWorklet thread.
    const pow2 = 1 << Math.ceil(Math.log2(Math.max(512, capacityFrames)));
    this.#capacityFrames = pow2;

    const useShared = typeof SharedArrayBuffer !== 'undefined';
    this.#sharedRingActive = useShared;
    this.#ctrlBuffer = useShared
      ? new SharedArrayBuffer(RING_HEADER_INTS * 4)
      : new ArrayBuffer(RING_HEADER_INTS * 4);
    this.#pcmBuffer = useShared
      ? new SharedArrayBuffer(pow2 * 2 * 4)
      : new ArrayBuffer(pow2 * 2 * 4);

    this.#ctrl = new Int32Array(this.#ctrlBuffer);
    this.#pcm = new Float32Array(this.#pcmBuffer);
    this.#ctrl[0] = 0;
    this.#ctrl[1] = 0;
    this.#ctrl[2] = pow2;
    this.#ctrl[3] = 0;
  }

  get sharedRingBuffers(): { ctrlBuffer: SharedArrayBuffer | ArrayBuffer; pcmBuffer: SharedArrayBuffer | ArrayBuffer } {
    return { ctrlBuffer: this.#ctrlBuffer, pcmBuffer: this.#pcmBuffer };
  }

  async #attachWorklet(ctx: AudioContext): Promise<boolean> {
    if (!ctx.audioWorklet || !this.#sharedRingActive) {
      return false;
    }

    let loaded = false;
    try {
      await ctx.audioWorklet.addModule('/audio/audren_worklet.js');
      loaded = true;
    } catch {
      const blob = new Blob([WORKLET_PROCESSOR_SOURCE], { type: 'application/javascript' });
      const moduleUrl = URL.createObjectURL(blob);
      try {
        await ctx.audioWorklet.addModule(moduleUrl);
        loaded = true;
      } catch {
        loaded = false;
      } finally {
        URL.revokeObjectURL(moduleUrl);
      }
    }

    if (!loaded || !this.#gainNode) {
      return false;
    }

    const node = new AudioWorkletNode(ctx, 'wasmnx-audren-processor', {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [2],
      processorOptions: {
        ctrlBuffer: this.#ctrlBuffer,
        pcmBuffer: this.#pcmBuffer,
      },
    });
    node.connect(this.#gainNode);
    this.#workletNode = node;
    return true;
  }

  #attachFallbackNode(ctx: AudioContext): boolean {
    if (typeof ctx.createScriptProcessor !== 'function' || !this.#gainNode) {
      return false;
    }
    const node = ctx.createScriptProcessor(1024, 0, 2);
    const mask = this.#capacityFrames - 1;
    node.onaudioprocess = (event: AudioProcessingEvent) => {
      const left = event.outputBuffer.getChannelData(0);
      const right = event.outputBuffer.numberOfChannels > 1 ? event.outputBuffer.getChannelData(1) : null;
      const frames = left.length;

      const readIdx = this.#sharedRingActive ? Atomics.load(this.#ctrl, 0) : this.#ctrl[0]!;
      const writeIdx = this.#sharedRingActive ? Atomics.load(this.#ctrl, 1) : this.#ctrl[1]!;
      let available = writeIdx - readIdx;
      if (available < 0) {
        available += this.#capacityFrames;
      }

      if (available < frames) {
        if (this.#sharedRingActive) {
          Atomics.add(this.#ctrl, 3, 1);
        } else {
          this.#ctrl[3] = (this.#ctrl[3] ?? 0) + 1;
        }
      }

      const toRead = Math.min(available, frames);
      for (let i = 0; i < toRead; i += 1) {
        const slot = ((readIdx + i) & mask) * 2;
        left[i] = this.#pcm[slot]!;
        if (right) {
          right[i] = this.#pcm[slot + 1]!;
        }
      }
      for (let i = toRead; i < frames; i += 1) {
        left[i] = 0;
        if (right) {
          right[i] = 0;
        }
      }

      const nextRead = (readIdx + toRead) & mask;
      if (this.#sharedRingActive) {
        Atomics.store(this.#ctrl, 0, nextRead);
      } else {
        this.#ctrl[0] = nextRead;
      }
    };
    node.connect(this.#gainNode);
    this.#fallbackNode = node;
    return true;
  }

  async start(): Promise<void> {
    if (this.#context) {
      if (this.#context.state === 'suspended') {
        try {
          await this.#context.resume();
        } catch {
          // Deferred until next user gesture.
        }
      }
      return;
    }
    if (this.#startPromise) {
      return this.#startPromise;
    }
    if (typeof AudioContext === 'undefined') {
      return;
    }

    const gen = this.#startGeneration;
    const pending = (async () => {
      const ctx = new AudioContext({ sampleRate: DEFAULT_SAMPLE_RATE, latencyHint: 'interactive' });
      const gainNode = ctx.createGain();
      gainNode.gain.value = this.#volume;
      gainNode.connect(ctx.destination);
      this.#gainNode = gainNode;

      const workletAttached = await this.#attachWorklet(ctx);
      if (gen !== this.#startGeneration) {
        if (this.#workletNode) {
          this.#workletNode.disconnect();
          this.#workletNode = null;
        }
        gainNode.disconnect();
        if (this.#gainNode === gainNode) {
          this.#gainNode = null;
        }
        try {
          await ctx.close();
        } catch {
          // Ignore close faults on cancelled start.
        }
        return;
      }
      if (!workletAttached) {
        this.#attachFallbackNode(ctx);
      }

      this.#context = ctx;
      if (ctx.state === 'suspended') {
        try {
          await ctx.resume();
        } catch {
          // Browser autoplay policy may defer resume until user gesture.
        }
      }
    })();

    this.#startPromise = pending;
    try {
      await pending;
    } finally {
      if (this.#startPromise === pending) {
        this.#startPromise = null;
      }
    }
  }

  writeInterleavedPcm(stereoSamples: Float32Array): number {
    const inFrames = Math.floor(stereoSamples.length / 2);
    if (inFrames <= 0) {
      return 0;
    }

    const actualRate = this.#context?.sampleRate ?? DEFAULT_SAMPLE_RATE;
    let src = stereoSamples;
    let framesToWrite = inFrames;

    // Resample 48 kHz Switch PCM cleanly when the host AudioContext runs at a different sample rate (e.g. 44.1 kHz / 96 kHz).
    if (actualRate > 0 && actualRate !== DEFAULT_SAMPLE_RATE) {
      const ratio = DEFAULT_SAMPLE_RATE / actualRate;
      const maxOut = Math.ceil(inFrames / ratio) + 4;
      const resampled = new Float32Array(maxOut * 2);
      let outCount = 0;
      let phase = this.#resamplePhase;
      const prevL = this.#resamplePrevL;
      const prevR = this.#resamplePrevR;
      while (phase < inFrames && outCount < maxOut) {
        const idx = Math.floor(phase);
        const frac = phase - idx;
        const l0 = idx < 0 ? prevL : stereoSamples[idx * 2]!;
        const r0 = idx < 0 ? prevR : stereoSamples[idx * 2 + 1]!;
        const i1 = Math.min(idx + 1, inFrames - 1);
        const l1 = stereoSamples[i1 * 2]!;
        const r1 = stereoSamples[i1 * 2 + 1]!;
        resampled[outCount * 2] = l0 + (l1 - l0) * frac;
        resampled[outCount * 2 + 1] = r0 + (r1 - r0) * frac;
        outCount += 1;
        phase += ratio;
      }
      this.#resamplePhase = phase - inFrames;
      this.#resamplePrevL = stereoSamples[(inFrames - 1) * 2]!;
      this.#resamplePrevR = stereoSamples[(inFrames - 1) * 2 + 1]!;
      src = resampled;
      framesToWrite = outCount;
    }

    const mask = this.#capacityFrames - 1;
    const readIdx = this.#sharedRingActive ? Atomics.load(this.#ctrl, 0) : this.#ctrl[0]!;
    let writeIdx = this.#sharedRingActive ? Atomics.load(this.#ctrl, 1) : this.#ctrl[1]!;

    let used = writeIdx - readIdx;
    if (used < 0) {
      used += this.#capacityFrames;
    }
    const freeFrames = this.#capacityFrames - 1 - used;
    const count = Math.min(framesToWrite, freeFrames);

    for (let i = 0; i < count; i += 1) {
      const slot = ((writeIdx + i) & mask) * 2;
      this.#pcm[slot] = src[i * 2]!;
      this.#pcm[slot + 1] = src[i * 2 + 1]!;
    }

    writeIdx = (writeIdx + count) & mask;
    if (this.#sharedRingActive) {
      Atomics.store(this.#ctrl, 1, writeIdx);
    } else {
      this.#ctrl[1] = writeIdx;
    }
    return count;
  }

  setVolume(volume: number): void {
    this.#volume = Math.max(0, Math.min(1, volume));
    if (this.#gainNode) {
      this.#gainNode.gain.value = this.#volume;
    }
  }

  async pause(): Promise<void> {
    if (this.#context && this.#context.state === 'running') {
      await this.#context.suspend();
    }
  }

  async resume(): Promise<void> {
    if (this.#context && this.#context.state === 'suspended') {
      await this.#context.resume();
    }
  }

  async stop(): Promise<void> {
    this.#startGeneration += 1;
    if (this.#workletNode) {
      this.#workletNode.disconnect();
      this.#workletNode = null;
    }
    if (this.#fallbackNode) {
      this.#fallbackNode.onaudioprocess = null;
      this.#fallbackNode.disconnect();
      this.#fallbackNode = null;
    }
    if (this.#gainNode) {
      this.#gainNode.disconnect();
      this.#gainNode = null;
    }
    if (this.#context) {
      const ctx = this.#context;
      this.#context = null;
      await ctx.close();
    }
    this.#ctrl[0] = 0;
    this.#ctrl[1] = 0;
  }

  getStats(): AudrenStats {
    const readIdx = this.#sharedRingActive ? Atomics.load(this.#ctrl, 0) : this.#ctrl[0]!;
    const writeIdx = this.#sharedRingActive ? Atomics.load(this.#ctrl, 1) : this.#ctrl[1]!;
    let bufferedFrames = writeIdx - readIdx;
    if (bufferedFrames < 0) {
      bufferedFrames += this.#capacityFrames;
    }
    return {
      running: this.#context?.state === 'running',
      sampleRate: this.#context?.sampleRate ?? DEFAULT_SAMPLE_RATE,
      bufferedFrames,
      capacityFrames: this.#capacityFrames,
      underruns: this.#sharedRingActive ? Atomics.load(this.#ctrl, 3) : this.#ctrl[3]!,
      sharedRingActive: this.#sharedRingActive,
    };
  }
}
