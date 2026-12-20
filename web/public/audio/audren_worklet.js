const INITIAL_PRIME_FRAMES = 3072; // ~64.0 ms initial jitter cushion at 48 kHz
const REPRIME_FRAMES = 2560;       // ~53.3 ms (>3 full 60 Hz frames) prevents underrun sawtooth
const FADE_IN_FRAMES = 48;         // ~1.0 ms smooth fade-in prevents click after silence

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
      // Soft exponential fade-out to silence eliminates hard step clicks on underrun.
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
