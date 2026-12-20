class WasmnxAudrenProcessor extends AudioWorkletProcessor {
  #ctrl;
  #pcm;
  #capacity;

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

    if (available < frames) {
      Atomics.add(this.#ctrl, 3, 1);
    }

    const mask = this.#capacity - 1;
    const toRead = Math.min(available, frames);
    for (let i = 0; i < toRead; i += 1) {
      const slot = ((readIdx + i) & mask) * 2;
      left[i] = this.#pcm[slot];
      if (right) {
        right[i] = this.#pcm[slot + 1];
      }
    }
    for (let i = toRead; i < frames; i += 1) {
      left[i] = 0;
      if (right) {
        right[i] = 0;
      }
    }

    Atomics.store(this.#ctrl, 0, (readIdx + toRead) & mask);
    return true;
  }
}

registerProcessor('wasmnx-audren-processor', WasmnxAudrenProcessor);
