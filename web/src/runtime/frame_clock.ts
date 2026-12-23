/** Length of a Switch display frame. */
export const GUEST_FRAME_MS = 1000 / 60;

const PERIOD_SAMPLES = 31;
/** Displays this close to 60 Hz drive the guest directly, which avoids doubled or dropped frames. */
const LOCK_TOLERANCE_MS = 0.8;
/** Timer jitter that still counts as on time. */
const EARLY_MS = 1;

/** Turns display frames of any refresh rate into 60 guest frames per second. */
export class FrameClock {
  #periods: number[] = [];
  #lastDisplayMs = 0;
  #nextMs = 0;
  #locked = true;

  /** Whether guest frames follow display frames one to one. */
  get locked(): boolean {
    return this.#locked;
  }

  /** Records a display frame to measure the refresh rate. */
  noteDisplayFrame(now: number): void {
    const period = now - this.#lastDisplayMs;
    this.#lastDisplayMs = now;
    if (period <= 0 || period > 100) return;
    this.#periods.push(period);
    if (this.#periods.length < PERIOD_SAMPLES) return;
    const median = this.#periods.sort((a, b) => a - b)[PERIOD_SAMPLES >> 1]!;
    this.#periods.length = 0;
    this.#locked = Math.abs(median - GUEST_FRAME_MS) <= LOCK_TOLERANCE_MS;
  }

  /** Starts the next guest frame if it is due. */
  take(now: number, isDisplayFrame: boolean): boolean {
    if (this.#locked) {
      if (!isDisplayFrame) return false;
      this.#nextMs = now + GUEST_FRAME_MS;
      return true;
    }
    if (now < this.#nextMs - EARLY_MS) return false;
    // After a stall the clock restarts instead of rushing through the missed frames.
    const behind = now - this.#nextMs;
    this.#nextMs = (behind > GUEST_FRAME_MS ? now : this.#nextMs) + GUEST_FRAME_MS;
    return true;
  }

  /** Time until the next guest frame is due. */
  delay(now: number): number {
    return Math.max(0, this.#nextMs - now);
  }
}

interface HeldPresent {
  due: number;
  resume: () => void;
}

/** Keeps every presented frame on screen for as many guest frames as the game asked for. */
export class PresentPacer {
  #frame = 0;
  #lastDue = 0;
  #held: HeldPresent[] = [];

  get waiting(): boolean {
    return this.#held.length > 0;
  }

  /** Resumes the guest once its frame has been shown for `interval` frames, or now if it is late. */
  present(interval: number, resume: () => void): void {
    this.#lastDue = Math.max(this.#lastDue + Math.max(1, interval), this.#frame);
    if (this.#lastDue <= this.#frame) {
      resume();
      return;
    }
    this.#held.push({ due: this.#lastDue, resume });
  }

  nextFrame(): void {
    this.#frame += 1;
    this.#release((held) => held.due <= this.#frame);
  }

  releaseAll(): void {
    this.#lastDue = this.#frame;
    this.#release(() => true);
  }

  #release(isDue: (held: HeldPresent) => boolean): void {
    if (this.#held.length === 0) return;
    const held = this.#held;
    this.#held = held.filter((entry) => !isDue(entry));
    for (const entry of held) {
      if (isDue(entry)) entry.resume();
    }
  }
}
