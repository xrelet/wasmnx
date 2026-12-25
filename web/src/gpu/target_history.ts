/** Most frames between two draws for a render target to count as redrawn all the time. Frames of
 *  applets on top count too, so a game that keeps drawing can still have gaps. */
const MAX_FRAMES_APART = 4;
/** Frames in a row before a render target counts as redrawn all the time. */
const STEADY_FRAMES = 10;

/**
 * Tells render targets that are redrawn all the time from those a game draws only once or for a few
 * frames, such as text it renders into a texture and then keeps. A steady target can miss a draw,
 * as the next frame fills it in. For the others that draw would be lost.
 */
export class TargetHistory<T extends object> {
  readonly #runs = new WeakMap<T, { start: number; last: number }>();

  /** Notes that `target` is drawn to in `frame`. */
  mark(target: T, frame: number): void {
    const run = this.#runs.get(target);
    if (!run) {
      this.#runs.set(target, { start: frame, last: frame });
      return;
    }
    if (frame - run.last > MAX_FRAMES_APART) run.start = frame;
    run.last = frame;
  }

  isSteady(target: T, frame: number): boolean {
    const run = this.#runs.get(target);
    if (!run || frame - run.last > MAX_FRAMES_APART) return false;
    return frame - run.start >= STEADY_FRAMES;
  }
}
