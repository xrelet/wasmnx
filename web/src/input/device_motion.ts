// The motion sensors of a phone or tablet.

import type { MotionInput } from './motion.ts';

type MotionEventClass = typeof DeviceMotionEvent & {
  requestPermission?(): Promise<'granted' | 'denied'>;
};

const STANDARD_GRAVITY = 9.80665;

function motionEventClass(): MotionEventClass | null {
  return (globalThis.DeviceMotionEvent as MotionEventClass | undefined) ?? null;
}

/** Computers define the event too, but only touch devices have the sensors. */
export function hasDeviceMotion(): boolean {
  return motionEventClass() !== null && (globalThis.navigator?.maxTouchPoints ?? 0) > 0;
}

/** Turns device axes (x right, y up in portrait) into screen axes for a rotated screen. */
export function toScreenAxes(x: number, y: number, screenAngle: number): [number, number] {
  switch (((screenAngle % 360) + 360) % 360) {
    case 90:
      return [-y, x];
    case 180:
      return [-x, -y];
    case 270:
      return [y, -x];
    default:
      return [x, y];
  }
}

/** Safari, and every browser on iPhone and iPad, reports acceleration with the opposite sign. */
function gravitySign(): 1 | -1 {
  const vendor = globalThis.navigator?.vendor ?? '';
  return vendor.startsWith('Apple') ? 1 : -1;
}

export class DeviceMotionSource {
  #motion: MotionInput;
  #listening = false;
  #wanted = false;
  #gravitySign = gravitySign();

  constructor(motion: MotionInput) {
    this.#motion = motion;
  }

  /** Starts now if the browser allows it, otherwise with the next tap. */
  enable(): void {
    this.#wanted = true;
    void this.start().then((started) => {
      if (!started && this.#wanted) window.addEventListener('click', this.#onClick, { once: true });
    });
  }

  /** On iPhone and iPad this has to run from a tap. Resolves to whether the sensors may be read. */
  async start(): Promise<boolean> {
    const eventClass = motionEventClass();
    if (!eventClass) return false;
    if (this.#listening) return true;
    if (typeof eventClass.requestPermission === 'function') {
      const answer = await eventClass.requestPermission().catch(() => 'denied');
      if (answer !== 'granted') return false;
    }
    if (!this.#listening) {
      this.#listening = true;
      window.addEventListener('devicemotion', this.#onMotion);
    }
    return true;
  }

  stop(): void {
    this.#wanted = false;
    if (!this.#listening) return;
    this.#listening = false;
    window.removeEventListener('devicemotion', this.#onMotion);
  }

  #onClick = (): void => {
    if (this.#wanted) void this.start();
  };

  #onMotion = (event: DeviceMotionEvent): void => {
    const a = event.accelerationIncludingGravity;
    const r = event.rotationRate;
    if (!a || a.x === null || a.y === null || a.z === null) return;
    const angle = screen.orientation?.angle ?? 0;
    const scale = this.#gravitySign / STANDARD_GRAVITY;
    const [ax, ay] = toScreenAxes(a.x * scale, a.y * scale, angle);
    const [gx, gy] = toScreenAxes((r?.alpha ?? 0) / 360, (r?.beta ?? 0) / 360, angle);
    // Older Safari versions report the interval in seconds.
    const interval = event.interval < 1 ? event.interval : event.interval / 1000;
    const seconds = interval > 0 && interval < 0.1 ? interval : 1 / 60;
    this.#motion.add('device', ax, ay, a.z * scale, gx, gy, (r?.gamma ?? 0) / 360, seconds);
  };
}
