// Aims with the mouse, either by turning a simulated motion sensor or by pushing the right stick.

import type { MouseAim } from './controller_settings.ts';
import type { MotionInput } from './motion.ts';
import { STICK_MAX } from './pad_state.ts';

/** Key codes of the mouse buttons, by MouseEvent.button. */
export const MOUSE_BUTTONS = [
  'MouseLeft',
  'MouseMiddle',
  'MouseRight',
  'MouseBack',
  'MouseForward',
] as const;

const DEGREES_PER_PIXEL = 0.06;
const RADIANS = Math.PI / 180;
/** Looking further up or down than this would tip the simulated controller over. */
const MAX_PITCH = 80;
/** Mouse speed in pixels per millisecond that pushes the stick all the way. */
const FULL_STICK_SPEED = 1.5;
/** Games ignore small stick movement, so slow mouse movement starts from here. */
const MIN_STICK = 0.25;
const MAX_STEP_SECONDS = 0.05;

export interface MouseAimOutput {
  setKey(code: string, pressed: boolean): void;
  setStick(x: number, y: number): void;
}

export class MouseAimSource {
  sensitivity = 1;
  #mode: MouseAim = 'off';
  #motion: MotionInput;
  #output: MouseAimOutput;
  #element: Element | null = null;
  #dx = 0;
  #dy = 0;
  #pitch = 0;
  #lastTick = 0;

  constructor(motion: MotionInput, output: MouseAimOutput) {
    this.#motion = motion;
    this.#output = output;
  }

  get mode(): MouseAim {
    return this.#mode;
  }

  set mode(mode: MouseAim) {
    if (mode === this.#mode) return;
    this.#mode = mode;
    this.#output.setStick(0, 0);
    if (mode === 'off') this.release();
  }

  get captured(): boolean {
    return this.#element !== null;
  }

  /** Hides the pointer and takes over the mouse until Escape. Has to run from a click. */
  capture(element: Element): void {
    if (this.#mode === 'off' || this.captured) return;
    document.addEventListener('pointerlockchange', this.#onLockChange);
    // Browsers refuse for a moment after Escape. The next click tries again.
    void Promise.resolve(element.requestPointerLock()).catch(() => {});
  }

  release(): void {
    if (this.captured) document.exitPointerLock();
  }

  /** Passes on the movement since the last call. Called every frame. */
  tick(now: number): void {
    const elapsed = (now - this.#lastTick) / 1000;
    if (!this.captured || elapsed <= 0) return;
    this.#lastTick = now;
    const seconds = Math.min(elapsed, MAX_STEP_SECONDS);
    const dx = this.#dx * this.sensitivity;
    const dy = this.#dy * this.sensitivity;
    this.#dx = 0;
    this.#dy = 0;
    if (this.#mode === 'motion') this.#turn(dx, dy, seconds);
    else this.#pushStick(dx, dy, seconds);
  }

  move(dx: number, dy: number): void {
    this.#dx += dx;
    this.#dy += dy;
  }

  #turn(dx: number, dy: number, seconds: number): void {
    const wanted = this.#pitch - dy * DEGREES_PER_PIXEL;
    const next = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, wanted));
    const pitchRate = (next - this.#pitch) / 360 / seconds;
    const yawRate = (-dx * DEGREES_PER_PIXEL) / 360 / seconds;
    this.#pitch = next;
    // Up as the tilted controller sees it. Turning left or right goes around this axis.
    const upY = Math.sin(next * RADIANS);
    const upZ = Math.cos(next * RADIANS);
    this.#motion.add('mouse', 0, -upY, -upZ, pitchRate, yawRate * upY, yawRate * upZ, seconds);
  }

  #pushStick(dx: number, dy: number, seconds: number): void {
    const speed = Math.hypot(dx, dy) / (seconds * 1000);
    if (speed === 0) {
      this.#output.setStick(0, 0);
      return;
    }
    const push = Math.min(1, MIN_STICK + (speed / FULL_STICK_SPEED) * (1 - MIN_STICK));
    const scale = (push * STICK_MAX) / Math.hypot(dx, dy);
    this.#output.setStick(Math.round(dx * scale), Math.round(-dy * scale));
  }

  #onLockChange = (): void => {
    const element = document.pointerLockElement;
    if (element) this.#begin(element);
    else this.#end();
  };

  #begin(element: Element): void {
    this.#element = element;
    this.#dx = 0;
    this.#dy = 0;
    this.#lastTick = performance.now();
    document.addEventListener('mousemove', this.#onMove);
    document.addEventListener('mousedown', this.#onButton);
    document.addEventListener('mouseup', this.#onButton);
    document.addEventListener('contextmenu', this.#onContextMenu);
  }

  #end(): void {
    this.#element = null;
    document.removeEventListener('pointerlockchange', this.#onLockChange);
    document.removeEventListener('mousemove', this.#onMove);
    document.removeEventListener('mousedown', this.#onButton);
    document.removeEventListener('mouseup', this.#onButton);
    document.removeEventListener('contextmenu', this.#onContextMenu);
    for (const code of MOUSE_BUTTONS) this.#output.setKey(code, false);
    this.#output.setStick(0, 0);
  }

  #onMove = (event: MouseEvent): void => {
    this.move(event.movementX, event.movementY);
  };

  #onButton = (event: MouseEvent): void => {
    event.preventDefault();
    const code = MOUSE_BUTTONS[event.button];
    if (code) this.#output.setKey(code, event.type === 'mousedown');
  };

  #onContextMenu = (event: Event): void => {
    event.preventDefault();
  };
}
