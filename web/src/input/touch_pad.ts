// Pointer handling for the on-screen controller. Each pointer binds to the
// control it lands on (stick, D-pad or button) and keeps that binding until it
// lifts, so several fingers can hold different controls at once. Buttons in the
// same data-group (the face buttons) let a finger slide from one to the next.

import { EMPTY_VIRTUAL_PAD, HidButton, type VirtualPadState } from './hid_driver.ts';

const STICK_MAX = 32767;
const STICK_DEADZONE = 0.12;
const STICK_TRAVEL = 0.34; // knob travel as a fraction of the base width
const DPAD_DEADZONE = 0.12; // fraction of the pad width around the center
const DPAD_AXIS = 0.38; // cos/sin threshold, about 67.5 degrees, gives 8 directions
const SLIDE_SLOP_PX = 6;

export const TOUCH_BUTTON_BITS: Readonly<Record<string, number>> = {
  A: HidButton.A,
  B: HidButton.B,
  X: HidButton.X,
  Y: HidButton.Y,
  L: HidButton.L,
  R: HidButton.R,
  ZL: HidButton.ZL,
  ZR: HidButton.ZR,
  Plus: HidButton.Plus,
  Minus: HidButton.Minus,
  StickL: HidButton.StickL,
  StickR: HidButton.StickR,
};

type Binding =
  | { kind: 'stick'; el: HTMLElement; side: 'left' | 'right' }
  | { kind: 'dpad'; el: HTMLElement; mask: number }
  | { kind: 'button'; el: HTMLElement; name: string; group: string | null };

export interface TouchPadOptions {
  haptics?: boolean;
}

/** Maps a vector inside a stick base to Switch stick units (Y up is positive). */
export function stickVectorToAxes(dx: number, dy: number, travel: number): [number, number] {
  if (travel <= 0) {
    return [0, 0];
  }
  let nx = dx / travel;
  let ny = dy / travel;
  const mag = Math.hypot(nx, ny);
  if (mag < STICK_DEADZONE) {
    return [0, 0];
  }
  if (mag > 1) {
    nx /= mag;
    ny /= mag;
  }
  // "|| 0" folds -0 into 0.
  return [Math.round(nx * STICK_MAX) || 0, Math.round(-ny * STICK_MAX) || 0];
}

/** Maps an offset from the D-pad center to direction bits, diagonals included. */
export function dpadVectorToMask(dx: number, dy: number, size: number): number {
  const mag = Math.hypot(dx, dy);
  if (mag < size * DPAD_DEADZONE || mag === 0) {
    return 0;
  }
  const cos = dx / mag;
  const sin = dy / mag;
  let mask = 0;
  if (cos > DPAD_AXIS) mask |= HidButton.DpadRight;
  if (cos < -DPAD_AXIS) mask |= HidButton.DpadLeft;
  if (sin > DPAD_AXIS) mask |= HidButton.DpadDown;
  if (sin < -DPAD_AXIS) mask |= HidButton.DpadUp;
  return mask;
}

const DPAD_DIRS: ReadonlyArray<[number, string]> = [
  [HidButton.DpadUp, 'up'],
  [HidButton.DpadDown, 'down'],
  [HidButton.DpadLeft, 'left'],
  [HidButton.DpadRight, 'right'],
];

export class TouchPadController {
  #root: HTMLElement;
  #sink: (state: VirtualPadState) => void;
  #haptics: boolean;
  #bindings = new Map<number, Binding>();
  #sticks: Record<'left' | 'right', [number, number]> = { left: [0, 0], right: [0, 0] };
  #last: VirtualPadState = { ...EMPTY_VIRTUAL_PAD };
  #attached = false;

  constructor(root: HTMLElement, sink: (state: VirtualPadState) => void, options: TouchPadOptions = {}) {
    this.#root = root;
    this.#sink = sink;
    this.#haptics = options.haptics ?? true;
  }

  setHaptics(enabled: boolean): void {
    this.#haptics = enabled;
  }

  attach(): void {
    if (this.#attached) {
      return;
    }
    this.#root.addEventListener('pointerdown', this.#onDown);
    this.#root.addEventListener('pointermove', this.#onMove);
    this.#root.addEventListener('pointerup', this.#onUp);
    this.#root.addEventListener('pointercancel', this.#onUp);
    this.#root.addEventListener('lostpointercapture', this.#onUp);
    this.#root.addEventListener('contextmenu', this.#onContextMenu);
    window.addEventListener('blur', this.#releaseAll);
    document.addEventListener('visibilitychange', this.#onVisibility);
    this.#attached = true;
  }

  detach(): void {
    if (!this.#attached) {
      return;
    }
    this.#root.removeEventListener('pointerdown', this.#onDown);
    this.#root.removeEventListener('pointermove', this.#onMove);
    this.#root.removeEventListener('pointerup', this.#onUp);
    this.#root.removeEventListener('pointercancel', this.#onUp);
    this.#root.removeEventListener('lostpointercapture', this.#onUp);
    this.#root.removeEventListener('contextmenu', this.#onContextMenu);
    window.removeEventListener('blur', this.#releaseAll);
    document.removeEventListener('visibilitychange', this.#onVisibility);
    this.#attached = false;
    this.#releaseAll();
  }

  #onContextMenu = (event: Event): void => {
    event.preventDefault();
  };

  #onVisibility = (): void => {
    if (document.visibilityState !== 'visible') {
      this.#releaseAll();
    }
  };

  #releaseAll = (): void => {
    const held = [...this.#bindings.values()];
    this.#bindings.clear();
    for (const binding of held) {
      this.#clearVisual(binding);
    }
    this.#sticks = { left: [0, 0], right: [0, 0] };
    this.#publish();
  };

  #onDown = (event: PointerEvent): void => {
    const target = event.target instanceof Element ? event.target.closest<HTMLElement>('[data-control]') : null;
    if (!target || !this.#root.contains(target)) {
      return;
    }
    event.preventDefault();
    try {
      target.setPointerCapture(event.pointerId);
    } catch {
      // Synthetic pointers cannot be captured; moves still bubble to the root.
    }
    const kind = target.dataset.control;
    let binding: Binding | null = null;
    if (kind === 'stick') {
      binding = { kind: 'stick', el: target, side: target.dataset.stick === 'right' ? 'right' : 'left' };
    } else if (kind === 'dpad') {
      binding = { kind: 'dpad', el: target, mask: 0 };
    } else if (kind === 'button' && target.dataset.button) {
      binding = { kind: 'button', el: target, name: target.dataset.button, group: target.dataset.group ?? null };
      this.#pulse();
    }
    if (!binding) {
      return;
    }
    this.#bindings.set(event.pointerId, binding);
    this.#track(binding, event.clientX, event.clientY);
    this.#publish();
  };

  #onMove = (event: PointerEvent): void => {
    const binding = this.#bindings.get(event.pointerId);
    if (!binding) {
      return;
    }
    event.preventDefault();
    this.#track(binding, event.clientX, event.clientY);
    this.#publish();
  };

  #onUp = (event: PointerEvent): void => {
    const binding = this.#bindings.get(event.pointerId);
    if (!binding) {
      return;
    }
    this.#bindings.delete(event.pointerId);
    if (binding.kind === 'stick') {
      this.#sticks[binding.side] = [0, 0];
    }
    this.#clearVisual(binding);
    this.#publish();
  };

  #track(binding: Binding, x: number, y: number): void {
    if (binding.kind === 'stick') {
      const rect = binding.el.getBoundingClientRect();
      const travel = rect.width * STICK_TRAVEL;
      let dx = x - (rect.left + rect.width / 2);
      let dy = y - (rect.top + rect.height / 2);
      const mag = Math.hypot(dx, dy);
      if (mag > travel && mag > 0) {
        dx = (dx / mag) * travel;
        dy = (dy / mag) * travel;
      }
      this.#sticks[binding.side] = stickVectorToAxes(dx, dy, travel);
      const knob = binding.el.querySelector<HTMLElement>('.touch-stick-knob');
      if (knob) {
        knob.style.transform = `translate(${dx.toFixed(1)}px, ${dy.toFixed(1)}px)`;
      }
      binding.el.toggleAttribute('data-pressed', true);
      return;
    }
    if (binding.kind === 'dpad') {
      const rect = binding.el.getBoundingClientRect();
      const mask = dpadVectorToMask(
        x - (rect.left + rect.width / 2),
        y - (rect.top + rect.height / 2),
        rect.width,
      );
      if (mask !== binding.mask && (mask & ~binding.mask) !== 0) {
        this.#pulse();
      }
      binding.mask = mask;
      for (const [bit, dir] of DPAD_DIRS) {
        binding.el.querySelector(`[data-dir="${dir}"]`)?.toggleAttribute('data-pressed', (mask & bit) !== 0);
      }
      return;
    }
    if (binding.group) {
      const next = this.#buttonAt(binding.group, x, y);
      if (next && next !== binding.el && next.dataset.button) {
        binding.el.removeAttribute('data-pressed');
        binding.el = next;
        binding.name = next.dataset.button;
        this.#pulse();
      }
    }
    binding.el.toggleAttribute('data-pressed', true);
  }

  #buttonAt(group: string, x: number, y: number): HTMLElement | null {
    const candidates = this.#root.querySelectorAll<HTMLElement>(`[data-control="button"][data-group="${group}"]`);
    for (const el of candidates) {
      const r = el.getBoundingClientRect();
      if (
        x >= r.left - SLIDE_SLOP_PX &&
        x <= r.right + SLIDE_SLOP_PX &&
        y >= r.top - SLIDE_SLOP_PX &&
        y <= r.bottom + SLIDE_SLOP_PX
      ) {
        return el;
      }
    }
    return null;
  }

  #clearVisual(binding: Binding): void {
    if (binding.kind === 'stick') {
      const knob = binding.el.querySelector<HTMLElement>('.touch-stick-knob');
      if (knob) {
        knob.style.transform = '';
      }
    } else if (binding.kind === 'dpad') {
      binding.el.querySelectorAll('[data-dir]').forEach((arm) => arm.removeAttribute('data-pressed'));
      return;
    }
    // A button stays lit while another finger still holds it.
    const stillHeld = [...this.#bindings.values()].some((b) => b.el === binding.el);
    if (!stillHeld) {
      binding.el.removeAttribute('data-pressed');
    }
  }

  #pulse(): void {
    if (this.#haptics && typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
      navigator.vibrate(8);
    }
  }

  #publish(): void {
    let buttons = 0;
    let home = false;
    for (const binding of this.#bindings.values()) {
      if (binding.kind === 'dpad') {
        buttons |= binding.mask;
      } else if (binding.kind === 'button') {
        if (binding.name === 'Home') {
          home = true;
        } else {
          buttons |= TOUCH_BUTTON_BITS[binding.name] ?? 0;
        }
      }
    }
    const next: VirtualPadState = {
      buttons,
      stickLX: this.#sticks.left[0],
      stickLY: this.#sticks.left[1],
      stickRX: this.#sticks.right[0],
      stickRY: this.#sticks.right[1],
      home,
    };
    const prev = this.#last;
    if (
      next.buttons === prev.buttons &&
      next.home === prev.home &&
      next.stickLX === prev.stickLX &&
      next.stickLY === prev.stickLY &&
      next.stickRX === prev.stickRX &&
      next.stickRY === prev.stickRY
    ) {
      return;
    }
    this.#last = next;
    this.#sink(next);
  }
}
