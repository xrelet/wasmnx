// Switch HID SharedMemory ring buffer layout and HTML5 Gamepad + Keyboard driver.

export const HID_NPAD_OFFSET = 0x9a00;
export const HID_NPAD_ENTRY_STRIDE = 0x5000;
export const HID_NPAD_PLAYER1_INDEX = 0;
export const HID_NPAD_HANDHELD_INDEX = 8;

export const HID_NPAD_STYLE_SET_OFFSET = 0x0000;
export const HID_NPAD_FULLKEY_LIFO_OFFSET = 0x0028;
export const HID_NPAD_HANDHELD_LIFO_OFFSET = 0x0408;

export const HID_LIFO_ENTRY_COUNT = 17;
export const HID_LIFO_HEADER_SIZE = 0x20;
export const HID_LIFO_ENTRY_STRIDE = 0x38;

export const HID_STYLE_PRO_CONTROLLER = 1 << 0;
export const HID_STYLE_HANDHELD = 1 << 1;

export const HID_ATTR_IS_CONNECTED = 1 << 0;

export const HidButton = {
  A: 1 << 0,
  B: 1 << 1,
  X: 1 << 2,
  Y: 1 << 3,
  StickL: 1 << 4,
  StickR: 1 << 5,
  L: 1 << 6,
  R: 1 << 7,
  ZL: 1 << 8,
  ZR: 1 << 9,
  Plus: 1 << 10,
  Minus: 1 << 11,
  DpadLeft: 1 << 12,
  DpadUp: 1 << 13,
  DpadRight: 1 << 14,
  DpadDown: 1 << 15,
} as const;
export type HidButton = (typeof HidButton)[keyof typeof HidButton];

export interface HidKeyBinding {
  code: string;
  label: string;
  action: string;
  button: HidButton;
}

export const DEFAULT_KEY_BINDINGS: readonly HidKeyBinding[] = [
  { code: 'ArrowUp', label: 'Up / W', action: 'D-Pad Up / L-Stick Up', button: HidButton.DpadUp },
  { code: 'ArrowDown', label: 'Down / S', action: 'D-Pad Down / L-Stick Down', button: HidButton.DpadDown },
  { code: 'ArrowLeft', label: 'Left / A', action: 'D-Pad Left / L-Stick Left', button: HidButton.DpadLeft },
  { code: 'ArrowRight', label: 'Right / D', action: 'D-Pad Right / L-Stick Right', button: HidButton.DpadRight },
  { code: 'KeyL', label: 'L / X', action: 'A', button: HidButton.A },
  { code: 'KeyK', label: 'K / Z', action: 'B', button: HidButton.B },
  { code: 'KeyI', label: 'I / C', action: 'X', button: HidButton.X },
  { code: 'KeyJ', label: 'J / V', action: 'Y', button: HidButton.Y },
  { code: 'KeyQ', label: 'Q / U', action: 'L', button: HidButton.L },
  { code: 'KeyE', label: 'E / O', action: 'R', button: HidButton.R },
  { code: 'Digit1', label: '1 / 7', action: 'ZL', button: HidButton.ZL },
  { code: 'Digit3', label: '3 / 9', action: 'ZR', button: HidButton.ZR },
  { code: 'Enter', label: 'Enter', action: 'Plus (+)', button: HidButton.Plus },
  { code: 'ShiftLeft', label: 'Shift', action: 'Minus (-)', button: HidButton.Minus },
  { code: 'ShiftRight', label: 'Shift', action: 'Minus (-)', button: HidButton.Minus },
];

const KEY_TO_BUTTON = new Map<string, HidButton>([
  ['ArrowUp', HidButton.DpadUp],
  ['ArrowDown', HidButton.DpadDown],
  ['ArrowLeft', HidButton.DpadLeft],
  ['ArrowRight', HidButton.DpadRight],
  ['KeyW', HidButton.DpadUp],
  ['KeyS', HidButton.DpadDown],
  ['KeyA', HidButton.DpadLeft],
  ['KeyD', HidButton.DpadRight],
  ['KeyL', HidButton.A],
  ['KeyX', HidButton.A],
  ['KeyK', HidButton.B],
  ['KeyZ', HidButton.B],
  ['KeyI', HidButton.X],
  ['KeyC', HidButton.X],
  ['KeyJ', HidButton.Y],
  ['KeyV', HidButton.Y],
  ['KeyQ', HidButton.L],
  ['KeyU', HidButton.L],
  ['KeyE', HidButton.R],
  ['KeyO', HidButton.R],
  ['Digit1', HidButton.ZL],
  ['Digit7', HidButton.ZL],
  ['Digit3', HidButton.ZR],
  ['Digit9', HidButton.ZR],
  ['Enter', HidButton.Plus],
  ['ShiftLeft', HidButton.Minus],
  ['ShiftRight', HidButton.Minus],
]);

/** Input from the on-screen touch controller, merged into every poll. */
export interface VirtualPadState {
  buttons: number;
  stickLX: number;
  stickLY: number;
  stickRX: number;
  stickRY: number;
  home: boolean;
}

export const EMPTY_VIRTUAL_PAD: Readonly<VirtualPadState> = Object.freeze({
  buttons: 0,
  stickLX: 0,
  stickLY: 0,
  stickRX: 0,
  stickRY: 0,
  home: false,
});

export interface HidInputSnapshot {
  buttons: number;
  stickLX: number;
  stickLY: number;
  stickRX: number;
  stickRY: number;
  samplingNumber: bigint;
  gamepadConnected: boolean;
  gamepadName: string;
  homePressed: boolean;
}

const STICK_MAX = 32767;
const STICK_DEADZONE = 0.14;

function axisToSwitchStick(raw: number, invert = false): number {
  if (Math.abs(raw) < STICK_DEADZONE) {
    return 0;
  }
  const scaled = Math.max(-1, Math.min(1, invert ? -raw : raw));
  return Math.round(scaled * STICK_MAX);
}

export class HidDriver {
  #ramView: DataView | null = null;
  #hidBaseOffset = 0;
  #pressedKeys = new Set<string>();
  #samplingNumber = 0n;
  #attached = false;
  #virtual: VirtualPadState = { ...EMPTY_VIRTUAL_PAD };
  #lastSnapshot: HidInputSnapshot = {
    buttons: 0,
    stickLX: 0,
    stickLY: 0,
    stickRX: 0,
    stickRY: 0,
    samplingNumber: 0n,
    gamepadConnected: false,
    gamepadName: 'None',
    homePressed: false,
  };

  #onKeyDown = (event: KeyboardEvent): void => {
    const target = event.target as HTMLElement | null;
    if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable)) {
      return;
    }
    if (KEY_TO_BUTTON.has(event.code)) {
      this.#pressedKeys.add(event.code);
      if (event.code.startsWith('Arrow')) {
        event.preventDefault();
      }
    }
  };

  #onKeyUp = (event: KeyboardEvent): void => {
    this.#pressedKeys.delete(event.code);
  };

  #onBlur = (): void => {
    this.#pressedKeys.clear();
  };

  bindSharedMemory(buffer: ArrayBufferLike, hidBaseOffset: number): void {
    this.#ramView = new DataView(buffer);
    this.#hidBaseOffset = hidBaseOffset;
    this.#initializeHeaders();
  }

  #initializeHeaders(): void {
    const view = this.#ramView;
    if (!view) {
      return;
    }
    const p1Base = this.#hidBaseOffset + HID_NPAD_OFFSET + HID_NPAD_PLAYER1_INDEX * HID_NPAD_ENTRY_STRIDE;
    const hhBase = this.#hidBaseOffset + HID_NPAD_OFFSET + HID_NPAD_HANDHELD_INDEX * HID_NPAD_ENTRY_STRIDE;
    if (hhBase + HID_NPAD_ENTRY_STRIDE > view.byteLength) {
      return;
    }

    view.setUint32(p1Base + HID_NPAD_STYLE_SET_OFFSET, HID_STYLE_PRO_CONTROLLER, true);
    view.setBigUint64(p1Base + HID_NPAD_FULLKEY_LIFO_OFFSET + 0x08, BigInt(HID_LIFO_ENTRY_COUNT), true);

    view.setUint32(hhBase + HID_NPAD_STYLE_SET_OFFSET, HID_STYLE_HANDHELD, true);
    view.setBigUint64(hhBase + HID_NPAD_HANDHELD_LIFO_OFFSET + 0x08, BigInt(HID_LIFO_ENTRY_COUNT), true);
  }

  attach(target: Window = window): void {
    if (this.#attached) {
      return;
    }
    target.addEventListener('keydown', this.#onKeyDown);
    target.addEventListener('keyup', this.#onKeyUp);
    target.addEventListener('blur', this.#onBlur);
    this.#attached = true;
  }

  detach(target: Window = window): void {
    if (!this.#attached) {
      return;
    }
    target.removeEventListener('keydown', this.#onKeyDown);
    target.removeEventListener('keyup', this.#onKeyUp);
    target.removeEventListener('blur', this.#onBlur);
    this.#pressedKeys.clear();
    this.#attached = false;
  }

  setKeyStateForTest(code: string, pressed: boolean): void {
    if (pressed) {
      this.#pressedKeys.add(code);
    } else {
      this.#pressedKeys.delete(code);
    }
  }

  setVirtualInput(state: Readonly<VirtualPadState>): void {
    this.#virtual = { ...state };
  }

  poll(): HidInputSnapshot {
    let buttons = 0;
    let stickLX = 0;
    let stickLY = 0;
    let stickRX = 0;
    let stickRY = 0;

    for (const code of this.#pressedKeys) {
      const bit = KEY_TO_BUTTON.get(code);
      if (bit !== undefined) {
        buttons |= bit;
      }
    }

    if ((buttons & HidButton.DpadLeft) !== 0) {
      stickLX -= STICK_MAX;
    }
    if ((buttons & HidButton.DpadRight) !== 0) {
      stickLX += STICK_MAX;
    }
    if ((buttons & HidButton.DpadUp) !== 0) {
      stickLY += STICK_MAX;
    }
    if ((buttons & HidButton.DpadDown) !== 0) {
      stickLY -= STICK_MAX;
    }

    // Touch D-pad presses stay on the D-pad; only keyboard arrows double as the left stick.
    const touch = this.#virtual;
    buttons |= touch.buttons;
    if (touch.stickLX !== 0 || touch.stickLY !== 0) {
      stickLX = touch.stickLX;
      stickLY = touch.stickLY;
    }
    stickRX = touch.stickRX;
    stickRY = touch.stickRY;

    let gamepadConnected = false;
    let gamepadName = 'None';
    let homePressed = touch.home;
    if (typeof navigator !== 'undefined' && typeof navigator.getGamepads === 'function') {
      const pads = navigator.getGamepads();
      for (const pad of pads) {
        if (!pad || !pad.connected) {
          continue;
        }
        gamepadConnected = true;
        gamepadName = pad.id || 'Standard Gamepad';

        const b = pad.buttons;
        if (b[0]?.pressed) buttons |= HidButton.B;
        if (b[1]?.pressed) buttons |= HidButton.A;
        if (b[2]?.pressed) buttons |= HidButton.Y;
        if (b[3]?.pressed) buttons |= HidButton.X;
        if (b[4]?.pressed) buttons |= HidButton.L;
        if (b[5]?.pressed) buttons |= HidButton.R;
        if (b[6]?.pressed) buttons |= HidButton.ZL;
        if (b[7]?.pressed) buttons |= HidButton.ZR;
        if (b[8]?.pressed) buttons |= HidButton.Minus;
        if (b[9]?.pressed) buttons |= HidButton.Plus;
        if (b[10]?.pressed) buttons |= HidButton.StickL;
        if (b[11]?.pressed) buttons |= HidButton.StickR;
        if (b[12]?.pressed) buttons |= HidButton.DpadUp;
        if (b[13]?.pressed) buttons |= HidButton.DpadDown;
        if (b[14]?.pressed) buttons |= HidButton.DpadLeft;
        if (b[15]?.pressed) buttons |= HidButton.DpadRight;
        if (b[16]?.pressed) homePressed = true;

        const lx = axisToSwitchStick(pad.axes[0] ?? 0, false);
        const ly = axisToSwitchStick(pad.axes[1] ?? 0, true);
        const rx = axisToSwitchStick(pad.axes[2] ?? 0, false);
        const ry = axisToSwitchStick(pad.axes[3] ?? 0, true);
        if (lx !== 0 || ly !== 0) {
          stickLX = lx;
          stickLY = ly;
        }
        if (rx !== 0 || ry !== 0) {
          stickRX = rx;
          stickRY = ry;
        }
        break;
      }
    }

    this.#samplingNumber += 1n;
    this.#writeLifoSample(buttons, stickLX, stickLY, stickRX, stickRY, this.#samplingNumber);

    this.#lastSnapshot = {
      buttons,
      stickLX,
      stickLY,
      stickRX,
      stickRY,
      samplingNumber: this.#samplingNumber,
      gamepadConnected,
      gamepadName,
      homePressed,
    };
    return this.#lastSnapshot;
  }

  #writeLifoSample(
    buttons: number,
    stickLX: number,
    stickLY: number,
    stickRX: number,
    stickRY: number,
    sample: bigint,
  ): void {
    const view = this.#ramView;
    if (!view) {
      return;
    }

    const targets = [
      this.#hidBaseOffset + HID_NPAD_OFFSET + HID_NPAD_PLAYER1_INDEX * HID_NPAD_ENTRY_STRIDE + HID_NPAD_FULLKEY_LIFO_OFFSET,
      this.#hidBaseOffset + HID_NPAD_OFFSET + HID_NPAD_HANDHELD_INDEX * HID_NPAD_ENTRY_STRIDE + HID_NPAD_HANDHELD_LIFO_OFFSET,
    ];

    const tailIndex = Number(sample % BigInt(HID_LIFO_ENTRY_COUNT));
    const count = sample < BigInt(HID_LIFO_ENTRY_COUNT) ? sample : BigInt(HID_LIFO_ENTRY_COUNT);

    for (const lifoBase of targets) {
      const entryOffset = lifoBase + HID_LIFO_HEADER_SIZE + tailIndex * HID_LIFO_ENTRY_STRIDE;
      if (entryOffset + HID_LIFO_ENTRY_STRIDE > view.byteLength) {
        continue;
      }
      view.setBigUint64(entryOffset + 0x00, sample, true);
      view.setBigUint64(entryOffset + 0x08, sample, true);
      view.setBigUint64(entryOffset + 0x10, BigInt(buttons >>> 0), true);
      view.setInt32(entryOffset + 0x18, stickLX, true);
      view.setInt32(entryOffset + 0x1c, stickLY, true);
      view.setInt32(entryOffset + 0x20, stickRX, true);
      view.setInt32(entryOffset + 0x24, stickRY, true);
      view.setUint32(entryOffset + 0x28, HID_ATTR_IS_CONNECTED, true);
      view.setUint32(entryOffset + 0x2c, 0, true);
      view.setBigUint64(entryOffset + 0x30, 0n, true);

      view.setBigUint64(lifoBase + 0x08, BigInt(HID_LIFO_ENTRY_COUNT), true);
      view.setBigUint64(lifoBase + 0x10, BigInt(tailIndex), true);
      view.setBigUint64(lifoBase + 0x18, count, true);
    }
  }

  getLastSnapshot(): HidInputSnapshot {
    return this.#lastSnapshot;
  }
}

export function formatPressedButtons(mask: number): string[] {
  const names: Array<[HidButton, string]> = [
    [HidButton.A, 'A'],
    [HidButton.B, 'B'],
    [HidButton.X, 'X'],
    [HidButton.Y, 'Y'],
    [HidButton.L, 'L'],
    [HidButton.R, 'R'],
    [HidButton.ZL, 'ZL'],
    [HidButton.ZR, 'ZR'],
    [HidButton.Plus, 'Plus'],
    [HidButton.Minus, 'Minus'],
    [HidButton.DpadUp, 'Up'],
    [HidButton.DpadDown, 'Down'],
    [HidButton.DpadLeft, 'Left'],
    [HidButton.DpadRight, 'Right'],
    [HidButton.StickL, 'L3'],
    [HidButton.StickR, 'R3'],
  ];
  return names.filter(([bit]) => (mask & bit) !== 0).map(([, label]) => label);
}
