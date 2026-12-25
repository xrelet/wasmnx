// Keyboard, Gamepad API, touch and WebHID input for the guest.

import {
  CONTROLLER_TYPES,
  compileGamepad,
  compileKeys,
  ControllerSettingsStore,
  controllerTypeOfGamepad,
  inputBit,
  type ControllerSettings,
  type ControllerType,
  type PreferredGamepad,
} from './controller_settings.ts';
import { DeviceMotionSource } from './device_motion.ts';
import { MotionInput, type MotionTarget } from './motion.ts';
import { MouseAimSource } from './mouse_aim.ts';
import {
  PAD_FLAG_CONNECTED,
  PAD_FLAG_HOME,
  PAD_PLAYERS,
  PadLane,
  PadState,
  PadWord,
  STICK_MAX,
  type PadTarget,
} from './pad_state.ts';
import {
  canRumble,
  GAMEPAD_RUMBLE_INTERVAL_MS,
  playGamepadRumble,
  RumblePlayer,
  VIBRATION_WORDS,
  type RumbleOutput,
  type RumbleTest,
} from './rumble.ts';
import { browserHid, SwitchHidManager, type HidApi } from './switch_hid.ts';

/** The guest that has input: where its pad state and sensors go and where its vibration comes from. */
export interface InputTarget extends PadTarget, MotionTarget {
  /** Address of the guest's vibration values. Reading them clears the strongest pulse so far. */
  takeVibration?(): bigint | number;
  /** Player slot of every controller, packed. The controller applet can change it. */
  assignment?(): number;
  setAssignment?(packed: number): void;
}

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

const ALL_BUTTONS = 0xffff;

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
  gamepadConnected: boolean;
  gamepadName: string;
  homePressed: boolean;
}

const KEYBOARD_LANE = PadState.laneOffset(0, PadLane.Keyboard);
const TOUCH_LANE = PadState.laneOffset(0, PadLane.Touch);

const HOME_BIT = inputBit('Home');
const LEFT_X = [inputBit('LeftStickLeft'), inputBit('LeftStickRight')] as const;
const LEFT_Y = [inputBit('LeftStickDown'), inputBit('LeftStickUp')] as const;
const RIGHT_X = [inputBit('RightStickLeft'), inputBit('RightStickRight')] as const;
const RIGHT_Y = [inputBit('RightStickDown'), inputBit('RightStickUp')] as const;
const DPAD_X = [HidButton.DpadLeft, HidButton.DpadRight] as const;
const DPAD_Y = [HidButton.DpadDown, HidButton.DpadUp] as const;

function keyAxis(mask: number, [low, high]: readonly [number, number]): number {
  return ((mask & high) !== 0 ? STICK_MAX : 0) - ((mask & low) !== 0 ? STICK_MAX : 0);
}

function padAxis(raw: number, deadzone: number): number {
  if (Math.abs(raw) < deadzone) {
    return 0;
  }
  return Math.round(Math.max(-1, Math.min(1, raw)) * STICK_MAX);
}

/** The gamepad to read: the preferred one if it is connected, otherwise the first. */
export function selectGamepad(
  pads: ReadonlyArray<Gamepad | null>,
  preferred: PreferredGamepad | null,
): Gamepad | null {
  let first: Gamepad | null = null;
  let sameModel: Gamepad | null = null;
  for (let i = 0; i < pads.length; i += 1) {
    const pad = pads[i];
    if (!pad || !pad.connected) continue;
    first ??= pad;
    if (preferred && pad.id === preferred.id) {
      if (pad.index === preferred.index) return pad;
      sameModel ??= pad;
    }
  }
  return sameModel ?? first;
}

// Keys that scroll the page or press the focused control.
const SCROLL_KEYS = new Set(['Space', 'PageUp', 'PageDown', 'End']);

export class HidDriver {
  readonly pads = new PadState();
  readonly motion = new MotionInput();
  readonly deviceMotion = new DeviceMotionSource(this.motion);
  readonly mouse = new MouseAimSource(this.motion, {
    setKey: (code, pressed) => this.#setKey(code, pressed),
    setStick: (x, y) => this.#setMouseStick(x, y),
  });
  readonly webHid: SwitchHidManager;
  #settings: ControllerSettingsStore;
  #unsubSettings: (() => void) | null = null;
  #keyMasks = new Map<string, number>();
  #gamepadMasks: Int32Array = new Int32Array(0);
  #pressedKeys = new Set<string>();
  #mouseX = 0;
  #mouseY = 0;
  #attached = false;
  #paused = false;
  #target: InputTarget | null = null;
  // The gamepad each player holds, by gamepad index. Player 1 has the preferred or first one.
  #padIndices: Array<number | null> = Array.from({ length: PAD_PLAYERS }, () => null);
  #padTypes: ControllerType[] = Array.from({ length: PAD_PLAYERS }, () => 'auto');
  #gamepad: Gamepad | null = null;
  // Which player slot of the console every controller has, kept when input moves to another guest.
  #assignment: number | null = null;
  #rumble = new RumblePlayer();
  #gamepadRumble: RumbleOutput = {
    intervalMs: GAMEPAD_RUMBLE_INTERVAL_MS,
    play: (values) => this.#gamepad === null || playGamepadRumble(this.#gamepad, values),
  };

  constructor(
    settings = new ControllerSettingsStore(null),
    hid: HidApi | null = browserHid(),
  ) {
    this.#settings = settings;
    this.webHid = new SwitchHidManager(this.pads, hid, this.motion);
    this.webHid.subscribe(() => this.#updateTypes());
    this.webHid.onSplit = () => settings.update({ pairJoycons: false });
    this.#compile(settings.get());
  }

  get settings(): ControllerSettingsStore {
    return this.#settings;
  }

  #onKeyDown = (event: KeyboardEvent): void => {
    const target = event.target as HTMLElement | null;
    const tag = target?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target?.isContentEditable) {
      return;
    }
    if (!this.#readsKeyboard() || !this.#keyMasks.has(event.code)) {
      return;
    }
    if (event.code.startsWith('Arrow') || (SCROLL_KEYS.has(event.code) && tag === 'BODY')) {
      event.preventDefault();
    }
    if (!event.repeat) {
      this.#setKey(event.code, true);
    }
  };

  #onKeyUp = (event: KeyboardEvent): void => {
    this.#setKey(event.code, false);
  };

  #onBlur = (): void => {
    this.#pressedKeys.clear();
    this.mouse.release();
    this.#updateKeyboard();
  };

  attach(target: Window = window): void {
    if (this.#attached) {
      return;
    }
    target.addEventListener('keydown', this.#onKeyDown);
    target.addEventListener('keyup', this.#onKeyUp);
    target.addEventListener('blur', this.#onBlur);
    this.#attached = true;
    this.#unsubSettings = this.#settings.subscribe((next) => this.#apply(next));
    this.#apply(this.#settings.get());
  }

  detach(target: Window = window): void {
    if (!this.#attached) {
      return;
    }
    target.removeEventListener('keydown', this.#onKeyDown);
    target.removeEventListener('keyup', this.#onKeyUp);
    target.removeEventListener('blur', this.#onBlur);
    this.#attached = false;
    this.#unsubSettings?.();
    this.#unsubSettings = null;
    this.webHid.setActive(false);
    this.deviceMotion.stop();
    this.bindTarget(null);
    this.#onBlur();
  }

  setKeyStateForTest(code: string, pressed: boolean): void {
    this.#setKey(code, pressed);
  }

  setVirtualInput(state: Readonly<VirtualPadState>): void {
    const lanes = this.pads.lanes;
    lanes[TOUCH_LANE + PadWord.Buttons] = state.buttons;
    lanes[TOUCH_LANE + PadWord.LX] = state.stickLX;
    lanes[TOUCH_LANE + PadWord.LY] = state.stickLY;
    lanes[TOUCH_LANE + PadWord.RX] = state.stickRX;
    lanes[TOUCH_LANE + PadWord.RY] = state.stickRY;
    lanes[TOUCH_LANE + PadWord.Flags] = state.home ? PAD_FLAG_HOME : 0;
    this.pads.commit(0, true);
  }

  /** Sends input to this guest from now on. Cheap to call every frame with the same target. */
  bindTarget(target: InputTarget | null): void {
    if (target !== this.#target && this.#assignment !== null) target?.setAssignment?.(this.#assignment);
    this.#target = target;
    const active = this.#paused ? null : target;
    this.pads.bind(active);
    this.motion.bind(active);
  }

  /** Whether the controller in use can vibrate. */
  get canRumble(): boolean {
    return this.webHid.connected || canRumble(this.#gamepad);
  }

  startRumbleTest(test: RumbleTest): void {
    this.#rumble.startTest(test, performance.now());
  }

  /** Passes the guest's vibration, or a running test, on to the controller. Called every frame. */
  updateRumble(now: number): void {
    this.#rumble.update(now, this.#rumbleOutput(), this.#readVibration);
  }

  #rumbleOutput(): RumbleOutput | null {
    if (this.webHid.connected) return this.webHid;
    return this.#gamepad ? this.#gamepadRumble : null;
  }

  #readVibration = (): Float32Array | null => {
    const target = this.#target;
    if (this.#paused || !target?.takeVibration) return null;
    const ptr = Number(target.takeVibration());
    return new Float32Array(target.memory.buffer, ptr, VIBRATION_WORDS);
  };

  /** While paused the state keeps updating for the settings preview, but the guest sees no input. */
  setGuestInputPaused(paused: boolean): void {
    this.#paused = paused;
    if (paused) this.mouse.release();
    this.bindTarget(this.#target);
  }

  get homePressed(): boolean {
    return !this.#paused && (this.pads.merged[PadWord.Flags]! & PAD_FLAG_HOME) !== 0;
  }

  /** Reads the Gamepad API, the only source without events. The caller publishes the frame's sample. */
  poll(): void {
    const settings = this.#settings.get();
    this.mouse.tick(performance.now());
    if (settings.source !== 'auto' && settings.source !== 'gamepad') {
      return;
    }
    if (typeof navigator === 'undefined' || typeof navigator.getGamepads !== 'function') {
      return;
    }
    const pads = navigator.getGamepads();
    this.#gamepad = selectGamepad(pads, settings.preferredGamepad);
    this.#assignPlayers(pads);
    for (let player = 0; player < PAD_PLAYERS; player += 1) {
      const index = this.#padIndices[player]!;
      if (index !== null) this.#readGamepad(player, pads[index]!, settings.deadzone);
    }
  }

  /** Remembers the player slots picked in the guest. Called every frame. */
  trackAssignment(): void {
    if (!this.#paused && this.#target?.assignment) this.#assignment = this.#target.assignment();
  }

  /** Gives every connected gamepad a player and keeps it there until it disconnects. */
  #assignPlayers(pads: ReadonlyArray<Gamepad | null>): void {
    const first = this.#gamepad?.index ?? null;
    const players = this.#padIndices;
    if (players[0] !== first) this.#setPlayerPad(0, first, this.#gamepad);
    for (let player = 1; player < PAD_PLAYERS; player += 1) {
      const index = players[player]!;
      if (index !== null && (index === first || !pads[index]?.connected)) {
        this.#setPlayerPad(player, null, null);
      }
    }
    for (let i = 0; i < pads.length; i += 1) {
      const pad = pads[i];
      if (!pad?.connected || players.includes(i)) continue;
      const free = players.indexOf(null, 1);
      if (free === -1) return;
      this.#setPlayerPad(free, i, pad);
    }
  }

  #setPlayerPad(player: number, index: number | null, pad: Gamepad | null): void {
    this.#padIndices[player] = index;
    this.#padTypes[player] = pad ? controllerTypeOfGamepad(pad.id) : 'auto';
    this.#updateType(player);
    this.pads.clearLane(player, PadLane.Pad);
    this.pads.commit(player, false);
  }

  #readGamepad(player: number, { buttons, axes }: Gamepad, deadzone: number): void {
    const masks = this.#gamepadMasks;
    const count = Math.min(buttons.length, masks.length);
    let mask = 0;
    for (let i = 0; i < count; i += 1) {
      if (buttons[i]!.pressed) mask |= masks[i]!;
    }
    const lanes = this.pads.lanes;
    const lane = PadState.laneOffset(player, PadLane.Pad);
    lanes[lane + PadWord.Buttons] = mask & ALL_BUTTONS;
    lanes[lane + PadWord.LX] = padAxis(axes[0] ?? 0, deadzone);
    lanes[lane + PadWord.LY] = -padAxis(axes[1] ?? 0, deadzone);
    lanes[lane + PadWord.RX] = padAxis(axes[2] ?? 0, deadzone);
    lanes[lane + PadWord.RY] = -padAxis(axes[3] ?? 0, deadzone);
    lanes[lane + PadWord.Flags] =
      PAD_FLAG_CONNECTED | ((mask & HOME_BIT) !== 0 ? PAD_FLAG_HOME : 0);
    this.pads.commit(player, false);
  }

  getLastSnapshot(): HidInputSnapshot {
    const merged = this.pads.merged;
    const connected = this.#gamepad !== null || this.webHid.connected;
    let gamepadName = 'None';
    if (this.#gamepad) gamepadName = this.#gamepad.id || 'Standard Gamepad';
    else if (connected) gamepadName = 'Nintendo controller (WebHID)';
    return {
      buttons: merged[PadWord.Buttons]!,
      stickLX: merged[PadWord.LX]!,
      stickLY: merged[PadWord.LY]!,
      stickRX: merged[PadWord.RX]!,
      stickRY: merged[PadWord.RY]!,
      gamepadConnected: connected,
      gamepadName,
      homePressed: this.homePressed,
    };
  }

  #readsKeyboard(): boolean {
    const { source } = this.#settings.get();
    return source === 'auto' || source === 'keyboard';
  }

  #compile(settings: ControllerSettings): void {
    this.#keyMasks = compileKeys(settings.keys);
    this.#gamepadMasks = compileGamepad(settings.gamepad);
    this.webHid.pairJoycons = settings.pairJoycons;
    this.#updateTypes();
    this.webHid.deadzone = settings.deadzone;
    this.webHid.motionEnabled = settings.controllerMotion;
    this.#rumble.strength = settings.rumble;
    this.mouse.sensitivity = settings.mouseSensitivity;
    this.mouse.mode = this.#readsKeyboard() ? settings.mouseAim : 'off';
  }

  #updateTypes(): void {
    for (let player = 0; player < PAD_PLAYERS; player += 1) this.#updateType(player);
  }

  /** Tells the guest what a player holds, unless the settings name a type. */
  #updateType(player: number): void {
    const { type: chosen } = this.#settings.get();
    const real = this.webHid.typeOf(player);
    const type = chosen === 'auto' ? (real ?? this.#padTypes[player]!) : chosen;
    const isSingle = type === 'joycon-left' || type === 'joycon-right';
    this.pads.setControllerType(player, CONTROLLER_TYPES.indexOf(type), isSingle && type === real);
  }

  #apply(settings: ControllerSettings): void {
    this.#compile(settings);
    if (!this.#readsKeyboard()) this.#pressedKeys.clear();
    this.#updateKeyboard();
    if (settings.source !== 'auto' && settings.source !== 'gamepad') this.#releaseGamepads();
    this.webHid.setActive(settings.source === 'webhid');
    if (settings.deviceMotion) this.deviceMotion.enable();
    else this.deviceMotion.stop();
  }

  #setKey(code: string, pressed: boolean): void {
    if (pressed === this.#pressedKeys.has(code)) return;
    if (pressed) this.#pressedKeys.add(code);
    else this.#pressedKeys.delete(code);
    this.#updateKeyboard();
  }

  #setMouseStick(x: number, y: number): void {
    if (x === this.#mouseX && y === this.#mouseY) return;
    this.#mouseX = x;
    this.#mouseY = y;
    this.#updateKeyboard();
  }

  /** Takes the mouse for aiming if that is on. Returns whether the game uses the mouse this way. */
  captureMouse(element: Element): boolean {
    if (this.mouse.captured) return true;
    if (this.mouse.mode === 'off' || this.#paused || !this.#target) return false;
    this.mouse.capture(element);
    return true;
  }

  #updateKeyboard(): void {
    let mask = 0;
    for (const code of this.#pressedKeys) mask |= this.#keyMasks.get(code) ?? 0;
    let lx = keyAxis(mask, LEFT_X);
    let ly = keyAxis(mask, LEFT_Y);
    if (lx === 0 && ly === 0 && this.#settings.get().dpadMovesStick) {
      lx = keyAxis(mask, DPAD_X);
      ly = keyAxis(mask, DPAD_Y);
    }
    const lanes = this.pads.lanes;
    lanes[KEYBOARD_LANE + PadWord.Buttons] = mask & ALL_BUTTONS;
    lanes[KEYBOARD_LANE + PadWord.LX] = lx;
    lanes[KEYBOARD_LANE + PadWord.LY] = ly;
    lanes[KEYBOARD_LANE + PadWord.RX] = keyAxis(mask, RIGHT_X) || this.#mouseX;
    lanes[KEYBOARD_LANE + PadWord.RY] = keyAxis(mask, RIGHT_Y) || this.#mouseY;
    lanes[KEYBOARD_LANE + PadWord.Flags] = (mask & HOME_BIT) !== 0 ? PAD_FLAG_HOME : 0;
    this.pads.commit(0, true);
  }

  #releaseGamepads(): void {
    this.#gamepad = null;
    for (let player = 0; player < PAD_PLAYERS; player += 1) {
      if (this.#padIndices[player] !== null) this.#setPlayerPad(player, null, null);
    }
  }
}
