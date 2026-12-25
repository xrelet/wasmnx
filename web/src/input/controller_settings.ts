// Where controller input comes from and how keys and gamepad buttons map to the Switch controller.

import { browserStorage } from '../runtime/browser_storage.ts';

export type InputSource = 'auto' | 'keyboard' | 'gamepad' | 'webhid';
export const INPUT_SOURCES: readonly InputSource[] = ['auto', 'keyboard', 'gamepad', 'webhid'];

/** What the controllers show up as in docked mode, in HostControllerType order. */
export const CONTROLLER_TYPES = ['auto', 'pro', 'joycons', 'joycon-left', 'joycon-right'] as const;
export type ControllerType = (typeof CONTROLLER_TYPES)[number];

/** What moving the mouse over a running game does. */
export const MOUSE_AIMS = ['off', 'motion', 'stick'] as const;
export type MouseAim = (typeof MOUSE_AIMS)[number];
export const MIN_MOUSE_SENSITIVITY = 0.2;
export const MAX_MOUSE_SENSITIVITY = 3;

const NINTENDO_PRODUCTS: Readonly<Record<string, ControllerType>> = {
  '2006': 'joycon-left',
  '2007': 'joycon-right',
  '200e': 'joycons',
  '2009': 'pro',
};

/** What a gamepad is, from the name the browser gives it. */
export function controllerTypeOfGamepad(id: string): ControllerType {
  const product = /057e\W+(?:product\W+)?(20[0-9a-f]{2})/i.exec(id)?.[1];
  return NINTENDO_PRODUCTS[product?.toLowerCase() ?? ''] ?? 'auto';
}

/** Bindable inputs. The first 16 are in HID button bit order. */
export const SWITCH_INPUTS = [
  'A',
  'B',
  'X',
  'Y',
  'StickL',
  'StickR',
  'L',
  'R',
  'ZL',
  'ZR',
  'Plus',
  'Minus',
  'DpadLeft',
  'DpadUp',
  'DpadRight',
  'DpadDown',
  'LeftStickLeft',
  'LeftStickUp',
  'LeftStickRight',
  'LeftStickDown',
  'RightStickLeft',
  'RightStickUp',
  'RightStickRight',
  'RightStickDown',
  'Home',
] as const;
export type SwitchInput = (typeof SWITCH_INPUTS)[number];

/** Gamepad sticks are read as axes, so only buttons can be assigned there. */
export const GAMEPAD_INPUTS: readonly SwitchInput[] = SWITCH_INPUTS.filter(
  (input) => !input.startsWith('LeftStick') && !input.startsWith('RightStick'),
);

export function inputBit(input: SwitchInput): number {
  return 1 << SWITCH_INPUTS.indexOf(input);
}

export const KEYS_PER_INPUT = 2;
export const MAX_DEADZONE = 0.5;
export const DEFAULT_DEADZONE = 0.14;

export type KeyBindings = Readonly<Record<SwitchInput, readonly string[]>>;
export type GamepadBindings = Readonly<Partial<Record<SwitchInput, number>>>;

const NO_KEYS = Object.fromEntries(SWITCH_INPUTS.map((input) => [input, []])) as unknown as KeyBindings;

export const DEFAULT_KEYS: KeyBindings = {
  ...NO_KEYS,
  A: ['KeyL', 'KeyX'],
  B: ['KeyK', 'KeyZ'],
  X: ['KeyI', 'KeyC'],
  Y: ['KeyJ', 'KeyV'],
  L: ['KeyQ', 'KeyU'],
  R: ['KeyE', 'KeyO'],
  ZL: ['Digit1', 'Digit7'],
  ZR: ['Digit3', 'Digit9'],
  Plus: ['Enter'],
  Minus: ['ShiftLeft', 'ShiftRight'],
  DpadUp: ['ArrowUp', 'KeyW'],
  DpadDown: ['ArrowDown', 'KeyS'],
  DpadLeft: ['ArrowLeft', 'KeyA'],
  DpadRight: ['ArrowRight', 'KeyD'],
};

/** Movement on WASD with the mouse for aiming and shooting. */
export const SHOOTER_KEYS: KeyBindings = {
  ...NO_KEYS,
  LeftStickUp: ['KeyW'],
  LeftStickLeft: ['KeyA'],
  LeftStickDown: ['KeyS'],
  LeftStickRight: ['KeyD'],
  ZR: ['MouseLeft'],
  R: ['MouseRight', 'KeyQ'],
  StickR: ['MouseMiddle', 'KeyF'],
  ZL: ['ShiftLeft'],
  B: ['Space'],
  A: ['KeyE', 'Enter'],
  X: ['KeyX'],
  Y: ['KeyR'],
  L: ['KeyC'],
  StickL: ['KeyV'],
  DpadUp: ['ArrowUp', 'Digit1'],
  DpadLeft: ['ArrowLeft', 'Digit2'],
  DpadDown: ['ArrowDown', 'Digit3'],
  DpadRight: ['ArrowRight', 'Digit4'],
  Plus: ['KeyP'],
  Minus: ['KeyO'],
};

/** Button indices of the W3C standard gamepad, by position. */
export const DEFAULT_GAMEPAD: GamepadBindings = {
  B: 0,
  A: 1,
  Y: 2,
  X: 3,
  L: 4,
  R: 5,
  ZL: 6,
  ZR: 7,
  Minus: 8,
  Plus: 9,
  StickL: 10,
  StickR: 11,
  DpadUp: 12,
  DpadDown: 13,
  DpadLeft: 14,
  DpadRight: 15,
  Home: 16,
};

/** Keys the page uses itself: cancel, focus, HOME Menu, Quick Settings. */
const RESERVED_KEYS = new Set(['Escape', 'Tab', 'Home', 'F9', 'MetaLeft', 'MetaRight']);

export function isAssignableKey(code: string): boolean {
  return code !== '' && code !== 'Unidentified' && !RESERVED_KEYS.has(code);
}

export interface PreferredGamepad {
  readonly id: string;
  readonly index: number;
}

export interface ControllerSettings {
  readonly source: InputSource;
  readonly type: ControllerType;
  readonly keys: KeyBindings;
  readonly gamepad: GamepadBindings;
  readonly deadzone: number;
  /** D-pad keys also push the left stick. */
  readonly dpadMovesStick: boolean;
  /** The gamepad to read when several are connected. null picks the first. */
  readonly preferredGamepad: PreferredGamepad | null;
  /** Vibration strength from 0 to 1. */
  readonly rumble: number;
  /** A left and a right Joy-Con act as one controller. Off, each one belongs to its own player. */
  readonly pairJoycons: boolean;
  /** Motion sensors of Nintendo controllers. */
  readonly controllerMotion: boolean;
  /** Motion sensors of this phone or tablet. */
  readonly deviceMotion: boolean;
  readonly mouseAim: MouseAim;
  readonly mouseSensitivity: number;
}

export const DEFAULT_CONTROLLER_SETTINGS: ControllerSettings = {
  source: 'auto',
  type: 'auto',
  keys: DEFAULT_KEYS,
  gamepad: DEFAULT_GAMEPAD,
  deadzone: DEFAULT_DEADZONE,
  dpadMovesStick: true,
  preferredGamepad: null,
  rumble: 1,
  pairJoycons: true,
  controllerMotion: true,
  deviceMotion: false,
  mouseAim: 'off',
  mouseSensitivity: 1,
};

/** The settings a game can have its own version of. The rest belongs to the hardware or the player. */
const GAME_CONTROL_FIELDS = [
  'source',
  'type',
  'keys',
  'gamepad',
  'deadzone',
  'dpadMovesStick',
  'mouseAim',
] as const;
export type GameControls = Pick<ControllerSettings, (typeof GAME_CONTROL_FIELDS)[number]>;

export function pickGameControls(settings: ControllerSettings): GameControls {
  const { source, type, keys, gamepad, deadzone, dpadMovesStick, mouseAim } = settings;
  return { source, type, keys, gamepad, deadzone, dpadMovesStick, mouseAim };
}

const SHOOTER_CONTROLS: Partial<GameControls> = {
  source: 'keyboard',
  keys: SHOOTER_KEYS,
  dpadMovesStick: false,
  mouseAim: 'motion',
};

/** Mouse and keyboard layouts for games that aim with motion, by title ID. */
const MOUSE_LAYOUTS: Readonly<Record<string, Partial<GameControls>>> = {
  // Splatoon 2 (Europe, Americas, Japan) and Splatoon 3
  '0100F8F0000A2000': SHOOTER_CONTROLS,
  '01003BC0000A0000': SHOOTER_CONTROLS,
  '01003C700009C000': SHOOTER_CONTROLS,
  '0100C2500FC20000': SHOOTER_CONTROLS,
};

export function mouseLayoutFor(titleId: string): Partial<GameControls> | null {
  return MOUSE_LAYOUTS[titleId.toUpperCase()] ?? null;
}

/** Puts a key into a slot of an input. A key drives one input, so it leaves its previous one. */
export function assignKey(
  keys: KeyBindings,
  input: SwitchInput,
  slot: number,
  code: string,
): { keys: KeyBindings; movedFrom: SwitchInput | null } {
  const next = {} as Record<SwitchInput, readonly string[]>;
  let movedFrom: SwitchInput | null = null;
  for (const name of SWITCH_INPUTS) {
    if (name === input) {
      const own = [...keys[name]];
      own[Math.min(slot, own.length)] = code;
      next[name] = own.filter((key, i) => key !== code || i === Math.min(slot, keys[name].length));
    } else {
      if (keys[name].includes(code)) movedFrom = name;
      next[name] = keys[name].filter((key) => key !== code);
    }
  }
  return { keys: next, movedFrom };
}

export function assignGamepadButton(
  gamepad: GamepadBindings,
  input: SwitchInput,
  button: number,
): { gamepad: GamepadBindings; movedFrom: SwitchInput | null } {
  const next: Partial<Record<SwitchInput, number>> = {};
  let movedFrom: SwitchInput | null = null;
  for (const name of GAMEPAD_INPUTS) {
    const bound = gamepad[name];
    if (bound === undefined || name === input) continue;
    if (bound === button) movedFrom = name;
    else next[name] = bound;
  }
  next[input] = button;
  return { gamepad: next, movedFrom };
}

/** Input bits by KeyboardEvent.code. */
export function compileKeys(keys: KeyBindings): Map<string, number> {
  const masks = new Map<string, number>();
  for (const input of SWITCH_INPUTS) {
    for (const code of keys[input]) masks.set(code, (masks.get(code) ?? 0) | inputBit(input));
  }
  return masks;
}

/** Input bits by gamepad button index. */
export function compileGamepad(gamepad: GamepadBindings): Int32Array {
  const masks = new Int32Array(Math.max(-1, ...Object.values(gamepad)) + 1);
  for (const input of GAMEPAD_INPUTS) {
    const button = gamepad[input];
    if (button !== undefined) masks[button]! |= inputBit(input);
  }
  return masks;
}

const STORAGE_KEY = 'wasmnx.controllers';
const MAX_GAMEPAD_BUTTONS = 64;

type SettingsStorage = Pick<Storage, 'getItem' | 'setItem'>;

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function parseKeys(raw: unknown): KeyBindings {
  if (!isRecord(raw)) return DEFAULT_KEYS;
  const used = new Set<string>();
  const next = {} as Record<SwitchInput, readonly string[]>;
  for (const input of SWITCH_INPUTS) {
    const codes = Array.isArray(raw[input]) ? raw[input] : [];
    const own: string[] = [];
    for (const code of codes) {
      if (typeof code !== 'string' || !isAssignableKey(code) || used.has(code)) continue;
      if (own.length === KEYS_PER_INPUT) break;
      used.add(code);
      own.push(code);
    }
    next[input] = own;
  }
  return next;
}

function parseGamepad(raw: unknown): GamepadBindings {
  if (!isRecord(raw)) return DEFAULT_GAMEPAD;
  const used = new Set<number>();
  const next: Partial<Record<SwitchInput, number>> = {};
  for (const input of GAMEPAD_INPUTS) {
    const button = raw[input];
    if (typeof button !== 'number' || !Number.isInteger(button) || used.has(button)) continue;
    if (button < 0 || button >= MAX_GAMEPAD_BUTTONS) continue;
    used.add(button);
    next[input] = button;
  }
  return next;
}

export function parseControllerSettings(raw: unknown): ControllerSettings {
  if (!isRecord(raw)) return DEFAULT_CONTROLLER_SETTINGS;
  const preferred = raw.preferredGamepad;
  return {
    source: INPUT_SOURCES.find((source) => source === raw.source) ?? 'auto',
    type: CONTROLLER_TYPES.find((type) => type === raw.type) ?? 'auto',
    keys: parseKeys(raw.keys),
    gamepad: parseGamepad(raw.gamepad),
    deadzone:
      typeof raw.deadzone === 'number' && raw.deadzone >= 0 && raw.deadzone <= MAX_DEADZONE
        ? raw.deadzone
        : DEFAULT_DEADZONE,
    dpadMovesStick: raw.dpadMovesStick !== false,
    preferredGamepad:
      isRecord(preferred) && typeof preferred.id === 'string' && typeof preferred.index === 'number'
        ? { id: preferred.id, index: preferred.index }
        : null,
    rumble:
      typeof raw.rumble === 'number' && raw.rumble >= 0 && raw.rumble <= 1
        ? raw.rumble
        : DEFAULT_CONTROLLER_SETTINGS.rumble,
    pairJoycons: raw.pairJoycons !== false,
    controllerMotion: raw.controllerMotion !== false,
    deviceMotion: raw.deviceMotion === true,
    mouseAim: MOUSE_AIMS.find((aim) => aim === raw.mouseAim) ?? 'off',
    mouseSensitivity:
      typeof raw.mouseSensitivity === 'number' &&
      raw.mouseSensitivity >= MIN_MOUSE_SENSITIVITY &&
      raw.mouseSensitivity <= MAX_MOUSE_SENSITIVITY
        ? raw.mouseSensitivity
        : DEFAULT_CONTROLLER_SETTINGS.mouseSensitivity,
  };
}

export class ControllerSettingsStore {
  #storage: SettingsStorage | null;
  #shared: ControllerSettings;
  #gameControls: GameControls | null = null;
  #saveGameControls: (controls: GameControls) => void = () => {};
  // The shared settings with the game's own controls on top.
  #settings: ControllerSettings;
  #listeners = new Set<(settings: ControllerSettings) => void>();

  constructor(storage: SettingsStorage | null) {
    this.#storage = storage;
    let raw: unknown = null;
    try {
      raw = JSON.parse(storage?.getItem(STORAGE_KEY) ?? 'null');
    } catch {
      // Unreadable storage leaves the defaults.
    }
    this.#shared = parseControllerSettings(raw);
    this.#settings = this.#shared;
  }

  get(): ControllerSettings {
    return this.#settings;
  }

  update(patch: Partial<ControllerSettings>): void {
    if (this.#gameControls) this.#updateWithGame(this.#gameControls, patch);
    else this.#updateShared(patch);
    this.#publish();
  }

  /** Puts a game's own controls on top of the shared ones. Changes to them go to `save`. */
  setGameControls(controls: GameControls | null, save: (controls: GameControls) => void): void {
    this.#saveGameControls = save;
    if (controls === this.#gameControls) return;
    this.#gameControls = controls;
    this.#publish();
  }

  #updateWithGame(controls: GameControls, patch: Partial<ControllerSettings>): void {
    const next = pickGameControls({ ...this.#shared, ...controls, ...patch });
    const shared: Partial<Record<keyof ControllerSettings, unknown>> = { ...patch };
    let gameChanged = false;
    for (const field of GAME_CONTROL_FIELDS) {
      gameChanged ||= field in shared;
      delete shared[field];
    }
    if (Object.keys(shared).length > 0) this.#updateShared(shared as Partial<ControllerSettings>);
    if (!gameChanged) return;
    this.#gameControls = next;
    this.#saveGameControls(next);
  }

  #updateShared(patch: Partial<ControllerSettings>): void {
    this.#shared = { ...this.#shared, ...patch };
    try {
      this.#storage?.setItem(STORAGE_KEY, JSON.stringify(this.#shared));
    } catch {
      // Storage is optional.
    }
  }

  #publish(): void {
    this.#settings = { ...this.#shared, ...this.#gameControls };
    for (const listener of this.#listeners) listener(this.#settings);
  }

  subscribe(listener: (settings: ControllerSettings) => void): () => void {
    this.#listeners.add(listener);
    return () => this.#listeners.delete(listener);
  }
}

export const controllerSettings = new ControllerSettingsStore(browserStorage());

const INPUT_LABELS: Partial<Record<SwitchInput, string>> = {
  Plus: 'Plus (+)',
  Minus: 'Minus (-)',
  StickL: 'Left stick press',
  StickR: 'Right stick press',
  Home: 'HOME',
};

export function inputLabel(input: SwitchInput): string {
  const known = INPUT_LABELS[input];
  if (known) return known;
  const words = input.replace('Dpad', 'D-pad ').replace(/([a-z])([A-Z])/g, '$1 $2');
  return words.length <= 2 ? words : words[0]! + words.slice(1).toLowerCase();
}

export function keyLabel(code: string): string {
  const mouse = /^Mouse(.+)$/.exec(code)?.[1];
  if (mouse) return `${mouse} mouse button`;
  const plain = /^(?:Key|Digit)(.)$/.exec(code);
  if (plain) return plain[1]!;
  const sided = /^(Arrow|Shift|Control|Alt)(Up|Down|Left|Right)$/.exec(code);
  if (sided) {
    return sided[1] === 'Arrow' ? `${sided[2]} arrow` : `${sided[2]} ${sided[1]}`;
  }
  return code.replace(/([a-z])([A-Z0-9])/g, '$1 $2');
}

const STANDARD_BUTTON_LABELS: readonly string[] = [
  'Bottom button',
  'Right button',
  'Left button',
  'Top button',
  'Left bumper',
  'Right bumper',
  'Left trigger',
  'Right trigger',
  'Select',
  'Start',
  'Left stick press',
  'Right stick press',
  'D-pad up',
  'D-pad down',
  'D-pad left',
  'D-pad right',
  'Guide',
];

export function gamepadButtonLabel(button: number, standard: boolean): string {
  return (standard ? STANDARD_BUTTON_LABELS[button] : undefined) ?? `Button ${button + 1}`;
}
