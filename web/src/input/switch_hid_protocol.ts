// Joy-Con and Pro Controller reports. Offsets count from the byte after the report id, which WebHID
// passes separately.

import { PadWord, STICK_MAX } from './pad_state.ts';
import { NEUTRAL_RUMBLE } from './rumble.ts';

export const NINTENDO_VENDOR_ID = 0x057e;
export const PRODUCT_JOYCON_L = 0x2006;
export const PRODUCT_JOYCON_R = 0x2007;
export const PRODUCT_PRO_CONTROLLER = 0x2009;
export const PRODUCT_CHARGING_GRIP = 0x200e;

export const REPORT_COMMAND = 0x01;
export const REPORT_RUMBLE = 0x10;
export const REPORT_REPLY = 0x21;
/** Buttons only. Controllers start with these and fall back to them when something resets them. */
export const REPORT_SIMPLE = 0x3f;
export const REPORT_FULL = 0x30;
export const REPORT_USB_COMMAND = 0x80;
export const REPORT_USB_REPLY = 0x81;

export const COMMAND_DEVICE_INFO = 0x02;
export const COMMAND_SET_REPORT_MODE = 0x03;
export const COMMAND_READ_FLASH = 0x10;
export const COMMAND_PLAYER_LIGHTS = 0x30;
export const COMMAND_MOTION_SENSORS = 0x40;
export const COMMAND_VIBRATION = 0x48;

/** Bytes from the timer to the end of the right stick. */
export const INPUT_BYTES = 11;
const REPLY_ACK = 12;
const REPLY_COMMAND = 13;
export const REPLY_DATA = 14;
/** Flash replies repeat the address (4 bytes) and the size (1 byte) before the data. */
export const FLASH_REPLY_DATA = REPLY_DATA + 5;

export type ControllerKind = 'left' | 'right' | 'pro';

export function kindFromProduct(productId: number): ControllerKind | null {
  switch (productId) {
    case PRODUCT_JOYCON_L:
      return 'left';
    case PRODUCT_JOYCON_R:
      return 'right';
    case PRODUCT_PRO_CONTROLLER:
      return 'pro';
    default:
      return null;
  }
}

/** The controller type byte of a device info reply. */
export function kindFromInfo(type: number): ControllerKind | null {
  return ([null, 'left', 'right', 'pro'] as const)[type] ?? null;
}

// HID button bits per report bit, lowest bit first.
const RIGHT_BITS = [1 << 3, 1 << 2, 1 << 1, 1 << 0, 1 << 27, 1 << 26, 1 << 7, 1 << 9];
const LEFT_BITS = [1 << 15, 1 << 13, 1 << 14, 1 << 12, 1 << 25, 1 << 24, 1 << 6, 1 << 8];
const SHARED_BITS = [1 << 11, 1 << 10, 1 << 5, 1 << 4, 0, 0, 0, 0];
const SHARED_HOME = 0x10;

function buttonTable(bits: readonly number[]): Int32Array {
  const table = new Int32Array(256);
  for (let byte = 0; byte < 256; byte += 1) {
    for (let bit = 0; bit < 8; bit += 1) {
      if ((byte & (1 << bit)) !== 0) table[byte]! |= bits[bit]!;
    }
  }
  return table;
}

const RIGHT_TABLE = buttonTable(RIGHT_BITS);
const LEFT_TABLE = buttonTable(LEFT_BITS);
const SHARED_TABLE = buttonTable(SHARED_BITS);

/** Buttons that belong to a left Joy-Con. A right one has all the others. */
export const LEFT_BUTTONS =
  LEFT_BITS.reduce((mask, bit) => mask | bit, 0) | (1 << 11) | (1 << 4);

/** Six values: center x and y, range below the center x and y, range above it x and y. */
export type StickCalibration = Int32Array;

export const DEFAULT_CALIBRATION: readonly number[] = [2048, 2048, 1500, 1500, 1500, 1500];
const MIN_RANGE = 200;

/** Two 12 bit values packed into 3 bytes. */
function unpackPair(data: Uint8Array, at: number): [number, number] {
  return [
    data[at]! | ((data[at + 1]! & 0x0f) << 8),
    (data[at + 1]! >> 4) | (data[at + 2]! << 4),
  ];
}

/**
 * Reads one stick calibration block (9 bytes). The left stick stores the range above the center
 * first, then the center, then the range below. The right one stores center, below, above.
 * Returns null for blank or implausible data.
 */
export function parseCalibration(data: Uint8Array, side: 'left' | 'right'): StickCalibration | null {
  if (data.length < 9) return null;
  const blocks = [unpackPair(data, 0), unpackPair(data, 3), unpackPair(data, 6)] as const;
  const [center, below, above] =
    side === 'left' ? [blocks[1], blocks[2], blocks[0]] : [blocks[0], blocks[1], blocks[2]];
  for (const axis of [0, 1] as const) {
    if (
      below[axis] < MIN_RANGE ||
      above[axis] < MIN_RANGE ||
      center[axis] - below[axis] < 0 ||
      center[axis] + above[axis] > 0xfff
    ) {
      return null;
    }
  }
  return Int32Array.of(...center, ...below, ...above);
}

export const FLASH_FACTORY_STICKS = { address: 0x603d, size: 18 } as const;
export const FLASH_USER_STICKS = { address: 0x8010, size: 22 } as const;

function hasUserMagic(user: Uint8Array | null, at: number): user is Uint8Array {
  return user !== null && user[at] === 0xb2 && user[at + 1] === 0xa1;
}

/** User calibration if the player made one, then the factory one, then defaults. */
export function chooseCalibration(
  side: 'left' | 'right',
  user: Uint8Array | null,
  factory: Uint8Array | null,
): StickCalibration {
  const userAt = side === 'left' ? 0 : 11;
  const factoryAt = side === 'left' ? 0 : 9;
  const fromUser = hasUserMagic(user, userAt)
    ? parseCalibration(user.subarray(userAt + 2, userAt + 11), side)
    : null;
  const fromFactory = factory
    ? parseCalibration(factory.subarray(factoryAt, factoryAt + 9), side)
    : null;
  return fromUser ?? fromFactory ?? Int32Array.from(DEFAULT_CALIBRATION);
}

function stickAxis(raw: number, cal: StickCalibration, axis: 0 | 1, deadzone: number): number {
  const offset = raw - cal[axis]!;
  const scaled = offset / (offset < 0 ? cal[2 + axis]! : cal[4 + axis]!);
  if (scaled < deadzone && scaled > -deadzone) return 0;
  return Math.round(Math.max(-1, Math.min(1, scaled)) * STICK_MAX);
}

const OWN_BUTTONS: Readonly<Record<ControllerKind, number>> = {
  pro: -1,
  left: LEFT_BUTTONS,
  right: ~LEFT_BUTTONS,
};

/**
 * Writes an input report into a lane at words[base]. Runs for every report, so it allocates nothing.
 * A Joy-Con only touches its own half, which lets a left and a right one share a lane.
 * Returns whether HOME is held.
 */
export function writeInputReport(
  data: DataView,
  kind: ControllerKind,
  left: StickCalibration,
  right: StickCalibration,
  deadzone: number,
  words: Int32Array,
  base: number,
): boolean {
  const shared = data.getUint8(3);
  const pressed =
    RIGHT_TABLE[data.getUint8(2)]! | SHARED_TABLE[shared]! | LEFT_TABLE[data.getUint8(4)]!;
  const own = OWN_BUTTONS[kind];
  words[base + PadWord.Buttons] = (words[base + PadWord.Buttons]! & ~own) | (pressed & own);
  if (kind !== 'right') {
    const mid = data.getUint8(6);
    const x = data.getUint8(5) | ((mid & 0x0f) << 8);
    const y = (mid >> 4) | (data.getUint8(7) << 4);
    words[base + PadWord.LX] = stickAxis(x, left, 0, deadzone);
    words[base + PadWord.LY] = stickAxis(y, left, 1, deadzone);
  }
  if (kind !== 'left') {
    const mid = data.getUint8(9);
    const x = data.getUint8(8) | ((mid & 0x0f) << 8);
    const y = (mid >> 4) | (data.getUint8(10) << 4);
    words[base + PadWord.RX] = stickAxis(x, right, 0, deadzone);
    words[base + PadWord.RY] = stickAxis(y, right, 1, deadzone);
  }
  return (shared & SHARED_HOME) !== 0;
}

/** Whether a 0x21 report acknowledges a command, and for flash reads the requested address. */
export function isReplyTo(data: DataView, command: number, address: number): boolean {
  if (data.byteLength < REPLY_DATA || data.getUint8(REPLY_COMMAND) !== command) return false;
  if (command !== COMMAND_READ_FLASH) return true;
  return data.byteLength > FLASH_REPLY_DATA && data.getUint32(REPLY_DATA, true) === address;
}

export function isAcknowledged(data: DataView): boolean {
  return (data.getUint8(REPLY_ACK) & 0x80) !== 0;
}

/** Battery level from 0 (empty) to 4 (full). */
export function batteryLevel(data: DataView): number {
  return Math.min(4, data.getUint8(1) >> 5);
}

export function isCharging(data: DataView): boolean {
  return (data.getUint8(1) & 0x10) !== 0;
}

export const FLASH_FACTORY_MOTION = { address: 0x6020, size: 24 } as const;
export const FLASH_USER_MOTION = { address: 0x8026, size: 20 } as const;

/** Gyro offset, acceleration scale (to g) and gyro scale (to turns per second), x, y and z each. */
export type MotionCalibration = Float64Array;

const MOTION_AT = 12;
const MOTION_SAMPLE_BYTES = 12;
export const MOTION_SAMPLES = 3;
export const MOTION_REPORT_BYTES = MOTION_AT + MOTION_SAMPLES * MOTION_SAMPLE_BYTES;
const DEFAULT_ACCEL_SCALE = 1 / 4096;
const DEFAULT_GYRO_SCALE = 1 / 14.2842 / 360;

/** Zero offsets come from the user's calibration if there is one, the scales from the factory's. */
export function parseMotionCalibration(
  user: Uint8Array | null,
  factory: Uint8Array | null,
): MotionCalibration {
  const out = new Float64Array(9);
  out.fill(DEFAULT_ACCEL_SCALE, 3, 6);
  out.fill(DEFAULT_GYRO_SCALE, 6, 9);
  if (!factory || factory.length < FLASH_FACTORY_MOTION.size) return out;
  const word = (data: Uint8Array, index: number): number =>
    ((data[index * 2]! | (data[index * 2 + 1]! << 8)) << 16) >> 16;
  // Both blocks hold accelerometer offsets and scales, then the same for the gyro.
  const offsets = hasUserMagic(user, 0) ? user.subarray(2) : factory;
  for (let axis = 0; axis < 3; axis += 1) {
    const accel = word(factory, 3 + axis) - word(offsets, axis);
    const gyro = word(factory, 9 + axis) - word(offsets, 6 + axis);
    if (accel <= 0 || gyro <= 0) continue;
    out[axis] = word(offsets, 6 + axis);
    out[3 + axis] = 4 / accel;
    out[6 + axis] = 936 / 360 / gyro;
  }
  return out;
}

/**
 * Reads one of the motion samples of a full report into console axes: acceleration, then rotation
 * speed. Sample 0 is the newest.
 */
export function readMotion(
  data: DataView,
  sample: number,
  kind: ControllerKind,
  cal: MotionCalibration,
  out: Float64Array,
): void {
  const at = MOTION_AT + sample * MOTION_SAMPLE_BYTES;
  const ax = data.getInt16(at, true) * cal[3]!;
  const ay = data.getInt16(at + 2, true) * cal[4]!;
  const az = data.getInt16(at + 4, true) * cal[5]!;
  const gx = (data.getInt16(at + 6, true) - cal[0]!) * cal[6]!;
  const gy = (data.getInt16(at + 8, true) - cal[1]!) * cal[7]!;
  const gz = (data.getInt16(at + 10, true) - cal[2]!) * cal[8]!;
  // The sensor's x points away from the player. Its y and z are flipped in a right Joy-Con.
  const flip = kind === 'right' ? -1 : 1;
  out[0] = ay * flip;
  out[1] = -ax;
  out[2] = -az * flip;
  out[3] = -gy * flip;
  out[4] = gx;
  out[5] = gz * flip;
}

export function commandReport(
  counter: number,
  command: number,
  args: readonly number[],
): Uint8Array<ArrayBuffer> {
  return Uint8Array.of(counter & 0x0f, ...NEUTRAL_RUMBLE, command, ...args);
}

export function flashReadArgs(address: number, size: number): number[] {
  return [address & 0xff, (address >> 8) & 0xff, (address >> 16) & 0xff, (address >>> 24) & 0xff, size];
}

/** Lights the first LEDs, one per player number. */
export function playerLights(player: number): number {
  return (1 << Math.min(player + 1, 4)) - 1;
}
