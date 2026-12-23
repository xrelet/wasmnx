// Vibration of player 1. A value has four numbers per side, left first: strength (0 to 1) and
// frequency in Hz of the low band, then the same for the high band.

export const VIBRATION_WORDS = 8;
export const NEUTRAL_VIBRATION: readonly number[] = [0, 160, 0, 320, 0, 160, 0, 320];
/** Encodes no vibration for both sides. */
export const NEUTRAL_RUMBLE: readonly number[] = [0x00, 0x01, 0x40, 0x40, 0x00, 0x01, 0x40, 0x40];

const LOW_RANGE = [41, 626] as const;
const HIGH_RANGE = [82, 1252] as const;

function encodeFrequency(hz: number, [min, max]: readonly [number, number]): number {
  const clamped = Math.min(max, Math.max(min, hz || min));
  return Math.round(Math.log2(clamped / 10) * 32);
}

/** Steps of the controller's logarithmic strength scale, from 0 to 100. */
export function encodeStrength(value: number): number {
  const a = Math.min(1, value);
  if (!(a > 0.0078)) return 0;
  if (a > 0.2275) return Math.round(Math.log2(a * 8.7) * 32);
  if (a > 0.115) return Math.round(Math.log2(a * 17) * 16);
  return Math.max(1, Math.round(Math.log2(a) * 4 + 27.6));
}

/** Writes the 4 bytes of one side. */
export function encodeRumble(out: Uint8Array, at: number, values: ArrayLike<number>, side: 0 | 1): void {
  const base = side * 4;
  const low = encodeStrength(values[base]!);
  const high = encodeStrength(values[base + 2]!);
  const lowFrequency = encodeFrequency(values[base + 1]!, LOW_RANGE) - 0x40;
  const highFrequency = (encodeFrequency(values[base + 3]!, HIGH_RANGE) - 0x60) * 4;
  out[at] = highFrequency & 0xff;
  out[at + 1] = (high * 2) | (highFrequency >> 8);
  out[at + 2] = lowFrequency | ((low & 1) << 7);
  out[at + 3] = 0x40 + (low >> 1);
}

/** Plays vibration somewhere. Returns false when the last one is still being sent. */
export interface RumbleOutput {
  /** Shortest time between two values. Controllers drop their connection when it gets too busy. */
  readonly intervalMs: number;
  play(values: Float32Array): boolean;
}

export const GAMEPAD_RUMBLE_INTERVAL_MS = 12;
/** Controllers stop on their own, so a lasting vibration is repeated. */
const REPEAT_MS = 50;

/** A vibration to try out: the values at a time in seconds, or null once it is over. */
export type RumbleTest = (seconds: number) => readonly number[] | null;

/** Sends vibration to an output, but only as often as a controller can take it. */
export class RumblePlayer {
  strength = 1;
  #values = Float32Array.from(NEUTRAL_VIBRATION);
  #sent = Float32Array.from(NEUTRAL_VIBRATION);
  #sentAt = -Infinity;
  #test: RumbleTest | null = null;
  #testStart = 0;

  startTest(test: RumbleTest, now: number): void {
    this.#test = test;
    this.#testStart = now;
  }

  /** read() is only called when a value can be sent, so short pulses are never dropped. */
  update(now: number, output: RumbleOutput | null, read: () => ArrayLike<number> | null): void {
    if (!output || now - this.#sentAt < output.intervalMs) return;
    let source: ArrayLike<number> | null = null;
    if (this.#test) {
      source = this.#test((now - this.#testStart) / 1000);
      if (!source) this.#test = null;
    }
    source ??= read() ?? NEUTRAL_VIBRATION;
    const values = this.#values;
    let active = false;
    let changed = false;
    for (let i = 0; i < VIBRATION_WORDS; i += 1) {
      const isStrength = i % 2 === 0;
      values[i] = isStrength ? source[i]! * this.strength : source[i]!;
      if (isStrength && values[i]! > 0) active = true;
      if (values[i] !== this.#sent[i]) changed = true;
    }
    const wasActive = this.#isActive(this.#sent);
    if (!active && !wasActive) return;
    if (!changed && now - this.#sentAt < REPEAT_MS) return;
    if (!output.play(values)) return;
    this.#sent.set(values);
    this.#sentAt = now;
  }

  #isActive(values: Float32Array): boolean {
    return values[0]! > 0 || values[2]! > 0 || values[4]! > 0 || values[6]! > 0;
  }
}

interface DualRumbleActuator {
  playEffect(
    type: 'dual-rumble',
    params: { duration: number; strongMagnitude: number; weakMagnitude: number },
  ): Promise<unknown>;
}

function actuatorOf(pad: Gamepad | null): DualRumbleActuator | null {
  const actuator = (pad as { vibrationActuator?: DualRumbleActuator | null } | null)?.vibrationActuator;
  return typeof actuator?.playEffect === 'function' ? actuator : null;
}

export function canRumble(pad: Gamepad | null): boolean {
  return actuatorOf(pad) !== null;
}

/** Ordinary gamepads have one strong and one weak motor instead of two frequency bands per side. */
export function playGamepadRumble(pad: Gamepad, values: Float32Array): boolean {
  const actuator = actuatorOf(pad);
  if (!actuator) return true;
  void actuator
    .playEffect('dual-rumble', {
      duration: REPEAT_MS * 2,
      strongMagnitude: Math.min(1, Math.max(values[0]!, values[4]!)),
      weakMagnitude: Math.min(1, Math.max(values[2]!, values[6]!)),
    })
    .catch(() => {});
  return true;
}
