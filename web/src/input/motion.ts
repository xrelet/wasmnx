// Motion sensors for player 1. Axes follow the console: with the controller flat on a table, x points
// right, y away from the player and z up. Acceleration is in g and measures gravity, so it is
// (0, 0, -1) at rest. Rotation speed is in turns per second.

/** The guest's copy of the newest sample. Matches HostMotionState in services.hpp. */
export interface MotionTarget {
  readonly memory: { readonly buffer: ArrayBufferLike };
  readonly motionPtr?: number;
  publishMotion?(): void;
}

export const MotionWord = {
  Acceleration: 0,
  AngularVelocity: 3,
  Angle: 6,
  /** Three rows: where the controller's x, y and z axes point in the world. */
  Direction: 9,
  DeltaSeconds: 18,
} as const;
export const MOTION_WORDS = 20;

const TAU = Math.PI * 2;
/** How fast gravity pulls the orientation back, in radians per second per unit of error. */
const GRAVITY_GAIN = 1;
const STILL_SECONDS = 1;
const STILL_GYRO = 0.002;
const STILL_ACCEL = 0.03;
/** A steady reading above this is a real slow turn rather than sensor drift. */
const MAX_DRIFT = 0.02;

/** Turns raw samples into an orientation and removes the gyro's drift while the controller rests. */
export class MotionSensor {
  readonly state = new Float32Array(MOTION_WORDS);
  #qw = 1;
  #qx = 0;
  #qy = 0;
  #qz = 0;
  #hasOrientation = false;
  #drift = new Float64Array(3);
  #mean = new Float64Array(6);
  #stillFor = 0;

  constructor() {
    this.reset();
  }

  /** Makes the way the controller points now the new forward. */
  reset(): void {
    this.#hasOrientation = false;
    this.#qw = 1;
    this.#qx = 0;
    this.#qy = 0;
    this.#qz = 0;
    this.state.fill(0);
    this.state[MotionWord.Acceleration + 2] = -1;
    this.#writeDirection();
  }

  update(
    ax: number,
    ay: number,
    az: number,
    gx: number,
    gy: number,
    gz: number,
    seconds: number,
    drifts = true,
  ): void {
    if (drifts) this.#trackDrift(ax, ay, az, gx, gy, gz, seconds);
    else this.#drift.fill(0);
    const wx = gx - this.#drift[0]!;
    const wy = gy - this.#drift[1]!;
    const wz = gz - this.#drift[2]!;
    const state = this.state;
    state[0] = ax;
    state[1] = ay;
    state[2] = az;
    state[3] = wx;
    state[4] = wy;
    state[5] = wz;
    state[6]! += wx * seconds;
    state[7]! += wy * seconds;
    state[8]! += wz * seconds;
    state[MotionWord.DeltaSeconds] = seconds;
    this.#rotate(ax, ay, az, wx * TAU, wy * TAU, wz * TAU, seconds);
    this.#writeDirection();
  }

  #rotate(
    ax: number,
    ay: number,
    az: number,
    wx: number,
    wy: number,
    wz: number,
    seconds: number,
  ): void {
    const g = Math.hypot(ax, ay, az);
    // Only near 1 g does the accelerometer show which way is down.
    if (g > 0.85 && g < 1.15) {
      const ux = -ax / g;
      const uy = -ay / g;
      const uz = -az / g;
      if (!this.#hasOrientation) {
        this.#hasOrientation = true;
        this.#alignUp(ux, uy, uz);
      }
      const d = this.state;
      const vx = d[11]!;
      const vy = d[14]!;
      const vz = d[17]!;
      wx += GRAVITY_GAIN * (uy * vz - uz * vy);
      wy += GRAVITY_GAIN * (uz * vx - ux * vz);
      wz += GRAVITY_GAIN * (ux * vy - uy * vx);
    }
    const speed = Math.hypot(wx, wy, wz);
    const c = Math.cos((speed * seconds) / 2);
    const h = speed === 0 ? 0 : Math.sin((speed * seconds) / 2) / speed;
    const w = this.#qw;
    const x = this.#qx;
    const y = this.#qy;
    const z = this.#qz;
    this.#setOrientation(
      c * w - h * (x * wx + y * wy + z * wz),
      c * x + h * (w * wx + y * wz - z * wy),
      c * y + h * (w * wy + z * wx - x * wz),
      c * z + h * (w * wz + x * wy - y * wx),
    );
  }

  /** The shortest turn that puts this controller-relative direction at the top. */
  #alignUp(ux: number, uy: number, uz: number): void {
    if (uz < -0.999) this.#setOrientation(0, 1, 0, 0);
    else this.#setOrientation(1 + uz, uy, -ux, 0);
    this.#writeDirection();
  }

  #setOrientation(w: number, x: number, y: number, z: number): void {
    const n = 1 / Math.hypot(w, x, y, z);
    this.#qw = w * n;
    this.#qx = x * n;
    this.#qy = y * n;
    this.#qz = z * n;
  }

  #writeDirection(): void {
    const w = this.#qw;
    const x = this.#qx;
    const y = this.#qy;
    const z = this.#qz;
    const d = this.state;
    d[9] = 1 - 2 * (y * y + z * z);
    d[10] = 2 * (x * y + w * z);
    d[11] = 2 * (x * z - w * y);
    d[12] = 2 * (x * y - w * z);
    d[13] = 1 - 2 * (x * x + z * z);
    d[14] = 2 * (y * z + w * x);
    d[15] = 2 * (x * z + w * y);
    d[16] = 2 * (y * z - w * x);
    d[17] = 1 - 2 * (x * x + y * y);
  }

  #trackDrift(
    ax: number,
    ay: number,
    az: number,
    gx: number,
    gy: number,
    gz: number,
    seconds: number,
  ): void {
    const mean = this.#mean;
    const still =
      Math.abs(gx - mean[0]!) < STILL_GYRO &&
      Math.abs(gy - mean[1]!) < STILL_GYRO &&
      Math.abs(gz - mean[2]!) < STILL_GYRO &&
      Math.abs(ax - mean[3]!) < STILL_ACCEL &&
      Math.abs(ay - mean[4]!) < STILL_ACCEL &&
      Math.abs(az - mean[5]!) < STILL_ACCEL;
    const blend = still ? 0.05 : 0.5;
    mean[0]! += (gx - mean[0]!) * blend;
    mean[1]! += (gy - mean[1]!) * blend;
    mean[2]! += (gz - mean[2]!) * blend;
    mean[3]! += (ax - mean[3]!) * blend;
    mean[4]! += (ay - mean[4]!) * blend;
    mean[5]! += (az - mean[5]!) * blend;
    this.#stillFor = still ? this.#stillFor + seconds : 0;
    if (this.#stillFor < STILL_SECONDS) return;
    for (let i = 0; i < 3; i += 1) {
      if (Math.abs(mean[i]!) < MAX_DRIFT) this.#drift[i]! += (mean[i]! - this.#drift[i]!) * 0.05;
    }
  }
}

export type MotionSource = 'controller' | 'device' | 'mouse';
const CONTROLLER_TIMEOUT_MS = 500;

/** Feeds the sensor of player 1 and hands every sample to the guest that has input. */
export class MotionInput {
  readonly sensor = new MotionSensor();
  #target: MotionTarget | null = null;
  #heap: Float32Array | null = null;
  #lastController = -Infinity;
  #lastSample = -Infinity;

  /** Whether samples are arriving. */
  get active(): boolean {
    return performance.now() - this.#lastSample < CONTROLLER_TIMEOUT_MS;
  }

  bind(target: MotionTarget | null): void {
    if (target === this.#target) return;
    this.#target = target;
    this.#heap = null;
  }

  add(
    source: MotionSource,
    ax: number,
    ay: number,
    az: number,
    gx: number,
    gy: number,
    gz: number,
    seconds: number,
  ): void {
    const now = performance.now();
    // A controller with its own sensors wins over the phone it is connected to.
    if (source !== 'device') this.#lastController = now;
    else if (now - this.#lastController < CONTROLLER_TIMEOUT_MS) return;
    this.#lastSample = now;
    this.sensor.update(ax, ay, az, gx, gy, gz, seconds, source !== 'mouse');
    const target = this.#target;
    if (!target?.motionPtr || !target.publishMotion) return;
    const buffer = target.memory.buffer;
    if (this.#heap?.buffer !== buffer) {
      this.#heap = new Float32Array(buffer, target.motionPtr, MOTION_WORDS);
    }
    this.#heap!.set(this.sensor.state);
    target.publishMotion();
  }
}
