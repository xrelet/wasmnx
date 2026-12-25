// Joy-Con and Pro Controller over WebHID.

import {
  PAD_FLAG_CONNECTED,
  PAD_FLAG_HOME,
  PAD_PLAYERS,
  PadLane,
  PadState,
  PadWord,
} from './pad_state.ts';
import type { ControllerType } from './controller_settings.ts';
import type { MotionInput } from './motion.ts';
import { encodeRumble, type RumbleOutput } from './rumble.ts';
import {
  batteryLevel,
  COMMAND_DEVICE_INFO,
  COMMAND_MOTION_SENSORS,
  COMMAND_PLAYER_LIGHTS,
  COMMAND_READ_FLASH,
  COMMAND_SET_REPORT_MODE,
  COMMAND_VIBRATION,
  chooseCalibration,
  commandReport,
  DEFAULT_CALIBRATION,
  FLASH_FACTORY_MOTION,
  FLASH_FACTORY_STICKS,
  FLASH_REPLY_DATA,
  FLASH_USER_MOTION,
  FLASH_USER_STICKS,
  flashReadArgs,
  INPUT_BYTES,
  isAcknowledged,
  isCharging,
  isReplyTo,
  kindFromInfo,
  kindFromProduct,
  LEFT_BUTTONS,
  MOTION_REPORT_BYTES,
  MOTION_SAMPLES,
  NINTENDO_VENDOR_ID,
  parseMotionCalibration,
  playerLights,
  PRODUCT_CHARGING_GRIP,
  PRODUCT_JOYCON_L,
  PRODUCT_JOYCON_R,
  PRODUCT_PRO_CONTROLLER,
  readMotion,
  REPLY_DATA,
  REPORT_COMMAND,
  REPORT_FULL,
  REPORT_REPLY,
  REPORT_RUMBLE,
  REPORT_SIMPLE,
  REPORT_USB_COMMAND,
  REPORT_USB_REPLY,
  type ControllerKind,
  type StickCalibration,
  writeInputReport,
} from './switch_hid_protocol.ts';

interface HidInputReportEvent extends Event {
  readonly device: HidDevice;
  readonly reportId: number;
  readonly data: DataView;
}

interface HidConnectionEvent extends Event {
  readonly device: HidDevice;
}

/** The part of the WebHID API used here. TypeScript's DOM library does not include it. */
export interface HidDevice extends EventTarget {
  readonly opened: boolean;
  readonly vendorId: number;
  readonly productId: number;
  readonly collections: ReadonlyArray<{
    readonly outputReports?: ReadonlyArray<{ readonly reportId?: number }>;
  }>;
  open(): Promise<void>;
  close(): Promise<void>;
  sendReport(reportId: number, data: BufferSource): Promise<void>;
}

export interface HidApi extends EventTarget {
  getDevices(): Promise<HidDevice[]>;
  requestDevice(options: {
    filters: ReadonlyArray<{ vendorId: number; productId: number }>;
  }): Promise<HidDevice[]>;
}

export function browserHid(): HidApi | null {
  if (typeof navigator === 'undefined') return null;
  return (navigator as Navigator & { hid?: HidApi }).hid ?? null;
}

const PRODUCTS = [
  PRODUCT_JOYCON_L,
  PRODUCT_JOYCON_R,
  PRODUCT_PRO_CONTROLLER,
  PRODUCT_CHARGING_GRIP,
];
const FILTERS = PRODUCTS.map((productId) => ({ vendorId: NINTENDO_VENDOR_ID, productId }));

const REPLY_TIMEOUT_MS = 400;
const ATTEMPTS = 3;
const RETRY_MS = 2000;

/** Bluetooth controllers disconnect at random when they are sent more than this. */
const BLUETOOTH_INTERVAL_MS = 60;
const USB_INTERVAL_MS = 20;

/** Full reports arrive every 15 ms, so a controller without any for a few checks has stopped. */
const CHECK_MS = 500;
const SILENT_CHECKS = 3;
const SIMPLE_REPORTS = 5;
/** A vibration that takes longer than this to send is lost. */
const RUMBLE_TIMEOUT_MS = 1000;

/** SL and SR. Holding both asks for a Joy-Con to be used alone, like on the console. */
const LEFT_SIDE_BUTTONS = (1 << 24) | (1 << 25);
const RIGHT_SIDE_BUTTONS = (1 << 26) | (1 << 27);

export type ControllerStatus = 'connecting' | 'ready' | 'failed';

export interface ControllerInfo {
  readonly kind: ControllerKind | null;
  readonly status: ControllerStatus;
  /** Player index, or -1 while the controller is being set up. */
  readonly player: number;
  /** From 0 (empty) to 4 (full), or -1 until the first report. */
  readonly battery: number;
  readonly charging: boolean;
}

/** Motion samples are 5 ms apart. The measured report interval corrects for the connection. */
const REPORT_SECONDS = 0.015;

interface PendingReply {
  readonly reportId: number;
  readonly command: number;
  readonly address: number;
  resolve(data: DataView | null): void;
}

class SwitchController {
  readonly device: HidDevice;
  readonly wired: boolean;
  status: ControllerStatus = 'connecting';
  kind: ControllerKind | null;
  player = -1;
  battery = -1;
  charging = false;
  #owner: SwitchHidManager;
  #left: StickCalibration = Int32Array.from(DEFAULT_CALIBRATION);
  #right: StickCalibration = Int32Array.from(DEFAULT_CALIBRATION);
  #motion = parseMotionCalibration(null, null);
  #sample = new Float64Array(6);
  #reportSeconds = REPORT_SECONDS;
  #lastReport = 0;
  #rumbleSentAt = 0;
  #sendingRumble = false;
  #silentChecks = 0;
  #simpleReports = 0;
  #keepTrying: boolean;
  #base = 0;
  #counter = 0;
  #pending: PendingReply | null = null;
  #closed = false;

  /** With keepTrying a controller that does not answer is asked again until it is closed. */
  constructor(device: HidDevice, owner: SwitchHidManager, keepTrying: boolean) {
    this.device = device;
    this.#owner = owner;
    this.#keepTrying = keepTrying;
    this.kind = kindFromProduct(device.productId);
    this.wired = device.collections.some((collection) =>
      collection.outputReports?.some((report) => report.reportId === REPORT_USB_COMMAND),
    );
  }

  async start(): Promise<void> {
    while (!(await this.#connect())) {
      if (this.#closed) return;
      await this.device.close().catch(() => {});
      if (!this.#keepTrying) {
        this.status = 'failed';
        this.player = -1;
        break;
      }
      await new Promise((resolve) => setTimeout(resolve, RETRY_MS));
      if (this.#closed) return;
    }
    this.#owner.notify();
  }

  async #connect(): Promise<boolean> {
    try {
      if (!this.device.opened) await this.device.open();
      if (this.#closed) {
        await this.device.close();
        return false;
      }
      this.device.addEventListener('inputreport', this.#onReport as EventListener);
      await this.#setUp();
      if (this.#closed) return false;
      this.#base = PadState.laneOffset(this.player, PadLane.Pad);
      this.#silentChecks = 0;
      this.#simpleReports = 0;
      this.#sendingRumble = false;
      this.status = 'ready';
      return true;
    } catch {
      this.device.removeEventListener('inputreport', this.#onReport as EventListener);
      return false;
    }
  }

  moveTo(player: number): void {
    this.player = player;
    this.#base = PadState.laneOffset(player, PadLane.Pad);
    if (this.status === 'ready') {
      void this.#command(COMMAND_PLAYER_LIGHTS, [playerLights(player)]).catch(() => {});
    }
  }

  /** Called regularly. Sets the controller up again when its reports stopped. */
  check(): void {
    if (this.status !== 'ready') return;
    this.#silentChecks += 1;
    if (this.#silentChecks > SILENT_CHECKS) this.#recover();
  }

  #recover(): void {
    this.status = 'connecting';
    this.#keepTrying = true;
    this.#owner.release(this);
    this.#owner.notify();
    void this.start();
  }

  close(): void {
    if (this.#closed) return;
    this.#closed = true;
    this.device.removeEventListener('inputreport', this.#onReport as EventListener);
    this.#pending?.resolve(null);
    void this.device.close().catch(() => {});
  }

  async #setUp(): Promise<void> {
    if (this.wired) {
      // Handshake, faster link, handshake again, then stay in HID mode without the USB timeout.
      for (const command of [0x02, 0x03, 0x02]) await this.#usbCommand(command);
      await this.device.sendReport(REPORT_USB_COMMAND, Uint8Array.of(0x04));
    }
    const info = await this.#command(COMMAND_DEVICE_INFO, []);
    if (!info) throw new Error('controller did not answer');
    this.kind = kindFromInfo(info.getUint8(REPLY_DATA + 2)) ?? this.kind;
    if (!this.kind) throw new Error('unknown controller type');

    const factory = await this.#readFlash(FLASH_FACTORY_STICKS.address, FLASH_FACTORY_STICKS.size);
    const user = await this.#readFlash(FLASH_USER_STICKS.address, FLASH_USER_STICKS.size);
    this.#left = chooseCalibration('left', user, factory);
    this.#right = chooseCalibration('right', user, factory);
    this.#motion = parseMotionCalibration(
      await this.#readFlash(FLASH_USER_MOTION.address, FLASH_USER_MOTION.size),
      await this.#readFlash(FLASH_FACTORY_MOTION.address, FLASH_FACTORY_MOTION.size),
    );

    if (this.#closed) return;
    if (this.player < 0) this.player = this.#owner.assignPlayer(this);
    await this.#command(COMMAND_PLAYER_LIGHTS, [playerLights(this.player)]);
    await this.#command(COMMAND_MOTION_SENSORS, [1]);
    await this.#command(COMMAND_VIBRATION, [1]);
    if (!(await this.#command(COMMAND_SET_REPORT_MODE, [REPORT_FULL]))) {
      throw new Error('controller did not switch to full reports');
    }
  }

  /** Returns false while the previous vibration is still on its way. */
  rumble(encoded: Uint8Array): boolean {
    const now = performance.now();
    if (this.#sendingRumble && now - this.#rumbleSentAt < RUMBLE_TIMEOUT_MS) return false;
    this.#sendingRumble = true;
    this.#rumbleSentAt = now;
    this.#counter = (this.#counter + 1) & 0x0f;
    const done = (): void => {
      this.#sendingRumble = false;
    };
    this.device.sendReport(REPORT_RUMBLE, Uint8Array.of(this.#counter, ...encoded)).then(done, done);
    return true;
  }

  async #readFlash(address: number, size: number): Promise<Uint8Array | null> {
    const reply = await this.#command(COMMAND_READ_FLASH, flashReadArgs(address, size), address);
    if (!reply || reply.byteLength < FLASH_REPLY_DATA + size) return null;
    return new Uint8Array(reply.buffer, reply.byteOffset + FLASH_REPLY_DATA, size);
  }

  async #command(command: number, args: readonly number[], address = 0): Promise<DataView | null> {
    for (let attempt = 0; attempt < ATTEMPTS && !this.#closed; attempt += 1) {
      const reply = this.#waitFor(REPORT_REPLY, command, address);
      this.#counter = (this.#counter + 1) & 0x0f;
      await this.device.sendReport(REPORT_COMMAND, commandReport(this.#counter, command, args));
      const data = await reply;
      if (data) return isAcknowledged(data) ? data : null;
    }
    return null;
  }

  async #usbCommand(command: number): Promise<void> {
    const reply = this.#waitFor(REPORT_USB_REPLY, command, 0);
    await this.device.sendReport(REPORT_USB_COMMAND, Uint8Array.of(command));
    await reply;
  }

  #waitFor(reportId: number, command: number, address: number): Promise<DataView | null> {
    return new Promise((resolve) => {
      const timer = setTimeout(() => pending.resolve(null), REPLY_TIMEOUT_MS);
      const pending: PendingReply = {
        reportId,
        command,
        address,
        resolve: (data) => {
          clearTimeout(timer);
          if (this.#pending === pending) this.#pending = null;
          resolve(data);
        },
      };
      this.#pending = pending;
    });
  }

  #onReport = (event: HidInputReportEvent): void => {
    const { reportId, data } = event;
    this.#silentChecks = 0;
    if (this.#pending) this.#checkReply(this.#pending, reportId, data);
    if (reportId === REPORT_SIMPLE && this.status === 'ready') {
      this.#simpleReports += 1;
      if (this.#simpleReports >= SIMPLE_REPORTS) this.#recover();
      return;
    }
    if (
      this.status !== 'ready' ||
      (reportId !== REPORT_FULL && reportId !== REPORT_REPLY) ||
      data.byteLength < INPUT_BYTES
    ) {
      return;
    }
    const owner = this.#owner;
    const lanes = owner.pads.lanes;
    const home = writeInputReport(
      data,
      this.kind!,
      this.#left,
      this.#right,
      owner.deadzone,
      lanes,
      this.#base,
    );
    if (this.kind !== 'left') {
      lanes[this.#base + PadWord.Flags] = home
        ? PAD_FLAG_CONNECTED | PAD_FLAG_HOME
        : PAD_FLAG_CONNECTED;
    }
    owner.pads.commit(this.player, true);
    if (this.#holdsSideButtons(lanes[this.#base + PadWord.Buttons]!)) owner.splitPair(this);
    if (reportId === REPORT_FULL && data.byteLength >= MOTION_REPORT_BYTES) {
      this.#readSensors(data, event.timeStamp);
    }
    const battery = batteryLevel(data);
    const charging = isCharging(data);
    if (battery !== this.battery || charging !== this.charging) {
      this.battery = battery;
      this.charging = charging;
      owner.notify();
    }
  };

  #holdsSideButtons(buttons: number): boolean {
    switch (this.kind) {
      case 'left':
        return (buttons & LEFT_SIDE_BUTTONS) === LEFT_SIDE_BUTTONS;
      case 'right':
        return (buttons & RIGHT_SIDE_BUTTONS) === RIGHT_SIDE_BUTTONS;
      default:
        return false;
    }
  }

  #readSensors(data: DataView, timeStamp: number): void {
    const interval = (timeStamp - this.#lastReport) / 1000;
    this.#lastReport = timeStamp;
    if (interval > 0 && interval < 0.1) {
      this.#reportSeconds += (interval - this.#reportSeconds) * 0.02;
    }
    const { motion } = this.#owner;
    if (!motion || !this.#owner.providesMotion(this)) return;
    const out = this.#sample;
    const seconds = this.#reportSeconds / MOTION_SAMPLES;
    for (let i = MOTION_SAMPLES - 1; i >= 0; i -= 1) {
      readMotion(data, i, this.kind!, this.#motion, out);
      motion.add('controller', out[0]!, out[1]!, out[2]!, out[3]!, out[4]!, out[5]!, seconds);
    }
  }

  #checkReply(pending: PendingReply, reportId: number, data: DataView): void {
    if (reportId !== pending.reportId) return;
    const matches =
      reportId === REPORT_USB_REPLY
        ? data.byteLength > 0 && data.getUint8(0) === pending.command
        : isReplyTo(data, pending.command, pending.address);
    if (matches) pending.resolve(data);
  }
}

export class SwitchHidManager implements RumbleOutput {
  readonly pads: PadState;
  readonly motion: MotionInput | null;
  deadzone = 0;
  motionEnabled = true;
  /** Called when a player holds SL and SR on one half of a pair. */
  onSplit: () => void = () => {};
  #pairJoycons = true;
  #rumble = new Uint8Array(8);
  #hid: HidApi | null;
  #controllers: SwitchController[] = [];
  #active = false;
  #checkTimer: ReturnType<typeof setInterval> | null = null;
  #listeners = new Set<() => void>();

  constructor(pads: PadState, hid: HidApi | null, motion: MotionInput | null = null) {
    this.pads = pads;
    this.motion = motion;
    this.#hid = hid;
  }

  get supported(): boolean {
    return this.#hid !== null;
  }

  get connected(): boolean {
    return this.#controllers.some((controller) => controller.status === 'ready');
  }

  list(): ControllerInfo[] {
    return this.#controllers.map(({ kind, status, player, battery, charging }) => ({
      kind,
      status,
      player,
      battery,
      charging,
    }));
  }

  /** Games get one set of sensors for player 1. Of a pair, that is the right Joy-Con. */
  providesMotion(controller: SwitchController): boolean {
    if (!this.motionEnabled || controller.player !== 0) return false;
    if (controller.kind !== 'left') return true;
    return !this.#controllers.some(
      (other) => other.kind === 'right' && other.player === 0 && other.status === 'ready',
    );
  }

  get intervalMs(): number {
    const wireless = this.#controllers.some(
      (controller) => controller.player === 0 && controller.status === 'ready' && !controller.wired,
    );
    return wireless ? BLUETOOTH_INTERVAL_MS : USB_INTERVAL_MS;
  }

  /** Vibrates the controllers of player 1. */
  play(values: Float32Array): boolean {
    encodeRumble(this.#rumble, 0, values, 0);
    encodeRumble(this.#rumble, 4, values, 1);
    let sent = true;
    for (const controller of this.#controllers) {
      if (controller.player !== 0 || controller.status !== 'ready') continue;
      sent = controller.rumble(this.#rumble) && sent;
    }
    return sent;
  }

  subscribe(listener: () => void): () => void {
    this.#listeners.add(listener);
    return () => this.#listeners.delete(listener);
  }

  /** Opens the controllers the user already allowed, or releases them all. */
  setActive(active: boolean): void {
    const hid = this.#hid;
    if (!hid || active === this.#active) return;
    this.#active = active;
    if (active) {
      hid.addEventListener('connect', this.#onConnect as EventListener);
      hid.addEventListener('disconnect', this.#onDisconnect as EventListener);
      this.#checkTimer = setInterval(() => {
        for (const controller of this.#controllers) controller.check();
      }, CHECK_MS);
      void hid
        .getDevices()
        .then((devices) => devices.forEach((device) => this.#open(device)))
        .catch(() => {});
      return;
    }
    if (this.#checkTimer !== null) clearInterval(this.#checkTimer);
    this.#checkTimer = null;
    hid.removeEventListener('connect', this.#onConnect as EventListener);
    hid.removeEventListener('disconnect', this.#onDisconnect as EventListener);
    for (const controller of [...this.#controllers]) this.#remove(controller);
  }

  /** Shows the browser's device picker. Must run from a click. */
  async request(): Promise<void> {
    if (!this.#hid) return;
    const devices = await this.#hid.requestDevice({ filters: FILTERS });
    for (const device of devices) {
      const failed = this.#controllers.find((c) => c.device === device && c.status === 'failed');
      if (failed) this.#remove(failed);
      this.#open(device);
    }
  }

  /** Whether a left and a right Joy-Con share a player. A change deals the players out again. */
  set pairJoycons(pair: boolean) {
    if (pair === this.#pairJoycons) return;
    this.#pairJoycons = pair;
    const joycons = this.#controllers.filter((c) => c.player >= 0 && c.kind !== 'pro');
    for (const joycon of joycons) {
      this.release(joycon);
      joycon.player = -1;
    }
    for (const joycon of joycons) joycon.moveTo(this.assignPlayer(joycon));
    this.notify();
  }

  splitPair(controller: SwitchController): void {
    if (this.#shareController(controller)) this.onSplit();
  }

  /** What a player holds, or null without a controller. */
  typeOf(player: number): ControllerType | null {
    const held = this.#controllers.filter((c) => c.player === player && c.status === 'ready');
    if (held.length === 0) return null;
    if (held.length > 1) return 'joycons';
    switch (held[0]!.kind) {
      case 'left':
        return 'joycon-left';
      case 'right':
        return 'joycon-right';
      default:
        return 'pro';
    }
  }

  #shareController(controller: SwitchController): boolean {
    return this.#controllers.some(
      (other) => other !== controller && other.player === controller.player,
    );
  }

  #canShare(a: SwitchController, b: SwitchController): boolean {
    return this.#pairJoycons && a.kind !== 'pro' && b.kind !== 'pro' && a.kind !== b.kind;
  }

  /** The first player with room. */
  assignPlayer(controller: SwitchController): number {
    for (let player = 0; player < PAD_PLAYERS - 1; player += 1) {
      const taken = this.#controllers.some(
        (other) =>
          other !== controller && other.player === player && !this.#canShare(other, controller),
      );
      if (!taken) return player;
    }
    return PAD_PLAYERS - 1;
  }

  notify(): void {
    for (const controller of this.#controllers) {
      if (controller.status !== 'ready') continue;
      const base = PadState.laneOffset(controller.player, PadLane.Pad);
      this.pads.lanes[base + PadWord.Flags]! |= PAD_FLAG_CONNECTED;
      this.pads.commit(controller.player, true);
    }
    for (const listener of this.#listeners) listener();
  }

  #open(device: HidDevice, keepTrying = false): void {
    if (
      !this.#active ||
      device.vendorId !== NINTENDO_VENDOR_ID ||
      !PRODUCTS.includes(device.productId) ||
      this.#controllers.some((controller) => controller.device === device)
    ) {
      return;
    }
    const controller = new SwitchController(device, this, keepTrying);
    this.#controllers.push(controller);
    this.notify();
    void controller.start();
  }

  #remove(controller: SwitchController): void {
    controller.close();
    this.#controllers = this.#controllers.filter((other) => other !== controller);
    this.release(controller);
    this.notify();
  }

  // Lets go of everything the controller held, so a lost connection cannot leave a button stuck.
  release(controller: SwitchController): void {
    if (controller.player < 0) return;
    const { lanes } = this.pads;
    const base = PadState.laneOffset(controller.player, PadLane.Pad);
    if (!this.#shareController(controller)) {
      this.pads.clearLane(controller.player, PadLane.Pad);
    } else if (controller.kind === 'left') {
      lanes[base + PadWord.Buttons]! &= ~LEFT_BUTTONS;
      lanes[base + PadWord.LX] = 0;
      lanes[base + PadWord.LY] = 0;
    } else {
      lanes[base + PadWord.Buttons]! &= LEFT_BUTTONS;
      lanes[base + PadWord.RX] = 0;
      lanes[base + PadWord.RY] = 0;
      lanes[base + PadWord.Flags]! &= ~PAD_FLAG_HOME;
    }
    this.pads.commit(controller.player, true);
  }

  #onConnect = (event: HidConnectionEvent): void => {
    const { device } = event;
    // The same controller can come back as another device without a disconnect event for the first.
    const lost = this.#controllers.find(
      (other) => other.device !== device && other.device.productId === device.productId && other.status !== 'ready',
    );
    if (lost) this.#remove(lost);
    this.#open(device, true);
  };

  #onDisconnect = (event: HidConnectionEvent): void => {
    const controller = this.#controllers.find((other) => other.device === event.device);
    if (controller) this.#remove(controller);
  };
}
