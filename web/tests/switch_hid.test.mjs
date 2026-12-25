import assert from 'node:assert/strict';
import test from 'node:test';

import { PadLane, PadState, PadWord } from '../src/input/pad_state.ts';
import { SwitchHidManager } from '../src/input/switch_hid.ts';
import {
  chooseCalibration,
  commandReport,
  flashReadArgs,
  isReplyTo,
  parseCalibration,
  playerLights,
  writeInputReport,
} from '../src/input/switch_hid_protocol.ts';

const CENTERED = Int32Array.of(2000, 2100, 1000, 1000, 1500, 1500);

function packPair(a, b) {
  return [a & 0xff, (a >> 8) | ((b & 0x0f) << 4), b >> 4];
}

function inputReport({ right = 0, shared = 0, left = 0, l = [2000, 2100], r = [2000, 2100] } = {}) {
  const bytes = [0x10, 0x8e, right, shared, left, ...packPair(...l), ...packPair(...r), 0];
  return new DataView(Uint8Array.from([...bytes, ...new Array(36).fill(0)]).buffer);
}

function parse(report, kind, words = new Int32Array(8), deadzone = 0.1) {
  const home = writeInputReport(report, kind, CENTERED, CENTERED, deadzone, words, 0);
  return { words: [...words], home };
}

test('every report button maps to its HID bit', () => {
  const bit = (n) => 1 << n;
  const right = [3, 2, 1, 0, 27, 26, 7, 9];
  const left = [15, 13, 14, 12, 25, 24, 6, 8];
  const shared = [11, 10, 5, 4];
  right.forEach((n, i) => assert.equal(parse(inputReport({ right: 1 << i }), 'pro').words[0], bit(n)));
  left.forEach((n, i) => assert.equal(parse(inputReport({ left: 1 << i }), 'pro').words[0], bit(n)));
  shared.forEach((n, i) => assert.equal(parse(inputReport({ shared: 1 << i }), 'pro').words[0], bit(n)));
  const home = parse(inputReport({ shared: 0x10 }), 'pro');
  assert.deepEqual([home.words[0], home.home], [0, true]);
  assert.deepEqual(parse(inputReport({ shared: 0x20 }), 'pro').words[0], 0, 'capture is unused');
});

test('12 bit sticks are centered, scaled per direction, clamped and deadzoned', () => {
  const { words } = parse(inputReport({ l: [3500, 1100], r: [1500, 4095] }), 'pro');
  assert.deepEqual(words.slice(PadWord.LX, PadWord.RY + 1), [32767, -32767, -16383, 32767]);
  const near = parse(inputReport({ l: [2100, 2050] }), 'pro').words;
  assert.deepEqual(near.slice(1, 3), [0, 0]);
  const exact = parse(inputReport({ l: [2150, 2100] }), 'pro', new Int32Array(8), 0).words;
  assert.equal(exact[PadWord.LX], 3277);
});

test('a left and a right Joy-Con share one lane without overwriting each other', () => {
  const words = new Int32Array(8);
  parse(inputReport({ left: 0x40, shared: 0x01, l: [3500, 2100] }), 'left', words);
  parse(inputReport({ right: 0x08, shared: 0x02, r: [2000, 3600] }), 'right', words);
  assert.equal(words[0], (1 << 6) | (1 << 11) | (1 << 0) | (1 << 10));
  assert.deepEqual([...words.subarray(1, 5)], [32767, 0, 0, 32767]);
  parse(inputReport(), 'left', words);
  assert.equal(words[0], (1 << 0) | (1 << 10));
});

const LEFT_BLOCK = [...packPair(1400, 1300), ...packPair(2010, 2020), ...packPair(1100, 1200)];
const RIGHT_BLOCK = [...packPair(2030, 2040), ...packPair(1150, 1250), ...packPair(1450, 1350)];

test('calibration blocks use a different order per side', () => {
  assert.deepEqual([...parseCalibration(Uint8Array.from(LEFT_BLOCK), 'left')], [2010, 2020, 1100, 1200, 1400, 1300]);
  assert.deepEqual([...parseCalibration(Uint8Array.from(RIGHT_BLOCK), 'right')], [2030, 2040, 1150, 1250, 1450, 1350]);
  assert.equal(parseCalibration(new Uint8Array(9).fill(0xff), 'left'), null);
  assert.equal(parseCalibration(new Uint8Array(9), 'right'), null);
  assert.equal(parseCalibration(new Uint8Array(4), 'left'), null);
});

test('user calibration is preferred, then factory, then defaults', () => {
  const factory = Uint8Array.from([...LEFT_BLOCK, ...RIGHT_BLOCK]);
  const user = new Uint8Array(22).fill(0xff);
  assert.equal(chooseCalibration('left', user, factory)[0], 2010);
  assert.equal(chooseCalibration('right', user, factory)[0], 2030);
  user.set([0xb2, 0xa1, ...packPair(900, 900), ...packPair(1800, 1801), ...packPair(950, 950)], 0);
  assert.deepEqual([...chooseCalibration('left', user, factory)], [1800, 1801, 950, 950, 900, 900]);
  assert.equal(chooseCalibration('right', user, factory)[0], 2030);
  user.set([0xb2, 0xa1, ...new Array(9).fill(0xff)], 0);
  assert.equal(chooseCalibration('left', user, factory)[0], 2010, 'a blank user block is skipped');
  assert.deepEqual([...chooseCalibration('left', null, null)], [2048, 2048, 1500, 1500, 1500, 1500]);
});

test('commands carry a counter, neutral rumble and arguments', () => {
  assert.deepEqual(
    [...commandReport(0x13, 0x10, flashReadArgs(0x603d, 18))],
    [0x03, 0, 1, 0x40, 0x40, 0, 1, 0x40, 0x40, 0x10, 0x3d, 0x60, 0, 0, 18],
  );
  assert.deepEqual([0, 1, 2, 3, 7].map(playerLights), [1, 3, 7, 15, 15]);
  const reply = new DataView(new ArrayBuffer(48));
  reply.setUint8(13, 0x10);
  reply.setUint32(14, 0x8010, true);
  assert.equal(isReplyTo(reply, 0x10, 0x8010), true);
  assert.equal(isReplyTo(reply, 0x10, 0x603d), false);
  assert.equal(isReplyTo(reply, 0x03, 0), false);
});

class FakeDevice extends EventTarget {
  vendorId = 0x057e;
  opened = false;
  sent = [];
  collections;

  constructor(productId, { type, usb = false, silent = false } = {}) {
    super();
    this.productId = productId;
    this.type = type;
    this.silent = silent;
    this.collections = [{ outputReports: [{ reportId: 0x01 }, ...(usb ? [{ reportId: 0x80 }] : [])] }];
  }

  async open() {
    this.opened = true;
  }

  async close() {
    this.opened = false;
  }

  emitReport(reportId, data) {
    this.dispatchEvent(Object.assign(new Event('inputreport'), { reportId, data, device: this }));
  }

  async sendReport(reportId, data) {
    const bytes = [...data];
    this.sent.push([reportId, ...bytes]);
    if (this.silent) return;
    if (reportId === 0x80) {
      if (bytes[0] !== 0x04) queueMicrotask(() => this.emitReport(0x81, new DataView(Uint8Array.of(bytes[0]).buffer)));
      return;
    }
    const command = bytes[9];
    const reply = new Uint8Array(48);
    reply.set([...packPair(2010, 2020)], 5);
    reply[12] = 0x80;
    reply[13] = command;
    if (command === 0x02) reply[16] = this.type;
    if (command === 0x10) {
      reply.set(bytes.slice(10, 15), 14);
      reply.set(bytes[10] === 0x3d ? [...LEFT_BLOCK, ...RIGHT_BLOCK] : new Array(22).fill(0xff), 19);
    }
    queueMicrotask(() => this.emitReport(0x21, new DataView(reply.buffer)));
  }
}

class FakeHid extends EventTarget {
  constructor(granted, picked = []) {
    super();
    this.granted = granted;
    this.picked = picked;
  }

  async getDevices() {
    return this.granted;
  }

  async requestDevice({ filters }) {
    this.filters = filters;
    return this.picked;
  }

  emitConnection(type, device) {
    this.dispatchEvent(Object.assign(new Event(type), { device }));
  }
}

async function settled(manager, count) {
  for (let i = 0; i < 200; i += 1) {
    const list = manager.list();
    if (list.length === count && list.every((c) => c.status !== 'connecting')) return list;
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  throw new Error('controllers did not settle');
}

test('granted controllers open, pair up as player 1 and drive the shared state', async () => {
  const left = new FakeDevice(0x2006, { type: 1 });
  const right = new FakeDevice(0x2007, { type: 2 });
  const pads = new PadState();
  const hid = new FakeHid([left, right]);
  const manager = new SwitchHidManager(pads, hid);
  manager.setActive(true);
  const list = await settled(manager, 2);
  assert.deepEqual(list.map((c) => [c.kind, c.status, c.player]), [['left', 'ready', 0], ['right', 'ready', 0]]);
  assert.ok(left.sent.some((r) => r[10] === 0x03 && r[11] === 0x30), 'full report mode');
  assert.ok(left.sent.some((r) => r[10] === 0x30 && r[11] === 0x01), 'player light');

  left.emitReport(0x30, inputReport({ left: 0x02, l: [3410, 2020] }));
  right.emitReport(0x30, inputReport({ right: 0x08, shared: 0x10, r: [2030, 2040] }));
  assert.equal(pads.merged[PadWord.Buttons], (1 << 13) | 1);
  assert.equal(pads.merged[PadWord.LX], 32767, 'uses the flash calibration');
  assert.equal(pads.merged[PadWord.Flags], 3);

  right.emitReport(0x3f, inputReport({ right: 0xff }));
  assert.equal(pads.merged[PadWord.Buttons], (1 << 13) | 1, 'simple reports are ignored');

  hid.emitConnection('disconnect', right);
  assert.equal(pads.merged[PadWord.Buttons], 1 << 13, 'a lost controller lets go of its buttons');
  assert.equal(pads.merged[PadWord.Flags], 1);
  hid.emitConnection('connect', right);
  await settled(manager, 2);

  manager.setActive(false);
  assert.equal(left.opened, false);
  assert.deepEqual([...pads.merged.subarray(0, 6)], [0, 0, 0, 0, 0, 0]);
  left.emitReport(0x30, inputReport({ left: 0xff }));
  assert.equal(pads.merged[0], 0, 'a closed controller is ignored');
});

test('SL and SR split a pair, and each controller reports its own kind', async () => {
  const left = new FakeDevice(0x2006, { type: 1 });
  const right = new FakeDevice(0x2007, { type: 2 });
  const pro = new FakeDevice(0x2009, { type: 3 });
  const pads = new PadState();
  const manager = new SwitchHidManager(pads, new FakeHid([left, right, pro]));
  manager.onSplit = () => {
    manager.pairJoycons = false;
  };
  manager.setActive(true);
  await settled(manager, 3);
  assert.deepEqual([0, 1, 2].map((p) => manager.typeOf(p)), ['joycons', 'pro', null]);

  right.emitReport(0x30, inputReport({ right: 0x30 }));
  assert.deepEqual([0, 1, 2].map((p) => manager.typeOf(p)), ['joycon-left', 'pro', 'joycon-right']);
  right.emitReport(0x30, inputReport({ right: 0x08 }));
  assert.equal(pads.lanes[PadState.laneOffset(0, PadLane.Pad)], 0);
  assert.equal(pads.lanes[PadState.laneOffset(2, PadLane.Pad)], 1);

  manager.pairJoycons = true;
  assert.deepEqual([0, 1, 2].map((p) => manager.typeOf(p)), ['joycons', 'pro', null]);
  manager.setActive(false);
});

test('a USB grip half is identified by its device info and a second pad becomes player 2', async () => {
  const grip = new FakeDevice(0x200e, { type: 2, usb: true });
  const pro = new FakeDevice(0x2009, { type: 3, usb: true });
  const other = Object.assign(new FakeDevice(0x2009, { type: 3 }), { vendorId: 0x1234 });
  const pads = new PadState();
  const hid = new FakeHid([grip], [pro, other]);
  const manager = new SwitchHidManager(pads, hid);
  manager.setActive(true);
  await settled(manager, 1);
  assert.deepEqual(grip.sent.slice(0, 4), [[0x80, 2], [0x80, 3], [0x80, 2], [0x80, 4]]);
  await manager.request();
  assert.equal(hid.filters.length, 4);
  const list = await settled(manager, 2);
  assert.deepEqual(list.map((c) => [c.kind, c.player]), [['right', 0], ['pro', 1]]);
  pro.emitReport(0x30, inputReport({ right: 0x08 }));
  assert.equal(pads.merged[0], 0);
  assert.equal(pads.lanes[PadState.laneOffset(1, PadLane.Pad)], 1);
  manager.setActive(false);
});

test('a controller that never answers is reported as failed and closed', async () => {
  const silent = new FakeDevice(0x2009, { silent: true });
  const manager = new SwitchHidManager(new PadState(), new FakeHid([silent]));
  let changes = 0;
  manager.subscribe(() => (changes += 1));
  manager.setActive(true);
  for (let i = 0; i < 100 && manager.list()[0]?.status !== 'failed'; i += 1) {
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  assert.deepEqual(manager.list(), [{ kind: 'pro', status: 'failed', player: -1, battery: -1, charging: false }]);
  assert.equal(silent.opened, false);
  assert.ok(changes >= 2);
  manager.setActive(false);
});

test('a controller that goes silent is set up again as the same player', async (t) => {
  t.mock.timers.enable({ apis: ['setInterval'] });
  const pads = new PadState();
  const device = new FakeDevice(0x2009, { type: 3 });
  const hid = Object.assign(new EventTarget(), { getDevices: async () => [device], requestDevice: async () => [] });
  const manager = new SwitchHidManager(pads, hid);
  const settled = () => new Promise((resolve) => setTimeout(resolve, 20));
  const buttons = () => pads.lanes[PadState.laneOffset(0, PadLane.Pad) + PadWord.Buttons];
  manager.setActive(true);
  await settled();
  assert.equal(manager.connected, true);
  assert.equal(manager.intervalMs, 60, 'Bluetooth controllers are not flooded with vibration');

  device.emitReport(0x30, inputReport({ right: 0x08 }));
  assert.notEqual(buttons(), 0);
  t.mock.timers.tick(1500);
  assert.equal(manager.connected, true);
  t.mock.timers.tick(500);
  assert.equal(manager.connected, false);
  assert.equal(buttons(), 0, 'nothing stays pressed');
  await settled();
  assert.deepEqual(manager.list().map(({ status, player }) => [status, player]), [['ready', 0]]);

  for (let i = 0; i < 5; i += 1) device.emitReport(0x3f, new DataView(new ArrayBuffer(11)));
  assert.equal(manager.connected, false, 'reports without sticks mean that the controller was reset');
  await settled();
  assert.equal(manager.connected, true);
  manager.setActive(false);
});

test('without WebHID the manager reports it and stays idle', async () => {
  const manager = new SwitchHidManager(new PadState(), null);
  assert.equal(manager.supported, false);
  manager.setActive(true);
  await manager.request();
  assert.deepEqual(manager.list(), []);
});
