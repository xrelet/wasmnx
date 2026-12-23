import assert from 'node:assert/strict';
import test from 'node:test';

import { toScreenAxes } from '../src/input/device_motion.ts';
import { MotionInput, MotionSensor, MotionWord } from '../src/input/motion.ts';
import { encodeRumble, encodeStrength, NEUTRAL_RUMBLE, NEUTRAL_VIBRATION, RumblePlayer } from '../src/input/rumble.ts';
import { batteryLevel, isCharging, parseMotionCalibration, readMotion } from '../src/input/switch_hid_protocol.ts';

const near = (actual, expected, slack = 0.02) => {
  expected.forEach((value, i) => assert.ok(Math.abs(actual[i] - value) < slack, `${[...actual]} is not ${expected}`));
};
const direction = (sensor) => sensor.state.subarray(MotionWord.Direction, MotionWord.Direction + 9);

test('a flat controller at rest points forward', () => {
  const sensor = new MotionSensor();
  for (let i = 0; i < 100; i += 1) sensor.update(0, 0, -1, 0, 0, 0, 0.005);
  near(direction(sensor), [1, 0, 0, 0, 1, 0, 0, 0, 1]);
});

test('a quarter turn to the left moves forward to the left', () => {
  const sensor = new MotionSensor();
  for (let i = 0; i < 200; i += 1) sensor.update(0, 0, -1, 0, 0, 0.25, 0.005);
  near(direction(sensor), [0, 1, 0, -1, 0, 0, 0, 0, 1]);
  near(sensor.state.subarray(MotionWord.Angle, MotionWord.Angle + 3), [0, 0, 0.25]);
  sensor.reset();
  near(direction(sensor), [1, 0, 0, 0, 1, 0, 0, 0, 1]);
});

test('tilt comes from gravity, and turning keeps agreeing with it', () => {
  const sensor = new MotionSensor();
  // Tipped up by 90 degrees: forward now points at the ceiling.
  sensor.update(0, -1, 0, 0, 0, 0, 0.005);
  near(direction(sensor), [1, 0, 0, 0, 0, 1, 0, -1, 0]);

  const turned = new MotionSensor();
  for (let i = 0; i < 200; i += 1) {
    const angle = ((i + 1) / 200) * (Math.PI / 2);
    turned.update(0, -Math.sin(angle), -Math.cos(angle), 0.25, 0, 0, 0.005);
  }
  near(direction(turned), [1, 0, 0, 0, 0, 1, 0, -1, 0]);
});

test('gyro drift disappears while the controller rests', () => {
  const sensor = new MotionSensor();
  for (let i = 0; i < 2000; i += 1) sensor.update(0, 0, -1, 0.01, 0, -0.008, 0.005);
  near(sensor.state.subarray(3, 6), [0, 0, 0], 0.0005);
  sensor.update(0, 0, -1, 0.51, 0, -0.008, 0.005);
  near(sensor.state.subarray(3, 6), [0.5, 0, 0], 0.001);
});

test('samples reach the bound guest, and a controller wins over the phone', () => {
  const buffer = new ArrayBuffer(256);
  let published = 0;
  const input = new MotionInput();
  input.bind({ memory: { buffer }, motionPtr: 16, publishMotion: () => (published += 1) });
  input.add('device', 0, 0, -1, 0, 0, 0.5, 0.005);
  input.add('controller', 0, 0, -1, 0.5, 0, 0, 0.005);
  input.add('device', 0, 0, -1, 0, 0, 0.5, 0.005);
  assert.equal(published, 2);
  assert.deepEqual([...new Float32Array(buffer, 16, 6)], [0, 0, -1, 0.5, 0, 0]);
  input.bind(null);
  input.add('controller', 0, 0, -1, 0.5, 0, 0, 0.005);
  assert.equal(published, 2);
});

test('device axes follow the screen', () => {
  assert.deepEqual(toScreenAxes(1, 2, 0), [1, 2]);
  assert.deepEqual(toScreenAxes(1, 2, 90), [-2, 1]);
  assert.deepEqual(toScreenAxes(1, 2, 180), [-1, -2]);
  assert.deepEqual(toScreenAxes(1, 2, -90), [2, -1]);
});

function motionReport(values) {
  const data = new DataView(new ArrayBuffer(48));
  values.forEach((value, i) => data.setInt16(12 + i * 2, value, true));
  return data;
}

test('both kinds of Joy-Con report the same motion in console axes', () => {
  const cal = parseMotionCalibration(null, null);
  const out = new Float64Array(6);
  // Flat on a table, turning left at one turn per second. The right one is mounted upside down.
  readMotion(motionReport([0, 0, 4096, 0, 0, 5142]), 0, 'left', cal, out);
  near(out, [0, 0, -1, 0, 0, 1], 0.001);
  readMotion(motionReport([0, 0, -4096, 0, 0, -5142]), 0, 'right', cal, out);
  near(out, [0, 0, -1, 0, 0, 1], 0.001);
});

test('motion calibration applies offsets and scales', () => {
  const block = (words) => new Uint8Array(Int16Array.from(words).buffer);
  const factory = block([100, 100, 100, 16484, 16484, 16484, 10, 20, 30, 13381, 13391, 13401]);
  const cal = parseMotionCalibration(null, factory);
  near(cal, [10, 20, 30, 4 / 16384, 4 / 16384, 4 / 16384, 2.6 / 13371, 2.6 / 13371, 2.6 / 13371], 1e-9);
  const user = new Uint8Array(20);
  user.set([0xb2, 0xa1]);
  user.set(block([0, 0, 0, 0, 0, 0, -5, -6, -7]), 2);
  assert.deepEqual([...parseMotionCalibration(user, factory).subarray(0, 3)], [-5, -6, -7]);
  assert.equal(parseMotionCalibration(null, new Uint8Array(24).fill(0xff))[3], 1 / 4096);
});

test('battery bits', () => {
  const report = (byte) => new DataView(Uint8Array.of(0, byte).buffer);
  assert.deepEqual([0x8e, 0x9e, 0x20].map((b) => [batteryLevel(report(b)), isCharging(report(b))]), [[4, false], [4, true], [1, false]]);
});

test('vibration is encoded the way the controller expects', () => {
  const out = new Uint8Array(8);
  encodeRumble(out, 0, NEUTRAL_VIBRATION, 0);
  encodeRumble(out, 4, NEUTRAL_VIBRATION, 1);
  assert.deepEqual([...out], [...NEUTRAL_RUMBLE]);
  encodeRumble(out, 0, [1, 160, 1, 320], 0);
  assert.deepEqual([...out.subarray(0, 4)], [0x00, 0xc9, 0x40, 0x72]);
  // Amplitudes from the published table, and never above its safe maximum.
  assert.deepEqual([0, 514, 3686, 7372, 7698, 15067, 30134, 65535].map((a) => encodeStrength(a / 65535)), [0, 1, 11, 15, 16, 32, 64, 100]);
  assert.equal(encodeStrength(5), 100);
  let last = 0;
  for (let a = 0; a <= 1; a += 0.001) {
    const step = encodeStrength(a);
    assert.ok(step >= last);
    last = step;
  }
});

test('vibration repeats while it lasts and stops once', () => {
  const player = new RumblePlayer();
  const sent = [];
  const output = { intervalMs: 12, play: (values) => sent.push([...values]) > 0 };
  let value = null;
  const run = (from, to) => {
    for (let t = from; t < to; t += 16) player.update(t, output, () => value);
  };
  run(0, 200);
  assert.equal(sent.length, 0);
  value = [0.5, 160, 0, 320, 0, 160, 0, 320];
  run(200, 400);
  assert.ok(sent.length >= 3 && sent.length <= 5, String(sent.length));
  value = null;
  sent.length = 0;
  run(400, 800);
  assert.equal(sent.length, 1);
  assert.equal(sent[0][0], 0);
  player.strength = 0.5;
  player.startTest((t) => (t < 0.1 ? [1, 160, 0, 320, 0, 160, 0, 320] : null), 1000);
  sent.length = 0;
  run(1000, 1400);
  assert.equal(sent[0][0], 0.5);
  assert.equal(sent.at(-1)[0], 0);
});

test('vibration that changes all the time stays within the pace of the output', () => {
  const player = new RumblePlayer();
  const times = [];
  let now = 0;
  const output = { intervalMs: 60, play: () => times.push(now) > 0 };
  for (; now < 1000; now += 16) player.update(now, output, () => [(now % 90) / 100 + 0.05, 160, 0, 320, 0, 160, 0, 320]);
  assert.ok(times.length > 10);
  assert.ok(times.every((time, i) => i === 0 || time - times[i - 1] >= 60));
});
