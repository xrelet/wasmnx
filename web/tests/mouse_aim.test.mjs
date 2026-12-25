import assert from 'node:assert/strict';
import test from 'node:test';

import {
  ControllerSettingsStore,
  mouseLayoutFor,
  parseControllerSettings,
  SHOOTER_KEYS,
} from '../src/input/controller_settings.ts';
import { HidButton, HidDriver } from '../src/input/hid_driver.ts';
import { MotionWord } from '../src/input/motion.ts';
import { PadWord, STICK_MAX } from '../src/input/pad_state.ts';

function captured(settings, run) {
  const page = Object.assign(new EventTarget(), { pointerLockElement: null });
  page.exitPointerLock = () => {
    page.pointerLockElement = null;
    page.dispatchEvent(new Event('pointerlockchange'));
  };
  const canvas = {
    requestPointerLock() {
      page.pointerLockElement = canvas;
      page.dispatchEvent(new Event('pointerlockchange'));
    },
  };
  const mouse = (type, fields) => page.dispatchEvent(Object.assign(new Event(type), fields));
  globalThis.document = page;
  try {
    const driver = new HidDriver(new ControllerSettingsStore(null), null);
    const target = new EventTarget();
    driver.attach(target);
    driver.settings.update(settings);
    const heap = { buffer: new ArrayBuffer(1024) };
    driver.bindTarget({ memory: heap, ptr: 0, publish() {} });
    assert.equal(driver.captureMouse(canvas), true);
    run(driver, mouse);
    driver.detach(target);
  } finally {
    delete globalThis.document;
  }
}

test('the mouse turns the simulated sensor left, right, up and down', () => {
  captured({ mouseAim: 'motion' }, (driver, mouse) => {
    const { state } = driver.motion.sensor;
    const forward = MotionWord.Direction + 3;
    let now = performance.now();
    const move = (movementX, movementY) => {
      mouse('mousemove', { movementX, movementY });
      driver.mouse.tick((now += 16));
    };
    move(0, 0);
    move(-500, 0);
    assert.ok(state[MotionWord.AngularVelocity + 2] > 0);
    assert.ok(Math.abs(state[forward] + 0.5) < 0.02, '30 degrees to the left');
    move(500, 0);
    move(0, -500);
    assert.ok(Math.abs(state[forward + 2] - 0.5) < 0.02, 'points up');
    move(0, -5000);
    assert.ok(state[forward + 2] < 0.999, 'never tips over');
    const held = [...state.subarray(9, 18)];
    for (let i = 0; i < 200; i += 1) move(0, 0);
    held.forEach((value, i) => assert.ok(Math.abs(state[9 + i] - value) < 0.02, 'stays where it is'));
  });
});

test('the mouse pushes the right stick while it moves', () => {
  captured({ mouseAim: 'stick' }, (driver, mouse) => {
    const { merged } = driver.pads;
    const now = performance.now();
    mouse('mousemove', { movementX: 400, movementY: 0 });
    driver.mouse.tick(now + 16);
    assert.equal(merged[PadWord.RX], STICK_MAX);
    mouse('mousemove', { movementX: 0, movementY: -1 });
    driver.mouse.tick(now + 32);
    assert.ok(merged[PadWord.RX] === 0 && merged[PadWord.RY] > STICK_MAX * 0.2);
    driver.mouse.tick(now + 48);
    assert.equal(merged[PadWord.RY], 0);
  });
});

test('mouse buttons follow the bindings and let go when the pointer comes back', () => {
  captured({ mouseAim: 'motion', keys: SHOOTER_KEYS }, (driver, mouse) => {
    mouse('mousedown', { button: 0 });
    assert.equal(driver.pads.merged[PadWord.Buttons], HidButton.ZR);
    driver.setGuestInputPaused(true);
    assert.equal(driver.mouse.captured, false);
    assert.equal(driver.pads.merged[PadWord.Buttons], 0);
  });
});

test('the mouse stays free while aiming is off', () => {
  const driver = new HidDriver(new ControllerSettingsStore(null), null);
  driver.bindTarget({ memory: { buffer: new ArrayBuffer(1024) }, ptr: 0, publish() {} });
  assert.equal(driver.captureMouse({}), false);
});

test('mouse settings survive a reload and some games have a layout', () => {
  const layout = mouseLayoutFor('0100c2500fc20000');
  assert.equal(layout.mouseAim, 'motion');
  assert.equal(mouseLayoutFor('0100000000001000'), null);
  const saved = JSON.parse(JSON.stringify({ ...layout, mouseSensitivity: 9 }));
  const parsed = parseControllerSettings(saved);
  assert.deepEqual(parsed.keys, SHOOTER_KEYS);
  assert.equal(parsed.mouseSensitivity, 1);
});
