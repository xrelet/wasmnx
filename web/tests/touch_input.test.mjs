import assert from 'node:assert/strict';
import test from 'node:test';

import { EMPTY_VIRTUAL_PAD, HidButton, HidDriver } from '../src/input/hid_driver.ts';
import { dpadVectorToMask, stickVectorToAxes, TOUCH_BUTTON_BITS } from '../src/input/touch_pad.ts';
import { clientToGuestPoint } from '../src/ui/immersive.ts';

test('touch stick maps drag offsets to Switch stick units with a deadzone', () => {
  assert.deepEqual(stickVectorToAxes(0, 0, 40), [0, 0]);
  assert.deepEqual(stickVectorToAxes(3, 0, 40), [0, 0], 'inside deadzone');
  assert.deepEqual(stickVectorToAxes(40, 0, 40), [32767, 0]);
  assert.deepEqual(stickVectorToAxes(0, -40, 40), [0, 32767], 'screen up is stick up');
  assert.deepEqual(stickVectorToAxes(0, 80, 40), [0, -32767], 'clamped to the rim');
  const [x, y] = stickVectorToAxes(100, -100, 40);
  assert.ok(Math.abs(Math.hypot(x, y) - 32767) <= 1, 'diagonals stay on the unit circle');
});

test('touch D-pad resolves eight directions and ignores the center', () => {
  const size = 120;
  assert.equal(dpadVectorToMask(0, 0, size), 0);
  assert.equal(dpadVectorToMask(5, 5, size), 0, 'center deadzone');
  assert.equal(dpadVectorToMask(0, -50, size), HidButton.DpadUp);
  assert.equal(dpadVectorToMask(0, 50, size), HidButton.DpadDown);
  assert.equal(dpadVectorToMask(-50, 0, size), HidButton.DpadLeft);
  assert.equal(dpadVectorToMask(50, 0, size), HidButton.DpadRight);
  assert.equal(dpadVectorToMask(40, -40, size), HidButton.DpadUp | HidButton.DpadRight);
  assert.equal(dpadVectorToMask(-40, 40, size), HidButton.DpadDown | HidButton.DpadLeft);
  assert.equal(dpadVectorToMask(50, -10, size), HidButton.DpadRight, 'shallow angle is a cardinal');
});

test('every touch button name maps to a distinct HID bit', () => {
  const bits = Object.values(TOUCH_BUTTON_BITS);
  assert.equal(new Set(bits).size, bits.length);
  for (const name of ['A', 'B', 'X', 'Y', 'L', 'R', 'ZL', 'ZR', 'Plus', 'Minus']) {
    assert.equal(TOUCH_BUTTON_BITS[name], HidButton[name], name);
  }
});

test('HidDriver merges the virtual pad', () => {
  const hid = new HidDriver();
  assert.equal(hid.getLastSnapshot().buttons, 0);
  hid.setVirtualInput({
    buttons: HidButton.A | HidButton.DpadLeft,
    stickLX: 1000,
    stickLY: -2000,
    stickRX: 3000,
    stickRY: 4000,
    home: true,
  });
  const snap = hid.getLastSnapshot();
  assert.equal(snap.buttons, HidButton.A | HidButton.DpadLeft);
  assert.deepEqual([snap.stickLX, snap.stickLY, snap.stickRX, snap.stickRY], [1000, -2000, 3000, 4000]);
  assert.equal(snap.homePressed, true);
  hid.setVirtualInput(EMPTY_VIRTUAL_PAD);
  const idle = hid.getLastSnapshot();
  assert.equal(idle.buttons, 0);
  assert.equal(idle.homePressed, false);
  assert.deepEqual([idle.stickLX, idle.stickLY, idle.stickRX, idle.stickRY], [0, 0, 0, 0]);
});

test('guest touch mapping accounts for letterboxing', () => {
  // A 16:9 picture centered in a 1000x1000 box has 218.75px bars above and below.
  const rect = { left: 0, top: 0, width: 1000, height: 1000 };
  const center = clientToGuestPoint(rect, 500, 500);
  assert.deepEqual([center.x, center.y, center.inside], [640, 360, true]);
  const topLeft = clientToGuestPoint(rect, 0, 218.75);
  assert.deepEqual([topLeft.x, topLeft.y, topLeft.inside], [0, 0, true]);
  const bar = clientToGuestPoint(rect, 500, 100);
  assert.equal(bar.inside, false);
  assert.equal(bar.y, 0, 'clamped onto the picture');
  const exact = clientToGuestPoint({ left: 10, top: 20, width: 1280, height: 720 }, 10 + 1280, 20 + 720);
  assert.deepEqual([exact.x, exact.y, exact.inside], [1280, 720, true]);
});
