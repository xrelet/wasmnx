import assert from 'node:assert/strict';
import test from 'node:test';

import { FrameClock } from '../src/runtime/frame_clock.ts';

/** Guest frames per second for a display, with timers that fire when the clock asks for them. */
function guestRate(displayHz, seconds = 10) {
  const clock = new FrameClock();
  const period = 1000 / displayHz;
  let now = 1000;
  let nextDisplay = now;
  let frames = 0;
  const end = now + seconds * 1000;
  const measureFrom = now + 2000;
  while (now < end) {
    const timer = clock.locked ? Infinity : now + Math.max(0.5, clock.delay(now));
    const isDisplayFrame = nextDisplay <= timer;
    now = isDisplayFrame ? nextDisplay : timer;
    if (isDisplayFrame) {
      nextDisplay += period;
      clock.noteDisplayFrame(now);
    }
    if (clock.take(now, isDisplayFrame) && now >= measureFrom) frames += 1;
  }
  return frames / (seconds - 2);
}

for (const hz of [30, 50, 75, 90, 120, 144, 165, 240]) {
  test(`a ${hz} Hz display runs the guest at 60 fps`, () => {
    assert.ok(Math.abs(guestRate(hz) - 60) < 0.5, String(guestRate(hz)));
  });
}

test('displays near 60 Hz drive the guest directly', () => {
  assert.ok(Math.abs(guestRate(59.94) - 59.94) < 0.2);
  assert.ok(Math.abs(guestRate(60) - 60) < 0.2);
});

test('a stall does not make the guest rush', () => {
  const clock = new FrameClock();
  for (let i = 0; i < 40; i += 1) clock.noteDisplayFrame(1000 + i * 20);
  assert.equal(clock.locked, false);
  assert.equal(clock.take(5000, true), true);
  assert.equal(clock.take(5001, false), false);
  assert.ok(clock.delay(5001) > 15);
});
