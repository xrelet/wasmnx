import assert from 'node:assert/strict';
import test from 'node:test';

import { FrameClock, PresentPacer } from '../src/runtime/frame_clock.ts';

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

test('a present interval of 2 runs a 30 fps game at 30 fps', () => {
  const shownIn600Frames = (interval) => {
    const pacer = new PresentPacer();
    let shown = 0;
    const present = () => {
      shown += 1;
      pacer.present(interval, present);
    };
    present();
    for (let frame = 0; frame < 600; frame += 1) pacer.nextFrame();
    return shown - 1;
  };
  assert.equal(shownIn600Frames(1), 600);
  assert.equal(shownIn600Frames(2), 300);
  assert.equal(shownIn600Frames(3), 200);
});

test('a present without vsync still waits for one frame', () => {
  const pacer = new PresentPacer();
  let resumed = 0;
  pacer.present(0, () => (resumed += 1));
  assert.equal(resumed, 0);
  pacer.nextFrame();
  assert.equal(resumed, 1);
});

test('a late guest continues at once without catching up on older frames', () => {
  const pacer = new PresentPacer();
  let resumed = 0;
  const present = () => pacer.present(2, () => (resumed += 1));
  for (let i = 0; i < 10; i += 1) pacer.nextFrame();
  present();
  assert.equal(resumed, 1);
  present();
  assert.equal(resumed, 1);
  pacer.nextFrame();
  assert.equal(resumed, 1);
  pacer.nextFrame();
  assert.equal(resumed, 2);
});

test('stopping releases every held present', () => {
  const pacer = new PresentPacer();
  let resumed = 0;
  pacer.present(4, () => (resumed += 1));
  assert.ok(pacer.waiting);
  pacer.releaseAll();
  assert.equal(resumed, 1);
  assert.ok(!pacer.waiting);
});
