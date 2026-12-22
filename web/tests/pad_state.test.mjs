import assert from 'node:assert/strict';
import test from 'node:test';

import {
  PAD_FLAG_CONNECTED,
  PAD_FLAG_HOME,
  PAD_PLAYERS,
  PAD_WORDS,
  PadLane,
  PadState,
  PadWord,
} from '../src/input/pad_state.ts';

function fakeGuest(bytes = 4096, ptr = 256) {
  const guest = {
    memory: { buffer: new ArrayBuffer(bytes) },
    ptr,
    published: [],
    publish: () => guest.published.push(guest.words()),
    words: (player = 0) => [
      ...new Int32Array(guest.memory.buffer, ptr + player * PAD_WORDS * 4, PAD_WORDS),
    ],
  };
  return guest;
}

test('the heap layout is 32 bytes per player for 8 players', () => {
  assert.equal(PAD_WORDS * 4, 0x20);
  assert.equal(PAD_PLAYERS * PAD_WORDS * 4, 0x100);
  assert.deepEqual(PadWord, { Buttons: 0, LX: 1, LY: 2, RX: 3, RY: 4, Flags: 5 });
});

test('lanes merge buttons and the last lane with a deflected stick wins', () => {
  const pads = new PadState();
  const guest = fakeGuest();
  pads.bind(guest);
  const keyboard = PadState.laneOffset(0, PadLane.Keyboard);
  const pad = PadState.laneOffset(0, PadLane.Pad);
  pads.lanes.set([1, 100, 200, 300, 400, 0], keyboard);
  pads.lanes.set([2, -5, 0, 0, 0, PAD_FLAG_CONNECTED | PAD_FLAG_HOME], pad);
  assert.equal(pads.commit(0, true), true);
  assert.deepEqual(guest.words(), [3, -5, 0, 300, 400, 3, 0, 0]);
  assert.deepEqual([...pads.merged.subarray(0, PAD_WORDS)], guest.words());
});

test('only a change publishes, and polled sources leave publishing to the frame', () => {
  const pads = new PadState();
  const guest = fakeGuest();
  pads.bind(guest);
  pads.lanes[0] = 1;
  pads.commit(0, true);
  assert.equal(pads.commit(0, true), false);
  assert.equal(guest.published.length, 1);
  pads.lanes[0] = 2;
  assert.equal(pads.commit(0, false), true);
  assert.equal(guest.published.length, 1);
  assert.equal(guest.words()[0], 2);
});

test('players keep separate state', () => {
  const pads = new PadState();
  const guest = fakeGuest();
  pads.bind(guest);
  pads.lanes[PadState.laneOffset(1, PadLane.Pad)] = 8;
  pads.commit(1, true);
  assert.equal(guest.words(0)[0], 0);
  assert.equal(guest.words(1)[0], 8);
});

test('switching guests carries held input over and leaves the old one neutral', () => {
  const pads = new PadState();
  const game = fakeGuest();
  const overlay = fakeGuest(4096, 512);
  pads.bind(game);
  pads.lanes[0] = 4;
  pads.commit(0, true);
  pads.bind(overlay);
  assert.equal(game.words()[0], 0);
  assert.equal(overlay.words()[0], 4);
  pads.bind(null);
  assert.equal(overlay.words()[0], 0);
  assert.equal(pads.merged[0], 4);
});

test('a grown memory gets a fresh view', () => {
  const pads = new PadState();
  const memory = new WebAssembly.Memory({ initial: 1, maximum: 4 });
  const read = () => new Int32Array(memory.buffer, 64, PAD_WORDS)[0];
  pads.bind({ memory, ptr: 64, publish() {} });
  pads.lanes[0] = 1;
  pads.commit(0, true);
  memory.grow(1);
  pads.lanes[0] = 3;
  pads.commit(0, true);
  assert.equal(read(), 3);
});
