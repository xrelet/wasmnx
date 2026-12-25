import assert from 'node:assert/strict';
import { test } from 'node:test';

import { TargetHistory } from '../src/gpu/target_history.ts';

function drawn(frames) {
  const history = new TargetHistory();
  const target = {};
  for (const frame of frames) history.mark(target, frame);
  return (frame) => history.isSteady(target, frame);
}

const range = (from, to) => Array.from({ length: to - from + 1 }, (_, i) => from + i);

test('a target drawn for a few frames is not steady', () => {
  assert.equal(new TargetHistory().isSteady({}, 5), false);
  assert.equal(drawn([100])(100), false);
  // Splatoon 3 renders the text of its buttons like this
  assert.equal(drawn([100, 100, 101, 102])(102), false);
});

test('a target drawn all the time is steady', () => {
  assert.equal(drawn(range(100, 130))(130), true);
  assert.equal(drawn([100, 102, 104, 106, 108, 110, 112])(113), true);
});

test('a pause starts over', () => {
  assert.equal(drawn(range(100, 130))(160), false);
  assert.equal(drawn([...range(100, 130), 160])(160), false);
});
