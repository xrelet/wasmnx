import assert from 'node:assert/strict';
import test from 'node:test';

import { markTourSeen, TOUR_STEPS, unseenTourSteps } from '../src/runtime/tour.ts';

function memoryStorage(initial = {}) {
  const data = new Map(Object.entries(initial));
  return {
    getItem: (key) => data.get(key) ?? null,
    setItem: (key, value) => void data.set(key, value),
  };
}

test('a first visit gets the whole tour, once', () => {
  const storage = memoryStorage();
  assert.deepEqual(unseenTourSteps(storage), TOUR_STEPS);
  markTourSeen(storage);
  assert.deepEqual(unseenTourSteps(storage), []);
});

test('only steps added since the last tour are shown again', () => {
  const storage = memoryStorage();
  markTourSeen(storage);
  const added = { id: 'something-new', title: '', text: '', section: 'library', targets: [] };
  assert.deepEqual(unseenTourSteps(storage, [...TOUR_STEPS, added]), [added]);
});

test('unreadable storage shows the tour', () => {
  assert.deepEqual(unseenTourSteps(memoryStorage({ 'wasmnx.tour': '{' })), TOUR_STEPS);
  assert.deepEqual(unseenTourSteps(null), TOUR_STEPS);
});
