import assert from 'node:assert/strict';
import test from 'node:test';

import { FeatureFlagStore } from '../src/runtime/feature_flags.ts';

function memoryStorage(initial = {}) {
  const data = new Map(Object.entries(initial));
  return {
    getItem: (key) => data.get(key) ?? null,
    setItem: (key, value) => void data.set(key, value),
  };
}

test('features are off and hidden by default, including with unreadable storage', () => {
  for (const storage of [null, memoryStorage(), memoryStorage({ 'wasmnx.experimental': '{oops' })]) {
    const store = new FeatureFlagStore(storage);
    assert.deepEqual(store.snapshot(), { unlocked: false, enabled: { localPlay: false } });
  }
});

test('unlocking and enabling persist, reset turns everything off again', () => {
  const storage = memoryStorage();
  const store = new FeatureFlagStore(storage);
  const seen = [];
  store.subscribe((snapshot) => seen.push(snapshot.enabled.localPlay));
  store.unlock();
  store.setEnabled('localPlay', true);
  assert.deepEqual(seen, [false, true]);
  assert.deepEqual(new FeatureFlagStore(storage).snapshot(), {
    unlocked: true,
    enabled: { localPlay: true },
  });
  store.reset();
  assert.deepEqual(new FeatureFlagStore(storage).snapshot(), {
    unlocked: false,
    enabled: { localPlay: false },
  });
});

test('a room invite turns local play on for that visit only', () => {
  const storage = memoryStorage();
  const store = new FeatureFlagStore(storage, '?room=ABC123');
  assert.equal(store.isEnabled('localPlay'), true);
  assert.equal(store.snapshot().unlocked, false);
  store.unlock();
  assert.equal(new FeatureFlagStore(storage).isEnabled('localPlay'), false);
  store.setEnabled('localPlay', false);
  assert.equal(store.isEnabled('localPlay'), false);
  assert.equal(new FeatureFlagStore(null, '?room=!').isEnabled('localPlay'), false);
});
