import assert from 'node:assert/strict';
import test from 'node:test';

import {
  ControllerSettingsStore,
  DEFAULT_KEYS,
  pickGameControls,
} from '../src/input/controller_settings.ts';
import { GameOverrideStore } from '../src/runtime/game_overrides.ts';

const GAME = { titleId: '0100ABCD00010000', name: 'Game' };
const OTHER = { titleId: '0100ABCD00020000', name: 'Other' };

function memoryStorage() {
  const items = new Map();
  return { getItem: (key) => items.get(key) ?? null, setItem: (key, value) => items.set(key, value) };
}

test('game overrides keep only what differs and survive a reload', () => {
  const storage = memoryStorage();
  const store = new GameOverrideStore(storage);
  store.update(GAME.titleId.toLowerCase(), { singleCore: true, operationMode: 'handheld' });
  store.update('not a title', { singleCore: true });

  const reloaded = new GameOverrideStore(storage);
  assert.deepEqual(reloaded.snapshot().games, {
    [GAME.titleId]: { singleCore: true, operationMode: 'handheld' },
  });
  assert.deepEqual(reloaded.get(OTHER.titleId), {});

  reloaded.update(GAME.titleId, { singleCore: undefined, operationMode: undefined });
  assert.deepEqual(new GameOverrideStore(storage).snapshot().games, {});
});

test('unreadable or invalid saved overrides are ignored', () => {
  const storage = memoryStorage();
  storage.setItem('wasmnx.games', '{');
  assert.deepEqual(new GameOverrideStore(storage).snapshot().games, {});
  storage.setItem(
    'wasmnx.games',
    JSON.stringify({ [GAME.titleId]: { singleCore: 'yes', operationMode: 'tv' }, bad: { singleCore: true } }),
  );
  assert.deepEqual(new GameOverrideStore(storage).snapshot().games, {});
});

test('the running game takes precedence over the one being set up', () => {
  const store = new GameOverrideStore(null);
  store.setEdited(OTHER);
  assert.equal(store.snapshot().selected, OTHER);
  store.setRunning(GAME);
  assert.equal(store.snapshot().selected, GAME);
  store.setRunning(null);
  assert.equal(store.snapshot().selected, OTHER);
  store.setEdited(null);
  assert.equal(store.snapshot().selected, null);
});

test('a game with its own controls leaves the shared ones alone', () => {
  const storage = memoryStorage();
  const settings = new ControllerSettingsStore(storage);
  const seen = [];
  settings.subscribe((next) => seen.push(next.source));

  let saved = null;
  settings.setGameControls(pickGameControls(settings.get()), (next) => (saved = next));
  const keys = { ...DEFAULT_KEYS, A: ['KeyP'] };
  settings.update({ keys, source: 'keyboard', rumble: 0.5 });
  assert.equal(settings.get().source, 'keyboard');
  assert.deepEqual(saved.keys.A, ['KeyP']);
  assert.equal('rumble' in saved, false);

  settings.setGameControls(null, () => {});
  assert.equal(settings.get().source, 'auto');
  assert.deepEqual(settings.get().keys, DEFAULT_KEYS);
  assert.equal(settings.get().rumble, 0.5, 'vibration strength is shared by every game');
  assert.deepEqual(seen, ['auto', 'keyboard', 'auto']);

  const reloaded = new ControllerSettingsStore(storage).get();
  assert.equal(reloaded.source, 'auto');
  assert.equal(reloaded.rumble, 0.5);
});

test('a chosen game version is kept, including the one without updates', () => {
  const storage = memoryStorage();
  const store = new GameOverrideStore(storage);
  store.update('0100AAAA00000000', { version: 0 });
  assert.equal(new GameOverrideStore(storage).get('0100AAAA00000000').version, 0);
  store.update('0100AAAA00000000', { version: undefined });
  assert.deepEqual(store.snapshot().games, {});
});
