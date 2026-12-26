import assert from 'node:assert/strict';
import { test } from 'node:test';

import { clampTouchOffset, loadTouchLayouts, saveTouchLayouts } from '../src/input/touch_layout.ts';

function memoryStorage(initial) {
  const values = new Map(initial ? [['wasmnx.touchLayout', initial]] : []);
  return { getItem: (key) => values.get(key) ?? null, setItem: (key, value) => values.set(key, value) };
}

test('touch layouts are kept per orientation', () => {
  const storage = memoryStorage();
  const layouts = { portrait: { face: { x: 0.1, y: -0.2 } }, landscape: { dpad: { x: 0.5, y: 0 } } };
  saveTouchLayouts(storage, layouts);
  assert.deepEqual(loadTouchLayouts(storage), layouts);
});

test('missing or damaged touch layouts fall back to the standard one', () => {
  const standard = { portrait: {}, landscape: {} };
  for (const saved of [undefined, 'null', '{', '[]', '{"portrait":3,"landscape":{"face":null,"dpad":{"x":9,"y":0},"other":{"x":0,"y":0}}}']) {
    assert.deepEqual(loadTouchLayouts(memoryStorage(saved)), standard, String(saved));
  }
  assert.deepEqual(loadTouchLayouts(null), standard);
});

test('a moved control stays inside the control area', () => {
  const box = { left: 20, top: 30, width: 100, height: 50 };
  assert.deepEqual(clampTouchOffset({ x: 15, y: -10 }, box, 400, 300), { x: 15, y: -10 });
  assert.deepEqual(clampTouchOffset({ x: -500, y: -500 }, box, 400, 300), { x: -20, y: -30 });
  assert.deepEqual(clampTouchOffset({ x: 500, y: 500 }, box, 400, 300), { x: 280, y: 220 });
});
