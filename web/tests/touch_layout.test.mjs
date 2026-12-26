import assert from 'node:assert/strict';
import { test } from 'node:test';

import { clampTouchOffset, fitPicture, loadTouchLayouts, saveTouchLayouts } from '../src/input/touch_layout.ts';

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

test('the picture takes the largest free space between the controls', () => {
  assert.deepEqual(fitPicture(1600, 900, []), { left: 0, top: 0, width: 1600, height: 900 });
  const sides = [
    { left: 0, top: 0, width: 150, height: 400 },
    { left: 690, top: 0, width: 160, height: 400 },
  ];
  assert.deepEqual(fitPicture(850, 400, sides), { left: 150, top: 48.125, width: 540, height: 303.75 });
  const everything = [{ left: 0, top: 0, width: 850, height: 400 }];
  assert.equal(fitPicture(850, 400, everything), null);
});
