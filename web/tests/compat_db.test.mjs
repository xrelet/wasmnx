import test from 'node:test';
import assert from 'node:assert/strict';

import { createCompatDb } from '../src/runtime/compat_db.ts';

// Made-up entries, so that editing compat_list.js never needs a change here.
const PLAYABLE = '0100AAAAAAAA0000';
const PLAYABLE_WEBGL2 = '0100BBBBBBBB0000';
const GLITCHES = '0100CCCCCCCC0000';
const BROKEN = '0100DDDDDDDD0000';
const UNLISTED = '0100EEEEEEEE0000';

const db = createCompatDb(
  { playable: [PLAYABLE, PLAYABLE_WEBGL2], glitches: [GLITCHES], broken: [BROKEN] },
  [PLAYABLE_WEBGL2, GLITCHES],
);

test('lookupTitleCompat finds listed titles in any notation', () => {
  assert.equal(db.lookupTitleCompat(PLAYABLE)?.status, 'playable');
  assert.equal(db.lookupTitleCompat(GLITCHES.toLowerCase())?.status, 'glitches');
  assert.equal(db.lookupTitleCompat(` 0x${BROKEN.toLowerCase()} `)?.status, 'broken');
  for (const missing of [UNLISTED, '', null, undefined]) {
    assert.equal(db.lookupTitleCompat(missing), null);
  }
});

test('isWebgl2Compatible matches listed titles in any notation', () => {
  assert.equal(db.isWebgl2Compatible(`0x${PLAYABLE_WEBGL2.toLowerCase()}`), true);
  for (const missing of [PLAYABLE, '', null]) {
    assert.equal(db.isWebgl2Compatible(missing), false);
  }
});

test('lookupCompatBadge gives each title a single badge', () => {
  assert.equal(db.lookupCompatBadge(PLAYABLE), 'playable');
  assert.equal(db.lookupCompatBadge(PLAYABLE_WEBGL2), 'webgl2');
  assert.equal(db.lookupCompatBadge(GLITCHES), 'glitches');
  assert.equal(db.lookupCompatBadge(BROKEN), 'broken');
  assert.equal(db.lookupCompatBadge(UNLISTED), null);
});
