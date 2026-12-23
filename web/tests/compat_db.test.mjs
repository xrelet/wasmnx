import test from 'node:test';
import assert from 'node:assert/strict';

import { isWebgl2Compatible, lookupCompatBadge, lookupTitleCompat } from '../src/runtime/compat_db.ts';

test('lookupTitleCompat classifies playable, glitches, broken, and untested title IDs', () => {
  for (const tid of [
    '01009AA000FAA000',
    '0100554023408000',
    '0100A55003B5C000',
    '0100E3C016D4E000',
    '01002b30028f6000',
    '010003F003A34000',
    '0100187003A36000',
    '010042D022AEA000',
  ]) {
    const entry = lookupTitleCompat(tid);
    assert.ok(entry, `expected playable entry for ${tid}`);
    assert.equal(entry.status, 'playable');
  }

  for (const tid of [
    '0100C2500FC20000',
    '0100F43008C44000',
  ]) {
    const entry = lookupTitleCompat(`0x${tid.toLowerCase()}`);
    assert.ok(entry, `expected broken entry for ${tid}`);
    assert.equal(entry.status, 'broken');
  }

  assert.equal(lookupTitleCompat('0100000000001000'), null);
  assert.equal(lookupTitleCompat('0100DEADBEEF0000'), null);
  assert.equal(lookupTitleCompat(''), null);
  assert.equal(lookupTitleCompat(null), null);
});

test('isWebgl2Compatible matches listed title IDs in any notation', () => {
  assert.equal(isWebgl2Compatible('01009AA000FAA000'), true);
  assert.equal(isWebgl2Compatible('0x01002b30028f6000'), true);
  assert.equal(isWebgl2Compatible('0100152000022000'), false);
  assert.equal(isWebgl2Compatible(''), false);
  assert.equal(isWebgl2Compatible(null), false);
});

test('lookupCompatBadge gives each title a single badge', () => {
  assert.equal(lookupCompatBadge('01002B30028F6000'), 'webgl2');
  assert.equal(lookupCompatBadge('0100A55003B5C000'), 'playable');
  assert.equal(lookupCompatBadge('0100152000022000'), 'playable');
  assert.equal(lookupCompatBadge('0100C2500FC20000'), 'broken');
  assert.equal(lookupCompatBadge('0100DEADBEEF0000'), null);
});
