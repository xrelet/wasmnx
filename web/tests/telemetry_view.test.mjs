import assert from 'node:assert/strict';
import test from 'node:test';

import { sameVisibleTelemetry } from '../src/ui/telemetry_view.ts';

const snapshot = (overrides = {}) => ({
  runMode: 'guest',
  paused: false,
  fps: 60,
  activeThreads: 12,
  gpu: { initialized: true, adapterDescription: 'gpu', drawsLastFrame: 100 },
  audio: { running: true, sampleRate: 48000, bufferedFrames: 10 },
  hid: { gamepadConnected: false, buttons: 0 },
  dev: { enabled: false, svcCount: 1 },
  bootProgress: { active: false, percent: 0, modules: [{ name: 'main', stage: 'queued' }] },
  library: { titles: [{ titleId: 'a', status: 'inserted' }] },
  capabilities: { webgpu: true },
  fatalError: null,
  ...overrides,
});

test('counters alone do not count as a visible change', () => {
  assert.ok(sameVisibleTelemetry(snapshot(), snapshot()));
  assert.ok(
    sameVisibleTelemetry(
      snapshot(),
      snapshot({
        fps: 31,
        activeThreads: 13,
        gpu: { initialized: true, adapterDescription: 'gpu', drawsLastFrame: 7 },
        audio: { running: true, sampleRate: 48000, bufferedFrames: 99 },
        hid: { gamepadConnected: false, buttons: 5 },
        dev: { enabled: false, svcCount: 2 },
      }),
    ),
  );
});

test('anything else on the page counts, at any depth', () => {
  const changes = [
    { paused: true },
    { fatalError: { code: 1 } },
    { hid: { gamepadConnected: true, buttons: 0 } },
    { gpu: { initialized: false, adapterDescription: 'gpu', drawsLastFrame: 100 } },
    { audio: { running: false, sampleRate: 48000, bufferedFrames: 10 } },
    { bootProgress: { active: false, percent: 0, modules: [{ name: 'main', stage: 'compiled' }] } },
    { library: { titles: [{ titleId: 'a', status: 'ejected' }] } },
    { library: { titles: [] } },
    { addedLater: 1 },
  ];
  for (const change of changes) {
    assert.ok(!sameVisibleTelemetry(snapshot(), snapshot(change)), JSON.stringify(change));
  }
});
