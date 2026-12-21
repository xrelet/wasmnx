import assert from 'node:assert/strict';
import test from 'node:test';

import { TabInstanceLock } from '../src/runtime/tab_lock.ts';

test('TabInstanceLock detects concurrent tab via navigator.locks and supports takeover', async () => {
  const heldLocks = new Map();
  const channels = [];

  class FakeBroadcastChannel {
    constructor(name) {
      this.name = name;
      this.onmessage = null;
      this.closed = false;
      channels.push(this);
    }
    postMessage(data) {
      if (this.closed) return;
      for (const ch of channels) {
        if (ch !== this && !ch.closed && ch.name === this.name && typeof ch.onmessage === 'function') {
          ch.onmessage({ data });
        }
      }
    }
    close() {
      this.closed = true;
    }
  }

  const fakeLocks = {
    request(name, opts, cb) {
      if (opts?.ifAvailable && heldLocks.has(name)) {
        return Promise.resolve(cb(null));
      }
      heldLocks.set(name, true);
      const result = cb({ name });
      return Promise.resolve(result).finally(() => {
        heldLocks.delete(name);
      });
    },
  };

  const prevBC = globalThis.BroadcastChannel;
  const prevNav = globalThis.navigator;
  const prevWin = globalThis.window;
  globalThis.BroadcastChannel = FakeBroadcastChannel;
  Object.defineProperty(globalThis, 'navigator', {
    value: { locks: fakeLocks },
    configurable: true,
  });
  globalThis.window = {
    addEventListener() {},
    removeEventListener() {},
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
  };

  const lock1 = new TabInstanceLock(undefined, 60);
  let tab2Yielded = false;
  const lock2 = new TabInstanceLock(() => {
    tab2Yielded = true;
  }, 60);
  const lock3 = new TabInstanceLock(undefined, 60);

  try {
    lock1.start();
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(lock1.getState(), 'active');

    lock2.start();
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(lock2.getState(), 'conflict');

    // Simulate silent crash of tab1 (OS kills tab -> browser drops Web Lock & closes its channel
    // without firing beforeunload / posting BroadcastChannel 'released'):
    // lock2's periodic recheck must automatically acquire the lock and dismiss conflict.
    channels[0].close();
    heldLocks.delete('wasmnx-emulator-instance-v1');
    await new Promise((r) => setTimeout(r, 140));
    assert.equal(lock2.getState(), 'active');

    // Takeover from lock3 cleanly stops lock2 and hands control to lock3.
    lock3.start();
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(lock3.getState(), 'conflict');

    lock3.requestTakeover();
    await new Promise((r) => setTimeout(r, 100));
    assert.equal(tab2Yielded, true);
    assert.equal(lock2.getState(), 'taken-over');
    assert.equal(lock3.getState(), 'active');

    // Once lock3 closes, lock2 auto-recovers from 'taken-over' -> 'active' on its own.
    lock3.dispose();
    await new Promise((r) => setTimeout(r, 100));
    assert.equal(lock2.getState(), 'active');
  } finally {
    lock1.dispose();
    lock2.dispose();
    lock3.dispose();
    globalThis.BroadcastChannel = prevBC;
    if (prevNav !== undefined) {
      Object.defineProperty(globalThis, 'navigator', { value: prevNav, configurable: true });
    }
    globalThis.window = prevWin;
  }
});
