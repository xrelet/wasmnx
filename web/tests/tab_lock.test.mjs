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
  };

  try {
    let tab1Yielded = false;
    const lock1 = new TabInstanceLock(() => {
      tab1Yielded = true;
    });
    const lock2 = new TabInstanceLock();

    lock1.start();
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(lock1.getState(), 'active');

    lock2.start();
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(lock2.getState(), 'conflict');

    lock2.requestTakeover();
    await new Promise((r) => setTimeout(r, 240));
    assert.equal(tab1Yielded, true);
    assert.equal(lock1.getState(), 'taken-over');
    assert.equal(lock2.getState(), 'active');

    lock1.dispose();
    lock2.dispose();
  } finally {
    globalThis.BroadcastChannel = prevBC;
    if (prevNav !== undefined) {
      Object.defineProperty(globalThis, 'navigator', { value: prevNav, configurable: true });
    }
    globalThis.window = prevWin;
  }
});
