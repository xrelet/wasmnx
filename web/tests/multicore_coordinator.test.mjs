import assert from 'node:assert/strict';
import test from 'node:test';

import {
  MULTICORE_CTRL_BARRIER,
  MULTICORE_CTRL_MESSAGE_BASE,
  MULTICORE_CTRL_PAUSED,
  MULTICORE_CTRL_STOP,
  MULTICORE_CTRL_THREAD_OWNER_BASE,
  MULTICORE_CTRL_WAKE_BASE,
  MultiCoreSlotCoordinator,
  computeMultiCoreWorkerCount,
  isMultiCoreSupported,
} from '../src/runtime/multicore_coordinator.ts';
import { CPU_CTX_OFFSETS } from '../src/runtime/memory_layout.ts';

function createFakeMultiCoreEnv(workerCount) {
  const ramSab = new SharedArrayBuffer(0x4000);
  const i32 = new Int32Array(ramSab);
  const ptMem = new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true });
  const fakeWorkers = {};
  const readyCores = new Set();
  const threadCtxs = [0x1000n, 0x1400n, 0x1800n];
  const workerPorts = new Map();
  const received = {};
  let attachedCtrl = null;

  const emu = {
    wasmMemory: { buffer: ramSab },
    PThread: { pthreads: fakeWorkers },
    _wasmnx_emu_thread_count: () => threadCtxs.length,
    _wasmnx_emu_thread_ctx_ptr: (idx) => threadCtxs[idx] ?? 0n,
    _wasmnx_emu_spawn_core_worker: (coreId) => {
      const ptr = 1000 + coreId;
      fakeWorkers[ptr] = {
        postMessage(msg) {
          assert.equal(msg.cmd, 'wasmnx-core-attach');
          assert.equal(msg.coreId, coreId);
          assert.equal(msg.workerCount, workerCount);
          const port = msg.port;
          attachedCtrl = new Int32Array(msg.coreWakeSab);
          workerPorts.set(coreId, port);
          port.onmessage = (ev) => {
            const m = ev.data;
            received[coreId] = (received[coreId] ?? 0) + 1;
            if (m.type === 'install-nro' || m.type === 'unload-nro') {
              port.postMessage({ type: 'rpc-done', coreId, reqId: m.reqId, ok: true });
            } else if (m.type === 'stop') {
              port.postMessage({ type: 'stopped', coreId });
              port.close();
            }
          };
          port.postMessage({ type: 'ready', coreId });
        },
      };
      readyCores.add(coreId);
      return BigInt(ptr);
    },
    _wasmnx_emu_is_core_worker_ready: (coreId) => (readyCores.has(coreId) ? 1 : 0),
  };

  return {
    emu,
    ptMem,
    ramI32: i32,
    workerPorts,
    received,
    getCtrl: () => attachedCtrl,
  };
}

test('computeMultiCoreWorkerCount clamps Switch 3-core budget and low-end mode', () => {
  assert.equal(computeMultiCoreWorkerCount(true, 16), 2);
  assert.equal(computeMultiCoreWorkerCount(true, 2), 1);
  assert.equal(computeMultiCoreWorkerCount(false, 2), 1);
  assert.equal(computeMultiCoreWorkerCount(false, 4), 2);
  assert.equal(computeMultiCoreWorkerCount(false, 6), 3);
  assert.equal(computeMultiCoreWorkerCount(false, 32), 3);
});

test('isMultiCoreSupported checks required pthread exports and JSPI/SAB primitives', () => {
  const { emu } = createFakeMultiCoreEnv(2);
  const origSuspending = WebAssembly.Suspending;
  const origPromising = WebAssembly.promising;
  try {
    WebAssembly.Suspending = function Suspending() {};
    WebAssembly.promising = (fn) => fn;
    assert.equal(isMultiCoreSupported(emu), true);
    assert.equal(
      isMultiCoreSupported({ ...emu, _wasmnx_emu_spawn_core_worker: undefined }),
      false,
    );
  } finally {
    WebAssembly.Suspending = origSuspending;
    WebAssembly.promising = origPromising;
  }
});

test('MultiCoreSlotCoordinator boots 3 cores, routes RPCs/NROs, and halts cleanly on stop', async () => {
  const env = createFakeMultiCoreEnv(3);
  const events = [];

  const coordinator = await MultiCoreSlotCoordinator.create({
    emu: env.emu,
    ptMem: env.ptMem,
    workerCount: 3,
    trampModule: {},
    trampMeta: { next_free_slot: 2, present_hook_id: 42, entries: [] },
    nsoModules: [{}],
    dispatchManifest: [[]],
    entryModuleIndex: 0,
    totalSlots: 8,
    callbacks: {
      onSvcPostRpc(rpc, reply) {
        events.push(`svc:${rpc.coreId}:${rpc.ctxBig.toString(16)}:${rpc.hasBlob}`);
        reply();
      },
      onPresentOrReadbackRpc(rpc, reply) {
        events.push(`present:${rpc.coreId}:${rpc.isPresent}:${rpc.hasReadback}`);
        reply();
      },
      onMainExited(ev) {
        events.push(`exit:${ev.haltReason}:${ev.finalPc.toString(16)}`);
      },
      onWorkerTrap(ev) {
        events.push(`trap:${ev.coreId}:${ev.threadIdx}:${ev.error}`);
      },
    },
  });

  assert.equal(coordinator.workerCount, 3);
  const ctrl = env.getCtrl();
  assert.ok(ctrl);
  assert.equal(Atomics.load(ctrl, MULTICORE_CTRL_THREAD_OWNER_BASE + 0), -1);
  assert.equal(Atomics.load(ctrl, MULTICORE_CTRL_STOP), 0);

  // Start & pause/resume wake sequences
  coordinator.start(0x1000n);
  const seqBefore = Atomics.load(ctrl, MULTICORE_CTRL_WAKE_BASE + 1);
  coordinator.setPaused(true);
  assert.equal(Atomics.load(ctrl, MULTICORE_CTRL_PAUSED), 1);
  coordinator.setPaused(false);
  assert.equal(Atomics.load(ctrl, MULTICORE_CTRL_PAUSED), 0);
  assert.ok(Atomics.load(ctrl, MULTICORE_CTRL_WAKE_BASE + 1) > seqBefore);

  // Simulate worker -> host RPCs (blob svc-post, present, worker-trap)
  const port1 = env.workerPorts.get(1);
  const port0 = env.workerPorts.get(0);
  const replies = [];
  const origPort1OnMsg = port1.onmessage;
  port1.onmessage = (ev) => {
    if (ev.data?.type === 'rpc-done') {
      replies.push(ev.data.reqId);
      return;
    }
    origPort1OnMsg?.(ev);
  };
  port1.postMessage({
    type: 'rpc',
    op: 'svc-post',
    coreId: 1,
    reqId: 77,
    ctxBig: '4096',
    hasBlob: true,
    hasDynLoad: false,
    hasVideo: false,
    checkUnload: false,
  });
  port0.postMessage({
    type: 'present',
    coreId: 0,
    reqId: 88,
    hasReadback: false,
    isPresent: true,
  });

  // Dynamic NRO install + barrier-protected unload across all 3 cores
  await coordinator.installDynamicNro('0x10000000', [{}], [[{ slot: 10, exportName: 'f0' }]], 16);
  await coordinator.unloadDynamicNro('0x10000000', 10, 1);
  assert.equal(Atomics.load(ctrl, MULTICORE_CTRL_BARRIER), 0);

  await new Promise((r) => setTimeout(r, 15));
  assert.ok(events.includes('svc:1:1000:true'));
  assert.ok(events.includes('present:0:true:false'));
  assert.ok(replies.includes(77));

  // Stop coordinator and verify atomic HALT_REASON=1 on all guest threads + clean callback
  let allStopped = false;
  await new Promise((resolve) => {
    coordinator.stop(() => {
      allStopped = true;
      resolve();
    });
  });

  assert.equal(allStopped, true);
  // A core waiting in place compares this counter with the messages it handled, so none may go uncounted
  assert.ok(env.received[2] > 0);
  assert.equal(Atomics.load(ctrl, MULTICORE_CTRL_MESSAGE_BASE + 2), env.received[2]);
  assert.equal(Atomics.load(ctrl, MULTICORE_CTRL_STOP), 1);
  assert.equal(Atomics.load(env.ramI32, (0x1000 + CPU_CTX_OFFSETS.HALT_REASON) >>> 2), 1);
  assert.equal(Atomics.load(env.ramI32, (0x1400 + CPU_CTX_OFFSETS.HALT_REASON) >>> 2), 1);
  assert.equal(Atomics.load(env.ramI32, (0x1800 + CPU_CTX_OFFSETS.HALT_REASON) >>> 2), 1);
});
