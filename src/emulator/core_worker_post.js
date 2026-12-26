// WasmNX Multi-Core Emscripten PThread Core Worker runtime.
// Bundled into wasmnx_emulator.mjs via --post-js. Only activates inside Emscripten
// pthread workers spawned via wasmnx_emu_spawn_core_worker(core_id).

if (typeof ENVIRONMENT_IS_PTHREAD !== 'undefined' && ENVIRONMENT_IS_PTHREAD) {
  globalThis.__wasmnxCoreWorkerAttach = function attachWasmNxCoreWorker(mod, initMsg, coreId) {
    const port = initMsg.port;
    const workerCount = Math.max(1, initMsg.workerCount | 0);
    const ptMem = initMsg.ptMem;
    const trampMeta = initMsg.trampMeta;
    const ctrl = new Int32Array(initMsg.coreWakeSab);

    const CTRL_PAUSED = 4;
    const CTRL_STOP = 5;
    const CTRL_BARRIER = 6;
    const CTRL_ACTIVE_FIBERS_BASE = 8;
    const CTRL_BARRIER_ACK_BASE = 12;
    const CTRL_THREAD_OWNER_BASE = 16;
    const MAX_TRACKED_THREADS = 256;
    const CTRL_MESSAGE_BASE = CTRL_THREAD_OWNER_BASE + MAX_TRACKED_THREADS;
    const OFF_PC = 0x100;
    const OFF_HALT_REASON = 0x114;
    const OFF_EXECUTING = 0x384;
    const OFF_PAUSED = 0x388;

    // Attach shared PageTable view so Emscripten's js_write_pt_u64 mirrors PTE updates
    // atomically from this worker core too.
    mod._ptView = new BigUint64Array(ptMem.buffer);
    if (typeof mod._wasmnx_emu_set_worker_core_id === 'function') {
      mod._wasmnx_emu_set_worker_core_id(coreId >>> 0);
    }

    // Emscripten sets closure variable `wasmMemory` on cmd==1 without updating Module.wasmMemory.
    const ramMemory = mod.wasmMemory || wasmMemory;
    mod.wasmMemory = ramMemory;

    let cachedDv = new DataView(ramMemory.buffer);
    let cachedI32 = new Int32Array(ramMemory.buffer);
    const refreshViews = () => {
      if (cachedDv.buffer !== ramMemory.buffer) {
        cachedDv = new DataView(ramMemory.buffer);
        cachedI32 = new Int32Array(ramMemory.buffer);
      }
    };
    const readHaltReason = (ctxBig) => {
      refreshViews();
      return Atomics.load(cachedI32, (Number(ctxBig) + OFF_HALT_REASON) >>> 2);
    };
    const writeHaltReason = (ctxBig, value) => {
      refreshViews();
      Atomics.store(cachedI32, (Number(ctxBig) + OFF_HALT_REASON) >>> 2, value | 0);
    };
    const setExecuting = (ctxBig, value) => {
      refreshViews();
      Atomics.store(cachedI32, (Number(ctxBig) + OFF_EXECUTING) >>> 2, value);
    };
    // Set by svcSetThreadActivity, which waits until the thread's executing flag is clear.
    const isThreadPaused = (ctxBig) => {
      refreshViews();
      return Atomics.load(cachedI32, (Number(ctxBig) + OFF_PAUSED) >>> 2) !== 0;
    };
    const readPcBig = (ctxBig) => {
      refreshViews();
      return cachedDv.getBigUint64(Number(ctxBig) + OFF_PC, true);
    };
    const isStopped = () => stopRequested || Atomics.load(ctrl, CTRL_STOP) !== 0;
    const isPaused = () => Atomics.load(ctrl, CTRL_PAUSED) !== 0;
    const isBarrier = () => Atomics.load(ctrl, CTRL_BARRIER) !== 0;

    const wakeAllCores = () => {
      for (let c = 0; c < workerCount; c += 1) {
        Atomics.add(ctrl, c, 1);
        Atomics.notify(ctrl, c);
      }
    };

    const presentHookIds = new Set();
    if ((trampMeta.present_hook_id || 0) > 0) presentHookIds.add(trampMeta.present_hook_id);
    if ((trampMeta.egl_swap_hook_id || 0) > 0) presentHookIds.add(trampMeta.egl_swap_hook_id);
    if ((trampMeta.vk_present_hook_id || 0) > 0) presentHookIds.add(trampMeta.vk_present_hook_id);

    const wa = WebAssembly;
    const useJspi = typeof wa.Suspending === 'function' && typeof wa.promising === 'function';
    if (!useJspi) {
      port.postMessage({ type: 'init-error', coreId, error: 'Worker lacks WebAssembly JSPI support.' });
      return;
    }

    let stopRequested = false;
    let disposed = false;
    let started = false;
    let activeJspiTasks = 0;
    let inWasmCount = 0;
    let pumpScheduled = false;
    let waitingWake = false;
    let pollTimerId = 0;
    let disposeTimerId = 0;
    let sliceStartMs = performance.now();
    let sliceCheckCounter = 0;
    let nextRpcId = 1;

    // Refills for the counter of backward branches that recompiled code runs down between checks
    const CTX_YIELD_FUEL = 0x380;
    const MIN_YIELD_FUEL = 16;
    const MAX_YIELD_FUEL = 0x4000;
    const YIELD_CHECK_MS = 2;

    // Workers that run several guest cores keep the event loop free instead of waiting in place.
    const GUEST_CORES = 3;
    const canWaitInPlace = workerCount >= GUEST_CORES;
    const WAKE_SPINS = 500;
    const MAX_WAIT_IN_PLACE_MS = 8;
    const yieldFuel = new Map();
    let lastYieldCheckMs = 0;
    let lastYieldCheckCtx = null;

    const LOWEST_PRIORITY = 63;
    let seenWakeSeq = 0;
    let polledWakeSeq = 0;
    let receivedMessages = 0;
    const parkedResolvers = new Map();
    const ownedThreads = new Set();
    const threadIdxByCtx = new Map();
    const yieldWaiters = [];
    const runQueue = [];
    let resumeQueued = false;
    const pendingRpcs = new Map();
    // Presents the replay thread takes care of. The game may be one frame ahead of the page.
    let presentInFlight = false;
    let framesWithTime = 0;
    const keepsUp = () => framesWithTime >= 8;
    const presentWaiters = [];
    const dynamicInstances = new Map();
    let dispatchTable = null;
    let partLoader = null;
    let envImports = null;
    let promisingRun = null;

    // Local MessageChannel for zero-delay macrotask yielding between local fibers
    const macroChannel = new MessageChannel();
    let macroQueue = [];
    macroChannel.port1.onmessage = () => {
      const batch = macroQueue;
      macroQueue = [];
      sliceStartMs = performance.now();
      for (let i = 0; i < batch.length; i += 1) {
        batch[i]();
      }
    };
    const scheduleMacrotask = (fn) => {
      macroQueue.push(fn);
      if (macroQueue.length === 1) {
        macroChannel.port2.postMessage(null);
      }
    };

    const updateBarrierAck = () => {
      Atomics.store(ctrl, CTRL_ACTIVE_FIBERS_BASE + coreId, inWasmCount);
      if (isBarrier() && inWasmCount === 0) {
        Atomics.store(ctrl, CTRL_BARRIER_ACK_BASE + coreId, 1);
      } else if (!isBarrier()) {
        Atomics.store(ctrl, CTRL_BARRIER_ACK_BASE + coreId, 0);
      }
    };

    // Lets a suspended thread continue, or keeps it parked for as long as the guest has it paused.
    const resumeThread = (ctxBig) => {
      resumeQueued = false;
      if (isStopped()) {
        writeHaltReason(ctxBig, 1);
      } else {
        setExecuting(ctxBig, 1);
        if (isThreadPaused(ctxBig)) {
          setExecuting(ctxBig, 0);
          const parked = new Promise((resolve) => {
            parkedResolvers.set(findThreadIdx(ctxBig), resolve);
            schedulePump();
          }).then(() => resumeThread(ctxBig));
          runNext();
          return parked;
        }
      }
      inWasmCount += 1;
      updateBarrierAck();
      return undefined;
    };

    // Threads resume one at a time: each checks whether it is paused right before it runs, so none may
    // pass that check while another thread of this core still has to run.
    const runNext = () => {
      if (resumeQueued || inWasmCount > 0 || runQueue.length === 0 || isPaused() || isBarrier()) return;
      resumeQueued = true;
      sliceStartMs = performance.now();
      runQueue.shift().resolve();
    };

    const suspendWithPromise = (makePromise, ctxBig) => {
      setExecuting(ctxBig, 0);
      inWasmCount = Math.max(0, inWasmCount - 1);
      updateBarrierAck();
      const resumed = makePromise().then(() => resumeThread(ctxBig));
      runNext();
      return resumed;
    };

    const sendRpc = (payload, ctxBig) => {
      if (isStopped()) {
        return Promise.resolve();
      }
      const reqId = nextRpcId++;
      return new Promise((resolve) => {
        pendingRpcs.set(reqId, () => {
          if (isStopped()) {
            resolve();
            return;
          }
          runQueue.push({ tIdx: findThreadIdx(ctxBig), resolve });
          schedulePump();
          runNext();
        });
        port.postMessage({ ...payload, coreId, reqId });
      });
    };

    const yieldLocal = (ctxBig) => {
      return suspendWithPromise(
        () =>
          new Promise((resolve) => {
            if (isStopped()) {
              resolve();
              return;
            }
            yieldWaiters.push({ tIdx: findThreadIdx(ctxBig), resolve });
            if (isPaused() || isBarrier()) {
              armWakeWatcher();
            } else {
              schedulePump();
            }
          }),
        ctxBig,
      );
    };

    const threadPriority = (tIdx) => (tIdx >= 0 ? mod._wasmnx_emu_thread_priority(tIdx) : LOWEST_PRIORITY);

    // Horizon switches to a woken thread at once when it outranks the running one. Returns true when
    // a wake since the last check made such a thread runnable on this core.
    const shouldPreempt = (ctxBig) => {
      if (isThreadPaused(ctxBig)) return true;
      const seq = Atomics.load(ctrl, coreId);
      if (seq === seenWakeSeq) return false;
      seenWakeSeq = seq;
      if (parkedResolvers.size === 0) return false;
      const current = threadPriority(findThreadIdx(ctxBig));
      let polled = false;
      for (const tIdx of parkedResolvers.keys()) {
        if (threadPriority(tIdx) >= current) continue;
        if (!polled) {
          polled = true;
          mod._wasmnx_emu_poll_scheduler(0);
        }
        if (mod._wasmnx_emu_thread_state(tIdx) === 1) return true;
      }
      return false;
    };

    const shouldYieldSlice = () => {
      if (isPaused() || isBarrier()) return true;
      sliceCheckCounter = (sliceCheckCounter + 1) & 63;
      if (sliceCheckCounter !== 0) return false;
      return performance.now() - sliceStartMs >= 8;
    };

    // Aims the next yield check of a thread about YIELD_CHECK_MS ahead, whatever its loops cost.
    const refillYieldFuel = (ctxBig, now) => {
      let fuel = yieldFuel.get(ctxBig) ?? MAX_YIELD_FUEL;
      const since = lastYieldCheckCtx === ctxBig ? Math.max(lastYieldCheckMs, sliceStartMs) : sliceStartMs;
      const target = Math.round((fuel * YIELD_CHECK_MS) / Math.max(now - since, 0.01));
      fuel = Math.max(MIN_YIELD_FUEL, Math.min(MAX_YIELD_FUEL, fuel * 2, target));
      yieldFuel.set(ctxBig, fuel);
      lastYieldCheckCtx = ctxBig;
      lastYieldCheckMs = now;
      refreshViews();
      cachedI32[(Number(ctxBig) + CTX_YIELD_FUEL) / 4] = fuel;
    };

    const findThreadIdx = (ctxBig) => {
      const known = threadIdxByCtx.get(ctxBig);
      if (known !== undefined) return known;
      const count = mod._wasmnx_emu_thread_count();
      for (let i = 0; i < count; i += 1) {
        if (mod._wasmnx_emu_thread_ctx_ptr(i) === ctxBig) {
          return i;
        }
      }
      return -1;
    };

    const ownerCoreForThread = (tIdx) => {
      if (tIdx === 0) return 0;
      const existing = Atomics.load(ctrl, CTRL_THREAD_OWNER_BASE + tIdx);
      if (existing >= 0) return existing;
      return mod._wasmnx_emu_thread_host_core(tIdx) % workerCount;
    };

    const formatError = (err) => {
      if (err instanceof Error) return err.message || String(err);
      try {
        if (typeof err === 'object' && err !== null && typeof mod.getExceptionMessage === 'function') {
          const msg = mod.getExceptionMessage(err);
          if (Array.isArray(msg)) return msg.join(': ');
          if (typeof msg === 'string' && msg) return msg;
        }
      } catch {}
      return String(err);
    };

    const finalizeDisposal = () => {
      if (disposed) return;
      disposed = true;
      if (pollTimerId) {
        clearTimeout(pollTimerId);
        pollTimerId = 0;
      }
      if (disposeTimerId) {
        clearTimeout(disposeTimerId);
        disposeTimerId = 0;
      }
      if (dispatchTable) {
        for (let i = 0; i < dispatchTable.length; i += 1) {
          if (dispatchTable.get(i) !== null) {
            dispatchTable.set(i, null);
          }
        }
        dispatchTable = null;
      }
      dynamicInstances.clear();
      envImports = null;
      promisingRun = null;
      mod._ptView = undefined;
      macroQueue = [];
      macroChannel.port1.onmessage = null;
      macroChannel.port1.close();
      macroChannel.port2.close();
      Atomics.store(ctrl, CTRL_ACTIVE_FIBERS_BASE + coreId, 0);
      Atomics.store(ctrl, CTRL_BARRIER_ACK_BASE + coreId, 1);
      try {
        port.postMessage({ type: 'stopped', coreId });
        port.close();
      } catch {}
    };

    const wakeEverythingForStop = () => {
      stopRequested = true;
      const count = mod._wasmnx_emu_thread_count();
      for (let i = 0; i < count; i += 1) {
        if (ownedThreads.has(i) || Atomics.load(ctrl, CTRL_THREAD_OWNER_BASE + i) === coreId) {
          const tCtx = mod._wasmnx_emu_thread_ctx_ptr(i);
          if (tCtx) writeHaltReason(tCtx, 1);
        }
      }
      for (const [tIdx, resolve] of parkedResolvers) {
        const tCtx = mod._wasmnx_emu_thread_ctx_ptr(tIdx);
        if (tCtx) writeHaltReason(tCtx, 1);
        resolve();
      }
      parkedResolvers.clear();
      const yw = yieldWaiters.splice(0, yieldWaiters.length);
      for (let i = 0; i < yw.length; i += 1) yw[i].resolve();
      const queued = runQueue.splice(0, runQueue.length);
      for (let i = 0; i < queued.length; i += 1) queued[i].resolve();
      for (const [, resolve] of pendingRpcs) {
        resolve();
      }
      pendingRpcs.clear();
      if (activeJspiTasks === 0) {
        finalizeDisposal();
      } else if (!disposeTimerId) {
        disposeTimerId = setTimeout(() => {
          disposeTimerId = 0;
          finalizeDisposal();
        }, 200);
      }
    };

    const launchFiber = (tIdx, ctxBig, isMain) => {
      if (!promisingRun || isStopped()) return;
      setExecuting(ctxBig, 1);
      if (isThreadPaused(ctxBig)) {
        setExecuting(ctxBig, 0);
        return;
      }
      ownedThreads.add(tIdx);
      threadIdxByCtx.set(ctxBig, tIdx);
      activeJspiTasks += 1;
      inWasmCount += 1;
      updateBarrierAck();

      void promisingRun(ctxBig)
        .then(() => {
          if (isMain) {
            const hr = readHaltReason(ctxBig);
            const finalPc = readPcBig(ctxBig);
            port.postMessage({
              type: 'main-exited',
              coreId,
              haltReason: hr,
              finalPc: finalPc.toString(),
              wasStopped: isStopped(),
            });
          }
        })
        .catch((err) => {
          if (isStopped()) return;
          const msg = formatError(err);
          let rawDetail = '';
          try {
            if (typeof mod._wasmnx_emu_last_error === 'function' && typeof mod.UTF8ToString === 'function') {
              rawDetail = mod.UTF8ToString(Number(mod._wasmnx_emu_last_error()));
            }
          } catch {}
          const fullMsg =
            rawDetail && rawDetail !== 'not initialized' && !msg.includes(rawDetail)
              ? `${msg} (${rawDetail})`
              : msg;
          if (isMain) {
            port.postMessage({
              type: 'main-exited',
              coreId,
              haltReason: 2,
              finalPc: readPcBig(ctxBig).toString(),
              error: fullMsg,
              wasStopped: false,
            });
          } else {
            port.postMessage({
              type: 'worker-trap',
              coreId,
              threadIdx: tIdx,
              ctxBig: ctxBig.toString(),
              error: fullMsg,
            });
          }
        })
        .finally(() => {
          if (!disposed) setExecuting(ctxBig, 0);
          inWasmCount = Math.max(0, inWasmCount - 1);
          activeJspiTasks = Math.max(0, activeJspiTasks - 1);
          updateBarrierAck();
          if (isStopped() && activeJspiTasks === 0) {
            finalizeDisposal();
          } else if (!isStopped()) {
            runNext();
            schedulePump();
          }
        });
    };

    const armWakeWatcher = () => {
      if (waitingWake || disposed || isStopped()) return;
      // Compared with the last poll, so a wake that arrived since then is not slept through.
      const curSeq = started && !isPaused() && !isBarrier() ? polledWakeSeq : Atomics.load(ctrl, coreId);
      if (typeof Atomics.waitAsync === 'function') {
        const res = Atomics.waitAsync(ctrl, coreId, curSeq);
        if (!res.async) {
          schedulePump();
          return;
        }
        waitingWake = true;
        void res.value.then(() => {
          waitingWake = false;
          if (isStopped()) {
            wakeEverythingForStop();
            return;
          }
          schedulePump();
        });
      } else {
        waitingWake = true;
        setTimeout(() => {
          waitingWake = false;
          if (isStopped()) {
            wakeEverythingForStop();
            return;
          }
          schedulePump();
        }, 2);
      }
    };

    const canLaunchThread = () => {
      const count = Math.min(MAX_TRACKED_THREADS, mod._wasmnx_emu_thread_count());
      for (let i = 0; i < count; i += 1) {
        if (Atomics.load(ctrl, CTRL_THREAD_OWNER_BASE + i) !== -1) continue;
        if (mod._wasmnx_emu_thread_state(i) === 1 && ownerCoreForThread(i) === coreId) return true;
      }
      return false;
    };

    // Whether this core has to leave the current thread for something else.
    const hasOtherWork = () => {
      if (isStopped() || isPaused() || isBarrier()) return true;
      if (runQueue.length > 0 || yieldWaiters.length > 0) return true;
      if (Atomics.load(ctrl, CTRL_MESSAGE_BASE + coreId) !== receivedMessages) return true;
      for (const tIdx of parkedResolvers.keys()) {
        if (mod._wasmnx_emu_thread_state(tIdx) === 1) return true;
      }
      return canLaunchThread();
    };

    // Blocks the core until the wake sequence moves on from `seq`. Most waits end within a few
    // microseconds, sooner than the system can put the core to sleep and wake it again.
    const sleepUntilWake = (seq, maxMs) => {
      for (let i = 0; i < WAKE_SPINS; i += 1) {
        if (Atomics.load(ctrl, coreId) !== seq) return;
      }
      const deadlineMs = mod._wasmnx_emu_next_deadline_ms();
      Atomics.wait(ctrl, coreId, seq, deadlineMs >= 0 ? Math.min(deadlineMs, maxMs) : maxMs);
    };

    // Waits for a parked thread without suspending it, which costs a trip through the event loop on
    // both ends. Returns false when the core has something else to do, so the thread must suspend.
    const waitInPlace = (ctxBig, tIdx) => {
      if (!canWaitInPlace || tIdx < 0 || hasOtherWork()) return false;
      setExecuting(ctxBig, 0);
      inWasmCount = Math.max(0, inWasmCount - 1);
      updateBarrierAck();
      const giveUpAt = performance.now() + MAX_WAIT_IN_PLACE_MS;
      let woken = false;
      for (;;) {
        const seq = Atomics.load(ctrl, coreId);
        woken = mod._wasmnx_emu_thread_state(tIdx) === 1;
        if (woken) break;
        mod._wasmnx_emu_poll_scheduler(0);
        woken = mod._wasmnx_emu_thread_state(tIdx) === 1;
        if (woken || hasOtherWork()) break;
        const remainingMs = giveUpAt - performance.now();
        if (remainingMs <= 0) break;
        sleepUntilWake(seq, remainingMs);
      }
      setExecuting(ctxBig, 1);
      inWasmCount += 1;
      updateBarrierAck();
      if (!woken || isThreadPaused(ctxBig)) return false;
      writeHaltReason(ctxBig, 0);
      sliceStartMs = performance.now();
      return true;
    };

    const schedulePump = () => {
      if (pumpScheduled || disposed) return;
      if (isStopped()) {
        wakeEverythingForStop();
        return;
      }
      pumpScheduled = true;
      scheduleMacrotask(pumpScheduler);
    };

    const pumpScheduler = () => {
      pumpScheduled = false;
      if (disposed) return;
      if (isStopped()) {
        wakeEverythingForStop();
        return;
      }
      if (!started) {
        armWakeWatcher();
        return;
      }
      if (isPaused() || isBarrier()) {
        updateBarrierAck();
        armWakeWatcher();
        return;
      }

      const count = Math.min(MAX_TRACKED_THREADS, mod._wasmnx_emu_thread_count());
      for (let i = 0; i < count; i += 1) {
        if (ownedThreads.has(i)) continue;
        if (mod._wasmnx_emu_thread_state(i) !== 1) continue;
        if (ownerCoreForThread(i) !== coreId) continue;
        // Atomically claim ownership so a thread can never be double-started across cores
        const prev = Atomics.compareExchange(ctrl, CTRL_THREAD_OWNER_BASE + i, -1, coreId);
        if (prev !== -1 && prev !== coreId) continue;
        const tCtx = mod._wasmnx_emu_thread_ctx_ptr(i);
        if (tCtx) {
          launchFiber(i, tCtx, i === 0);
        }
      }

      polledWakeSeq = Atomics.load(ctrl, coreId);
      seenWakeSeq = polledWakeSeq;
      mod._wasmnx_emu_poll_scheduler(0);
      // Woken threads first, then those that yielded, each in guest priority order.
      const queuedBefore = runQueue.length;
      for (const [tIdx, resolve] of parkedResolvers) {
        if (mod._wasmnx_emu_thread_state(tIdx) === 1) {
          parkedResolvers.delete(tIdx);
          const tCtx = mod._wasmnx_emu_thread_ctx_ptr(tIdx);
          if (tCtx) writeHaltReason(tCtx, 0);
          runQueue.push({ tIdx, resolve });
        }
      }
      if (yieldWaiters.length > 0) runQueue.push(...yieldWaiters.splice(0, yieldWaiters.length));
      const wokeAny = runQueue.length > 0;
      if (runQueue.length > 1 && runQueue.length !== queuedBefore) {
        for (const entry of runQueue) entry.priority = threadPriority(entry.tIdx);
        runQueue.sort((a, b) => a.priority - b.priority);
      }
      if (wokeAny) sliceStartMs = performance.now();
      runNext();

      // If this core still has parked threads with finite timeouts (e.g. svcSleepThread(1ms)),
      // schedule a short 2 ms timer so sub-frame timers don't wait 16.6 ms for VSync.
      if (!wokeAny && parkedResolvers.size > 0 && inWasmCount === 0 && !pollTimerId) {
        pollTimerId = setTimeout(() => {
          pollTimerId = 0;
          if (!disposed && !isStopped() && !isPaused() && !isBarrier()) {
            mod._wasmnx_emu_poll_scheduler(0);
            schedulePump();
          }
        }, 2);
      }

      armWakeWatcher();
    };

    const maybePark = (ctxBig) => {
      if (isStopped()) {
        writeHaltReason(ctxBig, 1);
        return undefined;
      }
      if (readHaltReason(ctxBig) === 3) {
        const tIdx = findThreadIdx(ctxBig);
        if (waitInPlace(ctxBig, tIdx)) return undefined;
        return suspendWithPromise(
          () =>
            new Promise((resolve) => {
              if (tIdx < 0) {
                resolve();
                return;
              }
              parkedResolvers.set(tIdx, resolve);
              schedulePump();
            }),
          ctxBig,
        );
      }
      if (shouldYieldSlice() || shouldPreempt(ctxBig)) {
        return yieldLocal(ctxBig);
      }
      return undefined;
    };

    const sendQueuedPresent = (frame) => {
      const reqId = nextRpcId++;
      presentInFlight = true;
      pendingRpcs.set(reqId, () => {
        presentInFlight = false;
        if (isStopped()) {
          for (const waiter of presentWaiters.splice(0)) waiter.resolve();
          return;
        }
        if (presentWaiters[0]?.sent) resumePresenter(presentWaiters.shift());
        const next = presentWaiters[0];
        if (!next) return;
        sendQueuedPresent(next.frame);
        next.sent = true;
        if (!keepsUp()) resumePresenter(presentWaiters.shift());
      });
      port.postMessage({ type: 'present', coreId, reqId, frame });
    };

    const resumePresenter = ({ tIdx, resolve }) => {
      runQueue.push({ tIdx, resolve });
      schedulePump();
      runNext();
    };

    // Returns a promise when the game has to wait. A game that keeps up waits for its own frame,
    // which has less input lag. A slower one goes on with the next frame right away.
    const queuePresent = (ctxBig, frame) => {
      const sent = !presentInFlight;
      if (sent) sendQueuedPresent(frame);
      if (sent && !keepsUp()) return undefined;
      return suspendWithPromise(
        () => new Promise((resolve) => {
          presentWaiters.push({ tIdx: findThreadIdx(ctxBig), frame, sent, resolve });
        }),
        ctxBig,
      );
    };

    // Waits for a present or readback after a hook, or lets another thread run when it is time.
    const afterHook = (ctxBig, hookId) => {
      if (isStopped()) {
        writeHaltReason(ctxBig, 1);
        return undefined;
      }
      const hasReadback =
        typeof mod._wasmnx_emu_gpu_readback_count === 'function' &&
        mod._wasmnx_emu_gpu_readback_count() > 0;
      const isPresent = presentHookIds.has(hookId);
      const frame = isPresent ? mod._wasmnx_emu_queued_presents() : 0;
      if (frame !== 0 && !hasReadback) {
        const waiting = queuePresent(ctxBig, frame);
        if (waiting) return waiting;
      } else if (hasReadback || isPresent) {
        return suspendWithPromise(
          () =>
            sendRpc({
              type: isPresent ? 'present' : 'rpc',
              op: hasReadback ? 'gpu-readback' : 'present',
              hasReadback,
              isPresent,
              frame,
            }, ctxBig),
          ctxBig,
        ).then(() => {
          if (isStopped()) {
            writeHaltReason(ctxBig, 1);
            return undefined;
          }
          if (shouldYieldSlice()) {
            return yieldLocal(ctxBig);
          }
          return undefined;
        });
      }
      const sliceOver = performance.now() - sliceStartMs >= 8;
      if (sliceOver || isPaused() || isBarrier() || shouldPreempt(ctxBig)) {
        return yieldLocal(ctxBig);
      }
      return undefined;
    };

    // Build direct WASM-to-WASM envImports + JSPI Suspending wrappers for svc & interpose
    const Suspending = wa.Suspending;
    dispatchTable = new WebAssembly.Table({ initial: initMsg.totalSlots, element: 'anyfunc' });

    envImports = {
      ram: ramMemory,
      pt: ptMem,
      dispatch: dispatchTable,
      svc: new Suspending((ctxBig, imm) => {
        mod._wasmnx_host_svc(ctxBig, imm);
        if (
          imm === 0x09 ||
          imm === 0x0a ||
          imm === 0x11 ||
          imm === 0x19 ||
          imm === 0x1b ||
          imm === 0x1c ||
          imm === 0x1d ||
          imm === 0x32 ||
          imm === 0x35
        ) {
          wakeAllCores();
          schedulePump();
        }
        if (isStopped()) {
          writeHaltReason(ctxBig, 1);
          return undefined;
        }

        if (imm === 0x21 || imm === 0x22) {
          const hasDynUnload =
            typeof mod._wasmnx_emu_pending_unloaded_module_count === 'function' &&
            mod._wasmnx_emu_pending_unloaded_module_count() > 0;
          const hasDynLoad =
            typeof mod._wasmnx_emu_pending_dynamic_module_count === 'function' &&
            mod._wasmnx_emu_pending_dynamic_module_count() > 0;
          const hasBlob =
            typeof mod._wasmnx_emu_blob_pending_ctx === 'function'
              ? mod._wasmnx_emu_blob_pending_ctx(ctxBig) !== 0
              : typeof mod._wasmnx_emu_blob_pending === 'function' &&
                mod._wasmnx_emu_blob_pending() !== 0;
          const hasVideo =
            typeof mod._wasmnx_emu_video_pending_count === 'function' &&
            mod._wasmnx_emu_video_pending_count() > 0;

          if (hasDynUnload || hasDynLoad || hasBlob || hasVideo) {
            return suspendWithPromise(
              () =>
                sendRpc({
                  type: 'rpc',
                  op: 'svc-post',
                  ctxBig: ctxBig.toString(),
                  hasDynLoad,
                  hasBlob,
                  hasVideo,
                  checkUnload: hasDynUnload,
                }, ctxBig),
              ctxBig,
            ).then(() => maybePark(ctxBig));
          }
        }

        return maybePark(ctxBig);
      }),
      resolve_pc: mod._wasmnx_host_resolve_pc,
      interpose: new Suspending((ctxBig, hookId) => {
        if (hookId === 0xffff) {
          if (isStopped()) {
            writeHaltReason(ctxBig, 1);
            return undefined;
          }
          const now = performance.now();
          refillYieldFuel(ctxBig, now);
          if (isPaused() || isBarrier() || now - sliceStartMs >= 8 || shouldPreempt(ctxBig)) {
            return yieldLocal(ctxBig);
          }
          return undefined;
        }
        mod._wasmnx_host_interpose(ctxBig, hookId);
        return afterHook(ctxBig, hookId);
      }),
      interpose_direct: mod._wasmnx_host_interpose_direct,
      interpose_after: new Suspending((ctxBig, hookId) => afterHook(ctxBig, hookId)),
      mem_read_slow: mod._wasmnx_host_mem_read_slow,
      mem_write_slow: mod._wasmnx_host_mem_write_slow,
      mem_read_128: mod._wasmnx_host_mem_read_128,
      mem_write_128: mod._wasmnx_host_mem_write_128,
      excl_read: mod._wasmnx_host_excl_read,
      excl_write: mod._wasmnx_host_excl_write,
      excl_read_128: mod._wasmnx_host_excl_read_128,
      excl_write_128: mod._wasmnx_host_excl_write_128,
      excl_clear: mod._wasmnx_host_excl_clear,
      get_cntpct: mod._wasmnx_host_get_cntpct,
      data_cache_op: mod._wasmnx_host_data_cache_op,
      exception: mod._wasmnx_host_exception_raised,
      fallback_block: mod._wasmnx_host_fallback_block,
      fp_helper: mod._wasmnx_host_fp_helper,
      vec_helper: mod._wasmnx_host_vec_helper,
    };

    // MessagePort command handler (Main Thread -> Core Worker)
    port.onmessage = async (ev) => {
      receivedMessages = (receivedMessages + 1) | 0;
      const m = ev.data;
      if (!m || typeof m !== 'object') return;
      switch (m.type) {
        case 'start': {
          started = true;
          if (coreId === 0 && m.mainCtxPtr) {
            const mainCtx = BigInt(m.mainCtxPtr);
            Atomics.store(ctrl, CTRL_THREAD_OWNER_BASE + 0, 0);
            launchFiber(0, mainCtx, true);
          }
          schedulePump();
          break;
        }
        case 'rpc-done': {
          if (m.frameHadTime !== undefined) framesWithTime = m.frameHadTime ? framesWithTime + 1 : 0;
          const resolve = pendingRpcs.get(m.reqId);
          if (resolve) {
            pendingRpcs.delete(m.reqId);
            resolve();
          }
          break;
        }
        case 'wake': {
          schedulePump();
          break;
        }
        case 'install-nro': {
          try {
            if (dispatchTable && m.newTotalSlots > dispatchTable.length) {
              dispatchTable.grow(m.newTotalSlots - dispatchTable.length + 256);
            }
            const insts = [];
            for (let i = 0; i < m.modules.length; i += 1) {
              const inst = await WebAssembly.instantiate(m.modules[i], { env: envImports });
              insts.push(inst);
              const entries = m.manifest[i];
              for (let j = 0; j < entries.length; j += 1) {
                const entry = entries[j];
                const fn = inst.exports[entry.exportName];
                if (typeof fn === 'function' && dispatchTable) {
                  dispatchTable.set(entry.slot, fn);
                }
              }
            }
            dynamicInstances.set(m.baseVaKey, insts);
            port.postMessage({ type: 'rpc-done', coreId, reqId: m.reqId, ok: true });
          } catch (err) {
            port.postMessage({ type: 'rpc-done', coreId, reqId: m.reqId, ok: false, error: formatError(err) });
          }
          break;
        }
        case 'code-part': {
          partLoader?.addShared(m.moduleIndex, m.part, m.module);
          break;
        }
        case 'code-main': {
          try {
            // The module puts its functions into the table by itself
            await WebAssembly.instantiate(m.module, { env: envImports });
            partLoader?.dropParts(m.moduleIndex);
            port.postMessage({ type: 'rpc-done', coreId, reqId: m.reqId, ok: true });
          } catch (err) {
            port.postMessage({ type: 'rpc-done', coreId, reqId: m.reqId, ok: false, error: formatError(err) });
          }
          break;
        }
        case 'unload-nro': {
          if (dispatchTable) {
            const end = Math.min(dispatchTable.length, m.slotStart + m.slotCount);
            for (let s = m.slotStart; s < end; s += 1) {
              dispatchTable.set(s, null);
            }
          }
          dynamicInstances.delete(m.baseVaKey);
          port.postMessage({ type: 'rpc-done', coreId, reqId: m.reqId, ok: true });
          break;
        }
        case 'stop': {
          wakeEverythingForStop();
          break;
        }
      }
    };

    // Instantiate trampolines + guest NSO shards locally from pre-compiled WebAssembly.Module objects
    (async () => {
      try {
        const trampInst = await WebAssembly.instantiate(initMsg.trampModule, { env: envImports });
        for (let i = 0; i < trampMeta.entries.length; i += 1) {
          const entry = trampMeta.entries[i];
          const fn = trampInst.exports[entry.export];
          if (typeof fn === 'function') {
            dispatchTable.set(entry.slot, fn);
          }
        }

        if (initMsg.code) {
          await import(initMsg.code.loaderUrl);
          partLoader = globalThis.__wasmnxCreatePartLoader({
            code: initMsg.code,
            table: dispatchTable,
            env: envImports,
            share: (moduleIndex, part, module, byteLength) =>
              port.postMessage({ type: 'code-part', moduleIndex, part, module, byteLength }),
          });
        }

        let entryInst = null;
        for (let i = 0; i < initMsg.nsoModules.length; i += 1) {
          const inst = await WebAssembly.instantiate(initMsg.nsoModules[i], { env: envImports });
          if (initMsg.entryModuleIndex === i && !entryInst) {
            entryInst = inst;
          }
          const manifest = initMsg.dispatchManifest[i];
          if (manifest) {
            for (let j = 0; j < manifest.length; j += 1) {
              const entry = manifest[j];
              const fn = inst.exports[entry.exportName];
              if (typeof fn === 'function') {
                dispatchTable.set(entry.slot, fn);
              }
            }
          }
        }
        // Release strong references to incoming compiled modules once instantiated
        initMsg.trampModule = null;
        initMsg.nsoModules = null;
        initMsg.dispatchManifest = null;

        if (!entryInst || typeof entryInst.exports.run !== 'function') {
          throw new Error('Recompiled entry WASM module does not export run(ctx).');
        }
        promisingRun = wa.promising(entryInst.exports.run);
        armWakeWatcher();
        port.postMessage({ type: 'ready', coreId });
      } catch (err) {
        port.postMessage({ type: 'init-error', coreId, error: formatError(err) });
      }
    })();
  };
}
