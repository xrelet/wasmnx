// Main-thread coordinator for WasmNX multi-core Emscripten PThread CPU workers.
// Each worker runs an Emscripten pthread instance sharing linear memory ("ram")
// and PageTable memory ("pt"), executing guest fibers with M:N JSPI scheduling.

import type { CoreCode } from './core_part_loader';

// Exact mirror of CpuContext::halt_reason offset in src/common/abi.hpp (verified in tests)
const CPU_CTX_HALT_REASON_OFFSET = 0x114;

export const MULTICORE_CTRL_WAKE_BASE = 0; // 0..3: per-core Atomics wake sequence
export const MULTICORE_CTRL_PAUSED = 4; // 0 = running, 1 = paused/suspended
export const MULTICORE_CTRL_STOP = 5; // 0 = running, 1 = stopping
export const MULTICORE_CTRL_BARRIER = 6; // 0 = normal, 1 = pause for NRO unload
export const MULTICORE_CTRL_VSYNC_SEQ = 7;
export const MULTICORE_CTRL_ACTIVE_FIBERS_BASE = 8; // 8..11: active in-WASM fiber counts
export const MULTICORE_CTRL_BARRIER_ACK_BASE = 12; // 12..15: barrier ack flags
export const MULTICORE_CTRL_THREAD_OWNER_BASE = 16; // 16..271: thread -> owner coreId (-1 = unclaimed)
export const MULTICORE_MAX_TRACKED_THREADS = 256;
// 272..275: messages sent to each core, so one that sleeps inside a guest call notices them
export const MULTICORE_CTRL_MESSAGE_BASE = MULTICORE_CTRL_THREAD_OWNER_BASE + MULTICORE_MAX_TRACKED_THREADS;
export const MULTICORE_CTRL_INT32_COUNT = MULTICORE_CTRL_MESSAGE_BASE + 4;
export const MULTICORE_MAX_CORES = 3;

export interface CoreDispatchManifestEntry {
  slot: number;
  exportName: string;
}

export interface CoreTrampolineMeta {
  next_free_slot: number;
  present_hook_id?: number;
  egl_swap_hook_id?: number;
  vk_present_hook_id?: number;
  entries: Array<{ slot: number; export: string }>;
}

export interface MultiCoreEmuHandle {
  wasmMemory: WebAssembly.Memory;
  PThread?: {
    pthreads?: Record<number, Worker>;
    terminateRuntime?: () => void;
    terminateAllThreads?: () => void;
  };
  _wasmnx_emu_thread_count(): number;
  _wasmnx_emu_thread_ctx_ptr(idx: number): bigint;
  _wasmnx_emu_spawn_core_worker?(coreId: number): bigint;
  _wasmnx_emu_start_replay_thread?(): void;
  _wasmnx_emu_is_core_worker_ready?(coreId: number): number;
}

export interface MultiCoreSvcPostRpc {
  coreId: number;
  reqId: number;
  ctxBig: bigint;
  hasDynLoad: boolean;
  hasBlob: boolean;
  hasVideo: boolean;
  checkUnload: boolean;
}

export interface MultiCorePresentRpc {
  coreId: number;
  reqId: number;
  hasReadback: boolean;
  isPresent: boolean;
  /** Number of the presented frame when a replay thread puts it into the command stream, else 0. */
  frame: number;
}

export interface MultiCoreMainExitedEvent {
  haltReason: number;
  finalPc: bigint;
  error?: string;
  wasStopped: boolean;
}

export interface MultiCoreWorkerTrapEvent {
  coreId: number;
  threadIdx: number;
  ctxBig: bigint;
  error: string;
}

export interface MultiCoreCallbacks {
  onSvcPostRpc: (rpc: MultiCoreSvcPostRpc, reply: () => void) => void;
  /** `frameHadTime` tells the core that the page held the frame back for its display time. */
  onPresentOrReadbackRpc: (rpc: MultiCorePresentRpc, reply: (frameHadTime?: boolean) => void) => void;
  onMainExited: (ev: MultiCoreMainExitedEvent) => void;
  onWorkerTrap: (ev: MultiCoreWorkerTrapEvent) => void;
  /** A core has loaded another part of the game's code from storage. */
  onCodePart: (moduleIndex: number, byteLength: number) => void;
}

export interface MultiCoreCreateOptions {
  emu: MultiCoreEmuHandle;
  ptMem: WebAssembly.Memory;
  workerCount: number;
  trampModule: WebAssembly.Module;
  trampMeta: CoreTrampolineMeta;
  nsoModules: WebAssembly.Module[];
  dispatchManifest: CoreDispatchManifestEntry[][];
  entryModuleIndex: number;
  totalSlots: number;
  /** Code that the cores load from storage when it is first called. */
  code: CoreCode | null;
  callbacks: MultiCoreCallbacks;
}

const LOW_END_MAX_CORES = 2;

export function hostThreadCount(): number {
  return globalThis.navigator?.hardwareConcurrency || 4;
}

export function computeMultiCoreWorkerCount(lowEndMode: boolean, hostThreads = hostThreadCount()): number {
  // Leave room for the page itself and the GPU process.
  const available = Math.max(1, hostThreads - 2);
  return Math.min(available, lowEndMode ? LOW_END_MAX_CORES : MULTICORE_MAX_CORES);
}

export function isMultiCoreSupported(emu: MultiCoreEmuHandle): boolean {
  if (typeof SharedArrayBuffer === 'undefined' || typeof Atomics === 'undefined') {
    return false;
  }
  if (typeof MessageChannel === 'undefined') {
    return false;
  }
  const wa = WebAssembly as unknown as { Suspending?: unknown; promising?: unknown };
  if (typeof wa.Suspending !== 'function' || typeof wa.promising !== 'function') {
    return false;
  }
  return (
    typeof emu._wasmnx_emu_spawn_core_worker === 'function' &&
    typeof emu._wasmnx_emu_is_core_worker_ready === 'function' &&
    typeof emu.PThread?.pthreads === 'object' &&
    emu.PThread.pthreads !== null
  );
}

interface CoreChannelState {
  coreId: number;
  port: MessagePort;
  stopped: boolean;
}

export class MultiCoreSlotCoordinator {
  #emu: MultiCoreEmuHandle;
  #workerCount: number;
  #ctrl: Int32Array;
  #cores: CoreChannelState[];
  #callbacks: MultiCoreCallbacks;
  #pendingCoreReplies = new Map<number, { resolve: () => void; reject: (err: Error) => void }>();
  #nextHostReqId = 1;
  #stopping = false;
  #disposed = false;
  #onAllStopped: (() => void) | null = null;
  #stopTimer = 0;

  private constructor(
    emu: MultiCoreEmuHandle,
    workerCount: number,
    ctrl: Int32Array,
    cores: CoreChannelState[],
    callbacks: MultiCoreCallbacks,
  ) {
    this.#emu = emu;
    this.#workerCount = workerCount;
    this.#ctrl = ctrl;
    this.#cores = cores;
    this.#callbacks = callbacks;

    for (const core of this.#cores) {
      core.port.onmessage = (ev: MessageEvent) => this.#handleWorkerMessage(core, ev.data);
    }
  }

  get workerCount(): number {
    return this.#workerCount;
  }

  static async create(opts: MultiCoreCreateOptions): Promise<MultiCoreSlotCoordinator> {
    const { emu, ptMem, trampModule, trampMeta, nsoModules, dispatchManifest, entryModuleIndex, totalSlots, code } =
      opts;
    const workerCount = Math.min(MULTICORE_MAX_CORES, Math.max(1, opts.workerCount | 0));
    const ctrlSab = new SharedArrayBuffer(MULTICORE_CTRL_INT32_COUNT * 4);
    const ctrl = new Int32Array(ctrlSab);
    ctrl.fill(-1, MULTICORE_CTRL_THREAD_OWNER_BASE, MULTICORE_CTRL_MESSAGE_BASE);

    const cores: CoreChannelState[] = [];
    const readyPromises: Array<Promise<void>> = [];

    try {
      for (let coreId = 0; coreId < workerCount; coreId += 1) {
        const pthreadPtr = Number(emu._wasmnx_emu_spawn_core_worker!(coreId));
        if (!pthreadPtr) {
          throw new Error(`Failed to spawn Emscripten pthread for core ${coreId}.`);
        }

        // Wait briefly for CoreWorkerThreadEntry to install the attach message hook on this pthread
        const deadline = performance.now() + 5000;
        while (emu._wasmnx_emu_is_core_worker_ready!(coreId) === 0) {
          if (performance.now() >= deadline) {
            throw new Error(`Timed out waiting for core ${coreId} pthread bootstrap.`);
          }
          await new Promise((r) => setTimeout(r, 1));
        }

        const worker = emu.PThread?.pthreads?.[pthreadPtr];
        if (!worker) {
          throw new Error(`Missing Emscripten pthread worker handle for core ${coreId}.`);
        }

        const channel = new MessageChannel();
        const state: CoreChannelState = { coreId, port: channel.port1, stopped: false };
        cores.push(state);

        readyPromises.push(
          new Promise<void>((resolve, reject) => {
            const timeoutId = setTimeout(() => {
              reject(new Error(`Timed out waiting for core ${coreId} WASM instantiation.`));
            }, 30000);
            channel.port1.onmessage = (ev: MessageEvent) => {
              const data = ev.data as { type?: string; error?: string } | null;
              if (!data) return;
              if (data.type === 'ready') {
                clearTimeout(timeoutId);
                resolve();
              } else if (data.type === 'init-error') {
                clearTimeout(timeoutId);
                reject(new Error(data.error || `Core ${coreId} initialization failed.`));
              }
            };
          }),
        );

        worker.postMessage(
          {
            cmd: 'wasmnx-core-attach',
            coreId,
            workerCount,
            port: channel.port2,
            ptMem,
            trampModule,
            trampMeta,
            nsoModules,
            dispatchManifest,
            entryModuleIndex,
            totalSlots,
            code,
            coreWakeSab: ctrlSab,
          },
          [channel.port2],
        );
      }

      await Promise.all(readyPromises);
      return new MultiCoreSlotCoordinator(emu, workerCount, ctrl, cores, opts.callbacks);
    } catch (err) {
      Atomics.store(ctrl, MULTICORE_CTRL_STOP, 1);
      for (const core of cores) {
        try {
          core.port.postMessage({ type: 'stop' });
          core.port.close();
        } catch {
          // Ignore partial startup cleanup errors.
        }
      }
      throw err;
    }
  }

  start(mainCtxPtr: bigint): void {
    if (this.#stopping || this.#disposed) return;
    // With fewer cores the thread would only take time away from the game.
    if (this.#workerCount >= MULTICORE_MAX_CORES) this.#emu._wasmnx_emu_start_replay_thread?.();
    const mainCtxStr = mainCtxPtr.toString();
    for (const core of this.#cores) {
      this.#post(
        core,
        core.coreId === 0 ? { type: 'start', mainCtxPtr: mainCtxStr } : { type: 'start' },
      );
    }
    this.wakeAllCores();
  }

  setPaused(paused: boolean): void {
    if (this.#disposed) return;
    Atomics.store(this.#ctrl, MULTICORE_CTRL_PAUSED, paused ? 1 : 0);
    if (!paused) {
      this.wakeAllCores();
    }
  }

  wakeAllCores(): void {
    if (this.#disposed) return;
    for (let c = 0; c < this.#workerCount; c += 1) {
      Atomics.add(this.#ctrl, MULTICORE_CTRL_WAKE_BASE + c, 1);
      Atomics.notify(this.#ctrl, MULTICORE_CTRL_WAKE_BASE + c);
    }
  }

  async installDynamicNro(
    baseVaKey: string,
    modules: WebAssembly.Module[],
    manifest: CoreDispatchManifestEntry[][],
    newTotalSlots: number,
  ): Promise<void> {
    if (this.#stopping || this.#disposed) return;
    await Promise.all(
      this.#cores.map((core) =>
        this.#sendCoreRequest(core, {
          type: 'install-nro',
          baseVaKey,
          modules,
          manifest,
          newTotalSlots,
        }),
      ),
    );
  }

  /** Replaces the main module of a program on every core. */
  async installMainCode(moduleIndex: number, module: WebAssembly.Module): Promise<void> {
    if (this.#stopping || this.#disposed) return;
    await Promise.all(
      this.#cores.map((core) => this.#sendCoreRequest(core, { type: 'code-main', moduleIndex, module })),
    );
  }

  async unloadDynamicNro(baseVaKey: string, slotStart: number, slotCount: number): Promise<void> {
    if (this.#stopping || this.#disposed) return;
    Atomics.store(this.#ctrl, MULTICORE_CTRL_BARRIER, 1);
    this.wakeAllCores();

    // Wait briefly for cores to pause outside WASM before clearing table slots
    const deadline = performance.now() + 60;
    while (performance.now() < deadline && !this.#stopping) {
      let allPaused = true;
      for (let c = 0; c < this.#workerCount; c += 1) {
        if (
          Atomics.load(this.#ctrl, MULTICORE_CTRL_ACTIVE_FIBERS_BASE + c) > 0 &&
          Atomics.load(this.#ctrl, MULTICORE_CTRL_BARRIER_ACK_BASE + c) === 0
        ) {
          allPaused = false;
          break;
        }
      }
      if (allPaused) break;
      await new Promise((r) => setTimeout(r, 1));
    }

    try {
      await Promise.all(
        this.#cores.map((core) =>
          this.#sendCoreRequest(core, {
            type: 'unload-nro',
            baseVaKey,
            slotStart,
            slotCount,
          }),
        ),
      );
    } finally {
      Atomics.store(this.#ctrl, MULTICORE_CTRL_BARRIER, 0);
      this.wakeAllCores();
    }
  }

  stop(onAllStopped: () => void): void {
    if (this.#disposed) {
      onAllStopped();
      return;
    }
    if (this.#stopping) {
      const prev = this.#onAllStopped;
      this.#onAllStopped = () => {
        prev?.();
        onAllStopped();
      };
      return;
    }
    this.#stopping = true;
    this.#onAllStopped = onAllStopped;

    Atomics.store(this.#ctrl, MULTICORE_CTRL_STOP, 1);
    Atomics.store(this.#ctrl, MULTICORE_CTRL_PAUSED, 0);
    Atomics.store(this.#ctrl, MULTICORE_CTRL_BARRIER, 0);

    // Atomically mark every guest thread halted so active WASM loops unwind immediately
    try {
      const i32 = new Int32Array(this.#emu.wasmMemory.buffer);
      const count = this.#emu._wasmnx_emu_thread_count();
      for (let i = 0; i < count; i += 1) {
        const tCtx = this.#emu._wasmnx_emu_thread_ctx_ptr(i);
        if (tCtx !== 0n) {
          Atomics.store(i32, (Number(tCtx) + CPU_CTX_HALT_REASON_OFFSET) >>> 2, 1);
        }
      }
    } catch {
      // Ignore memory access faults if module already aborted.
    }

    for (const [, waiter] of this.#pendingCoreReplies) {
      waiter.resolve();
    }
    this.#pendingCoreReplies.clear();

    this.wakeAllCores();
    for (const core of this.#cores) {
      if (!core.stopped) {
        try {
          this.#post(core, { type: 'stop' });
        } catch {
          core.stopped = true;
        }
      }
    }

    if (this.#cores.every((c) => c.stopped)) {
      this.#finishStop();
      return;
    }

    this.#stopTimer = setTimeout(() => {
      this.#stopTimer = 0;
      this.#finishStop();
    }, 250) as unknown as number;
  }

  #post(core: CoreChannelState, message: Record<string, unknown>): void {
    core.port.postMessage(message);
    Atomics.add(this.#ctrl, MULTICORE_CTRL_MESSAGE_BASE + core.coreId, 1);
    Atomics.add(this.#ctrl, MULTICORE_CTRL_WAKE_BASE + core.coreId, 1);
    Atomics.notify(this.#ctrl, MULTICORE_CTRL_WAKE_BASE + core.coreId);
  }

  #sendCoreRequest(core: CoreChannelState, payload: Record<string, unknown>): Promise<void> {
    if (this.#stopping || this.#disposed || core.stopped) {
      return Promise.resolve();
    }
    const reqId = this.#nextHostReqId++;
    return new Promise<void>((resolve, reject) => {
      this.#pendingCoreReplies.set(reqId, { resolve, reject });
      this.#post(core, { ...payload, reqId });
    });
  }

  #finishRpc(core: CoreChannelState, reqId: number, frameHadTime?: boolean): void {
    if (this.#disposed || core.stopped) return;
    try {
      this.#post(core, { type: 'rpc-done', reqId, frameHadTime });
    } catch {
      // Ignore closed port during teardown.
    }
  }

  #handleWorkerMessage(core: CoreChannelState, msg: unknown): void {
    if (!msg || typeof msg !== 'object') return;
    const data = msg as Record<string, unknown>;
    switch (data.type) {
      case 'rpc-done': {
        const reqId = Number(data.reqId);
        const waiter = this.#pendingCoreReplies.get(reqId);
        if (waiter) {
          this.#pendingCoreReplies.delete(reqId);
          if (data.ok === false) {
            waiter.reject(new Error(String(data.error || 'Core worker request failed')));
          } else {
            waiter.resolve();
          }
        }
        break;
      }
      case 'rpc': {
        const reqId = Number(data.reqId);
        const reply = () => this.#finishRpc(core, reqId);
        if (data.op === 'svc-post') {
          this.#callbacks.onSvcPostRpc(
            {
              coreId: core.coreId,
              reqId,
              ctxBig: BigInt(String(data.ctxBig ?? '0')),
              hasDynLoad: Boolean(data.hasDynLoad),
              hasBlob: Boolean(data.hasBlob),
              hasVideo: Boolean(data.hasVideo),
              checkUnload: Boolean(data.checkUnload),
            },
            reply,
          );
        } else if (data.op === 'gpu-readback') {
          this.#callbacks.onPresentOrReadbackRpc(
            {
              coreId: core.coreId,
              reqId,
              hasReadback: Boolean(data.hasReadback),
              isPresent: Boolean(data.isPresent),
              frame: Number(data.frame ?? 0),
            },
            reply,
          );
        } else {
          reply();
        }
        break;
      }
      case 'present': {
        const reqId = Number(data.reqId);
        this.#callbacks.onPresentOrReadbackRpc(
          {
            coreId: core.coreId,
            reqId,
            hasReadback: Boolean(data.hasReadback),
            isPresent: true,
            frame: Number(data.frame ?? 0),
          },
          (frameHadTime) => this.#finishRpc(core, reqId, frameHadTime),
        );
        break;
      }
      case 'code-part': {
        if (this.#stopping) break;
        const { moduleIndex, part, module, byteLength } = data;
        for (const other of this.#cores) {
          if (other !== core && !other.stopped) this.#post(other, { type: 'code-part', moduleIndex, part, module });
        }
        this.#callbacks.onCodePart(Number(moduleIndex), Number(byteLength));
        break;
      }
      case 'main-exited': {
        this.#callbacks.onMainExited({
          haltReason: Number(data.haltReason ?? 1),
          finalPc: BigInt(String(data.finalPc ?? '0')),
          error: typeof data.error === 'string' ? data.error : undefined,
          wasStopped: Boolean(data.wasStopped),
        });
        break;
      }
      case 'worker-trap': {
        this.#callbacks.onWorkerTrap({
          coreId: core.coreId,
          threadIdx: Number(data.threadIdx ?? -1),
          ctxBig: BigInt(String(data.ctxBig ?? '0')),
          error: String(data.error ?? 'Unknown worker trap'),
        });
        break;
      }
      case 'stopped': {
        core.stopped = true;
        if (this.#stopping && this.#cores.every((c) => c.stopped)) {
          this.#finishStop();
        }
        break;
      }
    }
  }

  #finishStop(): void {
    if (this.#disposed) return;
    this.#disposed = true;
    if (this.#stopTimer !== 0) {
      clearTimeout(this.#stopTimer);
      this.#stopTimer = 0;
    }
    for (const core of this.#cores) {
      core.stopped = true;
      core.port.onmessage = null;
      try {
        core.port.close();
      } catch {
        // Ignore already closed port.
      }
    }
    const cb = this.#onAllStopped;
    this.#onAllStopped = null;
    cb?.();
  }
}
