import { AudrenSink, type AudrenStats } from '../audio/audren_sink';
import { WebGpuExecutor, type GpuExecutorStats } from '../gpu/webgpu_executor';
import { HidDriver, type HidInputSnapshot } from '../input/hid_driver';
import { AotCache, RECOMPILER_CACHE_VERSION, type AotCacheEntryMeta, type AotStorageBackend } from './aot_cache';
import {
  CODE_REGION_BASE,
  GuestMemorySpace,
  HID_SHMEM_OFFSET,
  PTE_EXEC,
  PTE_READ,
  PTE_WRITE,
  STACK_REGION_BASE,
  TLS_REGION_BASE,
  parseNsoHeader,
  parsePfs0Header,
  probeWasm64SharedMemory,
  probeWasmSimd,
} from './memory_layout';
import type { RecompileNsoResponse } from './recompiler_worker';
import type { ThreadWorkerOutMessage } from './thread_worker';

export interface PlatformCapabilities {
  webgpu: boolean;
  wasm64: boolean;
  sharedArrayBuffer: boolean;
  crossOriginIsolated: boolean;
  wasmSimd: boolean;
  opfs: boolean;
  audioWorklet: boolean;
}

export interface LogEntry {
  id: number;
  timestamp: string;
  source: 'SYS' | 'SVC' | 'GPU' | 'AOT' | 'HID';
  level: 'info' | 'warn' | 'error';
  message: string;
}

export interface LoadedModuleInfo {
  fileName: string;
  format: 'NSO0' | 'NSP' | 'WASM';
  buildIdHex: string;
  sizeBytes: number;
  status: 'loading' | 'cached' | 'recompiled' | 'ready' | 'error';
  compileMs: number | null;
  detail: string;
}

export type RunMode = 'idle' | 'self-test-static' | 'self-test-loop' | 'guest';

export interface TelemetrySnapshot {
  runMode: RunMode;
  paused: boolean;
  fps: number;
  activeThreads: number;
  keysLoadedCount: number;
  keysFileName: string | null;
  aotBackend: AotStorageBackend;
  aotCachedCount: number;
  capabilities: PlatformCapabilities;
  gpu: GpuExecutorStats;
  audio: AudrenStats;
  hid: HidInputSnapshot;
  loadingMessage: string | null;
  errorMessage: string | null;
}

export type HostListener = (snapshot: TelemetrySnapshot) => void;
export type LogListener = (entries: readonly LogEntry[]) => void;
export type ModuleListener = (modules: readonly LoadedModuleInfo[]) => void;

const MAX_LOG_ENTRIES = 400;

export function detectPlatformCapabilities(): PlatformCapabilities {
  const hasGpu = typeof navigator !== 'undefined' && 'gpu' in navigator && Boolean(navigator.gpu);
  const hasSab = typeof SharedArrayBuffer !== 'undefined';
  const isolated = typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated;
  const hasOpfs =
    typeof navigator !== 'undefined' &&
    Boolean(navigator.storage) &&
    typeof navigator.storage.getDirectory === 'function';
  const hasAudioWorklet =
    typeof AudioContext !== 'undefined' &&
    typeof AudioWorkletNode !== 'undefined';

  return {
    webgpu: hasGpu,
    wasm64: probeWasm64SharedMemory(),
    sharedArrayBuffer: hasSab,
    crossOriginIsolated: isolated,
    wasmSimd: probeWasmSimd(),
    opfs: hasOpfs,
    audioWorklet: hasAudioWorklet,
  };
}

export class EmulatorHost {
  #gpu: WebGpuExecutor;
  #memory: GuestMemorySpace | null = null;
  #aotCache = new AotCache();
  #hid = new HidDriver();
  #audio = new AudrenSink();
  #recompilerWorker: Worker | null = null;
  #threadWorkers = new Map<number, Worker>();

  #capabilities: PlatformCapabilities;
  #runMode: RunMode = 'idle';
  #paused = false;
  #rafId = 0;
  #selfTestPhase = 0;
  #fps = 0;
  #fpsFrameAccum = 0;
  #fpsWindowStart = 0;
  #lastFrameTime = 0;

  #keysMap = new Map<string, string>();
  #keysFileName: string | null = null;
  #aotCachedEntries: AotCacheEntryMeta[] = [];
  #loadedModules: LoadedModuleInfo[] = [];
  #logs: LogEntry[] = [];
  #nextLogId = 1;
  #nextRequestId = 1;
  #pendingRecompiles = new Map<number, (resp: RecompileNsoResponse) => void>();

  #loadingMessage: string | null = null;
  #errorMessage: string | null = null;

  #telemetryListeners = new Set<HostListener>();
  #logListeners = new Set<LogListener>();
  #moduleListeners = new Set<ModuleListener>();

  constructor(canvas: HTMLCanvasElement) {
    this.#capabilities = detectPlatformCapabilities();
    this.#gpu = new WebGpuExecutor(canvas, (syncId, value) => {
      this.#appendLog('GPU', 'info', `SignalSync #${syncId} = ${value.toString()}`);
    });
  }

  async initialize(): Promise<TelemetrySnapshot> {
    this.#hid.attach(window);
    await this.#aotCache.init();
    this.#aotCachedEntries = await this.#aotCache.listEntries();

    try {
      this.#memory = new GuestMemorySpace(64, 512);
      this.#hid.bindSharedMemory(this.#memory.ramMemory.buffer, HID_SHMEM_OFFSET);
      this.#appendLog(
        'SYS',
        'info',
        `Allocated guest memory (${this.#memory.isWasm64 ? 'WASM64 i64' : 'WASM32 fallback'}, ${
          this.#memory.isShared ? 'shared' : 'unshared'
        }, ${Math.round(this.#memory.ramByteLength / (1024 * 1024))} MiB RAM + 64 MiB PT).`,
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.#errorMessage = `Memory initialization failed: ${msg}`;
      this.#appendLog('SYS', 'error', this.#errorMessage);
    }

    try {
      const stats = await this.#gpu.initialize();
      this.#appendLog(
        'GPU',
        'info',
        `WebGPU ready: ${stats.adapterDescription} (${stats.canvasFormat}, BC=${
          stats.supportsBc ? 'yes' : 'no'
        }, ASTC=${stats.supportsAstc ? 'yes' : 'no'}).`,
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.#errorMessage = msg;
      this.#appendLog('GPU', 'error', msg);
    }

    this.#startVsyncLoop();
    this.#emitTelemetry();
    return this.getTelemetry();
  }

  subscribeTelemetry(listener: HostListener): () => void {
    this.#telemetryListeners.add(listener);
    listener(this.getTelemetry());
    return () => this.#telemetryListeners.delete(listener);
  }

  subscribeLogs(listener: LogListener): () => void {
    this.#logListeners.add(listener);
    listener(this.#logs);
    return () => this.#logListeners.delete(listener);
  }

  subscribeModules(listener: ModuleListener): () => void {
    this.#moduleListeners.add(listener);
    listener(this.#loadedModules);
    return () => this.#moduleListeners.delete(listener);
  }

  getTelemetry(): TelemetrySnapshot {
    return {
      runMode: this.#runMode,
      paused: this.#paused,
      fps: this.#fps,
      activeThreads: this.#threadWorkers.size,
      keysLoadedCount: this.#keysMap.size,
      keysFileName: this.#keysFileName,
      aotBackend: this.#aotCache.getStorageBackend(),
      aotCachedCount: this.#aotCachedEntries.length,
      capabilities: this.#capabilities,
      gpu: this.#gpu.getStats(),
      audio: this.#audio.getStats(),
      hid: this.#hid.getLastSnapshot(),
      loadingMessage: this.#loadingMessage,
      errorMessage: this.#errorMessage,
    };
  }

  clearLogs(): void {
    this.#logs = [];
    for (const listener of this.#logListeners) {
      listener(this.#logs);
    }
  }

  async clearAotCache(): Promise<void> {
    await this.#aotCache.clear();
    this.#aotCachedEntries = [];
    this.#appendLog('AOT', 'info', 'Cleared persistent AOT module cache.');
    this.#emitTelemetry();
  }

  async loadProdKeys(file: File): Promise<number> {
    const text = await file.text();
    const parsed = new Map<string, string>();
    for (const rawLine of text.split(/\r?\n/)) {
      const line = rawLine.trim();
      if (!line || line.startsWith('#') || line.startsWith(';')) {
        continue;
      }
      const eq = line.indexOf('=');
      if (eq <= 0) {
        continue;
      }
      const name = line.slice(0, eq).trim().toLowerCase();
      const value = line.slice(eq + 1).trim().toLowerCase();
      if (/^[a-z0-9_]+$/.test(name) && /^[0-9a-f]+$/.test(value)) {
        parsed.set(name, value);
      }
    }

    if (parsed.size === 0) {
      this.#errorMessage = `${file.name} did not contain any valid key=hex entries.`;
      this.#appendLog('SYS', 'error', this.#errorMessage);
      this.#emitTelemetry();
      return 0;
    }

    this.#keysMap = parsed;
    this.#keysFileName = file.name;
    this.#errorMessage = null;
    this.#appendLog(
      'SYS',
      'info',
      `Loaded ${parsed.size} keys from ${file.name} into local browser memory.`,
    );
    this.#emitTelemetry();
    return parsed.size;
  }

  async loadProgramFile(file: File): Promise<void> {
    this.#errorMessage = null;
    this.#loadingMessage = `Reading ${file.name}...`;
    this.#emitTelemetry();

    try {
      const arrayBuf = await file.arrayBuffer();
      const bytes = new Uint8Array(arrayBuf);
      const nsoHeader = parseNsoHeader(bytes);
      const pfs0Entries = parsePfs0Header(bytes);

      if (nsoHeader) {
        await this.#loadNsoBinary(file.name, arrayBuf, nsoHeader.buildIdHex);
        return;
      }

      if (pfs0Entries) {
        const entryInfo: LoadedModuleInfo = {
          fileName: file.name,
          format: 'NSP',
          buildIdHex: `${pfs0Entries.length} PFS0 files`,
          sizeBytes: bytes.byteLength,
          status: this.#keysMap.size > 0 ? 'ready' : 'error',
          compileMs: null,
          detail:
            this.#keysMap.size > 0
              ? `Indexed ${pfs0Entries.length} container files: ${pfs0Entries
                  .slice(0, 4)
                  .map((e) => e.name)
                  .join(', ')}`
              : `Indexed ${pfs0Entries.length} PFS0 files. Load prod.keys to decrypt NCA partitions.`,
        };
        this.#upsertModule(entryInfo);
        this.#appendLog(
          'SYS',
          this.#keysMap.size > 0 ? 'info' : 'warn',
          `${file.name}: ${entryInfo.detail}`,
        );
        if (this.#keysMap.size === 0) {
          this.#errorMessage = 'NSP container requires prod.keys for NCA decryption.';
        }
        return;
      }

      const isWasmMagic =
        bytes.byteLength >= 4 &&
        bytes[0] === 0x00 &&
        bytes[1] === 0x61 &&
        bytes[2] === 0x73 &&
        bytes[3] === 0x6d;

      if (isWasmMagic) {
        await this.#bootCompiledWasmModule(file.name, bytes, 'direct-wasm', 0, false);
        return;
      }

      this.#errorMessage = `${file.name} is not a recognized NSO0, NSP (PFS0), or WASM binary.`;
      this.#appendLog('SYS', 'error', this.#errorMessage);
    } catch (err) {
      this.#errorMessage = err instanceof Error ? err.message : String(err);
      this.#appendLog('SYS', 'error', `Failed to load ${file.name}: ${this.#errorMessage}`);
    } finally {
      this.#loadingMessage = null;
      this.#emitTelemetry();
    }
  }

  async #loadNsoBinary(fileName: string, arrayBuf: ArrayBuffer, buildIdHex: string): Promise<void> {
    const modRecord: LoadedModuleInfo = {
      fileName,
      format: 'NSO0',
      buildIdHex,
      sizeBytes: arrayBuf.byteLength,
      status: 'loading',
      compileMs: null,
      detail: 'Checking AOT cache and invoking WASM64 recompiler worker...',
    };
    this.#upsertModule(modRecord);
    this.#loadingMessage = `Compiling ${fileName} (${buildIdHex.slice(0, 12)})...`;
    this.#emitTelemetry();

    const resp = await this.#runRecompilerWorker(fileName, arrayBuf);
    this.#aotCachedEntries = await this.#aotCache.listEntries();

    if (!resp.ok || !resp.wasmBytes) {
      modRecord.status = 'error';
      modRecord.compileMs = Math.round(resp.elapsedMs);
      modRecord.detail = resp.error ?? 'AOT recompilation failed.';
      this.#upsertModule({ ...modRecord });
      this.#errorMessage = modRecord.detail;
      this.#appendLog('AOT', 'error', `${fileName}: ${modRecord.detail}`);
      return;
    }

    modRecord.status = resp.cacheHit ? 'cached' : 'recompiled';
    modRecord.compileMs = Math.round(resp.elapsedMs);
    modRecord.detail = resp.cacheHit
      ? `AOT cache hit (${resp.storageBackend}) in ${modRecord.compileMs} ms`
      : `Recompiled to ${(resp.wasmBytes.byteLength / 1024).toFixed(1)} KiB WASM in ${modRecord.compileMs} ms`;
    this.#upsertModule({ ...modRecord });
    this.#appendLog('AOT', 'info', `${fileName}: ${modRecord.detail}`);

    await this.#bootCompiledWasmModule(
      fileName,
      new Uint8Array(resp.wasmBytes),
      buildIdHex,
      resp.elapsedMs,
      resp.cacheHit,
    );
  }

  async #bootCompiledWasmModule(
    fileName: string,
    wasmBytes: Uint8Array,
    buildIdHex: string,
    compileMs: number,
    cacheHit: boolean,
  ): Promise<void> {
    if (!this.#memory) {
      throw new Error('Guest memory is not initialized.');
    }

    const compiled = await WebAssembly.compile(new Uint8Array(wasmBytes));
    this.stopGuestThreads();
    await this.#audio.start();

    const stackPhys = this.#memory.allocPhysicalPages(2 * 1024 * 1024);
    const tlsPhys = this.#memory.allocPhysicalPages(64 * 1024);
    this.#memory.mapRange(STACK_REGION_BASE, stackPhys, BigInt(2 * 1024 * 1024), PTE_READ | PTE_WRITE);
    this.#memory.mapRange(TLS_REGION_BASE, tlsPhys, BigInt(64 * 1024), PTE_READ | PTE_WRITE);
    const codePhys = this.#memory.allocPhysicalPages(64 * 1024);
    this.#memory.mapRange(CODE_REGION_BASE, codePhys, BigInt(64 * 1024), PTE_READ | PTE_EXEC);

    const threadId = 0;
    const ctxOffset = this.#memory.initThreadContext(
      threadId,
      CODE_REGION_BASE,
      STACK_REGION_BASE + BigInt(2 * 1024 * 1024),
      TLS_REGION_BASE,
    );

    const worker = new Worker(new URL('./thread_worker.ts', import.meta.url), { type: 'module' });
    worker.addEventListener('message', (event: MessageEvent<ThreadWorkerOutMessage>) => {
      this.#handleThreadMessage(event.data);
    });
    worker.addEventListener('error', (event) => {
      this.#appendLog('SVC', 'error', `Thread #${threadId} worker error: ${event.message}`);
      this.#threadWorkers.delete(threadId);
      this.#emitTelemetry();
    });

    this.#threadWorkers.set(threadId, worker);
    this.#runMode = 'guest';
    this.#paused = false;

    worker.postMessage({
      type: 'start-thread',
      threadId,
      ctxOffset,
      ramMemory: this.#memory.ramMemory,
      ptMemory: this.#memory.ptMemory,
      wasmModule: compiled,
    });

    if (buildIdHex === 'direct-wasm') {
      this.#upsertModule({
        fileName,
        format: 'WASM',
        buildIdHex: 'direct',
        sizeBytes: wasmBytes.byteLength,
        status: cacheHit ? 'cached' : 'ready',
        compileMs: Math.round(compileMs),
        detail: 'Instantiated on Horizon thread #0',
      });
    }
    this.#appendLog('SYS', 'info', `Booted ${fileName} on Horizon main thread #${threadId}.`);
    this.#emitTelemetry();
  }

  #runRecompilerWorker(fileName: string, arrayBuf: ArrayBuffer): Promise<RecompileNsoResponse> {
    if (!this.#recompilerWorker) {
      this.#recompilerWorker = new Worker(new URL('./recompiler_worker.ts', import.meta.url), {
        type: 'module',
      });
      this.#recompilerWorker.addEventListener('message', (event: MessageEvent<RecompileNsoResponse>) => {
        const resolver = this.#pendingRecompiles.get(event.data.id);
        if (resolver) {
          this.#pendingRecompiles.delete(event.data.id);
          resolver(event.data);
        }
      });
    }

    const id = this.#nextRequestId;
    this.#nextRequestId += 1;
    const copy = arrayBuf.slice(0);

    return new Promise<RecompileNsoResponse>((resolve) => {
      this.#pendingRecompiles.set(id, resolve);
      this.#recompilerWorker!.postMessage(
        {
          type: 'recompile-nso',
          id,
          fileName,
          nsoBytes: copy,
          recompilerVersion: RECOMPILER_CACHE_VERSION,
        },
        [copy],
      );
    });
  }

  #handleThreadMessage(msg: ThreadWorkerOutMessage): void {
    switch (msg.type) {
      case 'thread-started':
        this.#appendLog('SVC', 'info', `Horizon thread #${msg.threadId} started.`);
        this.#emitTelemetry();
        return;
      case 'thread-log':
        this.#appendLog('SVC', msg.level ?? 'info', `[T${msg.threadId}] ${msg.message ?? ''}`);
        return;
      case 'thread-gpu-submit':
        if (
          this.#gpu.isReady &&
          this.#memory &&
          msg.gpuStreamOffset !== undefined &&
          msg.gpuStreamLength !== undefined
        ) {
          try {
            this.#gpu.executeStream(
              this.#memory.ramMemory.buffer,
              this.#memory.ramBytes,
              msg.gpuStreamOffset,
              msg.gpuStreamLength,
            );
            this.#countPresentedFrame();
          } catch (err) {
            const text = err instanceof Error ? err.message : String(err);
            this.#appendLog('GPU', 'error', `GPU command stream fault: ${text}`);
          }
        }
        return;
      case 'thread-halted':
        this.#appendLog('SVC', 'info', `Horizon thread #${msg.threadId} halted (reason=${msg.haltReason ?? 0}).`);
        this.#terminateThread(msg.threadId);
        if (this.#threadWorkers.size === 0 && this.#runMode === 'guest') {
          this.#runMode = 'idle';
        }
        this.#emitTelemetry();
        return;
      case 'thread-error':
        this.#errorMessage = msg.message ?? 'Thread execution error';
        this.#appendLog('SVC', 'error', `[T${msg.threadId}] ${this.#errorMessage}`);
        this.#terminateThread(msg.threadId);
        this.#emitTelemetry();
        return;
    }
  }

  runGpuSelfTest(animated = false): void {
    if (!this.#gpu.isReady) {
      this.#errorMessage = 'WebGPU device is not available. Self-test requires WebGPU.';
      this.#appendLog('GPU', 'error', this.#errorMessage);
      this.#emitTelemetry();
      return;
    }

    this.stopGuestThreads();
    this.#errorMessage = null;
    this.#paused = false;
    this.#runMode = animated ? 'self-test-loop' : 'self-test-static';

    try {
      const stats = this.#gpu.runSelfTest(this.#selfTestPhase);
      this.#countPresentedFrame();
      this.#appendLog(
        'GPU',
        'info',
        `Pipeline self-test presented frame #${stats.frameCount} (${stats.packetsLastStream} packets, ${stats.drawsLastFrame} draw, ${stats.renderPipelines} cached pipeline).`,
      );
    } catch (err) {
      this.#errorMessage = err instanceof Error ? err.message : String(err);
      this.#appendLog('GPU', 'error', `Self-test failed: ${this.#errorMessage}`);
      this.#runMode = 'idle';
    }
    this.#emitTelemetry();
  }

  togglePause(): void {
    if (this.#runMode === 'idle') {
      return;
    }
    this.#paused = !this.#paused;
    for (const worker of this.#threadWorkers.values()) {
      worker.postMessage({ type: this.#paused ? 'pause' : 'resume' });
    }
    if (this.#paused) {
      void this.#audio.pause();
    } else {
      void this.#audio.resume();
    }
    this.#appendLog('SYS', 'info', this.#paused ? 'Execution paused.' : 'Execution resumed.');
    this.#emitTelemetry();
  }

  reset(): void {
    this.stopGuestThreads();
    this.#runMode = 'idle';
    this.#paused = false;
    this.#fps = 0;
    this.#selfTestPhase = 0;
    this.#errorMessage = null;
    void this.#audio.stop();
    this.#appendLog('SYS', 'info', 'Runtime state reset.');
    this.#emitTelemetry();
  }

  stopGuestThreads(): void {
    for (const [tid, worker] of this.#threadWorkers) {
      worker.postMessage({ type: 'stop' });
      worker.terminate();
      this.#threadWorkers.delete(tid);
    }
  }

  #terminateThread(threadId: number): void {
    const worker = this.#threadWorkers.get(threadId);
    if (worker) {
      worker.terminate();
      this.#threadWorkers.delete(threadId);
    }
  }

  #startVsyncLoop(): void {
    if (this.#rafId !== 0) {
      return;
    }
    this.#fpsWindowStart = performance.now();
    this.#lastFrameTime = this.#fpsWindowStart;

    const tick = (now: number): void => {
      const dtSec = Math.min(0.1, Math.max(0, (now - this.#lastFrameTime) / 1000));
      this.#lastFrameTime = now;

      this.#hid.poll();

      if (this.#runMode === 'self-test-loop' && !this.#paused && this.#gpu.isReady) {
        this.#selfTestPhase = (this.#selfTestPhase + dtSec * 1.1) % (Math.PI * 2);
        try {
          this.#gpu.runSelfTest(this.#selfTestPhase);
          this.#countPresentedFrame();
        } catch (err) {
          this.#errorMessage = err instanceof Error ? err.message : String(err);
          this.#runMode = 'idle';
          this.#appendLog('GPU', 'error', this.#errorMessage);
        }
      }

      const elapsed = now - this.#fpsWindowStart;
      if (elapsed >= 500) {
        this.#fps = Math.round((this.#fpsFrameAccum * 1000) / elapsed);
        this.#fpsFrameAccum = 0;
        this.#fpsWindowStart = now;
        this.#emitTelemetry();
      }

      this.#rafId = requestAnimationFrame(tick);
    };

    this.#rafId = requestAnimationFrame(tick);
  }

  #countPresentedFrame(): void {
    this.#fpsFrameAccum += 1;
  }

  #upsertModule(info: LoadedModuleInfo): void {
    const idx = this.#loadedModules.findIndex(
      (m) => m.fileName === info.fileName && m.buildIdHex === info.buildIdHex,
    );
    if (idx >= 0) {
      this.#loadedModules[idx] = info;
    } else {
      this.#loadedModules = [info, ...this.#loadedModules];
    }
    for (const listener of this.#moduleListeners) {
      listener(this.#loadedModules);
    }
  }

  #appendLog(source: LogEntry['source'], level: LogEntry['level'], message: string): void {
    const now = new Date();
    const timestamp = now.toTimeString().slice(0, 8);
    const entry: LogEntry = {
      id: this.#nextLogId,
      timestamp,
      source,
      level,
      message,
    };
    this.#nextLogId += 1;
    this.#logs = [...this.#logs.slice(-(MAX_LOG_ENTRIES - 1)), entry];
    for (const listener of this.#logListeners) {
      listener(this.#logs);
    }
  }

  #emitTelemetry(): void {
    const snapshot = this.getTelemetry();
    for (const listener of this.#telemetryListeners) {
      listener(snapshot);
    }
  }

  destroy(): void {
    if (this.#rafId !== 0) {
      cancelAnimationFrame(this.#rafId);
      this.#rafId = 0;
    }
    this.stopGuestThreads();
    this.#recompilerWorker?.terminate();
    this.#recompilerWorker = null;
    this.#hid.detach(window);
    void this.#audio.stop();
    this.#gpu.destroy();
  }
}
