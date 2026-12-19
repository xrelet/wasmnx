import { AudrenSink, type AudrenStats } from '../audio/audren_sink';
import { WebGpuExecutor, type GpuExecutorStats } from '../gpu/webgpu_executor';
import { HidDriver, type HidInputSnapshot } from '../input/hid_driver';
import { NvdecWebCodecsBridge } from '../video/nvdec_webcodecs';
import {
  AotCache,
  RECOMPILER_CACHE_VERSION,
  type AotCacheEntryMeta,
  type AotStorageBackend,
} from './aot_cache';
import {
  CPU_CTX_OFFSETS,
  GuestMemorySpace,
  HID_SHMEM_OFFSET,
  parseNsoHeader,
  parsePfs0Header,
  probeWasm64SharedMemory,
  probeWasmSimd,
} from './memory_layout';
import type { RecompileNsoResponse } from './recompiler_worker';

export interface PlatformCapabilities {
  webgpu: boolean;
  wasm64: boolean;
  sharedArrayBuffer: boolean;
  crossOriginIsolated: boolean;
  wasmSimd: boolean;
  jspi: boolean;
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
  format: 'NSO0' | 'NSP' | 'WASM' | 'FW';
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

interface WasmJspiNamespace {
  Suspending?: new (fn: (...args: never[]) => unknown) => (...args: never[]) => unknown;
  promising?: (fn: (...args: never[]) => unknown) => (...args: never[]) => Promise<unknown>;
}

interface TrampolineEntry {
  slot: number;
  export: string;
}

interface TrampolineMetadata {
  next_free_slot: number;
  present_hook_id?: number;
  entries: TrampolineEntry[];
}

interface GuestFuncMeta {
  vaddr: string;
  dispatch_export: string;
}

interface GuestModuleMeta {
  functions: GuestFuncMeta[];
}

interface WasmNxEmulatorModule {
  wasmMemory: WebAssembly.Memory;
  _ptView?: BigUint64Array;
  _malloc(size: number): number;
  _free(ptr: number): void;
  UTF8ToString(ptr: number): string;
  stringToUTF8(str: string, outPtr: number, maxBytes: number): void;
  lengthBytesUTF8(str: string): number;

  _wasmnx_emu_create(ramBytes: bigint, serviceProfile: number): number;
  _wasmnx_emu_destroy(): void;
  _wasmnx_emu_main_ctx_ptr(): bigint;
  _wasmnx_emu_entry_pc(): bigint;
  _wasmnx_emu_load_nso(namePtr: bigint, dataPtr: bigint, size: bigint, stackSize: bigint): number;
  _wasmnx_emu_load_nsp(
    basePtr: bigint,
    baseSize: bigint,
    updPtr: bigint,
    updSize: bigint,
    prodKeysPtr: bigint,
    titleKeysPtr: bigint,
  ): number;
  _wasmnx_emu_load_firmware(zipPtr: bigint, zipSize: bigint, prodKeysPtr: bigint): number;
  _wasmnx_emu_module_count(): number;
  _wasmnx_emu_module_base_va(idx: number): bigint;
  _wasmnx_emu_module_name(idx: number): bigint;
  _wasmnx_emu_module_raw_ptr(idx: number): bigint;
  _wasmnx_emu_module_raw_size(idx: number): number;
  _wasmnx_emu_set_trace(enabled: number): void;
  _wasmnx_emu_build_trampolines(): number;
  _wasmnx_emu_trampolines_ptr(): bigint;
  _wasmnx_emu_trampolines_size(): number;
  _wasmnx_emu_trampolines_json(): bigint;
  _wasmnx_emu_register_dispatch(guestPc: bigint, tableSlot: number): void;
  _wasmnx_emu_drain_gpu_cmds(): number;
  _wasmnx_emu_gpu_cmds_ptr(): bigint;
  _wasmnx_emu_drain_audio_f32(maxFrames: number): number;
  _wasmnx_emu_audio_ptr(): bigint;
  _wasmnx_emu_video_pending_count(): number;
  _wasmnx_emu_video_pop_job_json(): bigint;
  _wasmnx_emu_video_write_guest_bytes(guestVa: bigint, srcPtr: bigint, size: number): number;
  _wasmnx_emu_log_count(): number;
  _wasmnx_emu_get_log(idx: number): bigint;
  _wasmnx_emu_last_error(): bigint;
  _wasmnx_emu_svc_count(): bigint;
  _wasmnx_emu_interpose_count(): bigint;
  _wasmnx_emu_thread_count(): number;
  _wasmnx_emu_thread_ctx_ptr(idx: number): bigint;
  _wasmnx_emu_thread_state(idx: number): number;
  _wasmnx_emu_poll_scheduler(expireIfStalled: number): number;
  _wasmnx_emu_signal_vsync(): void;
  _wasmnx_emu_set_pad_input(buttons: bigint, lx: number, ly: number, rx: number, ry: number): void;

  _wasmnx_host_svc: WebAssembly.ImportValue;
  _wasmnx_host_resolve_pc: WebAssembly.ImportValue;
  _wasmnx_host_interpose: WebAssembly.ImportValue;
  _wasmnx_host_mem_read_slow: WebAssembly.ImportValue;
  _wasmnx_host_mem_write_slow: WebAssembly.ImportValue;
  _wasmnx_host_mem_read_128: WebAssembly.ImportValue;
  _wasmnx_host_mem_write_128: WebAssembly.ImportValue;
  _wasmnx_host_excl_read: WebAssembly.ImportValue;
  _wasmnx_host_excl_write: WebAssembly.ImportValue;
  _wasmnx_host_excl_read_128: WebAssembly.ImportValue;
  _wasmnx_host_excl_write_128: WebAssembly.ImportValue;
  _wasmnx_host_excl_clear: WebAssembly.ImportValue;
  _wasmnx_host_get_cntpct: WebAssembly.ImportValue;
  _wasmnx_host_data_cache_op: WebAssembly.ImportValue;
  _wasmnx_host_exception_raised: WebAssembly.ImportValue;
  _wasmnx_host_fallback_block: WebAssembly.ImportValue;
  _wasmnx_host_fp_helper: WebAssembly.ImportValue;
  _wasmnx_host_vec_helper: WebAssembly.ImportValue;
}

type EmulatorFactory = () => Promise<WasmNxEmulatorModule>;

const MAX_LOG_ENTRIES = 400;
const GUEST_RAM_BYTES_NSO = 128n * 1024n * 1024n;
const GUEST_RAM_BYTES_NSP = 768n * 1024n * 1024n;

function hasWasmJspi(): boolean {
  const wa = WebAssembly as unknown as WasmJspiNamespace;
  return typeof wa.Suspending === 'function' && typeof wa.promising === 'function';
}

export function detectPlatformCapabilities(): PlatformCapabilities {
  const hasGpu = typeof navigator !== 'undefined' && 'gpu' in navigator && Boolean(navigator.gpu);
  const hasSab = typeof SharedArrayBuffer !== 'undefined';
  const isolated = typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated;
  const hasOpfs =
    typeof navigator !== 'undefined' &&
    Boolean(navigator.storage) &&
    typeof navigator.storage.getDirectory === 'function';
  const hasAudioWorklet =
    typeof AudioContext !== 'undefined' && typeof AudioWorkletNode !== 'undefined';

  return {
    webgpu: hasGpu,
    wasm64: probeWasm64SharedMemory(),
    sharedArrayBuffer: hasSab,
    crossOriginIsolated: isolated,
    wasmSimd: probeWasmSimd(),
    jspi: hasWasmJspi(),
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
  #videoBridge: NvdecWebCodecsBridge;
  #recompilerWorker: Worker | null = null;

  #emu: WasmNxEmulatorModule | null = null;
  #emuPtMem: WebAssembly.Memory | null = null;
  #emuRunFn: ((ctx: bigint) => void) | null = null;
  #emuStopRequested = false;
  #emuLastLogCursor = 0;
  #emuParkedResolvers = new Map<number, () => void>();
  #emuStartedThreads = new Set<number>();
  #emuPumpScheduled = false;
  #emuActiveThreadCount = 0;
  #emuFrameWaiters: Array<() => void> = [];

  #capabilities: PlatformCapabilities;
  #runMode: RunMode = 'idle';
  #paused = false;
  #rafId = 0;
  #selfTestPhase = 0;
  #fps = 0;
  #fpsFrameAccum = 0;
  #fpsWindowStart = 0;
  #lastFrameTime = 0;

  #prodKeysText = '';
  #titleKeysText = '';
  #keysMap = new Map<string, string>();
  #keysFileName: string | null = null;
  #firmwareZipBytes: Uint8Array | null = null;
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
    this.#videoBridge = new NvdecWebCodecsBridge((level, msg) => {
      this.#appendLog('GPU', level, `[nvdec] ${msg}`);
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
        `Runtime initialized (${this.#capabilities.wasm64 ? 'WASM64 i64' : 'WASM32'}, ${
          this.#capabilities.jspi ? 'JSPI fibers ready' : 'sync mode'
        }, AOT cache=${this.#aotCache.getStorageBackend().toUpperCase()}).`,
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
      activeThreads: this.#emuActiveThreadCount,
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

  async loadFiles(files: readonly File[]): Promise<void> {
    const keyFiles: File[] = [];
    const nspFiles: File[] = [];
    const nsoFiles: File[] = [];
    const zipFiles: File[] = [];

    for (const file of files) {
      const lower = file.name.toLowerCase();
      if (lower.endsWith('.keys') || lower.endsWith('.txt')) {
        keyFiles.push(file);
      } else if (lower.endsWith('.nsp')) {
        nspFiles.push(file);
      } else if (lower.endsWith('.zip')) {
        zipFiles.push(file);
      } else {
        nsoFiles.push(file);
      }
    }

    for (const kf of keyFiles) {
      await this.loadProdKeys(kf);
    }

    for (const zf of zipFiles) {
      await this.#loadFirmwareZipFile(zf);
    }

    if (nspFiles.length > 0) {
      await this.#loadNspFiles(nspFiles);
      return;
    }

    if (nsoFiles.length > 0) {
      await this.loadProgramFile(nsoFiles[0]!);
    }
  }

  async loadProdKeys(file: File): Promise<number> {
    const text = await file.text();
    const isTitleKeys = file.name.toLowerCase().includes('title');
    let added = 0;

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
        this.#keysMap.set(name, value);
        added += 1;
      }
    }

    if (added === 0) {
      this.#errorMessage = `${file.name} did not contain any valid key=hex entries.`;
      this.#appendLog('SYS', 'error', this.#errorMessage);
      this.#emitTelemetry();
      return 0;
    }

    if (isTitleKeys) {
      this.#titleKeysText = text;
    } else {
      this.#prodKeysText = text;
    }
    this.#keysFileName = file.name;
    this.#errorMessage = null;
    this.#appendLog(
      'SYS',
      'info',
      `Loaded ${added} entries from ${file.name} (${this.#keysMap.size} total keys in local memory).`,
    );
    this.#emitTelemetry();
    return added;
  }

  async #loadFirmwareZipFile(file: File): Promise<void> {
    this.#loadingMessage = `Reading firmware archive ${file.name}...`;
    this.#emitTelemetry();
    try {
      this.#firmwareZipBytes = new Uint8Array(await file.arrayBuffer());
      this.#upsertModule({
        fileName: file.name,
        format: 'FW',
        buildIdHex: 'firmware-zip',
        sizeBytes: this.#firmwareZipBytes.byteLength,
        status: 'ready',
        compileMs: null,
        detail: `Staged ${(this.#firmwareZipBytes.byteLength / (1024 * 1024)).toFixed(1)} MiB firmware ZIP for SharedFonts and timezone data.`,
      });
      this.#appendLog('SYS', 'info', `Staged firmware package ${file.name}.`);
    } finally {
      this.#loadingMessage = null;
      this.#emitTelemetry();
    }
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
        await this.#bootViaWasmNxEmulator({
          kind: 'nso',
          name: file.name,
          nsoBytes: bytes,
        });
        return;
      }

      if (pfs0Entries) {
        await this.#loadNspFiles([file]);
        return;
      }

      this.#errorMessage = `${file.name} is not a recognized NSO0 or NSP (PFS0) binary.`;
      this.#appendLog('SYS', 'error', this.#errorMessage);
    } catch (err) {
      this.#errorMessage = err instanceof Error ? err.message : String(err);
      this.#appendLog('SYS', 'error', `Failed to load ${file.name}: ${this.#errorMessage}`);
    } finally {
      this.#loadingMessage = null;
      this.#emitTelemetry();
    }
  }

  async #loadNspFiles(nspFiles: readonly File[]): Promise<void> {
    if (!this.#prodKeysText) {
      this.#errorMessage = 'Load prod.keys (and title.keys if needed) before booting an NSP package.';
      this.#appendLog('SYS', 'warn', this.#errorMessage);
      this.#emitTelemetry();
      return;
    }

    // Separate Base NSP from Update NSP (Update filenames contain [UPD] or [v...] with non-v0, or are smaller/second)
    let baseFile = nspFiles[0]!;
    let updateFile: File | null = null;
    if (nspFiles.length >= 2) {
      const sorted = [...nspFiles].sort((a, b) => {
        const aUpd = /upd|update|patch|800\]/i.test(a.name) ? 1 : 0;
        const bUpd = /upd|update|patch|800\]/i.test(b.name) ? 1 : 0;
        return aUpd - bUpd;
      });
      baseFile = sorted[0]!;
      updateFile = sorted[1]!;
    }

    this.#loadingMessage = updateFile
      ? `Decrypting ${baseFile.name} + ${updateFile.name}...`
      : `Decrypting ${baseFile.name}...`;
    this.#emitTelemetry();

    const baseBytes = new Uint8Array(await baseFile.arrayBuffer());
    const updateBytes = updateFile ? new Uint8Array(await updateFile.arrayBuffer()) : new Uint8Array(0);

    this.#upsertModule({
      fileName: baseFile.name,
      format: 'NSP',
      buildIdHex: updateFile ? 'Base + Update' : 'Base NSP',
      sizeBytes: baseBytes.byteLength + updateBytes.byteLength,
      status: 'loading',
      compileMs: null,
      detail: updateFile ? `Loading Base + ${updateFile.name}` : 'Loading Base NSP',
    });

    await this.#bootViaWasmNxEmulator({
      kind: 'nsp',
      name: baseFile.name,
      baseNsp: baseBytes,
      updateNsp: updateBytes,
    });
  }

  async #loadEmulatorModule(): Promise<WasmNxEmulatorModule> {
    const url = new URL('/wasm/wasmnx_emulator.mjs', window.location.origin).href;
    const imported = (await import(/* @vite-ignore */ url)) as { default?: EmulatorFactory };
    if (typeof imported.default !== 'function') {
      throw new Error('Failed to load /wasm/wasmnx_emulator.mjs factory. Run "pnpm run build:wasm".');
    }
    return imported.default();
  }

  #allocBytes(emu: WasmNxEmulatorModule, bytes: Uint8Array): number {
    if (bytes.byteLength === 0) {
      return 0;
    }
    const ptr = emu._malloc(bytes.byteLength);
    new Uint8Array(emu.wasmMemory.buffer, ptr, bytes.byteLength).set(bytes);
    return ptr;
  }

  #allocCString(emu: WasmNxEmulatorModule, text: string): number {
    const len = emu.lengthBytesUTF8(text) + 1;
    const ptr = emu._malloc(len);
    emu.stringToUTF8(text, ptr, len);
    return ptr;
  }

  async #bootViaWasmNxEmulator(
    target:
      | { kind: 'nso'; name: string; nsoBytes: Uint8Array }
      | { kind: 'nsp'; name: string; baseNsp: Uint8Array; updateNsp: Uint8Array },
  ): Promise<void> {
    this.stopGuestThreads();
    this.#errorMessage = null;
    await this.#audio.start();

    this.#loadingMessage = 'Starting WasmNX WASM64 runtime...';
    this.#emitTelemetry();

    const ptMem = new WebAssembly.Memory({
      initial: 1024n,
      maximum: 1024n,
      shared: true,
      address: 'i64',
    } as unknown as WebAssembly.MemoryDescriptor);
    const ptView = new BigUint64Array(ptMem.buffer);

    const emu = await this.#loadEmulatorModule();
    emu._ptView = ptView;

    const ramSize = target.kind === 'nsp' ? GUEST_RAM_BYTES_NSP : GUEST_RAM_BYTES_NSO;
    if (emu._wasmnx_emu_create(ramSize, 0) !== 1) {
      throw new Error('wasmnx_emu_create failed to allocate guest memory.');
    }

    this.#emu = emu;
    this.#emuPtMem = ptMem;
    this.#emuStopRequested = false;
    this.#emuLastLogCursor = 0;
    this.#emuParkedResolvers.clear();
    this.#emuStartedThreads.clear();
    this.#emuFrameWaiters = [];

    if (this.#firmwareZipBytes && this.#prodKeysText) {
      const fwPtr = this.#allocBytes(emu, this.#firmwareZipBytes);
      const pkPtr = this.#allocCString(emu, this.#prodKeysText);
      const fwOk = emu._wasmnx_emu_load_firmware(
        BigInt(fwPtr),
        BigInt(this.#firmwareZipBytes.byteLength),
        BigInt(pkPtr),
      );
      emu._free(fwPtr);
      emu._free(pkPtr);
      if (fwOk === 1) {
        this.#appendLog('SYS', 'info', 'Attached Switch firmware SharedFonts to pl:u.');
      }
    }

    if (target.kind === 'nso') {
      const namePtr = this.#allocCString(emu, target.name);
      const dataPtr = this.#allocBytes(emu, target.nsoBytes);
      const ok = emu._wasmnx_emu_load_nso(
        BigInt(namePtr),
        BigInt(dataPtr),
        BigInt(target.nsoBytes.byteLength),
        0x100000n,
      );
      emu._free(namePtr);
      emu._free(dataPtr);
      if (ok !== 1) {
        throw new Error(emu.UTF8ToString(Number(emu._wasmnx_emu_last_error())));
      }
    } else {
      const basePtr = this.#allocBytes(emu, target.baseNsp);
      const updPtr = this.#allocBytes(emu, target.updateNsp);
      const pkPtr = this.#allocCString(emu, this.#prodKeysText);
      const tkPtr = this.#allocCString(emu, this.#titleKeysText);
      const ok = emu._wasmnx_emu_load_nsp(
        BigInt(basePtr),
        BigInt(target.baseNsp.byteLength),
        BigInt(updPtr),
        BigInt(target.updateNsp.byteLength),
        BigInt(pkPtr),
        BigInt(tkPtr),
      );
      emu._free(basePtr);
      if (updPtr !== 0) emu._free(updPtr);
      emu._free(pkPtr);
      emu._free(tkPtr);
      if (ok !== 1) {
        throw new Error(emu.UTF8ToString(Number(emu._wasmnx_emu_last_error())));
      }
    }

    const modCount = emu._wasmnx_emu_module_count();
    this.#appendLog('SYS', 'info', `Loaded ${modCount} NSO module(s) from ${target.name}.`);

    if (emu._wasmnx_emu_build_trampolines() !== 1) {
      throw new Error('Failed to build NVN/libc interpose trampoline module.');
    }
    const trampPtr = Number(emu._wasmnx_emu_trampolines_ptr());
    const trampSz = emu._wasmnx_emu_trampolines_size();
    const trampBytes = new Uint8Array(emu.wasmMemory.buffer, trampPtr, trampSz).slice();
    const trampMeta = JSON.parse(
      emu.UTF8ToString(Number(emu._wasmnx_emu_trampolines_json())),
    ) as TrampolineMetadata;

    const compiledMods: Array<{
      index: number;
      name: string;
      wasmBytes: ArrayBuffer;
      meta: GuestModuleMeta;
    }> = [];
    let totalSlots = trampMeta.next_free_slot + 64;

    for (let i = 0; i < modCount; i += 1) {
      const modName = emu.UTF8ToString(Number(emu._wasmnx_emu_module_name(i)));
      const baseVa = emu._wasmnx_emu_module_base_va(i);
      const baseVaHex = `0x${baseVa.toString(16)}`;
      const rawPtr = Number(emu._wasmnx_emu_module_raw_ptr(i));
      const rawSz = emu._wasmnx_emu_module_raw_size(i);
      const rawCopy = new ArrayBuffer(rawSz);
      new Uint8Array(rawCopy).set(new Uint8Array(emu.wasmMemory.buffer, rawPtr, rawSz));

      this.#loadingMessage = `AOT compiling ${modName} (${i + 1}/${modCount}) @ ${baseVaHex}...`;
      this.#upsertModule({
        fileName: modName,
        format: 'NSO0',
        buildIdHex: baseVaHex,
        sizeBytes: rawSz,
        status: 'loading',
        compileMs: null,
        detail: 'Checking OPFS AOT cache / recompiling AArch64 to WASM64...',
      });
      this.#emitTelemetry();

      const resp = await this.#runRecompilerWorker(modName, rawCopy, baseVaHex);
      this.#aotCachedEntries = await this.#aotCache.listEntries();

      if (!resp.ok || !resp.wasmBytes || !resp.metadataJson) {
        throw new Error(resp.error ?? `AOT recompilation failed for ${modName}`);
      }

      const meta = JSON.parse(resp.metadataJson) as GuestModuleMeta;
      totalSlots += meta.functions.length;
      compiledMods.push({
        index: i,
        name: modName,
        wasmBytes: resp.wasmBytes,
        meta,
      });

      this.#upsertModule({
        fileName: modName,
        format: 'NSO0',
        buildIdHex: resp.buildIdHex.slice(0, 16) || baseVaHex,
        sizeBytes: resp.wasmBytes.byteLength,
        status: resp.cacheHit ? 'cached' : 'recompiled',
        compileMs: Math.round(resp.elapsedMs),
        detail: `${resp.cacheHit ? 'OPFS cache hit' : 'Recompiled'} (${meta.functions.length} funcs, ${(
          resp.wasmBytes.byteLength /
          (1024 * 1024)
        ).toFixed(2)} MiB) in ${Math.round(resp.elapsedMs)} ms`,
      });
      this.#appendLog(
        'AOT',
        'info',
        `${modName}: ${resp.cacheHit ? 'cache hit' : 'recompiled'} (${meta.functions.length} funcs) in ${Math.round(
          resp.elapsedMs,
        )} ms.`,
      );
    }

    this.#loadingMessage = `Instantiating ${compiledMods.length} WASM64 module(s)...`;
    this.#emitTelemetry();

    const dispatchTable = new WebAssembly.Table({ initial: totalSlots, element: 'anyfunc' });
    let cachedDv = new DataView(emu.wasmMemory.buffer);
    const getDv = (): DataView => {
      if (cachedDv.buffer !== emu.wasmMemory.buffer) {
        cachedDv = new DataView(emu.wasmMemory.buffer);
      }
      return cachedDv;
    };
    const wa = WebAssembly as unknown as WasmJspiNamespace;
    const useJspi = typeof wa.Suspending === 'function' && typeof wa.promising === 'function';
    const presentHookId = trampMeta.present_hook_id ?? -1;

    const envImports: WebAssembly.ModuleImports = {
      ram: emu.wasmMemory,
      pt: ptMem,
      dispatch: dispatchTable,
      svc: emu._wasmnx_host_svc,
      resolve_pc: emu._wasmnx_host_resolve_pc,
      interpose: emu._wasmnx_host_interpose,
      mem_read_slow: emu._wasmnx_host_mem_read_slow,
      mem_write_slow: emu._wasmnx_host_mem_write_slow,
      mem_read_128: emu._wasmnx_host_mem_read_128,
      mem_write_128: emu._wasmnx_host_mem_write_128,
      excl_read: emu._wasmnx_host_excl_read,
      excl_write: emu._wasmnx_host_excl_write,
      excl_read_128: emu._wasmnx_host_excl_read_128,
      excl_write_128: emu._wasmnx_host_excl_write_128,
      excl_clear: emu._wasmnx_host_excl_clear,
      get_cntpct: emu._wasmnx_host_get_cntpct,
      data_cache_op: emu._wasmnx_host_data_cache_op,
      exception: emu._wasmnx_host_exception_raised,
      fallback_block: emu._wasmnx_host_fallback_block,
      fp_helper: emu._wasmnx_host_fp_helper,
      vec_helper: emu._wasmnx_host_vec_helper,
    };

    if (useJspi && wa.Suspending) {
      const Suspending = wa.Suspending;

      envImports.svc = new Suspending((ctxBig: bigint, imm: number) => {
        (emu._wasmnx_host_svc as (c: bigint, i: number) => void)(ctxBig, imm);
        if (imm === 0x09 || imm === 0x0a || imm === 0x1b || imm === 0x1d || imm === 0x11) {
          this.#scheduleJspiPump();
        }
        const dv = getDv();
        if (this.#emuStopRequested) {
          dv.setUint32(Number(ctxBig) + CPU_CTX_OFFSETS.HALT_REASON, 1, true);
          return undefined;
        }
        const maybePark = (): Promise<void> | undefined => {
          const hr = getDv().getUint32(Number(ctxBig) + CPU_CTX_OFFSETS.HALT_REASON, true);
          if (hr === 3) {
            const tIdx = this.#findThreadIdx(ctxBig);
            return new Promise<void>((resolve) => {
              this.#emuParkedResolvers.set(tIdx, resolve);
              this.#scheduleJspiPump();
            });
          }
          return undefined;
        };
        if (imm === 0x21 && emu._wasmnx_emu_video_pending_count() > 0) {
          return this.#videoBridge
            .drainPending(emu, this.#gpu, () => this.#drainGpuCommandsOnly())
            .then(() => maybePark());
        }
        return maybePark();
      }) as unknown as WebAssembly.ImportValue;

      envImports.interpose = new Suspending((ctxBig: bigint, hookId: number) => {
        (emu._wasmnx_host_interpose as (c: bigint, h: number) => void)(ctxBig, hookId);
        if (this.#emuStopRequested) {
          getDv().setUint32(Number(ctxBig) + CPU_CTX_OFFSETS.HALT_REASON, 1, true);
          return undefined;
        }
        // Drain GPU/audio and pace to display VSync on nvnQueuePresentTexture
        if (hookId === presentHookId) {
          this.#drainGuestOutputs();
          return new Promise<void>((resolve) => {
            this.#emuFrameWaiters.push(resolve);
            this.#scheduleJspiPump();
          });
        }
        return undefined;
      }) as unknown as WebAssembly.ImportValue;
    }

    const trampInst = (await WebAssembly.instantiate(trampBytes, { env: envImports })).instance;
    for (const entry of trampMeta.entries) {
      const fn = trampInst.exports[entry.export];
      if (typeof fn === 'function') {
        dispatchTable.set(entry.slot, fn);
      }
    }

    let nextSlot = trampMeta.next_free_slot;
    let entryInst: WebAssembly.Instance | null = null;
    for (const cm of compiledMods) {
      const inst = (await WebAssembly.instantiate(cm.wasmBytes, { env: envImports })).instance;
      if (cm.index === 0) {
        entryInst = inst;
      }
      for (const fn of cm.meta.functions) {
        const mvFn = inst.exports[fn.dispatch_export];
        if (typeof mvFn === 'function') {
          dispatchTable.set(nextSlot, mvFn);
          emu._wasmnx_emu_register_dispatch(BigInt(fn.vaddr), nextSlot);
          nextSlot += 1;
        }
      }
    }

    if (!entryInst || typeof entryInst.exports.run !== 'function') {
      throw new Error('Recompiled entry WASM module does not export run(ctx).');
    }

    const ctxPtr = emu._wasmnx_emu_main_ctx_ptr();
    const entryPc = emu._wasmnx_emu_entry_pc();
    getDv().setBigUint64(Number(ctxPtr) + CPU_CTX_OFFSETS.PC, entryPc, true);

    this.#runMode = 'guest';
    this.#paused = false;
    this.#loadingMessage = null;
    this.#emuActiveThreadCount = emu._wasmnx_emu_thread_count();
    this.#appendLog(
      'SYS',
      'info',
      `Booting ${target.name} at PC=0x${entryPc.toString(16)} (${useJspi ? 'WASM64+JSPI' : 'WASM64 sync'}).`,
    );
    this.#emitTelemetry();

    if (useJspi && wa.promising) {
      const promisingRun = wa.promising(
        entryInst.exports.run as (...args: never[]) => unknown,
      ) as (ctx: bigint) => Promise<void>;
      this.#emuRunFn = (ctx: bigint) => {
        void promisingRun(ctx);
      };
      this.#emuStartedThreads.add(0);
      void promisingRun(ctxPtr)
        .then(() => {
          this.#drainGuestOutputs();
          this.#emuStopRequested = true;
          this.#wakeAllParked(1);
          if (this.#runMode === 'guest') {
            this.#runMode = 'idle';
          }
          this.#emuActiveThreadCount = 0;
          this.#appendLog('SYS', 'info', `${target.name} main thread exited.`);
          this.#emitTelemetry();
        })
        .catch((err) => {
          this.#errorMessage = err instanceof Error ? err.message : String(err);
          this.#appendLog('SYS', 'error', `Guest execution trap: ${this.#errorMessage}`);
          this.#emuStopRequested = true;
          this.#runMode = 'idle';
          this.#emitTelemetry();
        });
    } else {
      const syncRun = entryInst.exports.run as (ctx: bigint) => void;
      this.#emuRunFn = syncRun;
      if (target.kind === 'nsp') {
        this.#appendLog(
          'SYS',
          'warn',
          'Browser lacks WebAssembly JSPI (Chrome 137+ recommended for multi-threaded NSPs); running single-thread step.',
        );
      }
      try {
        syncRun(ctxPtr);
        this.#drainGuestOutputs();
        this.#appendLog('SYS', 'info', `${target.name} finished synchronous execution.`);
      } catch (err) {
        this.#errorMessage = err instanceof Error ? err.message : String(err);
        this.#appendLog('SYS', 'error', `Guest execution trap: ${this.#errorMessage}`);
      }
      this.#runMode = 'idle';
      this.#emuActiveThreadCount = 0;
      this.#emitTelemetry();
    }
  }

  #findThreadIdx(ctxBig: bigint): number {
    const emu = this.#emu;
    if (!emu) return -1;
    const count = emu._wasmnx_emu_thread_count();
    for (let i = 0; i < count; i += 1) {
      if (emu._wasmnx_emu_thread_ctx_ptr(i) === ctxBig) {
        return i;
      }
    }
    return -1;
  }

  #scheduleJspiPump(): void {
    if (this.#emuPumpScheduled) {
      return;
    }
    this.#emuPumpScheduled = true;
    queueMicrotask(() => this.#pumpJspiScheduler());
  }

  #pumpJspiScheduler(): void {
    this.#emuPumpScheduled = false;
    const emu = this.#emu;
    if (!emu || this.#emuStopRequested || this.#paused) {
      return;
    }

    const count = emu._wasmnx_emu_thread_count();
    this.#emuActiveThreadCount = count;
    const dv = new DataView(emu.wasmMemory.buffer);

    for (let i = 0; i < count; i += 1) {
      if (this.#emuStartedThreads.has(i)) continue;
      if (emu._wasmnx_emu_thread_state(i) === 1 && this.#emuRunFn) {
        this.#emuStartedThreads.add(i);
        const tCtx = emu._wasmnx_emu_thread_ctx_ptr(i);
        this.#emuRunFn(tCtx);
      }
    }

    emu._wasmnx_emu_poll_scheduler(0);
    let wokeAny = false;
    for (const [tIdx, resolve] of Array.from(this.#emuParkedResolvers.entries())) {
      if (emu._wasmnx_emu_thread_state(tIdx) === 1) {
        this.#emuParkedResolvers.delete(tIdx);
        const tCtx = emu._wasmnx_emu_thread_ctx_ptr(tIdx);
        dv.setUint32(Number(tCtx) + CPU_CTX_OFFSETS.HALT_REASON, 0, true);
        resolve();
        wokeAny = true;
      }
    }

    // During boot / asset loading (no frame waiter blocking on VSync), advance timed sleeps
    // on a macrotask so guest threads make rapid progress without blocking the UI thread.
    if (!wokeAny && this.#emuParkedResolvers.size > 0 && this.#emuFrameWaiters.length === 0) {
      let anyActive = false;
      for (let i = 0; i < count; i += 1) {
        if (emu._wasmnx_emu_thread_state(i) === 1 && !this.#emuParkedResolvers.has(i)) {
          anyActive = true;
          break;
        }
      }
      if (!anyActive) {
        setTimeout(() => {
          if (!this.#emu || this.#emuStopRequested || this.#paused) return;
          if (this.#emuFrameWaiters.length > 0) return;
          if (this.#emu._wasmnx_emu_poll_scheduler(1) > 0) {
            this.#scheduleJspiPump();
          }
        }, 0);
      }
    }
  }

  #wakeAllParked(haltReason: number): void {
    const emu = this.#emu;
    const dv = emu ? new DataView(emu.wasmMemory.buffer) : null;
    for (const [tIdx, resolve] of this.#emuParkedResolvers) {
      if (emu && dv) {
        const tCtx = emu._wasmnx_emu_thread_ctx_ptr(tIdx);
        dv.setUint32(Number(tCtx) + CPU_CTX_OFFSETS.HALT_REASON, haltReason, true);
      }
      resolve();
    }
    this.#emuParkedResolvers.clear();
    const waiters = this.#emuFrameWaiters;
    this.#emuFrameWaiters = [];
    for (const w of waiters) {
      w();
    }
  }

  #drainGpuCommandsOnly(): void {
    const emu = this.#emu;
    if (!emu || !this.#gpu.isReady) return;
    const gpuBytes = emu._wasmnx_emu_drain_gpu_cmds();
    if (gpuBytes > 16) {
      const gpuPtr = Number(emu._wasmnx_emu_gpu_cmds_ptr());
      const ramBytes = new Uint8Array(emu.wasmMemory.buffer);
      try {
        this.#gpu.executeStream(emu.wasmMemory.buffer, ramBytes, gpuPtr, gpuBytes);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        this.#appendLog('GPU', 'error', `WebGPU executeStream fault: ${msg}`);
      }
    }
  }

  #drainGuestOutputs(): void {
    const emu = this.#emu;
    if (!emu) return;

    // 1. Drain binary GpuCmdStream directly out of WASM64 linear memory into WebGPU
    const gpuBytes = emu._wasmnx_emu_drain_gpu_cmds();
    if (gpuBytes > 16 && this.#gpu.isReady) {
      const gpuPtr = Number(emu._wasmnx_emu_gpu_cmds_ptr());
      const ramBytes = new Uint8Array(emu.wasmMemory.buffer);
      try {
        this.#gpu.executeStream(emu.wasmMemory.buffer, ramBytes, gpuPtr, gpuBytes);
        this.#countPresentedFrame();
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        this.#appendLog('GPU', 'error', `WebGPU executeStream fault: ${msg}`);
      }
    }

    // 2. Drain live stereo PCM audio into AudioWorklet ring
    const audioFrames = emu._wasmnx_emu_drain_audio_f32(2048);
    if (audioFrames > 0) {
      const audioPtr = Number(emu._wasmnx_emu_audio_ptr());
      const samples = new Float32Array(emu.wasmMemory.buffer, audioPtr, audioFrames * 2);
      this.#audio.writeInterleavedPcm(samples);
    }

    // 3. Forward newly emitted Horizon logs (lm::ILogger / svcOutputDebugString)
    const logCount = emu._wasmnx_emu_log_count();
    while (this.#emuLastLogCursor < logCount) {
      const line = emu.UTF8ToString(Number(emu._wasmnx_emu_get_log(this.#emuLastLogCursor)));
      this.#emuLastLogCursor += 1;
      if (line.trim().length > 0) {
        this.#appendLog('SVC', 'info', line.trim());
      }
    }
  }

  #runRecompilerWorker(
    fileName: string,
    arrayBuf: ArrayBuffer,
    baseVaddr: string,
  ): Promise<RecompileNsoResponse> {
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
          baseVaddr,
          recompilerVersion: RECOMPILER_CACHE_VERSION,
        },
        [copy],
      );
    });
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
    if (this.#paused) {
      void this.#audio.pause();
    } else {
      void this.#audio.resume();
      this.#scheduleJspiPump();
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
    this.#emuStopRequested = true;
    this.#wakeAllParked(1);
    this.#videoBridge.dispose();
    if (this.#emu) {
      try {
        this.#emu._wasmnx_emu_destroy();
      } catch {
        // Ignore teardown faults on aborted runtimes.
      }
      this.#emu = null;
    }
    this.#emuPtMem = null;
    this.#emuRunFn = null;
    this.#emuActiveThreadCount = 0;
    void this.#emuPtMem;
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

      const pad = this.#hid.poll();

      if (this.#runMode === 'guest' && !this.#paused && this.#emu) {
        this.#emu._wasmnx_emu_set_pad_input(
          BigInt(pad.buttons >>> 0),
          pad.stickLX,
          pad.stickLY,
          pad.stickRX,
          pad.stickRY,
        );
        this.#emu._wasmnx_emu_signal_vsync();
        this.#emu._wasmnx_emu_poll_scheduler(1);
        this.#drainGuestOutputs();

        const waiters = this.#emuFrameWaiters;
        this.#emuFrameWaiters = [];
        for (const w of waiters) {
          w();
        }
        this.#scheduleJspiPump();
      } else if (this.#runMode === 'self-test-loop' && !this.#paused && this.#gpu.isReady) {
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
    this.#videoBridge.dispose();
    this.#recompilerWorker?.terminate();
    this.#recompilerWorker = null;
    this.#hid.detach(window);
    void this.#audio.stop();
    this.#gpu.destroy();
  }
}
