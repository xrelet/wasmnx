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
  KeyVault,
  isLikelyTitleKeysText,
  type VaultSummary,
} from './key_vault';
import {
  CPU_CTX_OFFSETS,
  GuestMemorySpace,
  HID_SHMEM_OFFSET,
  parseNsoHeader,
  probeWasm64SharedMemory,
  probeWasmSimd,
} from './memory_layout';
import {
  TitleLibrary,
  base64ToBytes,
  buildMetadataPfs0Slice,
  normalizeTitleId,
  readPfs0HeaderFromBlob,
  type ExtractedTitleMeta,
  type LibraryScanProgress,
  type NspMetadataExtractor,
  type VgcStatus,
  type VgcTitleRecord,
} from './title_library';
import type {
  RecompileNsoResponse,
  RecompileStage,
  RecompileWorkerMessage,
} from './recompiler_worker';

export type { VgcStatus, VgcTitleRecord };

export interface SystemAppletDescriptor {
  id: string;
  programId: bigint;
  label: string;
  shortName: string;
}

export const SYSTEM_APPLETS: readonly SystemAppletDescriptor[] = [
  { id: 'qlaunch', programId: 0x0100000000001000n, label: 'Home Menu', shortName: 'qlaunch' },
  { id: 'swkbd', programId: 0x0100000000001008n, label: 'Keyboard (swkbd)', shortName: 'swkbd' },
  { id: 'miiEdit', programId: 0x0100000000001009n, label: 'Mii Editor', shortName: 'miiEdit' },
  { id: 'playerSelect', programId: 0x0100000000001007n, label: 'Player Select', shortName: 'playerSelect' },
  { id: 'controller', programId: 0x0100000000001003n, label: 'Controller', shortName: 'controller' },
  { id: 'error', programId: 0x0100000000001005n, label: 'Error', shortName: 'error' },
] as const;

export interface LibrarySnapshot {
  mountedFolderName: string | null;
  savedFolderName: string | null;
  hasSavedFolderHandle: boolean;
  supportsDirectoryPicker: boolean;
  scanning: boolean;
  scanDetail: string | null;
  titles: readonly VgcTitleRecord[];
}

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
  source: 'SYS' | 'SVC' | 'GPU' | 'AOT' | 'HID' | 'DEV';
  level: 'info' | 'warn' | 'error';
  message: string;
}

export interface DevTelemetrySnapshot {
  enabled: boolean;
  svcCount: number;
  interposeCount: number;
  wasmHeapBytes: number;
  videoPending: number;
  phaseTimingsMs: Readonly<Record<string, number>>;
  lastErrorDetail: string | null;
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

export type BootPhase = 'reading' | 'decrypting' | 'compiling' | 'instantiating' | 'starting';

export type BootModuleStage =
  | 'queued'
  | 'cache-check'
  | 'loading-compiler'
  | 'compiling'
  | 'caching'
  | 'cached'
  | 'instantiating'
  | 'ready'
  | 'error';

export interface BootModuleProgress {
  name: string;
  baseVa: string;
  sizeBytes: number;
  stage: BootModuleStage;
  cacheHit: boolean;
  elapsedMs: number | null;
  funcCount: number | null;
  wasmBytes: number | null;
}

export interface BootProgressState {
  active: boolean;
  title: string;
  phase: BootPhase;
  detail: string;
  percent: number;
  startedAtMs: number;
  modules: readonly BootModuleProgress[];
}

export interface TelemetrySnapshot {
  runMode: RunMode;
  paused: boolean;
  muted: boolean;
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
  bootProgress: BootProgressState;
  vault: VaultSummary;
  library: LibrarySnapshot;
  dev: DevTelemetrySnapshot;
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
  egl_swap_hook_id?: number;
  vk_present_hook_id?: number;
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
  getExceptionMessage?: (ex: unknown) => [string, string];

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
  _wasmnx_emu_begin_load_nsp_streamed?(
    baseSize: bigint,
    updateSize: bigint,
    prodKeysPtr: bigint,
    titleKeysPtr: bigint,
  ): number;
  _wasmnx_emu_step_load_nsp_streamed?(): number;
  _wasmnx_emu_blob_pending?(): number;
  _wasmnx_emu_blob_pending_id?(): number;
  _wasmnx_emu_blob_pending_offset?(): bigint;
  _wasmnx_emu_blob_pending_size?(): number;
  _wasmnx_emu_blob_staging_ptr?(size: number): bigint;
  _wasmnx_emu_blob_feed_chunk?(blobId: number, offset: bigint, actualSize: number): number;
  _wasmnx_emu_retry_pending_svc?(ctxPtr: bigint): number;
  _wasmnx_emu_load_firmware(zipPtr: bigint, zipSize: bigint, prodKeysPtr: bigint): number;
  _wasmnx_emu_load_firmware_applet?(
    programId: bigint,
    zipPtr: bigint,
    zipLen: bigint,
    prodKeysPtr: bigint,
  ): number;
  _wasmnx_emu_register_vgc_title?(
    titleId: bigint,
    version: number,
    inserted: number,
    namePtr: bigint,
    authorPtr: bigint,
    verPtr: bigint,
    nacpPtr: bigint,
    nacpLen: number,
    iconPtr: bigint,
    iconLen: number,
  ): number;
  _wasmnx_emu_register_title?(
    titleId: bigint,
    namePtr: bigint,
    authorPtr: bigint,
    verPtr: bigint,
    iconPtr: bigint,
    iconLen: number,
  ): number;
  _wasmnx_emu_register_title_from_nsp?(
    nspPtr: bigint,
    nspLen: bigint,
    prodKeysPtr: bigint,
  ): number;
  _wasmnx_emu_clear_titles?(): void;
  _wasmnx_emu_extract_nsp_metadata?(
    nspPtr: bigint,
    nspLen: bigint,
    prodKeysPtr: bigint,
  ): number;
  _wasmnx_emu_extracted_meta_json?(): bigint;
  _wasmnx_emu_extracted_cnmt_ptr?(): bigint;
  _wasmnx_emu_extracted_cnmt_size?(): number;
  _wasmnx_emu_extracted_nacp_ptr?(): bigint;
  _wasmnx_emu_extracted_nacp_size?(): number;
  _wasmnx_emu_extracted_icon_ptr?(): bigint;
  _wasmnx_emu_extracted_icon_size?(): number;
  _wasmnx_emu_requested_launch_title_id?(): bigint;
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

const COMPILE_STAGE_WEIGHTS: Record<BootModuleStage, number> = {
  queued: 0,
  'cache-check': 0.15,
  'loading-compiler': 0.25,
  compiling: 0.5,
  caching: 0.9,
  cached: 1,
  instantiating: 1,
  ready: 1,
  error: 1,
};

function createIdleBootProgress(): BootProgressState {
  return {
    active: false,
    title: '',
    phase: 'reading',
    detail: '',
    percent: 0,
    startedAtMs: 0,
    modules: [],
  };
}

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
  #vault = new KeyVault();
  #titleLibrary = new TitleLibrary();
  #hid = new HidDriver();
  #audio = new AudrenSink();
  #videoBridge: NvdecWebCodecsBridge;

  #libraryScanning = false;
  #libraryScanDetail: string | null = null;
  #pendingLaunchTitleId = 0n;
  #stagedNspPair: { baseFile: File; updateFile: File | null } | null = null;
  #activeBlobs: Array<Blob | null> = [];
  #inFlightBlobReads = new Map<string, Promise<Uint8Array>>();

  #workerPool: Worker[] = [];
  #activeWorkerAbortFns = new Set<() => void>();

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
  #emuSliceStartMs = 0;
  #emuSliceCheckCounter = 0;
  #macrotaskChannel: MessageChannel | null = null;
  #macrotaskQueue: Array<() => void> = [];

  #capabilities: PlatformCapabilities;
  #runMode: RunMode = 'idle';
  #paused = false;
  #muted = false;
  #devMode = false;
  #verboseTrace = false;
  #audioUnlockHandler: (() => void) | null = null;
  #phaseTimingsMs: Record<string, number> = {};
  #lastErrorDetail: string | null = null;
  #bootStartedAtMs = 0;
  #firstPresentLogged = false;
  #rafId = 0;
  #selfTestPhase = 0;
  #fps = 0;
  #fpsFrameAccum = 0;
  #fpsWindowStart = 0;
  #lastFrameTime = 0;

  #prodKeysText = '';
  #titleKeysText = '';
  #keysFileName: string | null = null;
  #firmwareZipBytes: Uint8Array | null = null;
  #aotCachedEntries: AotCacheEntryMeta[] = [];
  #loadedModules: LoadedModuleInfo[] = [];
  #logs: LogEntry[] = [];
  #lastLogKey = '';
  #lastLogBase = '';
  #lastLogRepeat = 1;
  #nextLogId = 1;
  #nextRequestId = 1;

  #bootGeneration = 0;
  #bootProgress: BootProgressState = createIdleBootProgress();
  #loadingMessage: string | null = null;
  #errorMessage: string | null = null;
  #lastGuestCrashLine: string | null = null;
  #inspectorVisible = false;

  #telemetryListeners = new Set<HostListener>();
  #logListeners = new Set<LogListener>();
  #moduleListeners = new Set<ModuleListener>();

  constructor(canvas: HTMLCanvasElement) {
    this.#capabilities = detectPlatformCapabilities();
    this.#gpu = new WebGpuExecutor(
      canvas,
      (syncId, value) => {
        if (this.#verboseTrace) {
          this.#appendLog('GPU', 'info', `SignalSync #${syncId} = ${value.toString()}`);
        }
      },
      (errorMsg) => {
        this.#handleGpuError(errorMsg);
      },
    );
    this.#videoBridge = new NvdecWebCodecsBridge((level, msg) => {
      this.#appendLog('GPU', level, `[nvdec] ${msg}`);
    });
    this.#devMode = this.#loadInitialDevMode();
    this.#verboseTrace = this.#loadInitialVerboseTrace();
  }

  #loadInitialVerboseTrace(): boolean {
    try {
      if (typeof window !== 'undefined') {
        const params = new URLSearchParams(window.location.search);
        return params.get('trace') === '1';
      }
    } catch {
      // Ignore storage/location restrictions.
    }
    return false;
  }

  #loadInitialDevMode(): boolean {
    try {
      if (typeof window !== 'undefined') {
        const params = new URLSearchParams(window.location.search);
        if (params.get('dev') === '1' || params.get('debug') === '1') {
          return true;
        }
        return window.localStorage.getItem('wasmnx.devMode') === '1';
      }
    } catch {
      // Ignore storage restrictions.
    }
    return false;
  }

  #formatError(err: unknown): string {
    let msg: string;
    const wasmExceptionCtor =
      typeof WebAssembly !== 'undefined'
        ? (WebAssembly as unknown as { Exception?: new (...args: never[]) => object }).Exception
        : undefined;
    if (err instanceof Error) {
      msg = err.message;
      this.#lastErrorDetail = err.stack ?? err.message;
    } else if (wasmExceptionCtor && err instanceof wasmExceptionCtor) {
      let decoded: string | null = null;
      const emu = this.#emu;
      if (emu && typeof emu.getExceptionMessage === 'function') {
        try {
          const [type, message] = emu.getExceptionMessage(err);
          decoded = `WASM C++ exception (${type || 'unknown'}): ${message || 'no message'}`;
        } catch {
          decoded = null;
        }
      }
      if (!decoded && emu) {
        try {
          const lastErr = emu.UTF8ToString(Number(emu._wasmnx_emu_last_error()));
          if (lastErr && lastErr !== 'not initialized') {
            decoded = `WASM C++ exception: ${lastErr}`;
          }
        } catch {
          // Ignore error lookup failures.
        }
      }
      msg = decoded ?? 'Unhandled WebAssembly.Exception in WASM runtime.';
      this.#lastErrorDetail = msg;
    } else {
      msg = String(err);
      this.#lastErrorDetail = msg;
    }
    if (this.#devMode && typeof console !== 'undefined') {
      console.error('[WasmNX DEV] Error:', msg, err);
    }
    return msg;
  }

  async initialize(): Promise<TelemetrySnapshot> {
    this.#hid.attach(window);
    if (typeof window !== 'undefined' && !this.#audioUnlockHandler) {
      this.#audioUnlockHandler = () => {
        if (!this.#paused) {
          void this.#audio.resume().catch(() => {});
        }
      };
      window.addEventListener('pointerdown', this.#audioUnlockHandler, { passive: true });
      window.addEventListener('keydown', this.#audioUnlockHandler, { passive: true });
    }
    await this.#aotCache.init();
    this.#aotCachedEntries = await this.#aotCache.listEntries();

    await this.#vault.init();
    const hydrated = await this.#vault.loadHydrated();
    this.#applyHydratedVault(hydrated);

    try {
      await this.#withScanExtractor(async (extractor) => {
        await this.#titleLibrary.init(extractor);
      });
      const initialVgcCount = this.#titleLibrary.getTitles().length;
      if (initialVgcCount > 0) {
        const mounted = this.#titleLibrary.getMountedFolderName();
        this.#appendLog(
          'SYS',
          'info',
          mounted
            ? `Mounted Game Folder "${mounted}" (${initialVgcCount} Virtual Game Card${initialVgcCount === 1 ? '' : 's'}).`
            : `Loaded ${initialVgcCount} cached Virtual Game Card${initialVgcCount === 1 ? '' : 's'}.`,
        );
      }
    } catch (err) {
      this.#appendLog('SYS', 'warn', `Title library initialization skipped: ${this.#formatError(err)}`);
    }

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

  #applyHydratedVault(hydrated: Awaited<ReturnType<KeyVault['loadHydrated']>>): void {
    const s = hydrated.summary;
    if (hydrated.prodKeysText) {
      this.#prodKeysText = hydrated.prodKeysText;
      this.#keysFileName = s.prodKeysFileName;
    }
    if (hydrated.titleKeysText) {
      this.#titleKeysText = hydrated.titleKeysText;
    }
    if (hydrated.firmwareBytes && hydrated.firmwareBytes.byteLength > 0) {
      this.#firmwareZipBytes = hydrated.firmwareBytes;
      const fwName = s.firmwareFileName ?? 'firmware.zip';
      this.#upsertModule({
        fileName: fwName,
        format: 'FW',
        buildIdHex: 'local-vault',
        sizeBytes: hydrated.firmwareBytes.byteLength,
        status: 'ready',
        compileMs: null,
        detail: `Restored ${(hydrated.firmwareBytes.byteLength / (1024 * 1024)).toFixed(1)} MiB firmware archive from local vault.`,
      });
    }

    const restoredParts: string[] = [];
    if (s.keysPersisted) {
      const mkTag =
        s.highestMasterKeyGen !== null
          ? ` (mk 0x${s.highestMasterKeyGen.toString(16).padStart(2, '0')})`
          : '';
      const tkTag = s.titleKeyCount > 0 ? ` + ${s.titleKeyCount} title key(s)` : '';
      restoredParts.push(`${s.rootKeyCount} persisted root keys${mkTag}${tkTag}`);
    } else if (s.titleKeyCount > 0) {
      restoredParts.push(`${s.titleKeyCount} persisted title key(s)`);
    }
    if (s.firmwarePersisted && s.firmwareFileName) {
      restoredParts.push(s.firmwareFileName);
    }
    if (restoredParts.length > 0) {
      this.#appendLog('SYS', 'info', `Restored ${restoredParts.join(' and ')} from local vault.`);
    }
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
    const vault = this.#vault.getSummary();
    return {
      runMode: this.#runMode,
      paused: this.#paused,
      muted: this.#muted,
      fps: this.#fps,
      activeThreads: this.#emuActiveThreadCount,
      keysLoadedCount: vault.rootKeyCount + vault.titleKeyCount,
      keysFileName: this.#keysFileName ?? vault.prodKeysFileName,
      aotBackend: this.#aotCache.getStorageBackend(),
      aotCachedCount: this.#aotCachedEntries.length,
      capabilities: this.#capabilities,
      gpu: this.#gpu.getStats(),
      audio: this.#audio.getStats(),
      hid: this.#hid.getLastSnapshot(),
      bootProgress: {
        ...this.#bootProgress,
        modules: this.#bootProgress.modules.map((m) => ({ ...m })),
      },
      vault,
      library: {
        mountedFolderName: this.#titleLibrary.getMountedFolderName(),
        savedFolderName: this.#titleLibrary.getSavedFolderName(),
        hasSavedFolderHandle: this.#titleLibrary.hasSavedFolderHandle(),
        supportsDirectoryPicker: this.#titleLibrary.supportsDirectoryPicker(),
        scanning: this.#libraryScanning,
        scanDetail: this.#libraryScanDetail,
        titles: this.#titleLibrary.getTitles(),
      },
      dev: {
        enabled: this.#devMode,
        svcCount: this.#emu ? Number(this.#emu._wasmnx_emu_svc_count()) : 0,
        interposeCount: this.#emu ? Number(this.#emu._wasmnx_emu_interpose_count()) : 0,
        wasmHeapBytes: this.#emu ? this.#emu.wasmMemory.buffer.byteLength : 0,
        videoPending: this.#emu ? this.#emu._wasmnx_emu_video_pending_count() : 0,
        phaseTimingsMs: { ...this.#phaseTimingsMs },
        lastErrorDetail: this.#lastErrorDetail,
      },
      loadingMessage: this.#loadingMessage,
      errorMessage: this.#errorMessage,
    };
  }

  setDevMode(enabled: boolean): void {
    if (this.#devMode === enabled) {
      return;
    }
    this.#devMode = enabled;
    try {
      window.localStorage.setItem('wasmnx.devMode', enabled ? '1' : '0');
    } catch {
      // Ignore storage errors.
    }
    if (this.#emu) {
      this.#emu._wasmnx_emu_set_trace(this.#verboseTrace ? 1 : 0);
    }
    this.#appendLog(
      'DEV',
      'info',
      enabled
        ? 'Dev telemetry enabled: phase timings, runtime counters, and console mirroring active.'
        : 'Dev telemetry disabled.',
    );
    this.#emitTelemetry();
  }

  toggleDevMode(): void {
    this.setDevMode(!this.#devMode);
  }

  exportDiagnosticsJson(): string {
    const snap = this.getTelemetry();
    const safeReport = {
      capturedAtIso: new Date().toISOString(),
      userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : 'unknown',
      runMode: snap.runMode,
      paused: snap.paused,
      fps: snap.fps,
      activeThreads: snap.activeThreads,
      capabilities: snap.capabilities,
      vault: {
        keysPersisted: snap.vault.keysPersisted,
        rootKeyCount: snap.vault.rootKeyCount,
        rootKeyNames: snap.vault.rootKeyNames,
        highestMasterKeyGen: snap.vault.highestMasterKeyGen,
        titleKeyCount: snap.vault.titleKeyCount,
        firmwarePersisted: snap.vault.firmwarePersisted,
        firmwareFileName: snap.vault.firmwareFileName,
        firmwareByteLength: snap.vault.firmwareByteLength,
      },
      gpu: snap.gpu,
      audio: snap.audio,
      dev: snap.dev,
      errorMessage: snap.errorMessage,
      modules: this.#loadedModules,
      logs: this.#logs.slice(-250),
    };
    return JSON.stringify(safeReport, null, 2);
  }

  clearError(): void {
    if (this.#errorMessage !== null) {
      this.#errorMessage = null;
      this.#emitTelemetry();
    }
  }

  clearLogs(): void {
    this.#logs = [];
    this.#lastLogKey = '';
    this.#lastLogBase = '';
    this.#lastLogRepeat = 1;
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

  async forgetKeys(): Promise<void> {
    await this.#vault.clearKeys();
    this.#prodKeysText = '';
    this.#titleKeysText = '';
    this.#keysFileName = null;
    this.#appendLog('SYS', 'info', 'Removed persisted keys from local vault.');
    this.#emitTelemetry();
  }

  async forgetFirmware(): Promise<void> {
    await this.#vault.clearFirmware();
    this.#firmwareZipBytes = null;
    this.#loadedModules = this.#loadedModules.filter((m) => m.format !== 'FW');
    for (const listener of this.#moduleListeners) {
      listener(this.#loadedModules);
    }
    this.#appendLog('SYS', 'info', 'Removed persisted firmware archive from local vault.');
    this.#emitTelemetry();
  }

  setMuted(muted: boolean): void {
    if (this.#muted === muted) {
      return;
    }
    this.#muted = muted;
    this.#audio.setVolume(muted ? 0 : 0.8);
    this.#appendLog('SYS', 'info', muted ? 'Audio muted.' : 'Audio unmuted.');
    this.#emitTelemetry();
  }

  toggleMute(): void {
    this.setMuted(!this.#muted);
  }

  abortBoot(): void {
    if (!this.#bootProgress.active) {
      return;
    }
    this.#bootGeneration += 1;
    this.#terminateWorkerPool();
    this.stopGuestThreads();
    this.#bootProgress = createIdleBootProgress();
    this.#loadingMessage = null;
    this.#runMode = 'idle';
    this.#appendLog('SYS', 'warn', 'Boot cancelled.');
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

  setInspectorVisible(visible: boolean): void {
    this.#inspectorVisible = visible;
    if (visible) {
      for (const listener of this.#logListeners) {
        listener(this.#logs);
      }
    }
  }

  #handleGpuError(errorMsg: string): void {
    const lower = errorMsg.toLowerCase();
    const isFatal =
      lower.includes('device lost') ||
      lower.includes('out_of_device_memory') ||
      lower.includes('out of memory') ||
      lower.includes('vkallocatememory') ||
      lower.includes('destroyed');

    this.#appendLog('GPU', 'error', `WebGPU error: ${errorMsg}`);
    if (isFatal) {
      this.stopGuestThreads();
      this.#runMode = 'idle';
      this.#paused = false;
      void this.#audio.stop();
      this.#errorMessage = `WebGPU fatal error (emulation stopped): ${errorMsg}`;
      this.#emitTelemetry();
    }
  }

  #formatGuestCrash(line: string): string {
    if (line.startsWith('[svcBreak]')) {
      return `Guest aborted (${line.replace('[svcBreak] ', '')})`;
    }
    if (line.startsWith('[cpu]')) {
      return `Guest CPU fault (${line.replace('[cpu] ', '')})`;
    }
    return `Guest stopped unexpectedly: ${line}`;
  }

  async loadProdKeys(file: File): Promise<number> {
    const text = await file.text();
    const isTitleKeys = file.name.toLowerCase().includes('title') || isLikelyTitleKeysText(text);

    if (isTitleKeys) {
      const saved = await this.#vault.saveTitleKeys(file.name, text);
      if (saved.addedCount === 0) {
        this.#errorMessage = `${file.name} did not contain any valid rights_id=title_key entries.`;
        this.#appendLog('SYS', 'error', this.#errorMessage);
        this.#emitTelemetry();
        return 0;
      }
      this.#titleKeysText = saved.mergedText;
      this.#errorMessage = null;
      this.#appendLog(
        'SYS',
        'info',
        `Saved ${saved.addedCount} title key(s) from ${file.name} (${saved.totalCount} total in local vault).`,
      );
      this.#emitTelemetry();
      return saved.addedCount;
    }

    const res = await this.#vault.saveProdKeys(file.name, text);
    if (res.rootKeyCount === 0) {
      this.#errorMessage = `${file.name} did not contain any valid key=hex entries.`;
      this.#appendLog('SYS', 'error', this.#errorMessage);
      this.#emitTelemetry();
      return 0;
    }

    this.#prodKeysText = res.compactedText;
    this.#keysFileName = res.sourceFileNames.length === 1
      ? res.sourceFileNames[0]!
      : `${res.sourceFileNames.length} keydumps`;
    this.#errorMessage = null;
    const mkTag =
      res.highestMasterKeyGen !== null
        ? `, mk 0x${res.highestMasterKeyGen.toString(16).padStart(2, '0')}`
        : '';
    const kpTag =
      res.consoleKeypairCount > 0
        ? `, ${res.consoleKeypairCount} console keypair${res.consoleKeypairCount === 1 ? '' : 's'}${
            res.addedConsoleKeypairs > 0 ? ` (+${res.addedConsoleKeypairs} new)` : ''
          }`
        : '';
    this.#appendLog(
      'SYS',
      'info',
      res.compacted
        ? `Merged ${file.name}: ${res.rootKeyCount} root keys (${res.inputKeyCount} parsed${mkTag}${kpTag}, derives ${res.derivedGenerationsEstimate} generations).`
        : `Merged ${file.name}: ${res.rootKeyCount} keys (${res.inputKeyCount} parsed${mkTag}${kpTag}).`,
    );
    this.#emitTelemetry();

    if (
      this.#titleLibrary.getMountedFolderName() &&
      this.#titleLibrary.getTitles().some((t) => t.status === 'inserted' && !t.nacpBase64 && !t.iconBase64)
    ) {
      void this.rescanMountedFolder();
    }
    return res.rootKeyCount;
  }

  getVgcTitles(): VgcTitleRecord[] {
    return this.#titleLibrary.getTitles();
  }

  getMountedFolderName(): string | null {
    return this.#titleLibrary.getMountedFolderName();
  }

  supportsDirectoryPicker(): boolean {
    return this.#titleLibrary.supportsDirectoryPicker();
  }

  async selectNspFolder(): Promise<void> {
    if (this.#libraryScanning) {
      return;
    }
    this.#errorMessage = null;
    this.#libraryScanning = true;
    this.#libraryScanDetail = 'Select your Switch Game Folder...';
    this.#emitTelemetry();
    try {
      const result = await this.#withScanExtractor((extractor) =>
        this.#titleLibrary.selectDirectory(extractor, (p) => this.#onLibraryScanProgress(p)),
      );
      if (result.cancelled) {
        return;
      }
      this.#appendLog(
        'SYS',
        'info',
        `Mounted Game Folder "${result.folderName ?? 'Game Folder'}": ${result.insertedCount} inserted, ${result.ejectedCount} not inserted.`,
      );
    } catch (err) {
      this.#errorMessage = this.#formatError(err);
      this.#appendLog('SYS', 'error', `Failed to open Game Folder: ${this.#errorMessage}`);
    } finally {
      this.#libraryScanning = false;
      this.#libraryScanDetail = null;
      this.#emitTelemetry();
    }
  }

  async mountNspFolderFiles(files: FileList | File[], folderName?: string): Promise<void> {
    if (this.#libraryScanning) {
      return;
    }
    this.#errorMessage = null;
    this.#libraryScanning = true;
    this.#libraryScanDetail = 'Scanning selected Game Folder...';
    this.#emitTelemetry();
    try {
      const result = await this.#withScanExtractor((extractor) =>
        this.#titleLibrary.mountFileList(files, folderName, extractor, (p) =>
          this.#onLibraryScanProgress(p),
        ),
      );
      this.#appendLog(
        'SYS',
        'info',
        `Mounted Game Folder "${result.folderName ?? 'Game Folder'}": ${result.insertedCount} inserted, ${result.ejectedCount} not inserted.`,
      );
    } catch (err) {
      this.#errorMessage = this.#formatError(err);
      this.#appendLog('SYS', 'error', `Failed to scan Game Folder: ${this.#errorMessage}`);
    } finally {
      this.#libraryScanning = false;
      this.#libraryScanDetail = null;
      this.#emitTelemetry();
    }
  }

  async remountSavedFolder(): Promise<void> {
    if (this.#libraryScanning) {
      return;
    }
    this.#errorMessage = null;
    this.#libraryScanning = true;
    this.#libraryScanDetail = `Remounting ${this.#titleLibrary.getSavedFolderName() ?? 'Game Folder'}...`;
    this.#emitTelemetry();
    try {
      const result = await this.#withScanExtractor((extractor) =>
        this.#titleLibrary.remountSavedDirectory(extractor, (p) => this.#onLibraryScanProgress(p)),
      );
      this.#appendLog(
        'SYS',
        'info',
        `Remounted Game Folder "${result.folderName ?? 'Game Folder'}": ${result.insertedCount} inserted, ${result.ejectedCount} not inserted.`,
      );
    } catch (err) {
      this.#errorMessage = this.#formatError(err);
      this.#appendLog('SYS', 'warn', `Remount Game Folder failed: ${this.#errorMessage}`);
    } finally {
      this.#libraryScanning = false;
      this.#libraryScanDetail = null;
      this.#emitTelemetry();
    }
  }

  async rescanMountedFolder(): Promise<void> {
    if (this.#libraryScanning) {
      return;
    }
    this.#errorMessage = null;
    this.#libraryScanning = true;
    this.#libraryScanDetail = `Rescanning ${this.#titleLibrary.getMountedFolderName() ?? 'Game Folder'}...`;
    this.#emitTelemetry();
    try {
      const result = await this.#withScanExtractor((extractor) =>
        this.#titleLibrary.rescanMountedDirectory(extractor, (p) => this.#onLibraryScanProgress(p)),
      );
      this.#appendLog(
        'SYS',
        'info',
        `Rescanned "${result.folderName ?? 'Game Folder'}": ${result.insertedCount} inserted, ${result.ejectedCount} not inserted.`,
      );
    } catch (err) {
      this.#errorMessage = this.#formatError(err);
      this.#appendLog('SYS', 'warn', `Rescan failed: ${this.#errorMessage}`);
    } finally {
      this.#libraryScanning = false;
      this.#libraryScanDetail = null;
      this.#emitTelemetry();
    }
  }

  async clearCachedLibrary(): Promise<void> {
    await this.#titleLibrary.clear();
    this.#stagedNspPair = null;
    this.#appendLog('SYS', 'info', 'Cleared cached Virtual Game Cards and saved folder reference.');
    this.#emitTelemetry();
  }

  async bootVgcTitle(titleId: string): Promise<void> {
    const norm = normalizeTitleId(titleId);
    if (!norm) {
      this.#errorMessage = `Invalid title ID: ${titleId}`;
      this.#emitTelemetry();
      return;
    }
    const record = this.#titleLibrary.getTitle(norm);
    if (!record || record.status === 'ejected') {
      this.#errorMessage = `${record ? record.name : norm} is not inserted. Select or remount your Game Folder to launch it.`;
      this.#appendLog('SYS', 'warn', this.#errorMessage);
      this.#emitTelemetry();
      return;
    }
    const pair = await this.#titleLibrary.readMountedNspPair(norm);
    if (!pair) {
      await this.#titleLibrary.markTitleEjected(norm);
      this.#errorMessage = `${record.name} could not be read from the Game Folder. Remount your Game Folder to insert it again.`;
      this.#appendLog('SYS', 'warn', this.#errorMessage);
      this.#emitTelemetry();
      return;
    }
    await this.#loadNspFiles(pair.updateFile ? [pair.baseFile, pair.updateFile] : [pair.baseFile]);
  }

  async bootFirmwareApplet(programId: bigint, label: string): Promise<void> {
    if (!this.#prodKeysText) {
      this.#errorMessage = `Add prod.keys before launching ${label}.`;
      this.#appendLog('SYS', 'warn', this.#errorMessage);
      this.#emitTelemetry();
      return;
    }
    if (!this.#firmwareZipBytes || this.#firmwareZipBytes.byteLength === 0) {
      this.#errorMessage = `Add a Switch Firmware ZIP archive before launching ${label}.`;
      this.#appendLog('SYS', 'warn', this.#errorMessage);
      this.#emitTelemetry();
      return;
    }

    const gen = ++this.#bootGeneration;
    const startedAtMs = performance.now();
    this.#errorMessage = null;
    this.#loadingMessage = `Booting ${label}...`;
    this.#bootProgress = {
      active: true,
      title: label,
      phase: 'reading',
      detail: `Preparing ${label} (0x${programId.toString(16).padStart(16, '0')})...`,
      percent: 8,
      startedAtMs,
      modules: [],
    };
    this.#emitTelemetry();
    await this.#nextPaint();
    if (this.#isBootCancelled(gen)) return;

    try {
      await this.#bootViaWasmNxEmulator(
        {
          kind: 'applet',
          name: label,
          programId,
        },
        gen,
        startedAtMs,
      );
    } catch (err) {
      if (!this.#isBootCancelled(gen)) {
        this.#errorMessage = this.#formatError(err);
        this.#appendLog('SYS', 'error', `Failed to boot ${label}: ${this.#errorMessage}`);
      }
    } finally {
      if (!this.#isBootCancelled(gen)) {
        this.#bootProgress = createIdleBootProgress();
        this.#loadingMessage = null;
        this.#emitTelemetry();
      }
    }
  }

  #onLibraryScanProgress(progress: LibraryScanProgress): void {
    if (progress.total <= 0) {
      this.#libraryScanDetail = 'Scanning Game Folder...';
    } else if (progress.currentFileName) {
      this.#libraryScanDetail = `Scanning ${progress.scanned}/${progress.total}: ${progress.currentFileName}`;
    } else {
      this.#libraryScanDetail = `Scanned ${progress.scanned}/${progress.total} NSP files`;
    }
    this.#emitTelemetry();
  }

  async #withScanExtractor<T>(fn: (extractor: NspMetadataExtractor | undefined) => Promise<T>): Promise<T> {
    if (!this.#prodKeysText) {
      return fn(undefined);
    }

    const state: { emu: WasmNxEmulatorModule | null; unavailable: boolean } = {
      emu: null,
      unavailable: false,
    };

    const extractor: NspMetadataExtractor = async (nspBytes, fileName) => {
      if (state.unavailable) {
        return null;
      }
      try {
        if (!state.emu) {
          const loaded = await this.#loadEmulatorModule();
          if (typeof loaded._wasmnx_emu_extract_nsp_metadata !== 'function') {
            state.unavailable = true;
            return null;
          }
          if (loaded._wasmnx_emu_create(16n * 1024n * 1024n, 0) !== 1) {
            state.unavailable = true;
            return null;
          }
          state.emu = loaded;
        }

        const emu = state.emu;
        const nspPtr = this.#allocBytes(emu, nspBytes);
        const pkPtr = this.#allocCString(emu, this.#prodKeysText);
        let ok = 0;
        try {
          ok = emu._wasmnx_emu_extract_nsp_metadata!(
            BigInt(nspPtr),
            BigInt(nspBytes.byteLength),
            BigInt(pkPtr),
          );
        } finally {
          emu._free(nspPtr);
          emu._free(pkPtr);
        }

        if (ok !== 1) {
          return null;
        }
        return this.#readExtractedMeta(emu);
      } catch (err) {
        this.#appendLog('SYS', 'warn', `Metadata extraction skipped for ${fileName}: ${this.#formatError(err)}`);
        return null;
      }
    };

    try {
      return await fn(extractor);
    } finally {
      if (state.emu) {
        try {
          state.emu._wasmnx_emu_destroy();
        } catch {
          // Ignore teardown faults on temporary metadata runtime.
        }
        state.emu = null;
      }
    }
  }

  #readExtractedMeta(emu: WasmNxEmulatorModule): ExtractedTitleMeta | null {
    const out: ExtractedTitleMeta = {};

    if (typeof emu._wasmnx_emu_extracted_meta_json === 'function') {
      const jsonPtr = Number(emu._wasmnx_emu_extracted_meta_json());
      if (jsonPtr !== 0) {
        const rawJson = emu.UTF8ToString(jsonPtr);
        if (rawJson) {
          try {
            const parsed = JSON.parse(rawJson) as Record<string, unknown>;
            const rawTid = parsed.titleId ?? parsed.title_id;
            if (typeof rawTid === 'string') out.titleId = rawTid;
            const rawVer = parsed.version;
            if (typeof rawVer === 'number' && Number.isFinite(rawVer)) out.version = rawVer >>> 0;
            if (typeof parsed.name === 'string') out.name = parsed.name;
            if (typeof parsed.author === 'string') out.author = parsed.author;
            const dispVer = parsed.displayVersion ?? parsed.display_version;
            if (typeof dispVer === 'string') out.displayVersion = dispVer;
          } catch {
            // Ignore malformed metadata JSON.
          }
        }
      }
    }

    if (
      typeof emu._wasmnx_emu_extracted_cnmt_ptr === 'function' &&
      typeof emu._wasmnx_emu_extracted_cnmt_size === 'function'
    ) {
      const sz = emu._wasmnx_emu_extracted_cnmt_size();
      const ptr = Number(emu._wasmnx_emu_extracted_cnmt_ptr());
      if (ptr !== 0 && sz > 0) {
        out.cnmtBytes = new Uint8Array(emu.wasmMemory.buffer, ptr, sz).slice();
      }
    }

    if (
      typeof emu._wasmnx_emu_extracted_nacp_ptr === 'function' &&
      typeof emu._wasmnx_emu_extracted_nacp_size === 'function'
    ) {
      const sz = emu._wasmnx_emu_extracted_nacp_size();
      const ptr = Number(emu._wasmnx_emu_extracted_nacp_ptr());
      if (ptr !== 0 && sz > 0) {
        out.nacpBytes = new Uint8Array(emu.wasmMemory.buffer, ptr, sz).slice();
      }
    }

    if (
      typeof emu._wasmnx_emu_extracted_icon_ptr === 'function' &&
      typeof emu._wasmnx_emu_extracted_icon_size === 'function'
    ) {
      const sz = emu._wasmnx_emu_extracted_icon_size();
      const ptr = Number(emu._wasmnx_emu_extracted_icon_ptr());
      if (ptr !== 0 && sz > 0) {
        out.iconBytes = new Uint8Array(emu.wasmMemory.buffer, ptr, sz).slice();
      }
    }

    return out;
  }

  async #registerVgcTitlesOnEmulator(emu: WasmNxEmulatorModule): Promise<void> {
    if (typeof emu._wasmnx_emu_clear_titles === 'function') {
      emu._wasmnx_emu_clear_titles();
    }

    const titles = this.#titleLibrary.getTitles();
    let registeredCount = 0;

    for (const entry of titles) {
      const tid = BigInt(`0x${entry.titleId}`);
      const inserted = entry.status === 'inserted' ? 1 : 0;
      const nacpBytes = entry.nacpBase64 ? base64ToBytes(entry.nacpBase64) : new Uint8Array(0);
      const iconBytes = entry.iconBase64 ? base64ToBytes(entry.iconBase64) : new Uint8Array(0);

      const namePtr = this.#allocCString(emu, entry.name || `Title ${entry.titleId}`);
      const authorPtr = this.#allocCString(emu, entry.author || 'Unknown');
      const verPtr = this.#allocCString(emu, entry.displayVersion || '1.0.0');
      const nacpPtr = this.#allocBytes(emu, nacpBytes);
      const iconPtr = this.#allocBytes(emu, iconBytes);
      try {
        if (typeof emu._wasmnx_emu_register_vgc_title === 'function') {
          if (
            emu._wasmnx_emu_register_vgc_title(
              tid,
              entry.version >>> 0,
              inserted,
              BigInt(namePtr),
              BigInt(authorPtr),
              BigInt(verPtr),
              BigInt(nacpPtr),
              nacpBytes.byteLength,
              BigInt(iconPtr),
              iconBytes.byteLength,
            ) === 1
          ) {
            registeredCount += 1;
          }
        } else if (typeof emu._wasmnx_emu_register_title === 'function') {
          if (
            emu._wasmnx_emu_register_title(
              tid,
              BigInt(namePtr),
              BigInt(authorPtr),
              BigInt(verPtr),
              BigInt(iconPtr),
              iconBytes.byteLength,
            ) === 1
          ) {
            registeredCount += 1;
          }
        }
      } finally {
        emu._free(namePtr);
        emu._free(authorPtr);
        emu._free(verPtr);
        if (nacpPtr !== 0) emu._free(nacpPtr);
        if (iconPtr !== 0) emu._free(iconPtr);
      }
    }

    // Also register a staged individual Base NSP directly if present and supported.
    if (
      this.#stagedNspPair &&
      this.#prodKeysText &&
      typeof emu._wasmnx_emu_register_title_from_nsp === 'function'
    ) {
      try {
        const baseFile = this.#stagedNspPair.baseFile;
        const header = await readPfs0HeaderFromBlob(baseFile);
        const slice = header ? await buildMetadataPfs0Slice(baseFile, header) : null;
        if (slice && slice.byteLength > 0) {
          const nspPtr = this.#allocBytes(emu, slice);
          const pkPtr = this.#allocCString(emu, this.#prodKeysText);
          try {
            emu._wasmnx_emu_register_title_from_nsp(
              BigInt(nspPtr),
              BigInt(slice.byteLength),
              BigInt(pkPtr),
            );
          } finally {
            emu._free(nspPtr);
            emu._free(pkPtr);
          }
        }
      } catch {
        // Staged NSP already registered via cached VGC metadata when possible.
      }
    }

    if (registeredCount > 0) {
      this.#appendLog(
        'SYS',
        'info',
        `Synced ${registeredCount} Virtual Game Card${registeredCount === 1 ? '' : 's'} to Home Menu.`,
      );
    }
  }

  async #handleAppletRequestedLaunch(titleIdHex: string): Promise<void> {
    const record = this.#titleLibrary.getTitle(titleIdHex);
    if (record && record.status === 'inserted') {
      await this.bootVgcTitle(titleIdHex);
      return;
    }
    this.#errorMessage = `${
      record ? `${record.name} (${titleIdHex})` : titleIdHex
    } is not inserted. Select or remount your Game Folder to launch it.`;
    this.#appendLog('SYS', 'warn', this.#errorMessage);
    this.#emitTelemetry();
  }

  async #loadFirmwareZipFile(file: File): Promise<void> {
    const gen = ++this.#bootGeneration;
    const startedAtMs = performance.now();
    this.#errorMessage = null;
    this.#loadingMessage = `Staging ${file.name}...`;
    this.#bootProgress = {
      active: true,
      title: file.name,
      phase: 'reading',
      detail: `Reading firmware archive (${(file.size / (1024 * 1024)).toFixed(1)} MiB)...`,
      percent: 15,
      startedAtMs,
      modules: [],
    };
    this.#emitTelemetry();
    await this.#nextPaint();
    if (this.#isBootCancelled(gen)) return;

    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      if (this.#isBootCancelled(gen)) return;

      this.#bootProgress = {
        ...this.#bootProgress,
        detail: 'Saving firmware archive locally...',
        percent: 65,
      };
      this.#emitTelemetry();
      await this.#nextPaint();
      if (this.#isBootCancelled(gen)) return;

      await this.#vault.saveFirmware(file.name, bytes);
      if (this.#isBootCancelled(gen)) return;

      this.#firmwareZipBytes = bytes;
      this.#upsertModule({
        fileName: file.name,
        format: 'FW',
        buildIdHex: 'local-vault',
        sizeBytes: bytes.byteLength,
        status: 'ready',
        compileMs: null,
        detail: `Persisted ${(bytes.byteLength / (1024 * 1024)).toFixed(1)} MiB firmware archive for SharedFonts and timezone data.`,
      });
      this.#appendLog(
        'SYS',
        'info',
        `Persisted firmware package ${file.name} (${(bytes.byteLength / (1024 * 1024)).toFixed(1)} MiB).`,
      );
    } catch (err) {
      if (!this.#isBootCancelled(gen)) {
        this.#errorMessage = err instanceof Error ? err.message : String(err);
        this.#appendLog('SYS', 'error', `Failed to stage firmware ${file.name}: ${this.#errorMessage}`);
      }
    } finally {
      if (!this.#isBootCancelled(gen)) {
        this.#bootProgress = createIdleBootProgress();
        this.#loadingMessage = null;
        this.#emitTelemetry();
      }
    }
  }

  async loadProgramFile(file: File): Promise<void> {
    const gen = ++this.#bootGeneration;
    const startedAtMs = performance.now();
    this.#errorMessage = null;
    this.#loadingMessage = `Reading ${file.name}...`;
    this.#bootProgress = {
      active: true,
      title: file.name,
      phase: 'reading',
      detail: `Reading ${file.name} (${(file.size / (1024 * 1024)).toFixed(1)} MiB)...`,
      percent: 6,
      startedAtMs,
      modules: [],
    };
    this.#emitTelemetry();
    await this.#nextPaint();
    if (this.#isBootCancelled(gen)) return;

    try {
      const headBuf = await file.slice(0, Math.min(file.size, 4096)).arrayBuffer();
      if (this.#isBootCancelled(gen)) return;

      const headBytes = new Uint8Array(headBuf);
      const nsoHeader = parseNsoHeader(headBytes);

      if (nsoHeader) {
        const arrayBuf = await file.arrayBuffer();
        if (this.#isBootCancelled(gen)) return;
        await this.#bootViaWasmNxEmulator(
          {
            kind: 'nso',
            name: file.name,
            nsoBytes: new Uint8Array(arrayBuf),
          },
          gen,
          startedAtMs,
        );
        return;
      }

      const pfs0Header = await readPfs0HeaderFromBlob(file);
      if (this.#isBootCancelled(gen)) return;

      if (pfs0Header) {
        if (!this.#prodKeysText) {
          this.#errorMessage = 'Add prod.keys before booting an NSP package.';
          this.#appendLog('SYS', 'warn', this.#errorMessage);
          return;
        }
        this.#stagedNspPair = { baseFile: file, updateFile: null };
        void this.#withScanExtractor((extractor) =>
          this.#titleLibrary.registerSingleLoadedNsp(file, null, extractor),
        ).then(() => this.#emitTelemetry());
        this.#upsertModule({
          fileName: file.name,
          format: 'NSP',
          buildIdHex: 'Base NSP',
          sizeBytes: file.size,
          status: 'loading',
          compileMs: null,
          detail: 'Streaming Base NSP on demand',
        });
        await this.#bootViaWasmNxEmulator(
          {
            kind: 'nsp',
            name: file.name,
            baseNsp: file,
            updateNsp: null,
          },
          gen,
          startedAtMs,
        );
        return;
      }

      this.#errorMessage = `${file.name} is not a recognized NSO0 or NSP (PFS0) binary.`;
      this.#appendLog('SYS', 'error', this.#errorMessage);
    } catch (err) {
      if (!this.#isBootCancelled(gen)) {
        this.#errorMessage = this.#formatError(err);
        this.#appendLog('SYS', 'error', `Failed to load ${file.name}: ${this.#errorMessage}`);
      }
    } finally {
      if (!this.#isBootCancelled(gen)) {
        this.#bootProgress = createIdleBootProgress();
        this.#loadingMessage = null;
        this.#emitTelemetry();
      }
    }
  }

  async #loadNspFiles(nspFiles: readonly File[]): Promise<void> {
    if (!this.#prodKeysText) {
      this.#errorMessage = 'Add prod.keys before booting an NSP package.';
      this.#appendLog('SYS', 'warn', this.#errorMessage);
      this.#emitTelemetry();
      return;
    }

    let baseFile = nspFiles[0]!;
    let updateFile: File | null = null;
    const isUpdateFileName = (name: string): boolean => /upd|update|patch|800\]/i.test(name);
    if (nspFiles.length >= 2) {
      const sorted = [...nspFiles].sort((a, b) => {
        const aUpd = isUpdateFileName(a.name) ? 1 : 0;
        const bUpd = isUpdateFileName(b.name) ? 1 : 0;
        return aUpd - bUpd;
      });
      baseFile = sorted[0]!;
      updateFile = sorted[1]!;
    } else if (isUpdateFileName(baseFile.name) && this.#stagedNspPair?.baseFile) {
      // Allow dropping an Update NSP right after a Base NSP to layer it cleanly.
      updateFile = baseFile;
      baseFile = this.#stagedNspPair.baseFile;
    }

    this.#stagedNspPair = { baseFile, updateFile };
    void this.#withScanExtractor((extractor) =>
      this.#titleLibrary.registerSingleLoadedNsp(baseFile, updateFile, extractor),
    ).then(() => this.#emitTelemetry());

    const gen = ++this.#bootGeneration;
    const startedAtMs = performance.now();
    const title = updateFile ? `${baseFile.name} + ${updateFile.name}` : baseFile.name;
    this.#errorMessage = null;
    this.#loadingMessage = `Streaming ${title}...`;
    this.#bootProgress = {
      active: true,
      title,
      phase: 'reading',
      detail: updateFile
        ? `Preparing Base (${(baseFile.size / (1024 * 1024)).toFixed(1)} MiB) and Update (${(
            updateFile.size /
            (1024 * 1024)
          ).toFixed(1)} MiB) for on-demand streaming...`
        : `Preparing ${baseFile.name} (${(baseFile.size / (1024 * 1024)).toFixed(1)} MiB) for on-demand streaming...`,
      percent: 6,
      startedAtMs,
      modules: [],
    };
    this.#emitTelemetry();
    await this.#nextPaint();
    if (this.#isBootCancelled(gen)) return;

    try {
      this.#upsertModule({
        fileName: baseFile.name,
        format: 'NSP',
        buildIdHex: updateFile ? 'Base + Update' : 'Base NSP',
        sizeBytes: baseFile.size + (updateFile?.size ?? 0),
        status: 'loading',
        compileMs: null,
        detail: updateFile ? `Streaming Base + ${updateFile.name}` : 'Streaming Base NSP on demand',
      });

      await this.#bootViaWasmNxEmulator(
        {
          kind: 'nsp',
          name: baseFile.name,
          baseNsp: baseFile,
          updateNsp: updateFile,
        },
        gen,
        startedAtMs,
      );
    } catch (err) {
      if (!this.#isBootCancelled(gen)) {
        this.#errorMessage = this.#formatError(err);
        this.#appendLog('SYS', 'error', `Failed to boot ${title}: ${this.#errorMessage}`);
        this.#upsertModule({
          fileName: baseFile.name,
          format: 'NSP',
          buildIdHex: updateFile ? 'Base + Update' : 'Base NSP',
          sizeBytes: baseFile.size + (updateFile?.size ?? 0),
          status: 'error',
          compileMs: null,
          detail: this.#errorMessage,
        });
      }
    } finally {
      if (!this.#isBootCancelled(gen)) {
        this.#bootProgress = createIdleBootProgress();
        this.#loadingMessage = null;
        this.#emitTelemetry();
      }
    }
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
    if (!ptr) {
      throw new Error(
        `WASM heap allocation failed for ${(bytes.byteLength / (1024 * 1024)).toFixed(1)} MiB buffer.`,
      );
    }
    new Uint8Array(emu.wasmMemory.buffer, ptr, bytes.byteLength).set(bytes);
    return ptr;
  }

  #allocCString(emu: WasmNxEmulatorModule, text: string): number {
    const len = emu.lengthBytesUTF8(text) + 1;
    const ptr = emu._malloc(len);
    emu.stringToUTF8(text, ptr, len);
    return ptr;
  }

  #nextPaint(): Promise<void> {
    return new Promise((resolve) => {
      if (typeof requestAnimationFrame === 'function') {
        requestAnimationFrame(() => setTimeout(resolve, 0));
      } else {
        setTimeout(resolve, 0);
      }
    });
  }

  #scheduleMacrotask(fn: () => void): void {
    if (typeof MessageChannel !== 'undefined') {
      if (!this.#macrotaskChannel) {
        this.#macrotaskChannel = new MessageChannel();
        this.#macrotaskChannel.port1.onmessage = () => {
          const batch = this.#macrotaskQueue;
          this.#macrotaskQueue = [];
          this.#emuSliceStartMs = performance.now();
          for (const task of batch) {
            task();
          }
        };
      }
      this.#macrotaskQueue.push(fn);
      if (this.#macrotaskQueue.length === 1) {
        this.#macrotaskChannel.port2.postMessage(null);
      }
    } else {
      setTimeout(() => {
        this.#emuSliceStartMs = performance.now();
        fn();
      }, 0);
    }
  }

  #yieldToBrowser(): Promise<void> {
    return new Promise((resolve) => {
      // setTimeout(0) gives the browser an explicit chance to paint and handle input events.
      setTimeout(() => {
        this.#emuSliceStartMs = performance.now();
        resolve();
      }, 0);
    });
  }

  #shouldYieldSlice(): boolean {
    this.#emuSliceCheckCounter += 1;
    if ((this.#emuSliceCheckCounter & 31) !== 0) {
      return false;
    }
    return performance.now() - this.#emuSliceStartMs >= 8;
  }

  #isBootCancelled(gen: number): boolean {
    return gen !== this.#bootGeneration;
  }

  #recomputeCompileProgress(): void {
    const mods = this.#bootProgress.modules;
    if (mods.length === 0) {
      return;
    }
    let totalWeight = 0;
    let doneWeight = 0;
    let completedCount = 0;
    const activeNames: string[] = [];

    for (const mod of mods) {
      const weight = Math.max(1, mod.sizeBytes);
      totalWeight += weight;
      doneWeight += weight * COMPILE_STAGE_WEIGHTS[mod.stage];
      if (mod.stage === 'cached' || mod.stage === 'ready') {
        completedCount += 1;
      } else if (mod.stage !== 'queued' && mod.stage !== 'error') {
        activeNames.push(mod.name);
      }
    }

    const percent = 20 + Math.round((62 * doneWeight) / Math.max(1, totalWeight));
    const activeSummary =
      activeNames.length > 0 ? ` (${activeNames.slice(0, 2).join(', ')})` : '';
    this.#bootProgress = {
      ...this.#bootProgress,
      phase: 'compiling',
      percent: Math.min(82, Math.max(20, percent)),
      detail: `Compiled ${completedCount}/${mods.length} NSO modules${activeSummary}`,
    };
  }

  #ensureWorkerPool(poolSize: number): Worker[] {
    while (this.#workerPool.length < poolSize) {
      const worker = new Worker(new URL('./recompiler_worker.ts', import.meta.url), {
        type: 'module',
      });
      this.#workerPool.push(worker);
    }
    return this.#workerPool.slice(0, poolSize);
  }

  #terminateWorkerPool(): void {
    for (const worker of this.#workerPool) {
      worker.terminate();
    }
    this.#workerPool = [];
    const aborts = Array.from(this.#activeWorkerAbortFns);
    this.#activeWorkerAbortFns.clear();
    for (const abort of aborts) {
      abort();
    }
  }

  #runTaskOnWorker(
    worker: Worker,
    fileName: string,
    arrayBuf: ArrayBuffer,
    baseVaddr: string,
    onProgress: (stage: RecompileStage) => void,
  ): Promise<{ cancelled: boolean; response: RecompileNsoResponse | null }> {
    const id = this.#nextRequestId;
    this.#nextRequestId += 1;
    const copy = arrayBuf.slice(0);

    return new Promise((resolve) => {
      let settled = false;
      const finish = (result: { cancelled: boolean; response: RecompileNsoResponse | null }): void => {
        if (settled) return;
        settled = true;
        worker.removeEventListener('message', onMessage);
        worker.removeEventListener('error', onError);
        this.#activeWorkerAbortFns.delete(abort);
        resolve(result);
      };

      const abort = (): void => {
        finish({ cancelled: true, response: null });
      };

      const onMessage = (event: MessageEvent<RecompileWorkerMessage>): void => {
        const msg = event.data;
        if (!msg || msg.id !== id) {
          return;
        }
        if (msg.type === 'recompile-progress') {
          onProgress(msg.stage);
          return;
        }
        if (msg.type === 'recompile-result') {
          finish({ cancelled: false, response: msg });
        }
      };

      const onError = (event: ErrorEvent): void => {
        finish({
          cancelled: false,
          response: {
            type: 'recompile-result',
            id,
            ok: false,
            fileName,
            buildIdHex: '',
            cacheHit: false,
            elapsedMs: 0,
            storageBackend: this.#aotCache.getStorageBackend(),
            header: null,
            error: event.message || `Recompiler worker failed while compiling ${fileName}.`,
          },
        });
      };

      this.#activeWorkerAbortFns.add(abort);
      worker.addEventListener('message', onMessage);
      worker.addEventListener('error', onError);

      worker.postMessage(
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

  #readBlobSlice(blobId: number, offset: bigint, size: number): Promise<Uint8Array> {
    const blob = this.#activeBlobs[blobId] ?? null;
    if (!blob) {
      return Promise.reject(new Error(`Missing active NSP blob #${blobId} for streamed read.`));
    }
    if (size <= 0) {
      return Promise.resolve(new Uint8Array(0));
    }
    const start = Number(offset);
    if (!Number.isSafeInteger(start) || start < 0 || start >= blob.size) {
      return Promise.resolve(new Uint8Array(0));
    }
    const end = Math.min(blob.size, start + size);
    const key = `${blobId}:${start}:${end}`;
    const existing = this.#inFlightBlobReads.get(key);
    if (existing) {
      return existing;
    }
    const promise = blob
      .slice(start, end)
      .arrayBuffer()
      .then((buf) => new Uint8Array(buf))
      .finally(() => {
        if (this.#inFlightBlobReads.get(key) === promise) {
          this.#inFlightBlobReads.delete(key);
        }
      });
    this.#inFlightBlobReads.set(key, promise);
    return promise;
  }

  #feedBlobChunk(
    emu: WasmNxEmulatorModule,
    blobId: number,
    offset: bigint,
    chunk: Uint8Array,
  ): void {
    const actualSize = chunk.byteLength;
    if (actualSize > 0) {
      const stagingPtr = Number(emu._wasmnx_emu_blob_staging_ptr!(actualSize));
      if (!stagingPtr) {
        throw new Error(`Failed to allocate ${actualSize} B blob staging buffer in WASM.`);
      }
      new Uint8Array(emu.wasmMemory.buffer, stagingPtr, actualSize).set(chunk);
    }
    if (emu._wasmnx_emu_blob_feed_chunk!(blobId, offset, actualSize) !== 1) {
      const reason = emu.UTF8ToString(Number(emu._wasmnx_emu_last_error()));
      throw new Error(`wasmnx_emu_blob_feed_chunk failed: ${reason}`);
    }
  }

  async #fulfillPendingBlobRead(emu: WasmNxEmulatorModule): Promise<number> {
    const blobId = emu._wasmnx_emu_blob_pending_id!();
    const offset = emu._wasmnx_emu_blob_pending_offset!();
    const size = emu._wasmnx_emu_blob_pending_size!();
    const chunk = await this.#readBlobSlice(blobId, offset, size);
    if (this.#emu !== emu || this.#emuStopRequested) {
      return 0;
    }
    if (size > 0 && chunk.byteLength === 0) {
      throw new Error(
        `Unexpected EOF reading NSP blob #${blobId} at offset 0x${offset.toString(16)}.`,
      );
    }
    this.#feedBlobChunk(emu, blobId, offset, chunk);
    return chunk.byteLength;
  }

  async #drainPendingBlobSvc(emu: WasmNxEmulatorModule, ctxBig: bigint): Promise<void> {
    // Capture the first pending request synchronously before yielding to async I/O.
    let blobId = emu._wasmnx_emu_blob_pending_id!();
    let offset = emu._wasmnx_emu_blob_pending_offset!();
    let size = emu._wasmnx_emu_blob_pending_size!();

    while (!this.#emuStopRequested && this.#emu === emu) {
      let chunk: Uint8Array;
      try {
        chunk = await this.#readBlobSlice(blobId, offset, size);
      } catch (err) {
        this.#appendLog('SVC', 'error', `Streamed RomFS read failed: ${this.#formatError(err)}`);
        break;
      }
      if (this.#emuStopRequested || this.#emu !== emu) {
        return;
      }
      if (size > 0 && chunk.byteLength === 0) {
        this.#appendLog(
          'SVC',
          'error',
          `Streamed RomFS read hit unexpected EOF on blob #${blobId} at offset 0x${offset.toString(16)}.`,
        );
        break;
      }
      this.#feedBlobChunk(emu, blobId, offset, chunk);
      const retried = emu._wasmnx_emu_retry_pending_svc!(ctxBig);
      if (retried === 0 || emu._wasmnx_emu_blob_pending!() === 0) {
        break;
      }
      // Capture the next pending request synchronously before the next async read.
      blobId = emu._wasmnx_emu_blob_pending_id!();
      offset = emu._wasmnx_emu_blob_pending_offset!();
      size = emu._wasmnx_emu_blob_pending_size!();
    }
    this.#emuSliceStartMs = performance.now();
  }

  async #bootViaWasmNxEmulator(
    target:
      | { kind: 'nso'; name: string; nsoBytes: Uint8Array }
      | { kind: 'nsp'; name: string; baseNsp: Blob; updateNsp: Blob | null }
      | { kind: 'applet'; name: string; programId: bigint },
    gen: number,
    startedAtMs: number,
  ): Promise<void> {
    this.stopGuestThreads();
    this.#errorMessage = null;
    await this.#gpu.ensureDeviceReady();
    try {
      await this.#audio.start();
      this.#audio.setVolume(this.#muted ? 0 : 0.8);
    } catch (err) {
      this.#appendLog('SYS', 'warn', `Audio output initialization deferred: ${this.#formatError(err)}`);
    }
    if (this.#isBootCancelled(gen)) return;

    this.#loadingMessage = 'Starting WasmNX WASM64 runtime...';
    this.#bootProgress = {
      active: true,
      title: this.#bootProgress.title || target.name,
      phase: 'decrypting',
      detail: 'Allocating WASM64 guest memory and Horizon kernel...',
      percent: 12,
      startedAtMs,
      modules: [],
    };
    this.#emitTelemetry();
    await this.#nextPaint();
    if (this.#isBootCancelled(gen)) return;

    const ptMem = new WebAssembly.Memory({
      initial: 1024n,
      maximum: 1024n,
      shared: true,
      address: 'i64',
    } as unknown as WebAssembly.MemoryDescriptor);
    const ptView = new BigUint64Array(ptMem.buffer);

    const emu = await this.#loadEmulatorModule();
    if (this.#isBootCancelled(gen)) return;
    emu._ptView = ptView;

    const ramSize = target.kind === 'nso' ? GUEST_RAM_BYTES_NSO : GUEST_RAM_BYTES_NSP;
    const serviceProfile = target.kind === 'applet' ? 1 : 0;
    this.#phaseTimingsMs = {};
    this.#lastErrorDetail = null;
    this.#bootStartedAtMs = performance.now();
    this.#firstPresentLogged = false;
    const tCreate = performance.now();
    if (emu._wasmnx_emu_create(ramSize, serviceProfile) !== 1) {
      const reason = emu.UTF8ToString(Number(emu._wasmnx_emu_last_error()));
      throw new Error(`wasmnx_emu_create failed: ${reason}`);
    }
    if (this.#verboseTrace) {
      emu._wasmnx_emu_set_trace(1);
    }
    this.#recordPhaseTiming('emu_create', performance.now() - tCreate);

    this.#emu = emu;
    this.#emuPtMem = ptMem;
    this.#emuStopRequested = false;
    this.#emuLastLogCursor = 0;
    this.#emuParkedResolvers.clear();
    this.#emuStartedThreads.clear();
    this.#emuFrameWaiters = [];
    this.#pendingLaunchTitleId = 0n;

    if (target.kind !== 'applet' && this.#firmwareZipBytes && this.#prodKeysText) {
      this.#bootProgress = {
        ...this.#bootProgress,
        phase: 'decrypting',
        detail: 'Extracting Switch firmware SharedFonts...',
        percent: 14,
      };
      this.#emitTelemetry();
      await this.#nextPaint();
      if (this.#isBootCancelled(gen)) return;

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

    this.#bootProgress = {
      ...this.#bootProgress,
      phase: 'decrypting',
      detail:
        target.kind === 'applet'
          ? `Extracting ${target.name} from Switch firmware archive...`
          : target.kind === 'nsp'
            ? 'Decrypting NSP, NCA sections, ExeFS, and RomFS...'
            : `Loading NSO image ${target.name}...`,
      percent: 16,
    };
    this.#emitTelemetry();
    await this.#nextPaint();
    if (this.#isBootCancelled(gen)) return;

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
    } else if (target.kind === 'applet') {
      if (typeof emu._wasmnx_emu_load_firmware_applet !== 'function') {
        throw new Error(
          'This WASM runtime build does not include firmware applet support. Rebuild wasmnx_emulator.',
        );
      }
      if (!this.#firmwareZipBytes || !this.#prodKeysText) {
        throw new Error('Both prod.keys and a Switch Firmware ZIP archive are required.');
      }
      const fwPtr = this.#allocBytes(emu, this.#firmwareZipBytes);
      const pkPtr = this.#allocCString(emu, this.#prodKeysText);
      const tLoad = performance.now();
      let ok = 0;
      try {
        ok = emu._wasmnx_emu_load_firmware_applet(
          target.programId,
          BigInt(fwPtr),
          BigInt(this.#firmwareZipBytes.byteLength),
          BigInt(pkPtr),
        );
      } finally {
        emu._free(fwPtr);
        emu._free(pkPtr);
      }
      this.#recordPhaseTiming('load_applet', performance.now() - tLoad);
      if (ok !== 1) {
        throw new Error(emu.UTF8ToString(Number(emu._wasmnx_emu_last_error())));
      }

      this.#bootProgress = {
        ...this.#bootProgress,
        phase: 'decrypting',
        detail: 'Syncing Virtual Game Cards...',
        percent: 18,
      };
      this.#emitTelemetry();
      await this.#registerVgcTitlesOnEmulator(emu);
      if (this.#isBootCancelled(gen)) return;
    } else {
      this.#activeBlobs = [target.baseNsp, target.updateNsp];
      const tLoad = performance.now();
      const supportsStreamed =
        typeof emu._wasmnx_emu_begin_load_nsp_streamed === 'function' &&
        typeof emu._wasmnx_emu_step_load_nsp_streamed === 'function' &&
        typeof emu._wasmnx_emu_blob_pending_id === 'function' &&
        typeof emu._wasmnx_emu_blob_pending_offset === 'function' &&
        typeof emu._wasmnx_emu_blob_pending_size === 'function' &&
        typeof emu._wasmnx_emu_blob_staging_ptr === 'function' &&
        typeof emu._wasmnx_emu_blob_feed_chunk === 'function';

      if (supportsStreamed) {
        const pkPtr = this.#allocCString(emu, this.#prodKeysText);
        const tkPtr = this.#allocCString(emu, this.#titleKeysText);
        let beginOk = 0;
        try {
          beginOk = emu._wasmnx_emu_begin_load_nsp_streamed!(
            BigInt(target.baseNsp.size),
            BigInt(target.updateNsp?.size ?? 0),
            BigInt(pkPtr),
            BigInt(tkPtr),
          );
        } finally {
          emu._free(pkPtr);
          emu._free(tkPtr);
        }
        if (beginOk !== 1) {
          throw new Error(emu.UTF8ToString(Number(emu._wasmnx_emu_last_error())));
        }

        let chunksRead = 0;
        let bytesStreamed = 0;
        let lastUiUpdateMs = performance.now();
        while (true) {
          if (this.#isBootCancelled(gen) || this.#emu !== emu) return;
          const st = emu._wasmnx_emu_step_load_nsp_streamed!();
          if (st === 1) {
            break;
          }
          if (st === 2) {
            const gotBytes = await this.#fulfillPendingBlobRead(emu);
            if (this.#isBootCancelled(gen) || this.#emu !== emu) return;
            chunksRead += 1;
            bytesStreamed += gotBytes;
            const now = performance.now();
            if (now - lastUiUpdateMs >= 80) {
              lastUiUpdateMs = now;
              this.#bootProgress = {
                ...this.#bootProgress,
                phase: 'decrypting',
                detail: `Streaming NSP boot data (${(bytesStreamed / (1024 * 1024)).toFixed(
                  1,
                )} MiB read across ${chunksRead} blocks)...`,
                percent: Math.min(18, 16 + Math.floor(chunksRead / 8)),
              };
              this.#emitTelemetry();
            }
            continue;
          }
          throw new Error(emu.UTF8ToString(Number(emu._wasmnx_emu_last_error())));
        }
        this.#appendLog(
          'SYS',
          'info',
          `Streamed NSP boot data (${(bytesStreamed / (1024 * 1024)).toFixed(
            1,
          )} MiB across ${chunksRead} blocks of ${(
            (target.baseNsp.size + (target.updateNsp?.size ?? 0)) /
            (1024 * 1024)
          ).toFixed(1)} MiB total).`,
        );
      } else {
        const baseBytes = new Uint8Array(await target.baseNsp.arrayBuffer());
        if (this.#isBootCancelled(gen) || this.#emu !== emu) return;
        const updateBytes = target.updateNsp
          ? new Uint8Array(await target.updateNsp.arrayBuffer())
          : new Uint8Array(0);
        if (this.#isBootCancelled(gen) || this.#emu !== emu) return;
        const basePtr = this.#allocBytes(emu, baseBytes);
        const updPtr = this.#allocBytes(emu, updateBytes);
        const pkPtr = this.#allocCString(emu, this.#prodKeysText);
        const tkPtr = this.#allocCString(emu, this.#titleKeysText);
        let ok = 0;
        try {
          ok = emu._wasmnx_emu_load_nsp(
            BigInt(basePtr),
            BigInt(baseBytes.byteLength),
            BigInt(updPtr),
            BigInt(updateBytes.byteLength),
            BigInt(pkPtr),
            BigInt(tkPtr),
          );
        } finally {
          emu._free(basePtr);
          if (updPtr !== 0) emu._free(updPtr);
          emu._free(pkPtr);
          emu._free(tkPtr);
        }
        if (ok !== 1) {
          throw new Error(emu.UTF8ToString(Number(emu._wasmnx_emu_last_error())));
        }
      }
      this.#recordPhaseTiming('load_nsp', performance.now() - tLoad);
    }

    const modCount = emu._wasmnx_emu_module_count();
    this.#appendLog('SYS', 'info', `Loaded ${modCount} NSO module(s) from ${target.name}.`);

    this.#bootProgress = {
      ...this.#bootProgress,
      phase: 'decrypting',
      detail: 'Building NVN and libc interpose trampolines...',
      percent: 19,
    };
    this.#emitTelemetry();
    await this.#nextPaint();
    if (this.#isBootCancelled(gen)) return;

    if (emu._wasmnx_emu_build_trampolines() !== 1) {
      throw new Error('Failed to build NVN/libc interpose trampoline module.');
    }
    const trampPtr = Number(emu._wasmnx_emu_trampolines_ptr());
    const trampSz = emu._wasmnx_emu_trampolines_size();
    const trampBytes = new Uint8Array(emu.wasmMemory.buffer, trampPtr, trampSz).slice();
    const trampMeta = JSON.parse(
      emu.UTF8ToString(Number(emu._wasmnx_emu_trampolines_json())),
    ) as TrampolineMetadata;

    interface RawModTask {
      index: number;
      name: string;
      baseVaHex: string;
      rawSz: number;
      rawCopy: ArrayBuffer;
    }

    const tasks: RawModTask[] = [];
    const moduleProgress: BootModuleProgress[] = [];

    for (let i = 0; i < modCount; i += 1) {
      const modName = emu.UTF8ToString(Number(emu._wasmnx_emu_module_name(i)));
      const baseVa = emu._wasmnx_emu_module_base_va(i);
      const baseVaHex = `0x${baseVa.toString(16)}`;
      const rawPtr = Number(emu._wasmnx_emu_module_raw_ptr(i));
      const rawSz = emu._wasmnx_emu_module_raw_size(i);
      const rawCopy = new ArrayBuffer(rawSz);
      new Uint8Array(rawCopy).set(new Uint8Array(emu.wasmMemory.buffer, rawPtr, rawSz));

      tasks.push({ index: i, name: modName, baseVaHex, rawSz, rawCopy });
      moduleProgress.push({
        name: modName,
        baseVa: baseVaHex,
        sizeBytes: rawSz,
        stage: 'queued',
        cacheHit: false,
        elapsedMs: null,
        funcCount: null,
        wasmBytes: null,
      });

      this.#upsertModule({
        fileName: modName,
        format: 'NSO0',
        buildIdHex: baseVaHex,
        sizeBytes: rawSz,
        status: 'loading',
        compileMs: null,
        detail: 'Queued for parallel AArch64 to WASM64 AOT compilation.',
      });
    }

    const poolSize = Math.min(
      Math.max(1, modCount),
      Math.max(1, Math.min(4, (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || 4)),
    );

    this.#loadingMessage = `Compiling ${modCount} NSO module(s) across ${poolSize} worker(s)...`;
    this.#bootProgress = {
      ...this.#bootProgress,
      phase: 'compiling',
      detail: `Compiling 0/${modCount} NSO modules (${poolSize} worker${poolSize > 1 ? 's' : ''})`,
      percent: 20,
      modules: moduleProgress,
    };
    this.#emitTelemetry();
    await this.#nextPaint();
    if (this.#isBootCancelled(gen)) return;

    interface CompiledMod {
      index: number;
      name: string;
      wasmBytes: ArrayBuffer;
      meta: GuestModuleMeta;
    }

    const compiledSlots: Array<CompiledMod | undefined> = new Array(modCount);
    const workers = this.#ensureWorkerPool(poolSize);
    let nextTaskIdx = 0;
    let firstError: Error | null = null;

    const runWorkerLoop = async (worker: Worker): Promise<void> => {
      while (!firstError && !this.#isBootCancelled(gen)) {
        const taskIdx = nextTaskIdx;
        if (taskIdx >= tasks.length) {
          return;
        }
        nextTaskIdx += 1;
        const task = tasks[taskIdx]!;

        const result = await this.#runTaskOnWorker(
          worker,
          task.name,
          task.rawCopy,
          task.baseVaHex,
          (stage) => {
            if (this.#isBootCancelled(gen)) return;
            moduleProgress[taskIdx] = { ...moduleProgress[taskIdx]!, stage };
            this.#bootProgress = {
              ...this.#bootProgress,
              modules: moduleProgress,
            };
            this.#recomputeCompileProgress();
            this.#emitTelemetry();
          },
        );

        if (result.cancelled || this.#isBootCancelled(gen)) {
          return;
        }

        const resp = result.response;
        if (!resp || !resp.ok || !resp.wasmBytes || !resp.metadataJson) {
          const errMsg = resp?.error ?? `AOT recompilation failed for ${task.name}`;
          moduleProgress[taskIdx] = { ...moduleProgress[taskIdx]!, stage: 'error' };
          this.#bootProgress = {
            ...this.#bootProgress,
            modules: moduleProgress,
          };
          this.#upsertModule({
            fileName: task.name,
            format: 'NSO0',
            buildIdHex: task.baseVaHex,
            sizeBytes: task.rawSz,
            status: 'error',
            compileMs: resp ? Math.round(resp.elapsedMs) : null,
            detail: errMsg,
          });
          this.#emitTelemetry();
          firstError = new Error(errMsg);
          return;
        }

        const meta = JSON.parse(resp.metadataJson) as GuestModuleMeta;
        const elapsedMs = Math.round(resp.elapsedMs);
        compiledSlots[taskIdx] = {
          index: task.index,
          name: task.name,
          wasmBytes: resp.wasmBytes,
          meta,
        };

        moduleProgress[taskIdx] = {
          ...moduleProgress[taskIdx]!,
          stage: resp.cacheHit ? 'cached' : 'ready',
          cacheHit: resp.cacheHit,
          elapsedMs,
          funcCount: meta.functions.length,
          wasmBytes: resp.wasmBytes.byteLength,
        };
        this.#bootProgress = {
          ...this.#bootProgress,
          modules: moduleProgress,
        };
        this.#recomputeCompileProgress();

        this.#upsertModule({
          fileName: task.name,
          format: 'NSO0',
          buildIdHex: resp.buildIdHex.slice(0, 16) || task.baseVaHex,
          sizeBytes: resp.wasmBytes.byteLength,
          status: resp.cacheHit ? 'cached' : 'recompiled',
          compileMs: elapsedMs,
          detail: `${resp.cacheHit ? 'Cached' : 'Recompiled'} (${meta.functions.length} funcs, ${(
            resp.wasmBytes.byteLength /
            (1024 * 1024)
          ).toFixed(2)} MiB) in ${elapsedMs} ms`,
        });
        this.#appendLog(
          'AOT',
          'info',
          `${task.name}: ${resp.cacheHit ? 'cache hit' : 'recompiled'} (${meta.functions.length} funcs) in ${elapsedMs} ms.`,
        );
        this.#emitTelemetry();
      }
    };

    const tCompileAll = performance.now();
    await Promise.all(workers.map((worker) => runWorkerLoop(worker)));
    // Reclaim compiler worker WASM linear memory immediately before guest instantiation.
    this.#terminateWorkerPool();
    this.#recordPhaseTiming('compile_all', performance.now() - tCompileAll);
    if (this.#isBootCancelled(gen)) return;
    if (firstError) {
      throw firstError;
    }

    this.#aotCachedEntries = await this.#aotCache.listEntries();
    if (this.#isBootCancelled(gen)) return;

    const compiledMods = compiledSlots.filter((m): m is CompiledMod => Boolean(m));
    let totalSlots = trampMeta.next_free_slot + 64;
    for (const cm of compiledMods) {
      totalSlots += cm.meta.functions.length;
    }

    for (let i = 0; i < moduleProgress.length; i += 1) {
      moduleProgress[i] = { ...moduleProgress[i]!, stage: 'instantiating' };
    }
    this.#loadingMessage = `Instantiating ${compiledMods.length} WASM64 module(s)...`;
    this.#bootProgress = {
      ...this.#bootProgress,
      phase: 'instantiating',
      detail: `Instantiating ${compiledMods.length} WASM64 modules in parallel...`,
      percent: 82,
      modules: moduleProgress,
    };
    this.#emitTelemetry();
    await this.#nextPaint();
    if (this.#isBootCancelled(gen)) return;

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
    const presentHookIds = new Set<number>();
    if ((trampMeta.present_hook_id ?? 0) > 0) presentHookIds.add(trampMeta.present_hook_id!);
    if ((trampMeta.egl_swap_hook_id ?? 0) > 0) presentHookIds.add(trampMeta.egl_swap_hook_id!);
    if ((trampMeta.vk_present_hook_id ?? 0) > 0) presentHookIds.add(trampMeta.vk_present_hook_id!);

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
          if (this.#shouldYieldSlice()) {
            return this.#yieldToBrowser();
          }
          return undefined;
        };
        if (
          (imm === 0x21 || imm === 0x22) &&
          typeof emu._wasmnx_emu_blob_pending === 'function' &&
          emu._wasmnx_emu_blob_pending() !== 0
        ) {
          return this.#drainPendingBlobSvc(emu, ctxBig).then(() => {
            if (this.#emuStopRequested) {
              if (this.#emu === emu) {
                getDv().setUint32(Number(ctxBig) + CPU_CTX_OFFSETS.HALT_REASON, 1, true);
              }
              return undefined;
            }
            if ((imm === 0x21 || imm === 0x22) && emu._wasmnx_emu_video_pending_count() > 0) {
              return this.#videoBridge
                .drainPending(emu, this.#gpu, () => this.#drainGpuCommandsOnly())
                .then(() => maybePark());
            }
            return maybePark();
          });
        }
        if ((imm === 0x21 || imm === 0x22) && emu._wasmnx_emu_video_pending_count() > 0) {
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
        if (presentHookIds.has(hookId)) {
          this.#drainGuestOutputs();
          return new Promise<void>((resolve) => {
            this.#emuFrameWaiters.push(resolve);
            this.#scheduleJspiPump();
          });
        }
        if (this.#shouldYieldSlice()) {
          return this.#yieldToBrowser();
        }
        return undefined;
      }) as unknown as WebAssembly.ImportValue;
    }

    // Instantiate sequentially and release each raw .wasm Uint8Array right away to minimize peak RAM
    const trampRes = await WebAssembly.instantiate(trampBytes, { env: envImports });
    if (this.#isBootCancelled(gen)) return;

    const guestInsts: WebAssembly.Instance[] = [];
    for (let idx = 0; idx < compiledMods.length; idx += 1) {
      const cm = compiledMods[idx]!;
      const res = await WebAssembly.instantiate(cm.wasmBytes, { env: envImports });
      cm.wasmBytes = new ArrayBuffer(0);
      guestInsts.push(res.instance);
      if (this.#isBootCancelled(gen)) return;
      moduleProgress[idx] = { ...moduleProgress[idx]!, stage: 'ready' };
      const pct = 82 + Math.round((14 * (idx + 1)) / Math.max(1, compiledMods.length));
      this.#bootProgress = {
        ...this.#bootProgress,
        phase: 'instantiating',
        detail: `Instantiated ${idx + 1}/${compiledMods.length} WASM64 modules`,
        percent: Math.min(96, pct),
        modules: moduleProgress,
      };
      this.#emitTelemetry();
    }

    const trampInst = trampRes.instance;
    for (const entry of trampMeta.entries) {
      const fn = trampInst.exports[entry.export];
      if (typeof fn === 'function') {
        dispatchTable.set(entry.slot, fn);
      }
    }

    let nextSlot = trampMeta.next_free_slot;
    let entryInst: WebAssembly.Instance | null = null;
    let registeredCount = 0;
    this.#emuSliceStartMs = performance.now();
    for (let i = 0; i < compiledMods.length; i += 1) {
      const cm = compiledMods[i]!;
      const inst = guestInsts[i]!;
      if (cm.index === 0) {
        entryInst = inst;
      }
      for (const fn of cm.meta.functions) {
        const mvFn = inst.exports[fn.dispatch_export];
        if (typeof mvFn === 'function') {
          dispatchTable.set(nextSlot, mvFn);
          emu._wasmnx_emu_register_dispatch(BigInt(fn.vaddr), nextSlot);
          nextSlot += 1;
          registeredCount += 1;
          if ((registeredCount & 8191) === 0 && performance.now() - this.#emuSliceStartMs >= 8) {
            await this.#yieldToBrowser();
            if (this.#isBootCancelled(gen)) return;
          }
        }
      }
    }

    if (!entryInst || typeof entryInst.exports.run !== 'function') {
      throw new Error('Recompiled entry WASM module does not export run(ctx).');
    }

    this.#bootProgress = {
      ...this.#bootProgress,
      phase: 'starting',
      detail: `Starting guest threads for ${target.name}...`,
      percent: 98,
    };
    this.#emitTelemetry();
    await this.#nextPaint();
    if (this.#isBootCancelled(gen)) return;

    const ctxPtr = emu._wasmnx_emu_main_ctx_ptr();
    const entryPc = emu._wasmnx_emu_entry_pc();
    getDv().setBigUint64(Number(ctxPtr) + CPU_CTX_OFFSETS.PC, entryPc, true);

    this.#runMode = 'guest';
    this.#paused = false;
    this.#lastGuestCrashLine = null;
    this.#bootProgress = createIdleBootProgress();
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
          const hr =
            this.#emu === emu
              ? getDv().getUint32(Number(ctxPtr) + CPU_CTX_OFFSETS.HALT_REASON, true)
              : 1;
          const finalPc =
            this.#emu === emu
              ? getDv().getBigUint64(Number(ctxPtr) + CPU_CTX_OFFSETS.PC, true)
              : 0n;
          this.#emuStopRequested = true;
          this.#wakeAllParked(1);
          if (this.#runMode === 'guest') {
            this.#runMode = 'idle';
          }
          this.#emuActiveThreadCount = 0;
          if (!this.#errorMessage) {
            if (this.#lastGuestCrashLine) {
              this.#errorMessage = `${target.name}: ${this.#formatGuestCrash(this.#lastGuestCrashLine)}`;
            } else if (hr === 2) {
              this.#errorMessage = `${target.name}: Guest hit svcBreak at PC=0x${finalPc.toString(16)}`;
            } else if (hr === 4) {
              this.#errorMessage = `${target.name}: Unresolved guest PC 0x${finalPc.toString(16)}`;
            } else if (hr === 5) {
              this.#errorMessage = `${target.name}: Guest memory access fault at PC=0x${finalPc.toString(16)}`;
            } else if (hr === 6) {
              this.#errorMessage = `${target.name}: Unhandled guest CPU exception at PC=0x${finalPc.toString(16)}`;
            }
          }
          this.#appendLog(
            'SYS',
            this.#errorMessage ? 'error' : 'info',
            `${target.name} main thread exited.`,
          );
          this.#emitTelemetry();
        })
        .catch((err) => {
          this.#errorMessage = this.#formatError(err);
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
        this.#errorMessage = this.#formatError(err);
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
    // Never starve the browser main thread in an endless microtask chain:
    // if the current guest time-slice has exceeded 8 ms, hand control back to the
    // browser event loop before waking the next guest thread.
    if (performance.now() - this.#emuSliceStartMs >= 8) {
      setTimeout(() => {
        this.#emuSliceStartMs = performance.now();
        this.#pumpJspiScheduler();
      }, 0);
    } else {
      this.#scheduleMacrotask(() => this.#pumpJspiScheduler());
    }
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

    const gpuBytes = emu._wasmnx_emu_drain_gpu_cmds();
    if (gpuBytes > 16 && this.#gpu.isReady) {
      const gpuPtr = Number(emu._wasmnx_emu_gpu_cmds_ptr());
      const ramBytes = new Uint8Array(emu.wasmMemory.buffer);
      const prevFrames = this.#gpu.getStats().frameCount;
      try {
        this.#gpu.executeStream(emu.wasmMemory.buffer, ramBytes, gpuPtr, gpuBytes);
        const presented = this.#gpu.getStats().frameCount - prevFrames;
        for (let i = 0; i < presented; i += 1) {
          this.#countPresentedFrame();
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        this.#handleGpuError(`executeStream fault: ${msg}`);
      }
    }

    for (let iter = 0; iter < 8; iter += 1) {
      const audioFrames = emu._wasmnx_emu_drain_audio_f32(2048);
      if (audioFrames <= 0) {
        break;
      }
      if (!this.#muted) {
        const audioPtr = Number(emu._wasmnx_emu_audio_ptr());
        const samples = new Float32Array(emu.wasmMemory.buffer, audioPtr, audioFrames * 2);
        this.#audio.writeInterleavedPcm(samples);
      }
    }

    const logCount = emu._wasmnx_emu_log_count();
    while (this.#emuLastLogCursor < logCount) {
      const line = emu.UTF8ToString(Number(emu._wasmnx_emu_get_log(this.#emuLastLogCursor))).trim();
      this.#emuLastLogCursor += 1;
      if (line.length === 0) {
        continue;
      }
      const isCrashLine =
        line.startsWith('[svcBreak]') ||
        line.startsWith('[cpu] Unresolved') ||
        line.startsWith('[cpu] MemFault') ||
        line.startsWith('[cpu] Exception');
      if (isCrashLine) {
        this.#lastGuestCrashLine = line;
        this.#appendLog('SVC', 'error', line);
        continue;
      }
      if (!this.#inspectorVisible && !this.#devMode) {
        continue;
      }
      if (!this.#verboseTrace && line.startsWith('[lm] File not found:')) {
        continue;
      }
      this.#appendLog('SVC', 'info', line);
    }
  }

  runGpuSelfTest(animated = false): void {
    if (!this.#gpu.isReady) {
      this.#errorMessage = 'WebGPU device is not available. Self-test requires WebGPU.';
      this.#appendLog('GPU', 'error', this.#errorMessage);
      this.#emitTelemetry();
      return;
    }

    if (this.#bootProgress.active) {
      this.#bootGeneration += 1;
      this.#terminateWorkerPool();
      this.#bootProgress = createIdleBootProgress();
      this.#loadingMessage = null;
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
    if (this.#bootProgress.active) {
      this.#bootGeneration += 1;
      this.#terminateWorkerPool();
      this.#bootProgress = createIdleBootProgress();
      this.#loadingMessage = null;
    }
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
    this.#pendingLaunchTitleId = 0n;
    this.#activeBlobs = [];
    this.#inFlightBlobReads.clear();
    this.#wakeAllParked(1);
    this.#videoBridge.dispose();
    this.#gpu.resetGuestResources();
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

        if (typeof this.#emu._wasmnx_emu_requested_launch_title_id === 'function') {
          const requestedTid = this.#emu._wasmnx_emu_requested_launch_title_id();
          if (requestedTid !== 0n && requestedTid !== this.#pendingLaunchTitleId) {
            this.#pendingLaunchTitleId = requestedTid;
            const tidHex = requestedTid.toString(16).toUpperCase().padStart(16, '0');
            this.#appendLog('SYS', 'info', `Home Menu requested launch for title ${tidHex}.`);
            void this.#handleAppletRequestedLaunch(tidHex);
          }
        }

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

  #recordPhaseTiming(phase: string, elapsedMs: number): void {
    const rounded = Math.round(elapsedMs);
    this.#phaseTimingsMs[phase] = rounded;
    if (this.#devMode) {
      const heapMb = this.#emu
        ? (this.#emu.wasmMemory.buffer.byteLength / (1024 * 1024)).toFixed(1)
        : '0.0';
      this.#appendLog('DEV', 'info', `phase=${phase} elapsed=${rounded}ms heap=${heapMb}MiB`);
    }
  }

  #countPresentedFrame(): void {
    this.#fpsFrameAccum += 1;
    if (!this.#firstPresentLogged && this.#runMode === 'guest' && this.#bootStartedAtMs > 0) {
      this.#firstPresentLogged = true;
      this.#recordPhaseTiming('first_present', performance.now() - this.#bootStartedAtMs);
    }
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
    // Skip storing/printing chatter logs while Inspector is hidden unless Dev Mode is on or level is warn/error
    if (!this.#inspectorVisible && !this.#devMode && level === 'info') {
      return;
    }

    const now = new Date();
    const timestamp = now.toTimeString().slice(0, 8);
    const key = `${source}|${level}|${message}`;

    if (this.#logs.length > 0 && key === this.#lastLogKey) {
      this.#lastLogRepeat += 1;
      const last = this.#logs[this.#logs.length - 1]!;
      const updated: LogEntry = {
        ...last,
        timestamp,
        message: `${this.#lastLogBase} (x${this.#lastLogRepeat})`,
      };
      this.#logs = [...this.#logs.slice(0, -1), updated];
      if (this.#inspectorVisible) {
        for (const listener of this.#logListeners) {
          listener(this.#logs);
        }
      }
      return;
    }

    this.#lastLogKey = key;
    this.#lastLogBase = message;
    this.#lastLogRepeat = 1;

    const entry: LogEntry = {
      id: this.#nextLogId,
      timestamp,
      source,
      level,
      message,
    };
    this.#nextLogId += 1;
    this.#logs = [...this.#logs.slice(-(MAX_LOG_ENTRIES - 1)), entry];
    if (this.#devMode && typeof console !== 'undefined') {
      const line = `[WasmNX ${timestamp} ${source}] ${message}`;
      if (level === 'error') {
        console.error(line);
      } else if (level === 'warn') {
        console.warn(line);
      } else {
        console.info(line);
      }
    }
    if (this.#inspectorVisible) {
      for (const listener of this.#logListeners) {
        listener(this.#logs);
      }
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
    this.#bootGeneration += 1;
    this.#terminateWorkerPool();
    this.stopGuestThreads();
    this.#videoBridge.dispose();
    this.#hid.detach(window);
    if (typeof window !== 'undefined' && this.#audioUnlockHandler) {
      window.removeEventListener('pointerdown', this.#audioUnlockHandler);
      window.removeEventListener('keydown', this.#audioUnlockHandler);
      this.#audioUnlockHandler = null;
    }
    void this.#audio.stop();
    this.#gpu.destroy();
  }
}
