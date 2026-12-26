import { AudrenSink, type AudrenStats } from '../audio/audren_sink';
import type { BcTranscodeFn, GpuBackendKind, GpuExecutor, GpuExecutorStats } from '../gpu/gpu_executor';
import { WebGl2Executor } from '../gpu/webgl2_executor';
import { WebGpuExecutor } from '../gpu/webgpu_executor';
import { controllerSettings } from '../input/controller_settings';
import { gameCombiner } from './game_combiner';
import { gameOverrides, type GameOverridesSnapshot } from './game_overrides';
import { HidDriver, type HidInputSnapshot, type InputTarget, type VirtualPadState } from '../input/hid_driver';
import { NvdecWebCodecsBridge } from '../video/nvdec_webcodecs';
import type { LdnNetExports } from '../net/ldn_bridge';
import type { RoomFriend } from '../net/LdnRoomPanel';
import { featureFlags } from './feature_flags';
import {
  AotCache,
  type AotCacheEntryMeta,
  type AotStorageBackend,
} from './aot_cache';
import { base64ToBytes } from './base64';
import { ShaderCacheStore, concatBytes, type ShaderCacheKind } from './shader_cache';
import { PipelineCache } from '../gpu/pipeline_cache';
import {
  KeyVault,
  isLikelyTitleKeysText,
  type VaultSummary,
} from './key_vault';
import { FrameClock, PresentPacer } from './frame_clock';
import { CPU_CTX_OFFSETS, parseNsoHeader } from './memory_layout';
import partLoaderUrl from './core_part_loader.ts?worker&url';
import { GameCode } from './game_code';
import type { StoredCode } from './stored_code';
import { probePlatformFeatures, type PlatformFeatureReport } from './platform_probes';
import { probeWasmFeatures, type WasmFeatureResult } from './wasm_feature_probes';
import {
  MultiCoreSlotCoordinator,
  computeMultiCoreWorkerCount,
  hostThreadCount,
  isMultiCoreSupported,
  type CoreDispatchManifestEntry,
} from './multicore_coordinator';
import {
  TitleLibrary,
  buildMetadataPfs0Slice,
  normalizeTitleId,
  readPfs0HeaderFromBlob,
  type ExtractedTitleMeta,
  type LibraryScanProgress,
  type NspMetadataExtractor,
  type TitleVersion,
  type UnusedUpdate,
  type VgcStatus,
  type VgcTitleRecord,
} from './title_library';
import {
  SaveDataStore,
  inspectSaveArchive,
  makeSaveStorageKey,
  parseSaveStorageKey,
  type SavedTitleSummary,
} from './save_store';
import {
  FS_SAVE_TYPE_DEVICE,
  FS_SAVE_TYPE_SYSTEM,
  SaveImportTargetRequiredError,
  createEmptySaveTree,
  encodeWxSave,
  exportAllSavesToJksvZip,
  exportWxSaveToJksvZip,
  importSaveFromEntries,
  importSaveFromZip,
  inspectSaveImportFromEntries,
  inspectSaveImportFromZip,
  isWxSaveBytes,
  parseTitleIdHex,
  sniffZipKind,
  type BulkSaveExportItem,
  type SaveImportEntry,
  type SaveImportPreview,
} from './save_archive';
import { extractZipSubset, hasCompressedEntries } from './zip_archive';
import {
  DEFAULT_ACCOUNT_UID_HEX,
  INITIAL_LAUNCH_COMPLETED_FLAGS,
  SystemSettingsStore,
  bytesToUidHex,
  normalizeAccountUidHex,
  uidHexToBytes,
  type SystemSettingsPatch,
  type SystemSettingsSnapshot,
  type UserAccountProfile,
} from './system_settings';
import {
  getSystemTitleInfo,
  isWebKitAppletProgramId,
} from './system_titles';
import {
  buildWebCommonReturnValue,
  parseWebAppletInData,
  type WebAppletSession,
} from './web_applet';
import type {
  RecompileNsoResponse,
  RecompileStage,
  RecompileWorkerMessage,
} from './recompiler_worker';

export type {
  GpuBackendKind,
  GpuExecutor,
  GpuExecutorStats,
  SaveImportPreview,
  SavedTitleSummary,
  SystemSettingsPatch,
  SystemSettingsSnapshot,
  UserAccountProfile,
  VgcStatus,
  VgcTitleRecord,
  WebAppletSession,
};

export { SaveImportTargetRequiredError };

export interface PreparedSaveImport {
  files: File[];
  isZip: boolean;
  preview: SaveImportPreview;
  presetTitleId: string | null;
  presetAccountUid: string | null;
}

export interface SaveExportOutput {
  fileName: string;
  bytes: Uint8Array;
  fileCount: number;
  totalBytes: number;
}

export interface BulkSaveExportOutput {
  fileName: string;
  bytes: Uint8Array;
  saveCount: number;
  fileCount: number;
  totalBytes: number;
}

export interface SaveImportOutput {
  summary: SavedTitleSummary;
  titleId: string;
  fileCount: number;
  totalBytes: number;
  warning: string | null;
}

export type ProcessSlotId = 'qlaunch' | 'game' | 'applet' | 'subapplet' | 'overlay';

export interface ProcessStateSnapshot {
  foregroundSlot: ProcessSlotId | null;
  activeSlots: readonly ProcessSlotId[];
  foregroundName: string | null;
  foregroundVersion: string | null;
  foregroundTitleId: string | null;
  homeMenuAlive: boolean;
  gameAlive: boolean;
  gameName: string | null;
  gameTitleId: string | null;
  appletAlive: boolean;
  overlayAlive: boolean;
  overlayOpen: boolean;
  overlayLogoActive: boolean;
  homeShortBlocked: boolean;
  homeLongBlocked: boolean;
}

export const GPU_BACKEND_STORAGE_KEY = 'wasmnx-gpu-backend-v1';
export const COMPAT_ACCEPTED_STORAGE_KEY = 'wasmnx-compat-accepted-v1';

export interface SystemAppletDescriptor {
  id: string;
  programId: bigint;
  label: string;
  shortName: string;
}

export const SYSTEM_APPLETS: readonly SystemAppletDescriptor[] = [
  { id: 'qlaunch', programId: 0x0100000000001000n, label: 'Home Menu', shortName: 'qlaunch' },
  { id: 'controller', programId: 0x0100000000001003n, label: 'Controllers', shortName: 'controller' },
  { id: 'splay', programId: 0x0100000000001048n, label: 'GameShare', shortName: 'splay' },
  { id: 'myPage', programId: 0x0100000000001013n, label: 'My Page', shortName: 'myPage' },
  { id: 'playerSelect', programId: 0x0100000000001007n, label: 'Player Select', shortName: 'playerSelect' },
  { id: 'miiEdit', programId: 0x0100000000001009n, label: 'Mii Editor', shortName: 'miiEdit' },
  { id: 'photoViewer', programId: 0x010000000000100dn, label: 'Album', shortName: 'photoViewer' },
  { id: 'swkbd', programId: 0x0100000000001008n, label: 'Keyboard', shortName: 'swkbd' },
  { id: 'web', programId: 0x010000000000100an, label: 'Web Browser', shortName: 'web' },
  { id: 'offlineWeb', programId: 0x010000000000100fn, label: 'Offline Web', shortName: 'offlineWeb' },
  { id: 'netConnect', programId: 0x0100000000001006n, label: 'Internet Settings', shortName: 'netConnect' },
  { id: 'maintenance', programId: 0x0100000000001015n, label: 'Maintenance Mode', shortName: 'maintenance' },
  { id: 'error', programId: 0x0100000000001005n, label: 'Error Viewer', shortName: 'error' },
] as const;

const HOME_MENU_PROGRAM_ID = 0x0100000000001000n;
const MII_EDITOR_PROGRAM_ID = 0x0100000000001009n;
const OVERLAY_DISP_PROGRAM_ID = 0x010000000000100cn;
const STARTER_PROGRAM_ID = 0x0100000000001012n;

const HORIZON_APPLET_ID_MAP: Readonly<Record<number, { programId: bigint; label: string }>> = {
  0x02: { programId: 0x010000000000100cn, label: 'Quick Settings' },
  0x03: { programId: 0x0100000000001000n, label: 'Home Menu' },
  0x04: { programId: 0x0100000000001012n, label: 'Initial Setup' },
  0x0a: { programId: 0x0100000000001001n, label: 'Auth' },
  0x0b: { programId: 0x0100000000001002n, label: 'amiibo Settings' },
  0x0c: { programId: 0x0100000000001003n, label: 'Controllers' },
  0x0d: { programId: 0x0100000000001004n, label: 'Data Erase' },
  0x0e: { programId: 0x0100000000001005n, label: 'Error' },
  0x0f: { programId: 0x0100000000001006n, label: 'Internet Settings' },
  0x10: { programId: 0x0100000000001007n, label: 'Player Select' },
  0x11: { programId: 0x0100000000001008n, label: 'Keyboard' },
  0x12: { programId: 0x0100000000001009n, label: 'Mii Editor' },
  0x13: { programId: 0x010000000000100an, label: 'Web Browser' },
  0x14: { programId: 0x010000000000100bn, label: 'Nintendo eShop' },
  0x15: { programId: 0x010000000000100dn, label: 'Album' },
  0x16: { programId: 0x010000000000100en, label: 'Settings' },
  0x17: { programId: 0x010000000000100fn, label: 'Offline Web' },
  0x18: { programId: 0x0100000000001010n, label: 'Login & Share' },
  0x19: { programId: 0x0100000000001011n, label: 'Wi-Fi Web Auth' },
  0x1a: { programId: 0x0100000000001013n, label: 'My Page' },
  0x22: { programId: 0x0100000000001007n, label: 'Player Select' },
  0x32: { programId: 0x010000000000100fn, label: 'Offline Web' },
  0x33: { programId: 0x010000000000100fn, label: 'Offline Web' },
  0x35: { programId: 0x0100000000001010n, label: 'Login & Share' },
  0x36: { programId: 0x0100000000001010n, label: 'Login & Share' },
  0x37: { programId: 0x0100000000001010n, label: 'Login & Share' },
  0x66: { programId: 0x0100000000001048n, label: 'GameShare' },
};

export interface LibrarySnapshot {
  mountedFolderName: string | null;
  savedFolderName: string | null;
  hasSavedFolderHandle: boolean;
  supportsDirectoryPicker: boolean;
  scanning: boolean;
  scanDetail: string | null;
  titles: readonly VgcTitleRecord[];
  unusedUpdates: readonly UnusedUpdate[];
}

export interface PlatformCapabilities {
  webgpu: boolean;
  webgl2: boolean;
  wasm64: boolean;
  sharedArrayBuffer: boolean;
  crossOriginIsolated: boolean;
  wasmSimd: boolean;
  jspi: boolean;
  opfs: boolean;
  audioWorklet: boolean;
  wasmFeatures: readonly WasmFeatureResult[];
  platform: PlatformFeatureReport;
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
  capturedNsoCount: number;
  autoSendNsoOnCrash: boolean;
  nsoUploadBusy: boolean;
  lastNsoUpload: string | null;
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

export type RunMode = 'idle' | 'guest';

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
  immersive: boolean;
  title: string;
  subtitle: string | null;
  iconUrl: string | null;
  phase: BootPhase;
  detail: string;
  percent: number;
  startedAtMs: number;
  modules: readonly BootModuleProgress[];
}

export interface FatalErrorState {
  codeText: string;
  rawHex: string;
  module: number;
  description: number;
  policy: number;
  programId: string;
  processName: string;
  slotId: ProcessSlotId;
  firmwareVersion: string | null;
  pc: string | null;
  lr: string | null;
  sp: string | null;
  startAddress: string | null;
  backtrace: readonly string[];
}

export interface TelemetrySnapshot {
  initialized: boolean;
  initDetail: string;
  initPercent: number;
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
  gpuBackend: GpuBackendKind;
  gpu: GpuExecutorStats;
  audio: AudrenStats;
  hid: HidInputSnapshot;
  bootProgress: BootProgressState;
  vault: VaultSummary;
  library: LibrarySnapshot;
  saves: readonly SavedTitleSummary[];
  processes: ProcessStateSnapshot;
  settings: SystemSettingsSnapshot;
  activeWebApplet: WebAppletSession | null;
  dev: DevTelemetrySnapshot;
  loadingMessage: string | null;
  errorMessage: string | null;
  fatalError: FatalErrorState | null;
}

export type HostListener = (snapshot: TelemetrySnapshot, periodic: boolean) => void;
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

interface CompiledCode {
  wasmBytes: ArrayBuffer;
  stored: StoredCode | null;
  meta: GuestModuleMeta;
  functionCount: number;
  byteLength: number;
}

function readCompiledCode({ stored, wasmBytes, metadataJson }: RecompileNsoResponse): CompiledCode | null {
  if (stored) {
    return {
      wasmBytes: new ArrayBuffer(0),
      stored,
      meta: { functions: [] },
      functionCount: stored.addresses.length,
      byteLength: stored.file.size,
    };
  }
  if (!wasmBytes || !metadataJson) return null;
  const meta = JSON.parse(metadataJson) as GuestModuleMeta;
  return { wasmBytes, stored: null, meta, functionCount: meta.functions.length, byteLength: wasmBytes.byteLength };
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
  PThread?: {
    pthreads?: Record<number, Worker>;
    terminateRuntime?: () => void;
    terminateAllThreads?: () => void;
  };

  _wasmnx_emu_create(ramBytes: bigint, serviceProfile: number): number;
  _wasmnx_emu_destroy(): void;
  _wasmnx_emu_reduce_memory_use(): void;
  _wasmnx_emu_release_boot_scratch?(): void;
  _wasmnx_emu_program_id?(): bigint;
  _wasmnx_emu_savedata_dirty?(): number;
  _wasmnx_emu_export_savedata_size?(): number;
  _wasmnx_emu_export_savedata_ptr?(): bigint;
  _wasmnx_emu_import_savedata?(ptr: bigint, len: number): number;
  _wasmnx_emu_shader_cache_version(): bigint;
  _wasmnx_emu_load_shader_cache(ptr: bigint, len: number): void;
  _wasmnx_emu_take_shader_cache(): number;
  _wasmnx_emu_shader_cache_ptr(): bigint;
  _wasmnx_emu_enable_shader_dump(): void;
  _wasmnx_emu_take_shader_dump(): number;
  _wasmnx_emu_shader_dump_ptr(): bigint;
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
  _wasmnx_emu_begin_load_firmware_streamed(zipSize: bigint, prodKeysPtr: bigint): number;
  _wasmnx_emu_step_load_firmware_streamed(): number;
  _wasmnx_emu_blob_pending?(): number;
  _wasmnx_emu_blob_pending_ctx?(ctxPtr: bigint): number;
  _wasmnx_emu_blob_pending_id?(): number;
  _wasmnx_emu_blob_pending_offset?(): bigint;
  _wasmnx_emu_blob_pending_size?(): number;
  _wasmnx_emu_blob_pending_id_ctx?(ctxPtr: bigint): number;
  _wasmnx_emu_blob_pending_offset_ctx?(ctxPtr: bigint): bigint;
  _wasmnx_emu_blob_pending_size_ctx?(ctxPtr: bigint): number;
  _wasmnx_emu_blob_staging_ptr?(size: number): bigint;
  _wasmnx_emu_blob_feed_chunk?(blobId: number, offset: bigint, actualSize: number): number;
  _wasmnx_emu_retry_pending_svc?(ctxPtr: bigint): number;
  _wasmnx_emu_load_firmware(zipPtr: bigint, zipSize: bigint, prodKeysPtr: bigint): number;
  _wasmnx_emu_load_firmware_take?(zipPtr: bigint, zipSize: bigint, prodKeysPtr: bigint): number;
  _wasmnx_emu_firmware_manifest_json?(): bigint;
  _wasmnx_emu_firmware_display_title?(): bigint;
  _wasmnx_emu_firmware_display_version?(): bigint;
  _wasmnx_emu_export_system_version_ptr?(): bigint;
  _wasmnx_emu_export_shared_font_ptr?(): bigint;
  _wasmnx_emu_export_shared_font_size?(): number;
  _wasmnx_emu_export_shared_font_table_ptr?(): bigint;
  _wasmnx_emu_attach_preloaded_firmware?(
    svPtr: bigint,
    svLen: number,
    fontPtr: bigint,
    fontLen: number,
    tablePtr: bigint,
  ): number;
  _wasmnx_emu_export_sysdata_romfs_size?(dataId: bigint): number;
  _wasmnx_emu_export_sysdata_romfs_ptr?(): bigint;
  _wasmnx_emu_attach_preloaded_sysdata?(dataId: bigint, ptr: bigint, len: number): number;
  _wasmnx_emu_load_firmware_applet?(
    programId: bigint,
    zipPtr: bigint,
    zipLen: bigint,
    prodKeysPtr: bigint,
  ): number;
  _wasmnx_emu_load_firmware_applet_take?(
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
  _wasmnx_emu_clear_requested_launch_title_id?(): void;
  _wasmnx_emu_consume_requested_launch_user_uid?(): bigint;
  _wasmnx_emu_set_nacp_launch_flags?(
    startupUserAccount: number,
    logoHandling: number,
    hasExplicitPreselectedUser: number,
  ): void;
  _wasmnx_emu_loaded_logo_png_ptr?(): bigint;
  _wasmnx_emu_loaded_logo_png_size?(): number;
  _wasmnx_emu_loaded_logo_gif_ptr?(): bigint;
  _wasmnx_emu_loaded_logo_gif_size?(): number;
  _wasmnx_emu_set_logo_assets?(
    appId: bigint,
    pngPtr: bigint,
    pngSize: number,
    gifPtr: bigint,
    gifSize: number,
  ): void;
  _wasmnx_emu_set_settings_json?(jsonPtr: bigint): number;
  _wasmnx_emu_settings_dirty?(): number;
  _wasmnx_emu_get_settings_json?(): bigint;
  _wasmnx_emu_push_applet_in_data?(ptr: bigint, len: number): void;
  _wasmnx_emu_clear_applet_in_data?(): void;
  _wasmnx_emu_pop_applet_out_data_size?(): number;
  _wasmnx_emu_pop_applet_out_data_ptr?(): bigint;
  _wasmnx_emu_pop_applet_interactive_out_data_size?(): number;
  _wasmnx_emu_pop_applet_interactive_out_data_ptr?(): bigint;
  _wasmnx_emu_push_applet_interactive_in_data?(ptr: bigint, len: number): void;
  _wasmnx_emu_push_caller_interactive_out_data?(ptr: bigint, len: number): void;
  _wasmnx_emu_pop_caller_interactive_in_data_size?(): number;
  _wasmnx_emu_pop_caller_interactive_in_data_ptr?(): bigint;
  _wasmnx_emu_set_lle_library_applets_available?(available: number): void;
  _wasmnx_emu_set_caller_applet_identity?(appletId: number, programId: bigint): void;
  _wasmnx_emu_pop_pending_applet?(): number;
  _wasmnx_emu_pending_applet_mode?(): number;
  _wasmnx_emu_pending_applet_suspend_caller?(): number;
  _wasmnx_emu_take_wound_state(): number;
  _wasmnx_emu_wound_state_ptr(): bigint;
  _wasmnx_emu_restore_wound_state(ptr: bigint, len: number): number;
  _wasmnx_emu_focus_suspend_mask?(): number;
  _wasmnx_emu_set_capture_image?(kind: number, ptr: bigint, size: number): void;
  _wasmnx_emu_pending_applet_in_data_count?(): number;
  _wasmnx_emu_pending_applet_in_data_ptr?(idx: number): bigint;
  _wasmnx_emu_pending_applet_in_data_size?(idx: number): number;
  _wasmnx_emu_clear_pending_completion_out_data?(): void;
  _wasmnx_emu_push_completion_out_data?(ptr: bigint, len: number): void;
  _wasmnx_emu_complete_library_applet?(result: number): void;
  _wasmnx_emu_applet_exit_requested?(): number;
  _wasmnx_emu_push_applet_message?(msg: number): void;
  _wasmnx_emu_set_focus_state?(focusState: number): void;
  _wasmnx_emu_set_application_running?(titleId: bigint, running: number): void;
  _wasmnx_emu_pop_host_window_event?(): number;
  _wasmnx_emu_fatal_error_json?(): bigint;
  _wasmnx_emu_overlay_status?(): number;
  _wasmnx_emu_home_button_block_mask?(): number;
  _wasmnx_emu_push_ovln_message?(tag: number): void;
  _wasmnx_emu_notify_friend_online?(uid: bigint, friendId: bigint): void;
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
  _wasmnx_emu_unregister_dispatch_range?(startVa: bigint, endVa: bigint): void;
  _wasmnx_emu_pending_dynamic_module_count?(): number;
  _wasmnx_emu_pending_unloaded_module_count?(): number;
  _wasmnx_emu_pop_pending_dynamic_module?(): number;
  _wasmnx_emu_dynamic_module_meta_json?(): bigint;
  _wasmnx_emu_dynamic_module_raw_ptr?(): bigint;
  _wasmnx_emu_dynamic_module_raw_size?(): number;
  _wasmnx_emu_pop_unloaded_dynamic_module?(): bigint;
  _wasmnx_emu_drain_gpu_cmds(): number;
  /** 0 while a guest core holds the lock that draining needs. */
  _wasmnx_emu_gpu_drain_ready?(): number;
  _wasmnx_emu_gpu_frame_ready?(frame: number): number;
  _wasmnx_emu_start_replay_thread?(): void;
  onGpuReplayed?: () => void;
  _wasmnx_emu_last_gpu_bank?(): number;
  _wasmnx_emu_gpu_cmds_ptr(): bigint;
  _wasmnx_emu_gpu_cmds_ptr_bank?(bank: number): bigint;
  _wasmnx_emu_gpu_drain_complete?(bank: number): void;
  _wasmnx_emu_drain_audio_f32(maxFrames: number): number;
  _wasmnx_emu_audio_ptr(): bigint;
  _wasmnx_emu_video_pending_count(): number;
  _wasmnx_emu_video_pop_job_json(): bigint;
  _wasmnx_emu_video_write_guest_bytes(guestVa: bigint, srcPtr: bigint, size: number): number;
  _wasmnx_emu_gpu_readback_count?(): number;
  _wasmnx_emu_gpu_pop_readback_json?(): bigint;
  _wasmnx_emu_complete_sample_report?(gpuAddress: bigint, samples: bigint, seq: number): void;
  _wasmnx_emu_complete_target_read?(seq: number, pixels: bigint, size: number): void;
  _wasmnx_bcn_encode_rgba8?(
    mode: number,
    rgbaPtr: bigint,
    width: number,
    height: number,
    outPtr: bigint,
    outCap: number,
  ): number;
  _wasmnx_bc_to_astc(
    format: number,
    swizzle: number,
    src: bigint,
    srcRowBytes: number,
    blocksX: number,
    blocksY: number,
    out: bigint,
    outCap: number,
  ): number;
  _wasmnx_bc_unpack(
    channels: number,
    isSigned: number,
    src: bigint,
    srcRowBytes: number,
    blocksX: number,
    blocksY: number,
    out: bigint,
    outCap: number,
  ): number;
  _wasmnx_emu_log_count(): number;
  _wasmnx_emu_get_log(idx: number): bigint;
  _wasmnx_emu_last_error(): bigint;
  _wasmnx_emu_describe_threads(): bigint;
  _wasmnx_emu_svc_count(): bigint;
  _wasmnx_emu_interpose_count(): bigint;
  _wasmnx_emu_thread_count(): number;
  _wasmnx_emu_thread_ctx_ptr(idx: number): bigint;
  _wasmnx_emu_thread_state(idx: number): number;
  _wasmnx_emu_thread_host_core?(idx: number): number;
  _wasmnx_emu_set_worker_core_id?(coreId: number): void;
  _wasmnx_emu_net_set_enabled?(enabled: number): void;
  _wasmnx_emu_set_friends?(records: bigint, count: number): void;
  _wasmnx_emu_spawn_core_worker?(coreId: number): bigint;
  _wasmnx_emu_is_core_worker_ready?(coreId: number): number;
  _wasmnx_emu_poll_scheduler(expireIfStalled: number): number;
  _wasmnx_emu_signal_vsync(): void;
  _wasmnx_emu_set_audio_buffered?(frames: number): void;
  _wasmnx_emu_pad_states_ptr(): bigint;
  _wasmnx_emu_publish_pads(): void;
  _wasmnx_emu_present_interval(): number;
  _wasmnx_emu_controller_assignment(): number;
  _wasmnx_emu_set_controller_assignment(packed: number): void;
  _wasmnx_emu_motion_state_ptr(): bigint;
  _wasmnx_emu_publish_motion(): void;
  _wasmnx_emu_take_vibration(): bigint;
  _wasmnx_emu_set_touch_input?(active: number, x: number, y: number): void;

  _wasmnx_host_svc: WebAssembly.ImportValue;
  _wasmnx_host_resolve_pc: WebAssembly.ImportValue;
  _wasmnx_host_interpose: WebAssembly.ImportValue;
  _wasmnx_host_interpose_direct: WebAssembly.ImportValue;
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
// Initial sizes; the emulator adds memory when a program needs more.
const GUEST_RAM_BYTES_NSP = 768n * 1024n * 1024n;
const GUEST_RAM_BYTES_QLAUNCH = 320n * 1024n * 1024n;
const GUEST_RAM_BYTES_APPLET = 256n * 1024n * 1024n;
const GUEST_RAM_BYTES_WEB_APPLET = 384n * 1024n * 1024n;
const GUEST_RAM_BYTES_OVERLAY = 160n * 1024n * 1024n;

type BootTarget =
  | { kind: 'nso'; name: string; nsoBytes: Uint8Array }
  | {
      kind: 'nsp';
      name: string;
      baseNsp: Blob;
      updateNsp: Blob | null;
      preselectedAccountUid?: string | null;
      fromQlaunchPreselected?: boolean;
    }
  | {
      kind: 'applet';
      name: string;
      programId: bigint;
      callerInData?: Uint8Array[];
      callerSlotId?: ProcessSlotId | null;
      callerAppletId?: number;
      callerProgramId?: bigint;
      libraryAppletMode?: number;
      suspendCallerOutOfFocus?: boolean;
      unwind?: AppletUnwind;
    };

/** Relaunches an applet that closed itself to run another one, with that applet's result. */
interface AppletUnwind {
  state: Uint8Array;
  result: number;
  outData: Uint8Array[];
}

function initialGuestRamBytes(slotId: ProcessSlotId, target: BootTarget): bigint {
  if (slotId === 'overlay') return GUEST_RAM_BYTES_OVERLAY;
  if (slotId === 'qlaunch') return GUEST_RAM_BYTES_QLAUNCH;
  if (slotId === 'applet' || slotId === 'subapplet') {
    const isWebApplet = target.kind === 'applet' && isWebKitAppletProgramId(target.programId);
    return isWebApplet ? GUEST_RAM_BYTES_WEB_APPLET : GUEST_RAM_BYTES_APPLET;
  }
  return target.kind === 'nso' ? GUEST_RAM_BYTES_NSO : GUEST_RAM_BYTES_NSP;
}

function describeExtraction(target: BootTarget): string {
  switch (target.kind) {
    case 'applet':
      return `Extracting ${target.name} from Switch firmware archive...`;
    case 'nsp':
      return 'Decrypting NSP, NCA sections, ExeFS, and RomFS...';
    case 'nso':
      return `Loading NSO image ${target.name}...`;
  }
}

interface LoadedDynamicNroEntry {
  baseVa: bigint;
  endVa: bigint;
  slotStart: number;
  slotCount: number;
  instances: WebAssembly.Instance[];
}

/** A frame held back at least this long was ready early, so the game keeps up with the display. */
const SPARE_FRAME_TIME_MS = 4;
const FRAME_TRACE_INTERVAL_MS = 15_000;
const FRAME_TRACE_LIMIT = 12;
const THREAD_REPORT_INTERVAL_MS = 5_000;

function createRecompilerWorker(): Worker {
  return new Worker(new URL('./recompiler_worker.ts', import.meta.url), { type: 'module' });
}

function captureName(title: string): string {
  return (title || 'title').replace(/[^A-Za-z0-9._-]+/g, '_').slice(0, 48);
}

/** Dev server only: saves one file to dev_captures/<session>. */
async function postDevCapture(session: string, filename: string, body: BodyInit, append = false): Promise<void> {
  const res = await fetch('/__dev/capture-nso', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/octet-stream',
      'X-Wasmnx-Session': session,
      'X-Wasmnx-Filename': filename,
      'X-Wasmnx-Append': append ? '1' : '0',
    },
    body,
  });
  if (res.ok) return;
  const detail = (await res.text().catch(() => '')).slice(0, 120);
  throw new Error(detail ? `HTTP ${res.status}: ${detail}` : `HTTP ${res.status}`);
}

/** Dev server only: writes a title's shaders and pipelines to dev_captures, in order. */
class ShaderDumpWriter {
  #session: string;
  #queue: Promise<void> = Promise.resolve();
  #failed = false;

  constructor(title: string, kind: 'shaders' | 'frames' | 'threads') {
    this.#session = `${captureName(title)}_${kind}`;
  }

  write(filename: string, bytes: Uint8Array, append: boolean): void {
    this.#queue = this.#queue.then(async () => {
      if (this.#failed) return;
      await postDevCapture(this.#session, filename, bytes as BodyInit, append);
    }).catch((err: unknown) => {
      this.#failed = true;
      console.warn('[WasmNX] Shader dump stopped:', err);
    });
  }
}

interface SlotShaderCache {
  dump: ShaderDumpWriter | null;
  titleId: string;
  version: string;
  pipelines: PipelineCache | null;
  flushTimer: number;
}

interface GuestProcessSlot {
  id: ProcessSlotId;
  name: string;
  displayVersion: string | null;
  programId: bigint;
  titleIdHex: string;
  accountUid: string | null;
  saveStorageKey: string;
  nacpStartupUserAccount: number;
  nacpLogoHandling: number;
  firstFramePresented: boolean;
  isApplication: boolean;
  isOverlay: boolean;
  callerSlotId: ProcessSlotId | null;
  libraryAppletMode: number;
  suspendCallerOutOfFocus: boolean;
  callerAppletId: number | undefined;
  callerProgramId: bigint | undefined;
  /** Set once the applet has wound itself up: it only waits to be relaunched with this state. */
  woundState: Uint8Array | null;
  bcnInPtr: number;
  bcnInCap: number;
  bcnOutPtr: number;
  bcnOutCap: number;
  emu: WasmNxEmulatorModule;
  padTarget: InputTarget;
  ptMem: WebAssembly.Memory;
  dispatchTable: WebAssembly.Table | null;
  envImports: WebAssembly.ModuleImports | null;
  multicore: MultiCoreSlotCoordinator | null;
  /** Set when the program's code is loaded from storage in pieces. */
  gameCode: GameCode | null;
  rpcChain: Promise<void>;
  nextDispatchSlot: number;
  dynamicModules: Map<bigint, LoadedDynamicNroEntry>;
  dynamicCompileChain: Promise<void>;
  runFn: ((ctx: bigint) => void) | null;
  stopRequested: boolean;
  suspended: boolean;
  interactiveWakeUntilMs: number;
  exited: boolean;
  lastLogCursor: number;
  parkedResolvers: Map<number, () => void>;
  startedThreads: Set<number>;
  pumpScheduled: boolean;
  activeThreadCount: number;
  activeJspiTasks: number;
  emuDisposed: boolean;
  disposeFallbackTimer: number;
  presents: PresentPacer;
  yieldWaiters: Array<() => void>;
  sliceStartMs: number;
  lastPaintYieldMs: number;
  sliceCheckCounter: number;
  lastBlobReadId: number;
  lastBlobReadEnd: bigint;
  activeBlobs: Array<Blob | null>;
  inFlightBlobReads: Map<string, Promise<Uint8Array>>;
  lastGuestCrashLine: string | null;
  pendingLaunchTitleId: bigint;
  saveDirtyPending: boolean;
  saveFlushTimer: number;
  shaderCache: SlotShaderCache | null;
  saveInFlight: boolean;
  overlayVisible: boolean;
  overlayWatchingHome: boolean;
  /** Until then a hidden overlay is stepped as eagerly as a visible one. */
  eagerUntilMs: number;
  /** Frame ticks in a row that left the GPU commands undrained. */
  deferredGpuDrains: number;
  /** Called after each submit or present that the replay thread finishes. */
  replayWaiters: Array<() => void>;
  videoBridge: NvdecWebCodecsBridge;
}

const SHADER_CACHE_FLUSH_MS = 10_000;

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
    immersive: false,
    title: '',
    subtitle: null,
    iconUrl: null,
    phase: 'reading',
    detail: '',
    percent: 0,
    startedAtMs: 0,
    modules: [],
  };
}

export function formatVersionLabel(raw: string | null | undefined): string | null {
  const trimmed = raw?.trim();
  if (!trimmed) {
    return null;
  }
  if (/^[0-9]/.test(trimmed)) {
    return `v${trimmed}`;
  }
  return trimmed;
}

function appletSlotFor(programId: bigint, callerSlotId?: ProcessSlotId | null): ProcessSlotId {
  if (programId === HOME_MENU_PROGRAM_ID) return 'qlaunch';
  if (programId === OVERLAY_DISP_PROGRAM_ID) return 'overlay';
  return callerSlotId === 'applet' ? 'subapplet' : 'applet';
}

function formatGameSubtitle(
  displayVersion: string | null | undefined,
  author: string | null | undefined,
  hasUpdate: boolean,
): string | null {
  const parts: string[] = [];
  const ver = formatVersionLabel(displayVersion);
  if (ver) {
    parts.push(ver);
  } else if (hasUpdate) {
    parts.push('Base + Update');
  }
  const cleanAuthor = author?.trim();
  if (cleanAuthor && cleanAuthor.toLowerCase() !== 'unknown') {
    parts.push(cleanAuthor);
  }
  return parts.length > 0 ? parts.join(' · ') : null;
}

function probeWebGl2Support(): boolean {
  if (typeof document === 'undefined') {
    return false;
  }
  try {
    const probeCanvas = document.createElement('canvas');
    probeCanvas.width = 1;
    probeCanvas.height = 1;
    const gl = probeCanvas.getContext('webgl2', {
      failIfMajorPerformanceCaveat: false,
    });
    if (!gl) {
      return false;
    }
    const loseExt = gl.getExtension('WEBGL_lose_context');
    loseExt?.loseContext();
    return true;
  } catch {
    return false;
  }
}

export function detectPlatformCapabilities(): PlatformCapabilities {
  const hasGpu = typeof navigator !== 'undefined' && 'gpu' in navigator && Boolean(navigator.gpu);
  const hasWebGl2 = probeWebGl2Support();
  const hasSab = typeof SharedArrayBuffer !== 'undefined';
  const isolated = typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated;
  const hasOpfs =
    typeof navigator !== 'undefined' &&
    Boolean(navigator.storage) &&
    typeof navigator.storage.getDirectory === 'function';
  const hasAudioWorklet =
    typeof AudioContext !== 'undefined' && typeof AudioWorkletNode !== 'undefined';

  const wasmFeatures = probeWasmFeatures();
  const wasmSupported = (id: WasmFeatureResult['id']): boolean =>
    wasmFeatures.some((f) => f.id === id && f.supported);

  return {
    webgpu: hasGpu,
    webgl2: hasWebGl2,
    wasm64: wasmSupported('memory64'),
    sharedArrayBuffer: hasSab,
    crossOriginIsolated: isolated,
    wasmSimd: wasmSupported('simd128'),
    jspi: wasmSupported('jspi'),
    opfs: hasOpfs,
    audioWorklet: hasAudioWorklet,
    wasmFeatures,
    platform: probePlatformFeatures(),
  };
}

export function loadSavedGpuBackend(capabilities: PlatformCapabilities): GpuBackendKind {
  try {
    if (typeof window !== 'undefined') {
      const saved = window.localStorage.getItem(GPU_BACKEND_STORAGE_KEY);
      if (saved === 'webgl2' && capabilities.webgl2) {
        return 'webgl2';
      }
      if (saved === 'webgpu' && capabilities.webgpu) {
        return 'webgpu';
      }
    }
  } catch {
    // Ignore storage access errors.
  }
  return capabilities.webgpu ? 'webgpu' : 'webgl2';
}

export function saveGpuBackend(backend: GpuBackendKind): void {
  try {
    if (typeof window !== 'undefined') {
      window.localStorage.setItem(GPU_BACKEND_STORAGE_KEY, backend);
    }
  } catch {
    // Ignore storage access errors.
  }
}

export interface HostInitializeOptions {
  canvas?: HTMLCanvasElement | null;
  preferredBackend?: GpuBackendKind;
  initGpu?: boolean;
}

export class EmulatorHost {
  #gpu: GpuExecutor | null = null;
  #gpuBackend: GpuBackendKind;
  #canvas: HTMLCanvasElement | null = null;
  #initialized = false;
  #initComplete = false;
  #initDetail = 'Opening storage...';
  #initPercent = 12;
  #gpuInitSeq = 0;
  #aotCache = new AotCache();
  #shaderCacheStore = new ShaderCacheStore();
  #vault = new KeyVault();
  #titleLibrary = new TitleLibrary((titleId) => gameOverrides.get(titleId).version);
  #saveStore = new SaveDataStore();
  #saveSummaries: SavedTitleSummary[] = [];
  #settingsStore = new SystemSettingsStore();
  #hid = new HidDriver(controllerSettings);
  #unsubGameOverrides: () => void;
  #audio = new AudrenSink();

  #libraryScanning = false;
  #libraryScanDetail: string | null = null;
  #stagedNspPair: { baseFile: File; updateFile: File | null } | null = null;

  #workerPool: Worker[] = [];
  #activeWorkerAbortFns = new Set<() => void>();

  #slots = new Map<ProcessSlotId, GuestProcessSlot>();
  #roomFriends: readonly RoomFriend[] = [];
  #roomFriendsKey = '[]';
  #foregroundSlotId: ProcessSlotId | null = null;
  #partialAppletSlotId: ProcessSlotId | null = null;
  #bcnEncodeSlot: GuestProcessSlot | null = null;
  #captureLastForeground: Uint8Array | null = null;
  #captureLastApplication: Uint8Array | null = null;
  #captureCallerApplet: Uint8Array | null = null;
  #overlayOpen = false;
  #overlayComposited = false;
  #overlayBooting = false;
  #overlayLogoActive = false;
  #overlayLogoAppId = 0n;
  #overlayLogoHideSent = false;
  #overlayLogoFallbackTimer = 0;
  #overlayToastUntilMs = 0;
  #lastHomeBlockMask = 0;
  #pendingAppletSwitch = false;
  #activeWebApplet: WebAppletSession | null = null;
  #nextWebAppletId = 1;
  #touchActive = false;
  #touchX = 0;
  #touchY = 0;
  #touchDirty = false;
  #macrotaskChannel: MessageChannel | null = null;
  #macrotaskQueue: Array<() => void> = [];
  #pendingTimers = new Set<number>();
  #pageHideHandler: (() => void) | null = null;
  #visibilityHandler: (() => void) | null = null;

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
  #devCapturedNsos: Array<{ index: number; name: string; baseVa: string; bytes: Uint8Array }> = [];
  #devCaptureTitle = '';
  #devAutoSendNso = false;
  #devNsoUploadBusy = false;
  #gpuReportTimer = 0;
  #frameTraceTimer = 0;
  #threadReportTimer = 0;
  #devLastNsoUpload: string | null = null;
  #rafId = 0;
  #idleTickTimer = 0;
  readonly #frameClock = new FrameClock();
  #vsyncTick: ((now: number) => void) | null = null;
  #fps = 0;
  #fpsFrameAccum = 0;
  #fpsWindowStart = 0;
  #gamepadHomeDownAtMs: number | null = null;
  #gamepadHomeLongFired = false;

  #prodKeysText = '';
  #titleKeysText = '';
  #keysFileName: string | null = null;
  /** Stays in browser storage; only the parts that are needed get read. */
  #firmware: Blob | null = null;
  #firmwareManifest: {
    applets: Record<string, string>;
    sysdata: Record<string, { entry: string; size: number }>;
    browserCoreDll: string;
  } | null = null;
  #preloadedFirmware: {
    systemVersionRaw: Uint8Array;
    sharedFont: Blob;
    sharedFontTable: Uint8Array;
    sysDataRomFs: Array<{ dataId: bigint; data: Blob }>;
  } | null = null;
  #firmwareProbePromise: Promise<{ displayTitle: string | null; displayVersion: string | null }> | null = null;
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
  #fatalError: FatalErrorState | null = null;
  #handlingFatalGpuError = false;
  #inspectorVisible = false;
  #unsubSettings: (() => void) | null = null;

  #telemetryListeners = new Set<HostListener>();
  #logListeners = new Set<LogListener>();
  #moduleListeners = new Set<ModuleListener>();

  constructor(canvas: HTMLCanvasElement | null = null, preferredBackend?: GpuBackendKind) {
    this.#capabilities = detectPlatformCapabilities();
    this.#canvas = canvas;
    this.#gpuBackend = preferredBackend ?? loadSavedGpuBackend(this.#capabilities);
    this.#devMode = this.#loadInitialDevMode();
    this.#verboseTrace = this.#loadInitialVerboseTrace();
    this.#unsubSettings = this.#settingsStore.subscribe(() => {
      this.#pushSettingsToAllSlots();
      this.#emitTelemetry();
    });
    this.#unsubGameOverrides = gameOverrides.subscribe((next) => this.#applyGameOverrides(next));
  }

  #applyGameOverrides({ games, running, selected }: GameOverridesSnapshot): void {
    const controls = selected ? games[selected.titleId]?.controls : undefined;
    controllerSettings.setGameControls(controls ?? null, (next) => {
      if (selected) gameOverrides.update(selected.titleId, { controls: next });
    });
    const mode = running ? games[running.titleId]?.operationMode : undefined;
    this.#settingsStore.setGameOperationMode(mode ?? null);
    void this.#applyChosenVersions();
  }

  async #applyChosenVersions(): Promise<void> {
    const changed = await this.#withScanExtractor((extractor) => this.#titleLibrary.applyChosenVersions(extractor));
    if (changed) this.#emitTelemetry();
  }

  getGameVersions(titleId: string): TitleVersion[] {
    return this.#titleLibrary.getVersions(titleId);
  }

  /** Saves the version of a game that would start now as one smaller file. */
  async combineGameFiles(titleId: string): Promise<void> {
    const record = this.#titleLibrary.getTitle(titleId);
    const files = await this.#titleLibrary.readMountedNspPair(titleId);
    if (!record || !files) return;
    const { name, version } = record;
    const saved = await gameCombiner.combine(
      { titleId: record.titleId, name, version, base: files.baseFile, update: files.updateFile },
      { prodKeys: this.#prodKeysText, titleKeys: this.#titleKeysText },
      this.#titleLibrary.getMountedDirectory(),
    );
    if (saved && this.#titleLibrary.getMountedDirectory()) await this.rescanMountedFolder();
  }

  #getForegroundSlot(): GuestProcessSlot | null {
    if (!this.#foregroundSlotId) return null;
    return this.#slots.get(this.#foregroundSlotId) ?? null;
  }

  #getInputTargetSlot(): GuestProcessSlot | null {
    if (this.#overlayOpen) {
      const overlay = this.#slots.get('overlay');
      if (overlay && !overlay.stopRequested && !overlay.suspended) {
        return overlay;
      }
    }
    return this.#getForegroundSlot();
  }

  getSystemSettings(): SystemSettingsSnapshot {
    return this.#settingsStore.getSnapshot();
  }

  updateSystemSettings(patch: SystemSettingsPatch): SystemSettingsSnapshot {
    const { operationMode, ...rest } = patch;
    const { running } = gameOverrides.snapshot();
    // A game with its own console mode keeps the change to itself.
    const ownsMode = running !== null && gameOverrides.get(running.titleId).operationMode !== undefined;
    if (operationMode && running && ownsMode) gameOverrides.update(running.titleId, { operationMode });
    const snap = this.#settingsStore.update(ownsMode ? rest : patch);
    if (snap.resolved.lowEndMode) {
      if (this.#slots.has('overlay')) {
        this.#destroySlot('overlay');
      }
      if (this.#slots.has('qlaunch') && this.#foregroundSlotId !== 'qlaunch') {
        this.#destroySlot('qlaunch');
      }
    }
    this.#pushSettingsToAllSlots();
    this.#syncGpuAstcRecompression();
    this.#emitTelemetry();
    return snap;
  }

  resetSystemSettings(): SystemSettingsSnapshot {
    const snap = this.#settingsStore.resetToBrowserDefaults();
    this.#pushSettingsToAllSlots();
    this.#syncGpuAstcRecompression();
    this.#emitTelemetry();
    return snap;
  }

  addUserAccount(nickname: string, bgColorId?: number): UserAccountProfile | null {
    const created = this.#settingsStore.addAccount(nickname, bgColorId);
    if (created) {
      // If Initial Setup flag was cleared when 0 accounts existed and starter is not running,
      // restore it once a profile exists so Home Menu boots normally instead of into starter.
      const resolved = this.#settingsStore.getSnapshot().resolved;
      const activeSlot = this.#getForegroundSlot();
      const starterActive = activeSlot?.programId === STARTER_PROGRAM_ID;
      if (!starterActive && (resolved.initialLaunchFlags & 1) === 0) {
        this.#settingsStore.update({ initialLaunchFlags: INITIAL_LAUNCH_COMPLETED_FLAGS });
      }
      this.#pushSettingsToAllSlots();
      this.#appendLog('SYS', 'info', `Added user profile "${created.nickname}" (${created.uid}).`);
      this.#emitTelemetry();
    }
    return created;
  }

  updateUserAccount(
    uid: string,
    patch: { nickname?: string; bgColorId?: number; iconId?: number; avatarJpegBase64?: string },
  ): boolean {
    const ok = this.#settingsStore.updateAccount(uid, patch);
    if (ok) {
      this.#pushSettingsToAllSlots();
      this.#emitTelemetry();
    }
    return ok;
  }

  deleteUserAccount(uid: string): boolean {
    const ok = this.#settingsStore.deleteAccount(uid);
    if (ok) {
      this.#pushSettingsToAllSlots();
      this.#appendLog('SYS', 'info', `Removed user profile ${uid}.`);
      this.#emitTelemetry();
    }
    return ok;
  }

  setActiveUserAccount(uid: string): boolean {
    const ok = this.#settingsStore.setActiveAccount(uid);
    if (ok) {
      this.#pushSettingsToAllSlots();
      this.#emitTelemetry();
    }
    return ok;
  }

  async launchSwitchInitialSetup(): Promise<void> {
    // Horizon OS requires starter to be launched by qlaunch (never directly), otherwise
    // the final OOBE handoff cannot transition back into the Home Menu.
    // Switch to Handheld mode automatically so starter skips the "remove from dock" prompt.
    this.updateSystemSettings({ initialLaunchFlags: 0, operationMode: 'handheld' });
    await this.bootFirmwareApplet(HOME_MENU_PROGRAM_ID, 'Home Menu');
  }

  async launchUserIconEditor(uid: string): Promise<void> {
    const norm = normalizeAccountUidHex(uid);
    if (!norm) return;
    const resolved = this.#settingsStore.getSnapshot().resolved;
    const uidBytes = uidHexToBytes(norm);

    // CommonArguments (0x20 bytes): commonVersion=1, commonSize=0x20, laVersion=0x20000
    const commonArgs = new Uint8Array(0x20);
    const commonDv = new DataView(commonArgs.buffer);
    commonDv.setUint32(0x00, 1, true);
    commonDv.setUint32(0x04, 0x20, true);
    commonDv.setUint32(0x08, 0x00020000, true);
    commonDv.setUint32(0x0c, resolved.colorSetId, true);
    commonArgs[0x10] = 0; // isPlayStartupSound = false
    commonDv.setBigUint64(0x18, BigInt(Math.floor(performance.now() * 19200)), true);

    // nn::account::UiSettings (0xA0 bytes): mode=3 (UiMode_EditUserIcon), editUserIcon.uid @ +0x08
    const uiSettings = new Uint8Array(0xa0);
    const uiDv = new DataView(uiSettings.buffer);
    uiDv.setUint32(0x00, 3, true); // UiMode::UserIconEditor
    uiSettings.set(uidBytes, 0x08);

    const callerSlot = this.#getForegroundSlot();
    await this.bootFirmwareApplet(0x0100000000001007n, 'Edit User Icon', {
      callerInData: [commonArgs, uiSettings],
      callerSlotId: callerSlot && callerSlot.id !== 'overlay' ? callerSlot.id : null,
      callerAppletId: callerSlot?.isApplication ? 1 : 3,
      callerProgramId: callerSlot?.programId || HOME_MENU_PROGRAM_ID,
      keepExistingSlots: Boolean(callerSlot),
    });
  }

  completeWebApplet(exitReason = 0, lastUrl = ''): void {
    const session = this.#activeWebApplet;
    if (!session) return;
    this.#activeWebApplet = null;
    this.#pendingAppletSwitch = false;

    const callerSlotId = session.callerSlotId;
    if (callerSlotId) {
      const caller = this.#slots.get(callerSlotId);
      if (caller && !caller.stopRequested && !caller.exited) {
        const retBuf = buildWebCommonReturnValue(exitReason, lastUrl || session.initialUrl);
        if (this.#relaunchWoundCaller(caller, 0, [retBuf])) return;
        this.#completeAppletOn(caller.emu, 0, [retBuf]);
        this.#foregroundSlotId = caller.id;
        this.#gpu?.setForegroundSlot(caller.id);
        this.#gpu?.compositeNow();
        this.#resumeSlot(caller, caller.id === 'qlaunch' ? [] : [1, 15]);
        this.#appendLog(
          'SYS',
          'info',
          `${session.label} closed (exitReason=${exitReason}); resumed ${caller.name}.`,
        );
      }
    }
    this.#emitTelemetry();
  }

  #pushSettingsToAllSlots(excludeSlotId?: ProcessSlotId): void {
    for (const slot of this.#slots.values()) {
      if (excludeSlotId && slot.id === excludeSlotId) continue;
      this.#pushSettingsToEmulator(slot.emu);
    }
  }

  #pushSettingsToEmulator(emuOverride?: WasmNxEmulatorModule | null): void {
    const emu = emuOverride ?? this.#getForegroundSlot()?.emu ?? null;
    if (!emu || typeof emu._wasmnx_emu_set_settings_json !== 'function') {
      return;
    }
    const json = this.#settingsStore.toRuntimeJson();
    const ptr = this.#allocCString(emu, json);
    try {
      emu._wasmnx_emu_set_settings_json(BigInt(ptr));
    } finally {
      emu._free(ptr);
    }
  }

  /** Phones close the page when it uses too much memory. They keep less code and smaller textures. */
  #shouldSaveMemory(): boolean {
    const { browser, touch } = this.#capabilities.platform;
    return touch || browser === 'ios-webkit' || this.#settingsStore.getSnapshot().resolved.lowEndMode;
  }

  probeCapabilities(): PlatformCapabilities {
    this.#capabilities = detectPlatformCapabilities();
    this.#emitTelemetry();
    return this.#capabilities;
  }

  getGpuBackend(): GpuBackendKind {
    return this.#gpuBackend;
  }

  // Players of the current room, listed as online friends by the system's friend service.
  setRoomFriends(friends: readonly RoomFriend[]): void {
    const key = JSON.stringify(friends);
    if (key === this.#roomFriendsKey) return;
    this.#roomFriendsKey = key;
    this.#roomFriends = friends;
    for (const slot of this.#slots.values()) {
      if (!slot.exited && !slot.stopRequested) this.#pushRoomFriends(slot.emu);
    }
  }

  /** Name and icon of a title in the library. */
  findTitle(titleId: string): { name: string; icon: string | null } | null {
    const record = this.#titleLibrary.getTitle(titleId);
    return record?.name ? { name: record.name, icon: record.iconBase64 || null } : null;
  }

  /** Shows the system's friend notification. False when its overlay applet is not running. */
  notifyFriendOnline(friendId: number): boolean {
    const ov = this.#slots.get('overlay');
    const uid = this.#resolveSaveAccountUid();
    if (!ov || ov.stopRequested || ov.exited || !uid || !ov.emu._wasmnx_emu_notify_friend_online) return false;
    const uidPtr = this.#allocBytes(ov.emu, uidHexToBytes(uid));
    ov.emu._wasmnx_emu_notify_friend_online(BigInt(uidPtr), BigInt(friendId));
    ov.emu._free(uidPtr);
    this.#showOverlayToast(ov, 6000);
    return true;
  }

  #pushRoomFriends(emu: WasmNxEmulatorModule): void {
    if (!emu._wasmnx_emu_set_friends) return;
    const recordSize = 0x150;
    const friends = this.#roomFriends.map((friend) => ({
      ...friend,
      pictures: [friend.avatar, friend.icon].map((image) => base64ToBytes(image ?? '')),
    }));
    // Allocating can move the memory, so the records are written after everything is in place.
    const pictures = friends.map((friend) => friend.pictures.map((bytes) => this.#allocBytes(emu, bytes)));
    const records = this.#allocBytes(emu, new Uint8Array(Math.max(1, friends.length) * recordSize));
    const view = new DataView(emu.wasmMemory.buffer);
    friends.forEach(({ id, name, titleId, game, pictures: [avatar, icon] }, i) => {
      const at = records + i * recordSize;
      view.setBigUint64(at, BigInt(id), true);
      view.setBigUint64(at + 8, titleId ? BigInt(`0x${titleId}`) : 0n, true);
      emu.stringToUTF8(name, at + 0x10, 0x21);
      view.setUint8(at + 0x31, titleId ? 1 : 0);
      view.setUint32(at + 0x34, avatar!.length, true);
      view.setBigUint64(at + 0x38, BigInt(pictures[i]![0]!), true);
      view.setBigUint64(at + 0x40, BigInt(pictures[i]![1]!), true);
      view.setUint32(at + 0x48, icon!.length, true);
      emu.stringToUTF8(game ?? '', at + 0x50, 0x100);
    });
    emu._wasmnx_emu_set_friends(BigInt(records), friends.length);
    for (const ptr of pictures.flat()) emu._free(ptr);
    emu._free(records);
  }

  // Frame exports of the program on local wireless, for the room bridge. The Mii Editor sends and
  // receives Miis itself, so it comes before the game while it is open.
  getLdnNetExports(): LdnNetExports | null {
    let application: LdnNetExports | null = null;
    for (const slot of this.#slots.values()) {
      if (slot.exited || slot.stopRequested) continue;
      const emu = slot.emu as Partial<LdnNetExports> & WasmNxEmulatorModule;
      if (typeof emu._wasmnx_emu_net_pop_outbound !== 'function') continue;
      if (slot.programId === MII_EDITOR_PROGRAM_ID) return emu as LdnNetExports;
      if (slot.isApplication) application ??= emu as LdnNetExports;
    }
    return application;
  }

  #createEmptyGpuStats(lastError: string | null = null): GpuExecutorStats {
    return {
      backend: this.#gpuBackend,
      initialized: false,
      adapterDescription:
        this.#gpuBackend === 'webgl2' ? 'WebGL2 (not initialized)' : 'WebGPU (not initialized)',
      canvasFormat: 'pending',
      supportsBc: false,
      supportsAstc: false,
      frameCount: 0,
      drawsLastFrame: 0,
      totalDraws: 0,
      packetsLastStream: 0,
      bufferPools: 0,
      textures: 0,
      samplers: 0,
      shaders: 0,
      renderPipelines: 0,
      computePipelines: 0,
      lastError,
    };
  }

  #createGpuExecutor(canvas: HTMLCanvasElement, backend: GpuBackendKind): GpuExecutor {
    const onSync = (syncId: number, value: bigint): void => {
      if (this.#verboseTrace) {
        this.#appendLog('GPU', 'info', `SignalSync #${syncId} = ${value.toString()}`);
      }
    };
    const onError = (errorMsg: string): void => {
      this.#handleGpuError(errorMsg);
    };
    const executor =
      backend === 'webgl2'
        ? new WebGl2Executor(canvas, onSync, onError)
        : new WebGpuExecutor(canvas, onSync, onError);
    executor.setSampleReportCallback((slotId, reports) => {
      const slot = this.#slots.get(slotId as ProcessSlotId);
      if (!slot || slot.stopRequested) return;
      for (const report of reports) {
        slot.emu._wasmnx_emu_complete_sample_report?.(report.address, report.samples, report.seq);
      }
    });
    executor.setTargetPixelsCallback((slotId, { seq, pixels }) => {
      const slot = this.#slots.get(slotId as ProcessSlotId);
      if (!slot || slot.stopRequested) return;
      const emu = slot.emu;
      const size = pixels?.byteLength ?? 0;
      const ptr = size > 0 ? emu._malloc(size) : 0;
      if (ptr !== 0 && pixels) new Uint8Array(emu.wasmMemory.buffer, ptr, size).set(pixels);
      emu._wasmnx_emu_complete_target_read?.(seq, BigInt(ptr), ptr !== 0 ? size : 0);
      if (ptr !== 0) emu._free(ptr);
    });
    return executor;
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
        try {
          this.#devAutoSendNso = window.localStorage.getItem('wasmnx.devAutoSendNso') === '1';
        } catch {
          this.#devAutoSendNso = false;
        }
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

  #normalizeErrorText(raw: string | null | undefined, fallback = 'Unknown runtime error'): string {
    const trimmed = (raw ?? '').trim();
    return trimmed.length > 0 && trimmed !== '[object Object]' ? trimmed : fallback;
  }

  #emuLastError(emu: WasmNxEmulatorModule, fallback: string): string {
    try {
      const text = emu.UTF8ToString(Number(emu._wasmnx_emu_last_error())).trim();
      if (text.length > 0 && text !== 'not initialized') {
        return text;
      }
    } catch {
      // Ignore error string lookup failures.
    }
    return fallback;
  }

  #formatError(err: unknown): string {
    let msg: string;
    const wasmExceptionCtor =
      typeof WebAssembly !== 'undefined'
        ? (WebAssembly as unknown as { Exception?: new (...args: never[]) => object }).Exception
        : undefined;
    if (err instanceof Error) {
      msg = this.#normalizeErrorText(err.message, err.name || 'Unknown runtime error');
      this.#lastErrorDetail = err.stack ?? msg;
    } else if (wasmExceptionCtor && err instanceof wasmExceptionCtor) {
      let decoded: string | null = null;
      const emu = this.#getForegroundSlot()?.emu ?? null;
      if (emu && typeof emu.getExceptionMessage === 'function') {
        try {
          const [type, message] = emu.getExceptionMessage(err);
          decoded = `WASM C++ exception (${type || 'unknown'}): ${message || 'no message'}`;
        } catch {
          decoded = null;
        }
      }
      if (!decoded && emu) {
        const lastErr = this.#emuLastError(emu, '');
        if (lastErr) decoded = `WASM C++ exception: ${lastErr}`;
      }
      msg = this.#normalizeErrorText(decoded, 'Unhandled WebAssembly.Exception in WASM runtime.');
      this.#lastErrorDetail = msg;
    } else {
      msg = this.#normalizeErrorText(err == null ? '' : String(err));
      this.#lastErrorDetail = msg;
    }
    if (this.#devMode && typeof console !== 'undefined') {
      console.error('[WasmNX DEV] Error:', msg, err);
    }
    return msg;
  }

  async initialize(
    optionsOrBackend?: HostInitializeOptions | GpuBackendKind,
  ): Promise<TelemetrySnapshot> {
    const opts: HostInitializeOptions =
      typeof optionsOrBackend === 'string'
        ? { preferredBackend: optionsOrBackend }
        : (optionsOrBackend ?? {});

    if (opts.canvas !== undefined) {
      this.#canvas = opts.canvas;
    }
    if (opts.preferredBackend) {
      this.#gpuBackend = opts.preferredBackend;
    }

    if (!this.#initialized) {
      this.#initialized = true;
      try {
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

        this.#initDetail = 'Loading module cache...';
        this.#initPercent = 20;
        this.#emitTelemetry();
        await this.#aotCache.init();
        this.#aotCachedEntries = await this.#aotCache.listEntries();

        await this.#saveStore.init();
        this.#saveSummaries = await this.#saveStore.listSummaries();

        if (typeof window !== 'undefined' && !this.#pageHideHandler) {
          this.#pageHideHandler = () => this.#releasePage();
          window.addEventListener('pagehide', this.#pageHideHandler);
          window.addEventListener('pageshow', (event) => {
            if (event.persisted) window.location.reload();
          });
        }
        if (typeof document !== 'undefined' && !this.#visibilityHandler) {
          this.#visibilityHandler = () => {
            if (document.visibilityState === 'hidden') {
              this.#flushAllSavesNow();
              for (const slot of this.#slots.values()) this.#flushShaderCache(slot);
            }
          };
          document.addEventListener('visibilitychange', this.#visibilityHandler);
        }

        this.#initDetail = 'Loading keys and firmware...';
        this.#initPercent = 45;
        this.#emitTelemetry();
        await this.#vault.init();
        const hydrated = await this.#vault.loadHydrated();
        this.#applyHydratedVault(hydrated);

        this.#initDetail = 'Loading title library...';
        this.#initPercent = 70;
        this.#emitTelemetry();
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

        this.#initDetail = 'Preparing runtime...';
        this.#initPercent = 90;
        this.#emitTelemetry();
        this.#appendLog(
          'SYS',
          'info',
          `Runtime initialized (${this.#capabilities.wasm64 ? 'WASM64 i64' : 'WASM32'}, ${
            this.#capabilities.jspi ? 'JSPI fibers ready' : 'sync mode'
          }, AOT cache=${this.#aotCache.getStorageBackend().toUpperCase()}).`,
        );

        this.#startVsyncLoop();
        if (
          this.#firmware &&
          this.#prodKeysText &&
          (!this.#vault.getSummary().firmwareDisplayTitle || !this.#preloadedFirmware)
        ) {
          void this.#probeAndPersistFirmwareMetadata();
        }
      } finally {
        this.#initComplete = true;
        this.#initDetail = 'Ready';
        this.#initPercent = 100;
      }
    }

    const shouldInitGpu = opts.initGpu ?? Boolean(this.#canvas);
    if (shouldInitGpu && this.#canvas) {
      await this.attachCanvasAndInitGpu(this.#canvas, this.#gpuBackend);
    } else {
      this.#emitTelemetry();
    }
    return this.getTelemetry();
  }

  async attachCanvasAndInitGpu(
    canvas: HTMLCanvasElement,
    backend: GpuBackendKind,
  ): Promise<GpuExecutorStats> {
    const seq = ++this.#gpuInitSeq;
    if (this.#gpu) {
      this.#gpu.setErrorCallback(null);
      this.#gpu.destroy();
      this.#gpu = null;
    }

    this.#canvas = canvas;
    this.#gpuBackend = backend;
    saveGpuBackend(backend);

    const executor = this.#createGpuExecutor(canvas, backend);
    this.#gpu = executor;
    this.#syncGpuAstcRecompression();
    this.#errorMessage = null;
    this.#emitTelemetry();

    const backendLabel = backend === 'webgl2' ? 'WebGL2 fallback' : 'WebGPU';
    try {
      const stats = await executor.initialize();
      if (seq !== this.#gpuInitSeq || this.#gpu !== executor) {
        executor.setErrorCallback(null);
        executor.destroy();
        return this.#gpu ? this.#gpu.getStats() : this.#createEmptyGpuStats();
      }
      this.#appendLog(
        'GPU',
        'info',
        `${backendLabel} ready: ${stats.adapterDescription} (${stats.canvasFormat}, BC=${
          stats.supportsBc ? 'yes' : 'no'
        }, ASTC=${stats.supportsAstc ? 'yes' : 'no'}).`,
      );
      this.#emitTelemetry();
      return stats;
    } catch (err) {
      const msg = this.#formatError(err);
      if (seq !== this.#gpuInitSeq || this.#gpu !== executor) {
        executor.setErrorCallback(null);
        executor.destroy();
        return this.#gpu ? this.#gpu.getStats() : this.#createEmptyGpuStats(msg);
      }
      this.#errorMessage = msg;
      this.#appendLog('GPU', 'error', `${backendLabel} initialization failed: ${msg}`);
      this.#emitTelemetry();
      const stats = executor.getStats();
      return {
        ...stats,
        initialized: false,
        lastError: this.#normalizeErrorText(stats.lastError, msg),
      };
    }
  }

  async switchGpuBackend(
    newCanvas: HTMLCanvasElement,
    backend: GpuBackendKind,
  ): Promise<GpuExecutorStats> {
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
    this.#handlingFatalGpuError = false;
    void this.#audio.stop();

    if (this.#gpu) {
      this.#gpu.setErrorCallback(null);
      this.#gpu.destroy();
      this.#gpu = null;
    }
    return this.attachCanvasAndInitGpu(newCanvas, backend);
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
    if (hydrated.firmware && hydrated.firmware.size > 0) {
      this.#firmware = hydrated.firmware;
      const fwLabel = s.firmwareDisplayTitle ?? s.firmwareFileName ?? 'System Firmware';
      this.#upsertModule({
        fileName: fwLabel,
        format: 'FW',
        buildIdHex: s.firmwareDisplayVersion ?? 'local-vault',
        sizeBytes: hydrated.firmware.size,
        status: 'ready',
        compileMs: null,
        detail: `Restored ${(hydrated.firmware.size / (1024 * 1024)).toFixed(1)} MiB firmware archive.`,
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
    if (s.firmwarePersisted) {
      const fwLabel = s.firmwareDisplayTitle ?? s.firmwareFileName;
      if (fwLabel) {
        restoredParts.push(fwLabel);
      }
    }
    if (restoredParts.length > 0) {
      this.#appendLog('SYS', 'info', `Restored ${restoredParts.join(' and ')} from local vault.`);
    }
  }

  subscribeTelemetry(listener: HostListener): () => void {
    this.#telemetryListeners.add(listener);
    listener(this.getTelemetry(), false);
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

  #getHomeButtonBlockState(): { shortBlocked: boolean; longBlocked: boolean } {
    let shortBlocked = this.#overlayLogoActive;
    let longBlocked = this.#overlayLogoActive;
    const fg = this.#getForegroundSlot();
    if (
      fg &&
      !fg.stopRequested &&
      typeof fg.emu._wasmnx_emu_home_button_block_mask === 'function'
    ) {
      const m = fg.emu._wasmnx_emu_home_button_block_mask();
      if ((m & 1) !== 0) shortBlocked = true;
      if ((m & 2) !== 0) longBlocked = true;
    }
    // When a child library applet (e.g. swkbd or netConnect launched by starter or a game) is in
    // foreground, inherit HOME blocking from its non-qlaunch caller (such as starter OOBE).
    if (
      fg &&
      (fg.id === 'subapplet' || fg.id === 'applet') &&
      fg.callerSlotId &&
      fg.callerSlotId !== 'qlaunch'
    ) {
      const parent = this.#slots.get(fg.callerSlotId);
      if (
        parent &&
        !parent.stopRequested &&
        typeof parent.emu._wasmnx_emu_home_button_block_mask === 'function'
      ) {
        const pm = parent.emu._wasmnx_emu_home_button_block_mask();
        if ((pm & 1) !== 0) shortBlocked = true;
        if ((pm & 2) !== 0) longBlocked = true;
      }
    }
    const ql = this.#slots.get('qlaunch');
    if (
      ql &&
      ql !== fg &&
      fg?.id !== 'applet' &&
      fg?.id !== 'subapplet' &&
      !ql.stopRequested &&
      typeof ql.emu._wasmnx_emu_home_button_block_mask === 'function'
    ) {
      const m = ql.emu._wasmnx_emu_home_button_block_mask();
      // Home button writer lock (bit 2) held by qlaunch blocks HOME globally during transitions.
      if ((m & 4) !== 0) {
        shortBlocked = true;
        longBlocked = true;
      }
    }
    return { shortBlocked, longBlocked };
  }

  #sendHomeProhibitedOverlayNotification(isLongPress: boolean): void {
    const ov = this.#slots.get('overlay');
    if (ov && !ov.stopRequested && !ov.exited) {
      // nn::ovln::FormatForOverlay: 2000 = HomeButtonIsNotPermittedDataTag,
      // 2001 = HomeButtonLongPressedIsNotPermittedDataTag
      ov.emu._wasmnx_emu_push_ovln_message?.(isLongPress ? 2001 : 2000);
      this.#showOverlayToast(ov, 3600);
    }
  }

  #showOverlayToast(ov: GuestProcessSlot, durationMs: number): void {
    this.#overlayToastUntilMs = Math.max(this.#overlayToastUntilMs, performance.now() + durationMs);
    if (!this.#overlayComposited) {
      this.#overlayComposited = true;
      this.#gpu?.setOverlaySlot('overlay', true);
    }
    this.#pumpOverlay(ov);
  }

  #resolveSaveAccountUid(explicitUid?: string | null): string | null {
    const direct = normalizeAccountUidHex(explicitUid);
    if (direct) return direct;
    const resolved = this.#settingsStore.getSnapshot().resolved;
    return normalizeAccountUidHex(resolved.activeAccountUid) ?? resolved.accounts[0]?.uid ?? null;
  }

  #extractNacpLaunchFlags(titleIdHex: string): {
    startupUserAccount: number;
    logoHandling: number;
  } {
    const rec = titleIdHex ? this.#titleLibrary.getTitle(titleIdHex) : null;
    if (rec?.nacpBase64) {
      const bytes = base64ToBytes(rec.nacpBase64);
      if (bytes.byteLength >= 0x30f2) {
        return {
          startupUserAccount: bytes[0x3025] ?? 1,
          logoHandling: bytes[0x30f1] ?? 0,
        };
      }
    }
    return { startupUserAccount: 1, logoHandling: 0 };
  }

  #registerGameMetadataOnEmulator(emu: WasmNxEmulatorModule, rec: VgcTitleRecord): void {
    if (typeof emu._wasmnx_emu_register_vgc_title !== 'function') return;
    const tidHex = normalizeTitleId(rec.titleId);
    if (!tidHex) return;
    const tid = BigInt(`0x${tidHex}`);
    const nacpBytes = rec.nacpBase64 ? base64ToBytes(rec.nacpBase64) : new Uint8Array(0);
    const iconBytes = rec.iconBase64 ? base64ToBytes(rec.iconBase64) : new Uint8Array(0);
    const namePtr = this.#allocCString(emu, rec.name || `Title ${tidHex}`);
    const authorPtr = this.#allocCString(emu, rec.author || 'Unknown');
    const verPtr = this.#allocCString(emu, rec.displayVersion || '1.0.0');
    const nacpPtr = this.#allocBytes(emu, nacpBytes);
    const iconPtr = this.#allocBytes(emu, iconBytes);
    try {
      emu._wasmnx_emu_register_vgc_title(
        tid,
        rec.version >>> 0,
        1,
        BigInt(namePtr),
        BigInt(authorPtr),
        BigInt(verPtr),
        BigInt(nacpPtr),
        nacpBytes.byteLength,
        BigInt(iconPtr),
        iconBytes.byteLength,
      );
    } finally {
      emu._free(namePtr);
      emu._free(authorPtr);
      emu._free(verPtr);
      if (nacpPtr !== 0) emu._free(nacpPtr);
      if (iconPtr !== 0) emu._free(iconPtr);
    }
  }

  #clearOverlayLogoState(): void {
    if (this.#overlayLogoFallbackTimer !== 0) {
      window.clearTimeout(this.#overlayLogoFallbackTimer);
      this.#overlayLogoFallbackTimer = 0;
    }
    this.#overlayLogoActive = false;
    this.#overlayLogoAppId = 0n;
    this.#overlayLogoHideSent = false;
  }

  #showOverlayBootLogo(appId: bigint, pngBytes: Uint8Array, gifBytes: Uint8Array): boolean {
    if (this.#settingsStore.getSnapshot().resolved.lowEndMode) return false;
    const ov = this.#slots.get('overlay');
    if (
      !ov ||
      ov.stopRequested ||
      ov.exited ||
      pngBytes.byteLength === 0 ||
      gifBytes.byteLength === 0 ||
      typeof ov.emu._wasmnx_emu_set_logo_assets !== 'function'
    ) {
      return false;
    }
    const pngPtr = this.#allocBytes(ov.emu, pngBytes);
    const gifPtr = this.#allocBytes(ov.emu, gifBytes);
    try {
      ov.emu._wasmnx_emu_set_logo_assets(
        appId,
        BigInt(pngPtr),
        pngBytes.byteLength,
        BigInt(gifPtr),
        gifBytes.byteLength,
      );
    } finally {
      if (pngPtr !== 0) ov.emu._free(pngPtr);
      if (gifPtr !== 0) ov.emu._free(gifPtr);
    }
    if (this.#overlayLogoFallbackTimer !== 0) {
      window.clearTimeout(this.#overlayLogoFallbackTimer);
      this.#overlayLogoFallbackTimer = 0;
    }
    this.#overlayLogoActive = true;
    this.#overlayLogoAppId = appId;
    this.#overlayLogoHideSent = false;
    const tidHex = appId.toString(16).toUpperCase().padStart(16, '0');
    // Register the launching title's real NACP on overlayDisp so IReadOnlyApplicationControlDataInterface
    // cmd 19 succeeds instead of returning kControlDataNotFound.
    const libEntry = this.#titleLibrary.getTitle(tidHex);
    if (libEntry && typeof ov.emu._wasmnx_emu_register_vgc_title === 'function') {
      const nacpBytes = libEntry.nacpBase64 ? base64ToBytes(libEntry.nacpBase64) : new Uint8Array(0);
      const iconBytes = libEntry.iconBase64 ? base64ToBytes(libEntry.iconBase64) : new Uint8Array(0);
      const namePtr = this.#allocCString(ov.emu, libEntry.name || `Title ${tidHex}`);
      const authorPtr = this.#allocCString(ov.emu, libEntry.author || 'Unknown');
      const verPtr = this.#allocCString(ov.emu, libEntry.displayVersion || '1.0.0');
      const nacpPtr = this.#allocBytes(ov.emu, nacpBytes);
      const iconPtr = this.#allocBytes(ov.emu, iconBytes);
      try {
        ov.emu._wasmnx_emu_register_vgc_title(
          appId,
          libEntry.version >>> 0,
          1,
          BigInt(namePtr),
          BigInt(authorPtr),
          BigInt(verPtr),
          BigInt(nacpPtr),
          nacpBytes.byteLength,
          BigInt(iconPtr),
          iconBytes.byteLength,
        );
      } finally {
        ov.emu._free(namePtr);
        ov.emu._free(authorPtr);
        ov.emu._free(verPtr);
        if (nacpPtr !== 0) ov.emu._free(nacpPtr);
        if (iconPtr !== 0) ov.emu._free(iconPtr);
      }
    }
    if (!this.#overlayComposited) {
      this.#overlayComposited = true;
      this.#gpu?.setOverlaySlot('overlay', true);
    }
    ov.emu._wasmnx_emu_set_application_running?.(appId, 1);
    ov.emu._wasmnx_emu_push_applet_message?.(55); // AppletMessage::ShowApplicationLogo
    this.#pumpOverlay(ov);
    this.#appendLog(
      'SYS',
      'info',
      `overlayDisp animating Nintendo Switch boot logo for ${tidHex} (PNG ${pngBytes.byteLength}B, GIF ${gifBytes.byteLength}B).`,
    );
    this.#emitTelemetry();
    return true;
  }

  #hideOverlayBootLogo(force = false): void {
    if (!this.#overlayLogoActive) return;
    if (!force && this.#overlayLogoHideSent) return;
    if (this.#overlayLogoFallbackTimer !== 0) {
      window.clearTimeout(this.#overlayLogoFallbackTimer);
      this.#overlayLogoFallbackTimer = 0;
    }
    this.#overlayLogoHideSent = true;
    const ov = this.#slots.get('overlay');
    if (ov && !ov.stopRequested && !ov.exited) {
      if (force) {
        ov.emu._wasmnx_emu_set_logo_assets?.(0n, 0n, 0, 0n, 0);
        ov.emu._wasmnx_emu_set_application_running?.(0n, 0);
      }
      ov.emu._wasmnx_emu_push_applet_message?.(force ? 57 : 56); // ForceHideApplicationLogo / HideApplicationLogo
      this.#pumpOverlay(ov);
    }
    if (force) {
      this.#clearOverlayLogoState();
      this.#emitTelemetry();
      return;
    }
    // Safety fallback in case overlayDisp finishes without emitting NotifyStartupLogoDisappeared (71).
    this.#overlayLogoFallbackTimer = window.setTimeout(() => {
      this.#overlayLogoFallbackTimer = 0;
      if (this.#overlayLogoActive) {
        this.#clearOverlayLogoState();
        const game = this.#slots.get('game');
        if (game && !game.stopRequested && !game.exited) {
          game.emu._wasmnx_emu_push_applet_message?.(95); // AppletMessage::StartupLogoDisappeared
          this.#scheduleSlotPump(game);
        }
        this.#emitTelemetry();
      }
    }, 2600);
  }

  #resolveSlotTitleIdHex(slot: GuestProcessSlot): string | null {
    if (slot.titleIdHex) {
      return slot.titleIdHex;
    }
    if (slot.programId !== 0n) {
      const id = slot.isApplication ? slot.programId & ~0xfffn : slot.programId;
      return id.toString(16).toUpperCase().padStart(16, '0');
    }
    return null;
  }

  #resolveSlotDisplayVersion(slot: GuestProcessSlot): string | null {
    if (slot.displayVersion) {
      return slot.displayVersion;
    }
    const tid = this.#resolveSlotTitleIdHex(slot);
    if (tid) {
      const rec = this.#titleLibrary.getTitle(tid);
      if (rec?.displayVersion) {
        slot.displayVersion = rec.displayVersion;
        return rec.displayVersion;
      }
    }
    if (!slot.isApplication) {
      const fwVer = this.#vault.getSummary().firmwareDisplayVersion;
      if (fwVer) {
        slot.displayVersion = fwVer;
        return fwVer;
      }
    }
    return null;
  }

  getTelemetry(): TelemetrySnapshot {
    const vault = this.#vault.getSummary();
    const fgSlot = this.#getForegroundSlot();
    const gameSlot = this.#slots.get('game');
    const homeBlock = this.#getHomeButtonBlockState();
    let totalThreads = 0;
    let totalHeapBytes = 0;
    for (const slot of this.#slots.values()) {
      totalThreads += slot.activeThreadCount;
      totalHeapBytes += slot.emu.wasmMemory.buffer.byteLength;
    }
    return {
      initialized: this.#initComplete,
      initDetail: this.#initDetail,
      initPercent: this.#initPercent,
      runMode: this.#runMode,
      paused: this.#paused,
      muted: this.#muted,
      fps: this.#fps,
      activeThreads: totalThreads,
      keysLoadedCount: vault.rootKeyCount + vault.titleKeyCount,
      keysFileName: this.#keysFileName ?? vault.prodKeysFileName,
      aotBackend: this.#aotCache.getStorageBackend(),
      aotCachedCount: this.#aotCachedEntries.length,
      capabilities: this.#capabilities,
      gpuBackend: this.#gpuBackend,
      gpu: this.#gpu ? this.#gpu.getStats() : this.#createEmptyGpuStats(),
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
        unusedUpdates: this.#titleLibrary.getUnusedUpdates(),
      },
      saves: this.#saveSummaries,
      processes: {
        foregroundSlot: this.#foregroundSlotId,
        activeSlots: Array.from(this.#slots.keys()),
        foregroundName: fgSlot ? fgSlot.name : null,
        foregroundVersion: fgSlot ? this.#resolveSlotDisplayVersion(fgSlot) : null,
        foregroundTitleId: fgSlot ? this.#resolveSlotTitleIdHex(fgSlot) : null,
        homeMenuAlive: this.#slots.has('qlaunch'),
        gameAlive: gameSlot !== undefined,
        gameName: gameSlot?.name ?? null,
        gameTitleId: gameSlot ? this.#resolveSlotTitleIdHex(gameSlot) : null,
        appletAlive: this.#slots.has('applet') || this.#slots.has('subapplet'),
        overlayAlive: this.#slots.has('overlay'),
        overlayOpen: this.#overlayOpen,
        overlayLogoActive: this.#overlayLogoActive,
        homeShortBlocked: homeBlock.shortBlocked,
        homeLongBlocked: homeBlock.longBlocked,
      },
      settings: this.#settingsStore.getSnapshot(),
      activeWebApplet: this.#activeWebApplet,
      dev: {
        enabled: this.#devMode,
        svcCount: fgSlot ? Number(fgSlot.emu._wasmnx_emu_svc_count()) : 0,
        interposeCount: fgSlot ? Number(fgSlot.emu._wasmnx_emu_interpose_count()) : 0,
        wasmHeapBytes: totalHeapBytes,
        videoPending: fgSlot ? fgSlot.emu._wasmnx_emu_video_pending_count() : 0,
        phaseTimingsMs: { ...this.#phaseTimingsMs },
        lastErrorDetail: this.#lastErrorDetail,
        capturedNsoCount: this.#devCapturedNsos.length,
        autoSendNsoOnCrash: this.#devAutoSendNso,
        nsoUploadBusy: this.#devNsoUploadBusy,
        lastNsoUpload: this.#devLastNsoUpload,
      },
      loadingMessage: this.#loadingMessage,
      errorMessage:
        this.#errorMessage && this.#errorMessage.trim().length > 0 ? this.#errorMessage : null,
      fatalError: this.#fatalError,
    };
  }

  #pushSaveToLiveSlot(storageKeyOrTitleId: string, wxSaveBytes: Uint8Array): boolean {
    const parsed = parseSaveStorageKey(storageKeyOrTitleId);
    let pushed = false;
    for (const slot of this.#slots.values()) {
      if (slot.isOverlay || slot.stopRequested) {
        continue;
      }
      const matches =
        slot.saveStorageKey === parsed.storageKey ||
        (parsed.accountUid === null && slot.titleIdHex === parsed.titleId);
      if (!matches) {
        continue;
      }
      if (typeof slot.emu._wasmnx_emu_import_savedata !== 'function') {
        continue;
      }
      if (slot.saveFlushTimer !== 0) {
        window.clearTimeout(slot.saveFlushTimer);
        slot.saveFlushTimer = 0;
      }
      slot.saveDirtyPending = false;
      const ptr = this.#allocBytes(slot.emu, wxSaveBytes);
      try {
        if (slot.emu._wasmnx_emu_import_savedata(BigInt(ptr), wxSaveBytes.byteLength) === 1) {
          pushed = true;
        }
      } finally {
        slot.emu._free(ptr);
      }
    }
    return pushed;
  }

  async deleteSaveData(storageKeyOrTitleId: string): Promise<void> {
    const parsed = parseSaveStorageKey(storageKeyOrTitleId);
    await this.#saveStore.remove(parsed.storageKey);
    this.#pushSaveToLiveSlot(parsed.storageKey, encodeWxSave(createEmptySaveTree()));
    this.#saveSummaries = await this.#saveStore.listSummaries();
    this.#appendLog('SYS', 'info', `Deleted saved data for ${parsed.storageKey}.`);
    this.#emitTelemetry();
  }

  async exportSaveDataZip(storageKeyOrTitleId: string): Promise<SaveExportOutput> {
    const parsed = parseSaveStorageKey(storageKeyOrTitleId);
    for (const slot of this.#slots.values()) {
      if (
        !slot.isOverlay &&
        !slot.stopRequested &&
        (slot.saveStorageKey === parsed.storageKey || slot.titleIdHex === parsed.titleId)
      ) {
        await this.#flushSlotSaveNow(slot);
      }
    }
    const raw = await this.#saveStore.load(parsed.storageKey);
    if (!raw || raw.byteLength < 16) {
      throw new Error(`No saved data found for ${parsed.titleId}.`);
    }
    const titleRec = this.#titleLibrary
      .getTitles()
      .find((t) => normalizeTitleId(t.titleId) === parsed.titleId);
    const sysInfo = getSystemTitleInfo(parsed.titleId);
    const nacpBytes = titleRec?.nacpBase64 ? base64ToBytes(titleRec.nacpBase64) : null;
    const resolvedSettings = this.#settingsStore.getSnapshot().resolved;
    const matchedAcc = parsed.accountUid
      ? resolvedSettings.accounts.find((a) => a.uid === parsed.accountUid)
      : resolvedSettings.accounts.find((a) => a.uid === resolvedSettings.activeAccountUid);
    const nickname =
      matchedAcc?.nickname ??
      (parsed.accountUid ? `User ${parsed.accountUid.slice(-6)}` : resolvedSettings.nickname);
    const ownerUid = parsed.accountUid || matchedAcc?.uid;
    const accountId = ownerUid ? uidHexToBytes(ownerUid) : null;
    const exported = await exportWxSaveToJksvZip(raw, {
      titleId: parsed.titleId,
      titleName: titleRec?.name ?? sysInfo?.name,
      nickname,
      accountId,
      nacpBytes,
    });
    this.#appendLog(
      'SYS',
      'info',
      `Exported JKSV save backup ${exported.fileName} (${exported.fileCount} file${exported.fileCount === 1 ? '' : 's'}, ${(exported.totalBytes / 1024).toFixed(1)} KiB).`,
    );
    return {
      fileName: exported.fileName,
      bytes: exported.bytes,
      fileCount: exported.fileCount,
      totalBytes: exported.totalBytes,
    };
  }

  async exportAllSaveDataZip(): Promise<BulkSaveExportOutput> {
    for (const slot of this.#slots.values()) {
      if (!slot.isOverlay && !slot.stopRequested) {
        const dirty = slot.saveDirtyPending || slot.emu._wasmnx_emu_savedata_dirty?.() === 1;
        if (dirty) {
          await this.#flushSlotSaveNow(slot);
        }
      }
    }
    const summaries = await this.#saveStore.listSummaries();
    if (summaries.length === 0) {
      throw new Error('No saved data found to export.');
    }
    const resolvedSettings = this.#settingsStore.getSnapshot().resolved;
    const titles = this.#titleLibrary.getTitles();
    const items: BulkSaveExportItem[] = [];
    for (const entry of summaries) {
      const raw = await this.#saveStore.load(entry.storageKey);
      if (!raw || raw.byteLength < 16) continue;
      const titleRec = titles.find((t) => normalizeTitleId(t.titleId) === entry.titleId);
      const sysInfo = getSystemTitleInfo(entry.titleId);
      const nacpBytes = titleRec?.nacpBase64 ? base64ToBytes(titleRec.nacpBase64) : null;
      const matchedAcc = entry.accountUid
        ? resolvedSettings.accounts.find((a) => a.uid === entry.accountUid)
        : null;
      const nickname = entry.accountUid
        ? (matchedAcc?.nickname ?? `User ${entry.accountUid.slice(-6)}`)
        : undefined;
      const accountId = entry.accountUid ? uidHexToBytes(entry.accountUid) : null;
      items.push({
        titleId: entry.titleId,
        titleName: titleRec?.name ?? sysInfo?.name,
        nickname,
        accountId,
        accountUidHex: entry.accountUid,
        nacpBytes,
        wxSaveBytes: raw,
      });
    }
    const exported = await exportAllSavesToJksvZip(items);
    this.#appendLog(
      'SYS',
      'info',
      `Exported bulk save archive ${exported.fileName} (${exported.saveCount} save${exported.saveCount === 1 ? '' : 's'}, ${exported.fileCount} file${exported.fileCount === 1 ? '' : 's'}, ${(exported.totalBytes / 1024).toFixed(1)} KiB).`,
    );
    return {
      fileName: exported.fileName,
      bytes: exported.bytes,
      saveCount: exported.saveCount,
      fileCount: exported.fileCount,
      totalBytes: exported.totalBytes,
    };
  }

  #resolveImportAccountUid(
    explicitUid: string | null,
    metaAccountId: Uint8Array | null | undefined,
  ): string | null {
    if (explicitUid) return explicitUid;
    if (metaAccountId && metaAccountId.byteLength === 16 && metaAccountId.some((b) => b !== 0)) {
      const metaHex = bytesToUidHex(metaAccountId);
      const accounts = this.#settingsStore.getSnapshot().resolved.accounts;
      if (accounts.some((a) => a.uid === metaHex)) {
        return metaHex;
      }
    }
    return this.#resolveSaveAccountUid();
  }

  async #readFolderImportFiles(
    files: readonly File[],
  ): Promise<{ entries: SaveImportEntry[]; sourceName: string }> {
    // Strip the browser-provided picked directory root segment if present on every file.
    const relPaths = files.map((f) => {
      const rp = (f as File & { webkitRelativePath?: string }).webkitRelativePath;
      return (rp && rp.length > 0 ? rp : f.name).replace(/\\/g, '/').replace(/^\/+/, '');
    });
    let pickedFolderName: string | undefined;
    const firstSegments = new Set(
      relPaths.map((p) => (p.includes('/') ? p.slice(0, p.indexOf('/')) : '')),
    );
    const stripFirstDir = firstSegments.size === 1 && !firstSegments.has('');
    if (stripFirstDir) {
      pickedFolderName = Array.from(firstSegments)[0];
    }

    const entries: SaveImportEntry[] = [];
    for (let i = 0; i < files.length; i += 1) {
      const file = files[i]!;
      let rel = relPaths[i]!;
      if (stripFirstDir && pickedFolderName) {
        rel = rel.slice(pickedFolderName.length + 1);
      }
      if (!rel) continue;
      entries.push({
        path: rel,
        data: new Uint8Array(await file.arrayBuffer()),
        isDirectory: false,
      });
    }

    return {
      entries,
      sourceName: pickedFolderName ?? files[0]!.name,
    };
  }

  async prepareSaveImport(
    files: readonly File[],
    presetStorageKey?: string,
  ): Promise<PreparedSaveImport> {
    if (files.length === 0) {
      throw new Error('No save files selected.');
    }

    const fileList = Array.from(files);
    const singleFile = fileList.length === 1 ? fileList[0]! : null;
    let isZip = false;
    if (singleFile) {
      const lower = singleFile.name.toLowerCase();
      if (lower.endsWith('.zip')) {
        isZip = true;
      } else {
        const head = new Uint8Array(await singleFile.slice(0, 16).arrayBuffer());
        if (isWxSaveBytes(head)) {
          isZip = true;
        }
      }
    }

    let preview: SaveImportPreview;
    if (isZip && singleFile) {
      const bytes = new Uint8Array(await singleFile.arrayBuffer());
      preview = await inspectSaveImportFromZip(bytes, singleFile.name);
    } else {
      const { entries, sourceName } = await this.#readFolderImportFiles(fileList);
      preview = inspectSaveImportFromEntries(entries, sourceName);
    }

    let presetTitleId: string | null = null;
    let presetAccountUid: string | null = null;
    if (presetStorageKey && presetStorageKey.trim().length > 0) {
      const parsed = parseSaveStorageKey(presetStorageKey);
      const validTid = parseTitleIdHex(parsed.titleId);
      if (validTid) {
        presetTitleId = validTid;
        presetAccountUid = parsed.accountUid;
      }
    }

    return {
      files: fileList,
      isZip,
      preview,
      presetTitleId,
      presetAccountUid,
    };
  }

  async commitPreparedSaveImport(
    prepared: PreparedSaveImport,
    targetTitleId: string,
    targetAccountUid: string | null,
  ): Promise<SaveImportOutput> {
    const validTid = parseTitleIdHex(targetTitleId);
    if (!validTid) {
      throw new Error('Select a valid 16-hex Switch Title ID.');
    }
    const storageKey = makeSaveStorageKey(validTid, targetAccountUid);
    if (prepared.isZip && prepared.files.length === 1) {
      return this.importSaveDataZip(prepared.files[0]!, storageKey);
    }
    return this.importSaveDataFiles(prepared.files, storageKey);
  }

  async importSaveDataZip(file: File, targetStorageKeyOrTitleId?: string): Promise<SaveImportOutput> {
    const bytes = new Uint8Array(await file.arrayBuffer());
    const explicitParsed =
      targetStorageKeyOrTitleId && targetStorageKeyOrTitleId.trim().length > 0
        ? parseSaveStorageKey(targetStorageKeyOrTitleId)
        : null;
    const explicitKey = explicitParsed ? (parseTitleIdHex(explicitParsed.titleId) ?? undefined) : undefined;
    const explicitUid = explicitParsed?.accountUid ?? null;
    const preTargetKey = explicitKey ? makeSaveStorageKey(explicitKey, explicitUid ?? this.#resolveSaveAccountUid()) : null;
    const existingInitial = preTargetKey ? await this.#saveStore.load(preTargetKey) : null;

    let imported = await importSaveFromZip(bytes, {
      targetTitleId: explicitKey,
      sourceName: file.name,
      existingWxSave: existingInitial,
    });

    const isSharedSaveType =
      imported.saveDataType === FS_SAVE_TYPE_DEVICE ||
      imported.saveDataType === FS_SAVE_TYPE_SYSTEM;
    const targetUid = isSharedSaveType
      ? null
      : this.#resolveImportAccountUid(explicitUid, imported.meta?.accountId);
    const finalStorageKey = makeSaveStorageKey(imported.titleId, targetUid);

    // If final storage key differs from pre-loaded key, re-merge to preserve sibling namespaces.
    if (finalStorageKey !== preTargetKey) {
      const existingFinal = await this.#saveStore.load(finalStorageKey);
      if (existingFinal && existingFinal.byteLength >= 16) {
        imported = await importSaveFromZip(bytes, {
          targetTitleId: imported.titleId,
          sourceName: file.name,
          existingWxSave: existingFinal,
        });
      }
    }

    const summary = await this.#saveStore.save(finalStorageKey, imported.wxSaveBytes);
    const syncedLive = this.#pushSaveToLiveSlot(finalStorageKey, imported.wxSaveBytes);
    this.#saveSummaries = await this.#saveStore.listSummaries();

    const titleRec = this.#titleLibrary
      .getTitles()
      .find((t) => normalizeTitleId(t.titleId) === imported.titleId);
    const displayName = titleRec?.name ?? imported.titleId;
    this.#appendLog(
      'SYS',
      imported.titleIdMismatchWarning ? 'warn' : 'info',
      `Imported save data for ${displayName} (${imported.fileCount} file${imported.fileCount === 1 ? '' : 's'}, ${(imported.totalBytes / 1024).toFixed(1)} KiB)${syncedLive ? ' (restart running game to reload cached save)' : ''}.${imported.titleIdMismatchWarning ? ` ${imported.titleIdMismatchWarning}` : ''}`,
    );
    this.#emitTelemetry();
    return {
      summary,
      titleId: imported.titleId,
      fileCount: imported.fileCount,
      totalBytes: imported.totalBytes,
      warning: imported.titleIdMismatchWarning,
    };
  }

  async importSaveDataFiles(
    files: readonly File[],
    targetStorageKeyOrTitleId?: string,
  ): Promise<SaveImportOutput> {
    if (files.length === 0) {
      throw new Error('No save files selected.');
    }
    if (files.length === 1 && files[0]!.name.toLowerCase().endsWith('.zip')) {
      return this.importSaveDataZip(files[0]!, targetStorageKeyOrTitleId);
    }

    const { entries, sourceName } = await this.#readFolderImportFiles(files);

    const explicitParsed =
      targetStorageKeyOrTitleId && targetStorageKeyOrTitleId.trim().length > 0
        ? parseSaveStorageKey(targetStorageKeyOrTitleId)
        : null;
    const explicitKey = explicitParsed ? (parseTitleIdHex(explicitParsed.titleId) ?? undefined) : undefined;
    const explicitUid = explicitParsed?.accountUid ?? null;
    const preTargetKey = explicitKey ? makeSaveStorageKey(explicitKey, explicitUid ?? this.#resolveSaveAccountUid()) : null;
    const existingInitial = preTargetKey ? await this.#saveStore.load(preTargetKey) : null;

    let imported = importSaveFromEntries(entries, {
      targetTitleId: explicitKey,
      sourceName,
      existingWxSave: existingInitial,
    });

    const isSharedSaveType =
      imported.saveDataType === FS_SAVE_TYPE_DEVICE ||
      imported.saveDataType === FS_SAVE_TYPE_SYSTEM;
    const targetUid = isSharedSaveType
      ? null
      : this.#resolveImportAccountUid(explicitUid, imported.meta?.accountId);
    const finalStorageKey = makeSaveStorageKey(imported.titleId, targetUid);

    if (finalStorageKey !== preTargetKey) {
      const existingFinal = await this.#saveStore.load(finalStorageKey);
      if (existingFinal && existingFinal.byteLength >= 16) {
        imported = importSaveFromEntries(entries, {
          targetTitleId: imported.titleId,
          sourceName,
          existingWxSave: existingFinal,
        });
      }
    }

    const summary = await this.#saveStore.save(finalStorageKey, imported.wxSaveBytes);
    const syncedLive = this.#pushSaveToLiveSlot(finalStorageKey, imported.wxSaveBytes);
    this.#saveSummaries = await this.#saveStore.listSummaries();

    const titleRec = this.#titleLibrary
      .getTitles()
      .find((t) => normalizeTitleId(t.titleId) === imported.titleId);
    const displayName = titleRec?.name ?? imported.titleId;
    this.#appendLog(
      'SYS',
      imported.titleIdMismatchWarning ? 'warn' : 'info',
      `Imported save folder for ${displayName} (${imported.fileCount} file${imported.fileCount === 1 ? '' : 's'}, ${(imported.totalBytes / 1024).toFixed(1)} KiB)${syncedLive ? ' (restart running game to reload cached save)' : ''}.`,
    );
    this.#emitTelemetry();
    return {
      summary,
      titleId: imported.titleId,
      fileCount: imported.fileCount,
      totalBytes: imported.totalBytes,
      warning: imported.titleIdMismatchWarning,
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
    for (const slot of this.#slots.values()) {
      slot.emu._wasmnx_emu_set_trace(this.#verboseTrace ? 1 : 0);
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

  setDevAutoSendNso(enabled: boolean): void {
    if (this.#devAutoSendNso === enabled) {
      return;
    }
    this.#devAutoSendNso = enabled;
    try {
      window.localStorage.setItem('wasmnx.devAutoSendNso', enabled ? '1' : '0');
    } catch {
      // Ignore storage errors.
    }
    this.#emitTelemetry();
  }

  async sendDevNsoCapture(
    reason = 'manual',
  ): Promise<{ ok: boolean; count: number; session?: string; error?: string }> {
    if (!this.#devMode) {
      return { ok: false, count: 0, error: 'Enable Dev Mode first.' };
    }
    if (this.#devNsoUploadBusy) {
      return { ok: false, count: 0, error: 'NSO upload already in progress.' };
    }

    const fgSlot = this.#getForegroundSlot();
    if (this.#devCapturedNsos.length === 0 && fgSlot) {
      const emu = fgSlot.emu;
      const modCount = emu._wasmnx_emu_module_count();
      const snapped: Array<{ index: number; name: string; baseVa: string; bytes: Uint8Array }> = [];
      for (let i = 0; i < modCount; i += 1) {
        const modName = emu.UTF8ToString(Number(emu._wasmnx_emu_module_name(i)));
        const baseVa = `0x${emu._wasmnx_emu_module_base_va(i).toString(16)}`;
        const rawPtr = Number(emu._wasmnx_emu_module_raw_ptr(i));
        const rawSz = emu._wasmnx_emu_module_raw_size(i);
        if (rawPtr > 0 && rawSz > 0) {
          snapped.push({
            index: i,
            name: modName,
            baseVa,
            bytes: new Uint8Array(emu.wasmMemory.buffer, rawPtr, rawSz).slice(),
          });
        }
      }
      this.#devCapturedNsos = snapped;
    }

    if (this.#devCapturedNsos.length === 0) {
      this.#devLastNsoUpload = 'No loaded NSOs to send';
      this.#emitTelemetry();
      return { ok: false, count: 0, error: this.#devLastNsoUpload };
    }

    this.#devNsoUploadBusy = true;
    this.#devLastNsoUpload = `Sending ${this.#devCapturedNsos.length} NSO(s)...`;
    this.#emitTelemetry();

    const stamp = new Date().toISOString().replace(/[:.]/g, '-');
    const session = `${captureName(this.#devCaptureTitle)}_${stamp}`;

    try {
      const reportBody = JSON.stringify(
        {
          reason,
          title: this.#devCaptureTitle || null,
          session,
          diagnostics: this.#collectDiagnostics(),
          fallbackShaders: this.#gpu instanceof WebGpuExecutor ? this.#gpu.getFallbackShaders() : [],
          capturedModules: this.#devCapturedNsos.map((m) => ({
            index: m.index,
            name: m.name,
            baseVa: m.baseVa,
            byteLength: m.bytes.byteLength,
          })),
        },
        null,
        2,
      );

      await postDevCapture(session, 'report.json', reportBody);
      for (const mod of this.#devCapturedNsos) {
        const safeMod = mod.name.replace(/[^A-Za-z0-9._-]+/g, '_') || `mod_${mod.index}`;
        await postDevCapture(session, `${mod.index}_${safeMod}.nso`, mod.bytes as BodyInit);
      }

      this.#devLastNsoUpload = `Saved ${this.#devCapturedNsos.length} NSO(s) to dev_captures/${session}`;
      this.#appendLog('DEV', 'info', this.#devLastNsoUpload);
      return { ok: true, count: this.#devCapturedNsos.length, session };
    } catch (err) {
      const msg = this.#formatError(err);
      this.#devLastNsoUpload = `NSO upload failed: ${msg}`;
      this.#appendLog('DEV', 'warn', this.#devLastNsoUpload);
      return { ok: false, count: 0, error: msg };
    } finally {
      this.#devNsoUploadBusy = false;
      this.#emitTelemetry();
    }
  }

  exportDiagnosticsJson(): string {
    return JSON.stringify(this.#collectDiagnostics(), null, 2);
  }

  #collectDiagnostics(): object {
    const snap = this.getTelemetry();
    return {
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
      gpuBackend: snap.gpuBackend,
      gpu: snap.gpu,
      audio: snap.audio,
      dev: snap.dev,
      errorMessage: snap.errorMessage,
      modules: this.#loadedModules,
      logs: this.#logs.slice(-250),
    };
  }

  clearError(): void {
    if (this.#errorMessage !== null) {
      this.#errorMessage = null;
      this.#emitTelemetry();
    }
  }

  dismissFatalError(): void {
    if (this.#fatalError !== null) {
      this.#fatalError = null;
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
    // A game that loads its code from storage would lose it
    if (this.#slots.get('game')?.gameCode) {
      this.#appendLog('AOT', 'warn', 'Close the game before clearing the cache.');
      this.#emitTelemetry();
      return;
    }
    await this.#aotCache.clear();
    await this.#shaderCacheStore.clear();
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
    this.#firmware = null;
    this.#firmwareManifest = null;
    this.#preloadedFirmware = null;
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
    const wasImmersive = this.#bootProgress.immersive;
    this.#bootGeneration += 1;
    this.#terminateWorkerPool();
    this.#hideOverlayBootLogo(true);
    this.#bootProgress = createIdleBootProgress();
    this.#loadingMessage = null;
    if (wasImmersive && this.#getForegroundSlot()) {
      // Preserve live foreground (e.g. Home Menu) when cancelling an in-session launch.
      if (this.#foregroundSlotId !== 'game' && this.#slots.has('game')) {
        this.#destroySlot('game');
      }
      if (this.#foregroundSlotId !== 'applet' && this.#slots.has('applet')) {
        this.#destroySlot('applet');
      }
      if (this.#foregroundSlotId !== 'subapplet' && this.#slots.has('subapplet')) {
        this.#destroySlot('subapplet');
      }
      this.#pendingAppletSwitch = false;
    } else {
      this.stopGuestThreads();
      this.#runMode = 'idle';
    }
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
      } else if (lower.endsWith('.nsp') || lower.endsWith('.xci')) {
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
      const zipBytes = new Uint8Array(await zf.arrayBuffer());
      const kind = sniffZipKind(zipBytes);
      if (kind === 'jksv-save') {
        try {
          await this.importSaveDataZip(zf);
        } catch (err) {
          this.#errorMessage = this.#formatError(err);
          this.#appendLog('SYS', 'error', `Save import failed (${zf.name}): ${this.#errorMessage}`);
          this.#emitTelemetry();
        }
      } else if (kind === 'firmware') {
        await this.#loadFirmwareZipFile(zf);
      } else {
        this.#errorMessage = `${zf.name} is neither a Switch firmware archive (.nca files) nor a JKSV backup (.nx_save_meta.bin). To import a plain save ZIP, open Save Data and select a target game.`;
        this.#appendLog('SYS', 'warn', this.#errorMessage);
        this.#emitTelemetry();
      }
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

  #cleanupAfterCrash(options?: {
    preserveError?: boolean;
    preserveFatal?: boolean;
    preserveModules?: boolean;
  }): void {
    this.#bootGeneration += 1;
    this.#terminateWorkerPool();
    this.#bootProgress = createIdleBootProgress();
    this.#loadingMessage = null;
    this.stopGuestThreads();
    if (!options?.preserveModules) {
      this.#loadedModules = this.#loadedModules.filter((m) => m.format === 'FW');
      for (const listener of this.#moduleListeners) {
        listener(this.#loadedModules);
      }
    }
    this.#runMode = 'idle';
    this.#paused = false;
    this.#fps = 0;
    if (!options?.preserveError) {
      this.#errorMessage = null;
    }
    if (!options?.preserveFatal) {
      this.#fatalError = null;
    }
    void this.#audio.stop();
  }

  // Dev server only: keeps what is needed to reproduce a graphics problem, even if the page dies later.
  #scheduleGpuReport(reason: string, delayMs: number): void {
    if (!import.meta.env?.DEV) return;
    window.clearTimeout(this.#gpuReportTimer);
    this.#gpuReportTimer = window.setTimeout(() => void this.#saveGpuReport(reason), delayMs);
  }

  // Dev server only: one frame in detail every so often, to see from the files why a picture is wrong.
  #scheduleFrameTraces(): void {
    window.clearInterval(this.#frameTraceTimer);
    if (!import.meta.env?.DEV) return;
    const writer = new ShaderDumpWriter(this.#devCaptureTitle, 'frames');
    let count = 0;
    this.#frameTraceTimer = window.setInterval(() => {
      if (!(this.#gpu instanceof WebGpuExecutor) || this.#runMode !== 'guest' || count >= FRAME_TRACE_LIMIT) {
        window.clearInterval(this.#frameTraceTimer);
        return;
      }
      count += 1;
      const name = String(count).padStart(2, '0');
      const time = new Date().toISOString();
      void this.#gpu.traceFrame().then(({ pictures, ...frame }) => {
        const text = JSON.stringify({ time, stats: this.#gpu?.getStats(), logs: this.#logs.slice(-40), ...frame });
        writer.write(`${name}.json`, new TextEncoder().encode(text), false);
        writer.write(`${name}.rgba16f`, pictures, false);
      });
    }, FRAME_TRACE_INTERVAL_MS);
  }

  // Dev server only: what every guest thread waits for, to see from the file why a game is stuck.
  #scheduleThreadReports(): void {
    window.clearInterval(this.#threadReportTimer);
    if (!import.meta.env?.DEV) return;
    const writer = new ShaderDumpWriter(this.#devCaptureTitle, 'threads');
    const filename = `${new Date().toISOString().replace(/[:.]/g, '-')}.txt`;
    this.#threadReportTimer = window.setInterval(() => {
      const emu = this.#slots.get('game')?.emu;
      if (!emu || this.#runMode !== 'guest') {
        window.clearInterval(this.#threadReportTimer);
        return;
      }
      const threads = emu.UTF8ToString(Number(emu._wasmnx_emu_describe_threads()));
      const state = JSON.stringify({ fps: this.#fps, paused: this.#paused, audio: this.#audio.getStats() });
      const logs = this.#logs.slice(-5).map((entry) => JSON.stringify(entry)).join('\n');
      const text = `== ${new Date().toISOString()} ${state}\n${threads}${logs}\n`;
      writer.write(filename, new TextEncoder().encode(text), true);
    }, THREAD_REPORT_INTERVAL_MS);
  }

  async #saveGpuReport(reason: string): Promise<void> {
    if (!(this.#gpu instanceof WebGpuExecutor)) return;
    const session = `${captureName(this.#devCaptureTitle)}_gpu_${new Date().toISOString().replace(/[:.]/g, '-')}`;
    try {
      const report = {
        reason,
        title: this.#devCaptureTitle || null,
        diagnostics: this.#collectDiagnostics(),
        fallbackShaders: this.#gpu.getFallbackShaders(),
      };
      await postDevCapture(session, 'report.json', JSON.stringify(report));
      this.#appendLog('DEV', 'info', `Saved a graphics report to dev_captures/${session}`);
    } catch (err) {
      this.#appendLog('DEV', 'warn', `Graphics report not saved: ${this.#formatError(err)}`);
    }
  }

  #handleGpuError(errorMsg: string): void {
    const normalizedMsg = this.#normalizeErrorText(errorMsg, 'Unknown graphics backend error');
    const lower = normalizedMsg.toLowerCase();
    const isFatal =
      lower.includes('device lost') ||
      lower.includes('webgl2 context lost') ||
      lower.includes('context lost') ||
      lower.includes('out_of_device_memory') ||
      lower.includes('out of memory') ||
      lower.includes('vkallocatememory') ||
      lower.includes('device destroyed') ||
      lower.includes('device is destroyed');

    const backendLabel = this.#gpuBackend === 'webgl2' ? 'WebGL2' : 'WebGPU';
    if (isFatal) {
      if (this.#handlingFatalGpuError) {
        return;
      }
      this.#handlingFatalGpuError = true;
      this.#appendLog('GPU', 'error', `${backendLabel} error: ${normalizedMsg}`);
      this.#scheduleGpuReport(normalizedMsg, 0);
      this.#cleanupAfterCrash({ preserveError: false, preserveFatal: false });
      this.#errorMessage = `${backendLabel} fatal error (emulation stopped): ${normalizedMsg}`;
      this.#emitTelemetry();
      return;
    }
    this.#appendLog('GPU', 'error', `${backendLabel} error: ${normalizedMsg}`);
    if (/uses the basic translator|is left out/.test(lower)) this.#scheduleGpuReport('fallback shaders', 5000);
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
      this.#firmware &&
      (!this.#vault.getSummary().firmwareDisplayTitle || !this.#preloadedFirmware)
    ) {
      void this.#probeAndPersistFirmwareMetadata();
    }

    if (
      this.#titleLibrary.getMountedFolderName() &&
      this.#titleLibrary.getTitles().some((t) => t.status === 'inserted' && !t.nacpBase64 && !t.iconBase64)
    ) {
      void this.rescanMountedFolder();
    }
    return res.rootKeyCount;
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

  async bootVgcTitle(
    titleId: string,
    options?: {
      keepHomeMenuAlive?: boolean;
      preselectedAccountUid?: string | null;
      fromQlaunchPreselected?: boolean;
    },
  ): Promise<void> {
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
    await this.#titleLibrary.recordTitlePlayed(norm);
    this.#emitTelemetry();
    await this.#loadNspFiles(
      pair.updateFile ? [pair.baseFile, pair.updateFile] : [pair.baseFile],
      options,
    );
  }

  async bootFirmwareApplet(
    programId: bigint,
    label: string,
    options?: {
      callerInData?: Uint8Array[];
      callerSlotId?: ProcessSlotId | null;
      callerAppletId?: number;
      callerProgramId?: bigint;
      libraryAppletMode?: number;
      suspendCallerOutOfFocus?: boolean;
      keepExistingSlots?: boolean;
      unwind?: AppletUnwind;
    },
  ): Promise<void> {
    if (
      this.#settingsStore.getSnapshot().resolved.lowEndMode &&
      (programId === HOME_MENU_PROGRAM_ID || programId === OVERLAY_DISP_PROGRAM_ID)
    ) {
      this.#errorMessage = `${label} is disabled while Low-End Device Mode is enabled in Settings.`;
      this.#appendLog(
        'SYS',
        'info',
        `Skipped ${label}: disabled while Low-End Device Mode is enabled.`,
      );
      this.#emitTelemetry();
      return;
    }
    if (!this.#prodKeysText || !this.#firmware || this.#firmware.size === 0) {
      if (isWebKitAppletProgramId(programId) && options?.callerSlotId) {
        const caller = this.#slots.get(options.callerSlotId);
        if (caller && !caller.stopRequested && !caller.exited) {
          this.#suspendSlot(caller, true);
        }
        this.#activeWebApplet = parseWebAppletInData(
          this.#nextWebAppletId++,
          programId,
          label,
          options.callerSlotId as WebAppletSession['callerSlotId'],
          options.callerInData ?? [],
        );
        this.#pendingAppletSwitch = false;
        this.#appendLog(
          'SYS',
          'info',
          `Opened ${label} via HLE fallback (no firmware ZIP loaded).`,
        );
        this.#emitTelemetry();
        return;
      }
      if (!this.#prodKeysText) {
        this.#errorMessage = `Add prod.keys before launching ${label}.`;
      } else {
        this.#errorMessage = `Add a Switch Firmware ZIP archive before launching ${label}.`;
      }
      this.#appendLog('SYS', 'warn', this.#errorMessage);
      this.#emitTelemetry();
      return;
    }

    // 0 user profiles always enforces Nintendo Switch Initial Setup via qlaunch -> starter.
    // Auto-switch to Handheld mode whenever entering Initial Setup so starter skips "remove from dock".
    if (programId === HOME_MENU_PROGRAM_ID) {
      const curSettings = this.#settingsStore.getSnapshot().resolved;
      const needsOobe = curSettings.accounts.length === 0 || (curSettings.initialLaunchFlags & 1) === 0;
      const patch: SystemSettingsPatch = {};
      if (curSettings.accounts.length === 0 && curSettings.initialLaunchFlags !== 0) {
        patch.initialLaunchFlags = 0;
      }
      if (needsOobe && curSettings.operationMode !== 'handheld') {
        patch.operationMode = 'handheld';
      }
      if (Object.keys(patch).length > 0) {
        this.updateSystemSettings(patch);
      }
    } else if (programId === STARTER_PROGRAM_ID) {
      const curSettings = this.#settingsStore.getSnapshot().resolved;
      if (curSettings.operationMode !== 'handheld') {
        this.updateSystemSettings({ operationMode: 'handheld' });
      }
    }

    const slotId = appletSlotFor(programId, options?.callerSlotId);

    const keepExisting = options?.keepExistingSlots ?? Boolean(options?.callerSlotId);
    const immersive =
      keepExisting && this.#runMode === 'guest' && this.#getForegroundSlot() !== null;

    if (slotId !== 'overlay') {
      const outgoing = this.#getForegroundSlot();
      if (outgoing && outgoing.id !== slotId) {
        await this.#captureOutgoingSlot(outgoing, Boolean(options?.callerSlotId));
      }
    }

    const gen = ++this.#bootGeneration;
    const startedAtMs = performance.now();
    this.#errorMessage = null;
    this.#pendingAppletSwitch = false;
    this.#loadingMessage = `Booting ${label}...`;
    this.#bootProgress = {
      active: true,
      immersive,
      title: label,
      subtitle: null,
      iconUrl: null,
      phase: 'reading',
      detail: `Preparing ${label}...`,
      percent: 8,
      startedAtMs,
      modules: [],
    };
    this.#emitTelemetry();
    await this.#nextPaint();
    if (this.#isBootCancelled(gen)) return;

    try {
      await this.#bootSlot(
        slotId,
        {
          kind: 'applet',
          name: label,
          programId,
          callerInData: options?.callerInData,
          callerSlotId: options?.callerSlotId ?? null,
          callerAppletId: options?.callerAppletId,
          callerProgramId: options?.callerProgramId,
          libraryAppletMode: options?.libraryAppletMode ?? 0,
          suspendCallerOutOfFocus: options?.suspendCallerOutOfFocus ?? false,
          unwind: options?.unwind,
        },
        gen,
        startedAtMs,
        { keepExistingSlots: keepExisting },
      );
    } catch (err) {
      if (!this.#isBootCancelled(gen)) {
        this.#errorMessage = this.#formatError(err);
        this.#appendLog('SYS', 'error', `Failed to boot ${label}: ${this.#errorMessage}`);
        if (options?.callerSlotId) {
          this.#terminateWorkerPool();
          this.#resumeCallerAfterAppletAbort(options.callerSlotId);
        } else if (!this.#getForegroundSlot()) {
          this.#cleanupAfterCrash({ preserveError: true, preserveFatal: true });
        } else {
          this.#terminateWorkerPool();
        }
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
            this.#disposeEmulatorModule(loaded);
            state.unavailable = true;
            return null;
          }
          if (loaded._wasmnx_emu_create(16n * 1024n * 1024n, 0) !== 1) {
            this.#disposeEmulatorModule(loaded);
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
        this.#disposeEmulatorModule(state.emu);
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
            const rawOriginalTid = parsed.rawTitleId ?? parsed.raw_title_id;
            if (typeof rawOriginalTid === 'string') out.rawTitleId = rawOriginalTid;
            const rawIsUpdate = parsed.isUpdate ?? parsed.is_update;
            if (typeof rawIsUpdate === 'boolean') out.isUpdate = rawIsUpdate;
            const rawIsDlc = parsed.isDlc ?? parsed.is_dlc;
            if (typeof rawIsDlc === 'boolean') out.isDlc = rawIsDlc;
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

  #recoverQlaunchAfterAbortedLaunch(): void {
    const ql = this.#slots.get('qlaunch');
    if (!ql || ql.stopRequested || ql.exited) return;
    ql.emu._wasmnx_emu_set_application_running?.(0n, 0);
    ql.emu._wasmnx_emu_set_focus_state?.(1);
    this.#foregroundSlotId = 'qlaunch';
    this.#partialAppletSlotId = null;
    this.#gpu?.setPartialSlot(null, false);
    this.#gpu?.setForegroundSlot('qlaunch');
    this.#gpu?.compositeNow();
    this.#resumeSlot(ql, [1, 51]);
  }

  async #handleAppletRequestedLaunch(
    titleIdHex: string,
    preselectedAccountUid: string | null = null,
  ): Promise<void> {
    const normHex = titleIdHex.toUpperCase().padStart(16, '0');
    const existingGame = this.#slots.get('game');
    if (existingGame && existingGame.titleIdHex === normHex && !existingGame.stopRequested) {
      this.#switchForegroundSlot('game');
      return;
    }
    const sysTitle = getSystemTitleInfo(normHex);
    if (sysTitle && this.#firmware && this.#prodKeysText) {
      await this.bootFirmwareApplet(sysTitle.programId, sysTitle.name, {
        keepExistingSlots: true,
        callerSlotId: 'qlaunch',
        callerAppletId: 3,
        callerProgramId: HOME_MENU_PROGRAM_ID,
      });
      return;
    }
    const record = this.#titleLibrary.getTitle(normHex);
    if (record && record.status === 'inserted') {
      await this.bootVgcTitle(normHex, {
        keepHomeMenuAlive: true,
        preselectedAccountUid,
        fromQlaunchPreselected: preselectedAccountUid !== null,
      });
      if (!this.#slots.has('game')) {
        this.#recoverQlaunchAfterAbortedLaunch();
      }
      return;
    }
    if (this.#stagedNspPair) {
      const stagedInfo = await this.#titleLibrary.inspectSingleNspFile(
        this.#stagedNspPair.baseFile,
      );
      if (stagedInfo.baseTitleId?.toUpperCase() === normHex) {
        await this.#loadNspFiles(
          this.#stagedNspPair.updateFile
            ? [this.#stagedNspPair.baseFile, this.#stagedNspPair.updateFile]
            : [this.#stagedNspPair.baseFile],
          {
            keepHomeMenuAlive: true,
            preselectedAccountUid,
            fromQlaunchPreselected: preselectedAccountUid !== null,
          },
        );
        if (!this.#slots.has('game')) {
          this.#recoverQlaunchAfterAbortedLaunch();
        }
        return;
      }
    }
    this.#errorMessage = `${
      record?.name ?? 'This game'
    } is not inserted. Select or remount your Game Folder to launch it.`;
    this.#appendLog('SYS', 'warn', this.#errorMessage);
    this.#recoverQlaunchAfterAbortedLaunch();
    this.#emitTelemetry();
  }

  #captureFirmwareMetadataFromEmu(emu: WasmNxEmulatorModule): {
    displayTitle: string | null;
    displayVersion: string | null;
  } {
    const titlePtr = Number(emu._wasmnx_emu_firmware_display_title?.() ?? 0n);
    const verPtr = Number(emu._wasmnx_emu_firmware_display_version?.() ?? 0n);
    const displayTitle = titlePtr !== 0 ? emu.UTF8ToString(titlePtr).trim() || null : null;
    const displayVersion = verPtr !== 0 ? emu.UTF8ToString(verPtr).trim() || null : null;

    // Cache pre-extracted SharedFonts + SystemVersion in JS memory so subsequent game boots
    // attach SharedFonts in < 5 ms instead of copying & decrypting the 325 MiB firmware ZIP.
    if (!this.#preloadedFirmware) {
      const svPtr = Number(emu._wasmnx_emu_export_system_version_ptr?.() ?? 0n);
      const fontPtr = Number(emu._wasmnx_emu_export_shared_font_ptr?.() ?? 0n);
      const fontSz = emu._wasmnx_emu_export_shared_font_size?.() ?? 0;
      const tblPtr = Number(emu._wasmnx_emu_export_shared_font_table_ptr?.() ?? 0n);
      if (fontPtr !== 0 && fontSz > 0 && tblPtr !== 0) {
        // Blobs can live outside the page's memory, and these are only needed when a program starts
        const copyToBlob = (ptr: number, size: number): Blob =>
          new Blob([new Uint8Array(emu.wasmMemory.buffer, ptr, size).slice()]);
        const sysDataRomFs: Array<{ dataId: bigint; data: Blob }> = [];
        if (
          typeof emu._wasmnx_emu_export_sysdata_romfs_size === 'function' &&
          typeof emu._wasmnx_emu_export_sysdata_romfs_ptr === 'function'
        ) {
          const preloadSysDataIds = [
            0x0100000000000807n, // NgWord (legacy nn::ngc)
            0x0100000000000823n, // NgWord2
            0x0100000000000802n, // MiiModel
            0x0100000000000809n, // SystemVersion
            0x010000000000080En, // TimeZoneBinary
          ];
          for (const dataId of preloadSysDataIds) {
            const sz = emu._wasmnx_emu_export_sysdata_romfs_size(dataId);
            if (sz > 0) {
              const ptr = Number(emu._wasmnx_emu_export_sysdata_romfs_ptr());
              if (ptr !== 0) {
                sysDataRomFs.push({
                  dataId,
                  data: copyToBlob(ptr, sz),
                });
              }
            }
          }
        }
        this.#preloadedFirmware = {
          systemVersionRaw:
            svPtr !== 0 ? new Uint8Array(emu.wasmMemory.buffer, svPtr, 0x100).slice() : new Uint8Array(0),
          sharedFont: copyToBlob(fontPtr, fontSz),
          sharedFontTable: new Uint8Array(emu.wasmMemory.buffer, tblPtr, 21 * 4).slice(),
          sysDataRomFs,
        };
      }
    }

    if (!this.#firmwareManifest && typeof emu._wasmnx_emu_firmware_manifest_json === 'function') {
      const mPtr = Number(emu._wasmnx_emu_firmware_manifest_json());
      if (mPtr !== 0) {
        try {
          const parsed = JSON.parse(emu.UTF8ToString(mPtr)) as {
            applets?: Record<string, string>;
            sysdata?: Record<string, { entry: string; size: number }>;
            browserCoreDll?: string;
          };
          if (parsed.applets && Object.keys(parsed.applets).length >= 5) {
            this.#firmwareManifest = {
              applets: parsed.applets,
              sysdata: parsed.sysdata ?? {},
              browserCoreDll: parsed.browserCoreDll ?? '',
            };
          }
        } catch {
          // Ignore malformed firmware manifest JSON.
        }
      }
    }

    if (displayTitle || displayVersion) {
      void this.#vault.updateFirmwareMetadata(displayTitle, displayVersion).then(() => {
        if (this.#bootProgress.active && !this.#bootProgress.iconUrl && !this.#bootProgress.subtitle && displayTitle) {
          this.#bootProgress = { ...this.#bootProgress, subtitle: displayTitle };
        }
        this.#emitTelemetry();
      });
    }
    return { displayTitle, displayVersion };
  }

  async #loadFirmwareArchive(emu: WasmNxEmulatorModule, archive: Blob): Promise<boolean> {
    const pkPtr = this.#allocCString(emu, this.#prodKeysText);
    try {
      // Compressed archives can't be read in pieces.
      if (await hasCompressedEntries(archive, '.nca')) {
        const bytes = new Uint8Array(await archive.arrayBuffer());
        const fwPtr = this.#allocBytes(emu, bytes);
        return (
          emu._wasmnx_emu_load_firmware_take!(BigInt(fwPtr), BigInt(bytes.byteLength), BigInt(pkPtr)) === 1
        );
      }
      if (emu._wasmnx_emu_begin_load_firmware_streamed(BigInt(archive.size), BigInt(pkPtr)) !== 1) {
        return false;
      }
    } finally {
      emu._free(pkPtr);
    }
    while (true) {
      const step = emu._wasmnx_emu_step_load_firmware_streamed();
      if (step !== 2) return step === 1;
      const offset = emu._wasmnx_emu_blob_pending_offset!();
      const start = Number(offset);
      const end = start + emu._wasmnx_emu_blob_pending_size!();
      const chunk = new Uint8Array(await archive.slice(start, end).arrayBuffer());
      this.#feedBlobChunk(emu, emu._wasmnx_emu_blob_pending_id!(), offset, chunk);
    }
  }

  async #probeAndPersistFirmwareMetadata(
    archiveOverride?: Blob,
  ): Promise<{ displayTitle: string | null; displayVersion: string | null }> {
    if (!archiveOverride && this.#firmwareProbePromise) {
      return this.#firmwareProbePromise;
    }
    const archive = archiveOverride ?? this.#firmware;
    if (!archive || archive.size === 0 || !this.#prodKeysText) {
      return { displayTitle: null, displayVersion: null };
    }
    const runProbe = async (): Promise<{ displayTitle: string | null; displayVersion: string | null }> => {
      let emu: WasmNxEmulatorModule | null = null;
      try {
        emu = await this.#loadEmulatorModule();
        if (emu._wasmnx_emu_create(16n * 1024n * 1024n, 0) !== 1) {
          return { displayTitle: null, displayVersion: null };
        }
        const ok = await this.#loadFirmwareArchive(emu, archive);
        if (!ok) {
          return { displayTitle: null, displayVersion: null };
        }
        const info = this.#captureFirmwareMetadataFromEmu(emu);
        if (info.displayTitle || info.displayVersion) {
          await this.#vault.updateFirmwareMetadata(info.displayTitle, info.displayVersion);
          this.#emitTelemetry();
        }
        return info;
      } catch {
        return { displayTitle: null, displayVersion: null };
      } finally {
        if (emu) {
          this.#disposeEmulatorModule(emu);
          emu = null;
        }
      }
    };

    if (archiveOverride) {
      return runProbe();
    }
    const promise = runProbe().finally(() => {
      if (this.#firmwareProbePromise === promise) {
        this.#firmwareProbePromise = null;
      }
    });
    this.#firmwareProbePromise = promise;
    return promise;
  }

  #resolveGameBootDisplay(
    baseFile: File,
    updateFile: File | null,
    baseTid: string | null,
    nameHint: string,
    versionHint: number,
  ): { title: string; subtitle: string | null; iconUrl: string | null } {
    const cached = baseTid ? this.#titleLibrary.getTitle(baseTid) : null;
    const title = cached?.name?.trim() || nameHint.trim() || baseFile.name.replace(/\.(nsp|xci)$/i, '');
    const verRaw =
      cached?.displayVersion?.trim() ||
      (versionHint > 0 ? `v${(versionHint >>> 16) || versionHint}` : null);
    const subtitle = formatGameSubtitle(verRaw, cached?.author ?? null, Boolean(updateFile));
    const iconUrl = cached?.iconBase64 ? `data:image/jpeg;base64,${cached.iconBase64}` : null;
    return { title, subtitle, iconUrl };
  }

  async #loadFirmwareZipFile(file: File): Promise<void> {
    const gen = ++this.#bootGeneration;
    const startedAtMs = performance.now();
    this.#errorMessage = null;
    this.#firmwareManifest = null;
    this.#preloadedFirmware = null;
    this.#loadingMessage = 'Loading System Firmware...';
    this.#bootProgress = {
      active: true,
      immersive: false,
      title: 'System Firmware',
      subtitle: null,
      iconUrl: null,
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
      let fwInfo: { displayTitle: string | null; displayVersion: string | null } = {
        displayTitle: null,
        displayVersion: null,
      };
      if (this.#prodKeysText) {
        this.#bootProgress = {
          ...this.#bootProgress,
          phase: 'decrypting',
          detail: 'Checking the version...',
          percent: 45,
        };
        this.#emitTelemetry();
        await this.#nextPaint();
        if (this.#isBootCancelled(gen)) return;
        fwInfo = await this.#probeAndPersistFirmwareMetadata(file);
        if (this.#isBootCancelled(gen)) return;
      }

      const fwLabel = fwInfo.displayTitle ?? file.name;
      this.#bootProgress = {
        ...this.#bootProgress,
        title: fwInfo.displayTitle ?? 'System Firmware',
        subtitle: fwInfo.displayVersion ? formatVersionLabel(fwInfo.displayVersion) : null,
        detail: 'Saving firmware archive...',
        percent: 75,
      };
      this.#emitTelemetry();
      await this.#nextPaint();
      if (this.#isBootCancelled(gen)) return;

      const archive = await this.#vault.saveFirmware(file.name, file, fwInfo);
      if (this.#isBootCancelled(gen)) return;

      this.#firmware = archive;
      this.#upsertModule({
        fileName: fwLabel,
        format: 'FW',
        buildIdHex: fwInfo.displayVersion ?? 'local-vault',
        sizeBytes: archive.size,
        status: 'ready',
        compileMs: null,
        detail: `Saved ${(archive.size / (1024 * 1024)).toFixed(1)} MiB firmware archive.`,
      });
      this.#appendLog(
        'SYS',
        'info',
        `Saved ${fwLabel} (${(archive.size / (1024 * 1024)).toFixed(1)} MiB).`,
      );
    } catch (err) {
      if (!this.#isBootCancelled(gen)) {
        this.#errorMessage = this.#formatError(err);
        this.#appendLog('SYS', 'error', `Failed to load firmware: ${this.#errorMessage}`);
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
    const cleanedName = file.name.replace(/\.(nso|nsp|xci)$/i, '');
    this.#errorMessage = null;
    this.#loadingMessage = `Loading ${cleanedName}...`;
    this.#bootProgress = {
      active: true,
      immersive: false,
      title: cleanedName,
      subtitle: null,
      iconUrl: null,
      phase: 'reading',
      detail: `Reading file (${(file.size / (1024 * 1024)).toFixed(1)} MiB)...`,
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
        await this.#bootSlot(
          'game',
          {
            kind: 'nso',
            name: file.name,
            nsoBytes: new Uint8Array(arrayBuf),
          },
          gen,
          startedAtMs,
          { keepExistingSlots: false },
        );
        return;
      }

      const pfs0Header = await readPfs0HeaderFromBlob(file);
      if (this.#isBootCancelled(gen)) return;

      if (pfs0Header) {
        if (!this.#prodKeysText) {
          this.#errorMessage = 'Add prod.keys before booting an NSP or XCI package.';
          this.#appendLog('SYS', 'warn', this.#errorMessage);
          return;
        }
        const inspected = await this.#titleLibrary.inspectSingleNspFile(file);
        if (this.#isBootCancelled(gen)) return;
        const display = this.#resolveGameBootDisplay(
          file,
          null,
          inspected.baseTitleId,
          inspected.nameHint,
          inspected.version,
        );
        this.#bootProgress = {
          ...this.#bootProgress,
          title: display.title,
          subtitle: display.subtitle,
          iconUrl: display.iconUrl,
          detail: `Preparing ${display.title} (${(file.size / (1024 * 1024)).toFixed(1)} MiB)...`,
        };
        this.#emitTelemetry();
        const isXci = file.name.toLowerCase().endsWith('.xci');
        this.#stagedNspPair = { baseFile: file, updateFile: null };
        void this.#withScanExtractor((extractor) =>
          this.#titleLibrary.registerSingleLoadedNsp(file, null, extractor),
        ).then((rec) => {
          if (rec && !this.#isBootCancelled(gen) && this.#bootProgress.active) {
            this.#bootProgress = {
              ...this.#bootProgress,
              title: rec.name,
              subtitle: formatGameSubtitle(rec.displayVersion, rec.author, false),
              iconUrl: rec.iconBase64 ? `data:image/jpeg;base64,${rec.iconBase64}` : this.#bootProgress.iconUrl,
            };
          }
          const gameSlot = this.#slots.get('game');
          if (rec && gameSlot) {
            gameSlot.name = rec.name;
          }
          this.#emitTelemetry();
        });
        this.#upsertModule({
          fileName: display.title,
          format: 'NSP',
          buildIdHex: isXci ? 'Base XCI' : 'Base NSP',
          sizeBytes: file.size,
          status: 'loading',
          compileMs: null,
          detail: 'Opening game...',
        });
        await this.#bootSlot(
          'game',
          {
            kind: 'nsp',
            name: display.title,
            baseNsp: file,
            updateNsp: null,
          },
          gen,
          startedAtMs,
          { keepExistingSlots: false },
        );
        return;
      }

      this.#errorMessage = `${file.name} is not an NSP, XCI, or NSO file.`;
      this.#appendLog('SYS', 'error', this.#errorMessage);
    } catch (err) {
      if (!this.#isBootCancelled(gen)) {
        this.#errorMessage = this.#formatError(err);
        this.#appendLog('SYS', 'error', `Failed to load ${file.name}: ${this.#errorMessage}`);
        if (!this.#getForegroundSlot()) {
          this.#cleanupAfterCrash({ preserveError: true, preserveFatal: true });
        } else {
          this.#terminateWorkerPool();
        }
      }
    } finally {
      if (!this.#isBootCancelled(gen)) {
        this.#bootProgress = createIdleBootProgress();
        this.#loadingMessage = null;
        this.#emitTelemetry();
      }
    }
  }

  async #loadNspFiles(
    nspFiles: readonly File[],
    options?: {
      keepHomeMenuAlive?: boolean;
      preselectedAccountUid?: string | null;
      fromQlaunchPreselected?: boolean;
    },
  ): Promise<void> {
    if (!this.#prodKeysText) {
      this.#errorMessage = 'Add prod.keys before booting an NSP or XCI package.';
      this.#appendLog('SYS', 'warn', this.#errorMessage);
      this.#emitTelemetry();
      return;
    }

    const inspected = await Promise.all(
      nspFiles.map(async (file) => ({
        file,
        info: await this.#titleLibrary.inspectSingleNspFile(file),
      })),
    );
    const bases = inspected.filter((item) => !item.info.isUpdate && !item.info.isDlc);
    const updates = inspected.filter((item) => item.info.isUpdate);
    const dlcs = inspected.filter((item) => item.info.isDlc);

    let baseFile: File | null = bases[0]?.file ?? null;
    let updateFile: File | null = null;

    if (baseFile) {
      const baseTid = bases[0]!.info.baseTitleId;
      const matchingUpdate = updates.find(
        (u) => !baseTid || !u.info.baseTitleId || u.info.baseTitleId === baseTid,
      );
      if (matchingUpdate) {
        updateFile = matchingUpdate.file;
      } else if (bases.length >= 2) {
        // Fallback when user selects two NSPs whose filenames lacked [UPD] tags
        const sorted = [...bases].sort((a, b) => b.file.size - a.file.size);
        baseFile = sorted[0]!.file;
        updateFile = sorted[1]!.file;
      }
    } else if (updates.length > 0) {
      const upd = updates[0]!;
      const updBaseTid = upd.info.baseTitleId;
      // 1. Check if a matching base NSP was previously staged in this session
      if (this.#stagedNspPair?.baseFile) {
        const stagedInfo = await this.#titleLibrary.inspectSingleNspFile(this.#stagedNspPair.baseFile);
        if (!updBaseTid || !stagedInfo.baseTitleId || stagedInfo.baseTitleId === updBaseTid) {
          baseFile = this.#stagedNspPair.baseFile;
          updateFile = upd.file;
        }
      }
      // 2. Otherwise check if the mounted Game Folder contains the matching base game
      if (!baseFile && updBaseTid) {
        baseFile = await this.#titleLibrary.readOriginalFile(updBaseTid);
        if (baseFile) updateFile = upd.file;
      }
      if (!baseFile) {
        this.#errorMessage = `"${upd.file.name}" is an update and needs its game. Put both files in your Game Folder, or open them together.`;
        this.#appendLog('SYS', 'error', this.#errorMessage);
        this.#emitTelemetry();
        return;
      }
    } else if (dlcs.length > 0) {
      const dlc = dlcs[0]!;
      const tidSuffix = dlc.info.baseTitleId ? ` for title ${dlc.info.baseTitleId}` : '';
      this.#errorMessage = `Cannot boot DLC (add-on content) NSP "${dlc.file.name}"${tidSuffix}. Select a standalone base game NSP.`;
      this.#appendLog('SYS', 'error', this.#errorMessage);
      this.#emitTelemetry();
      return;
    }

    if (!baseFile) {
      return;
    }

    const baseInspected =
      inspected.find((item) => item.file === baseFile)?.info ??
      (await this.#titleLibrary.inspectSingleNspFile(baseFile));
    const updateInspected = updateFile
      ? (inspected.find((item) => item.file === updateFile)?.info ??
        (await this.#titleLibrary.inspectSingleNspFile(updateFile)))
      : null;

    if (updateFile && baseInspected.isCombined) {
      this.#errorMessage = `"${baseFile.name}" already contains an update. To add a different one, open the original game file with it.`;
      this.#appendLog('SYS', 'error', this.#errorMessage);
      this.#emitTelemetry();
      return;
    }

    const gen = ++this.#bootGeneration;
    const startedAtMs = performance.now();
    const display = this.#resolveGameBootDisplay(
      baseFile,
      updateFile,
      baseInspected.baseTitleId,
      baseInspected.nameHint,
      updateInspected?.version || baseInspected.version,
    );
    const keepHomeAlive = Boolean(options?.keepHomeMenuAlive && this.#slots.has('qlaunch'));
    const immersive =
      keepHomeAlive && this.#runMode === 'guest' && this.#getForegroundSlot() !== null;
    const totalMiB = ((baseFile.size + (updateFile?.size ?? 0)) / (1024 * 1024)).toFixed(1);
    this.#errorMessage = null;
    this.#loadingMessage = `Booting ${display.title}...`;
    this.#bootProgress = {
      active: true,
      immersive,
      title: display.title,
      subtitle: display.subtitle,
      iconUrl: display.iconUrl,
      phase: 'reading',
      detail: updateFile
        ? `Preparing ${display.title} + Update (${totalMiB} MiB)...`
        : `Preparing ${display.title} (${totalMiB} MiB)...`,
      percent: 6,
      startedAtMs,
      modules: [],
    };
    this.#emitTelemetry();
    await this.#nextPaint();
    if (this.#isBootCancelled(gen)) return;

    try {
      const baseLabel = baseFile.name.toLowerCase().endsWith('.xci') ? 'Base XCI' : 'Base NSP';
      this.#upsertModule({
        fileName: display.title,
        format: 'NSP',
        buildIdHex: updateFile ? 'Base + Update' : baseLabel,
        sizeBytes: baseFile.size + (updateFile?.size ?? 0),
        status: 'loading',
        compileMs: null,
        detail: updateFile ? 'Opening game and update...' : 'Opening game...',
      });

      this.#stagedNspPair = { baseFile, updateFile };
      void this.#withScanExtractor((extractor) =>
        this.#titleLibrary.registerSingleLoadedNsp(baseFile!, updateFile, extractor),
      ).then((rec) => {
        if (rec && !this.#isBootCancelled(gen) && this.#bootProgress.active) {
          this.#bootProgress = {
            ...this.#bootProgress,
            title: rec.name,
            subtitle: formatGameSubtitle(rec.displayVersion, rec.author, Boolean(updateFile)),
            iconUrl: rec.iconBase64 ? `data:image/jpeg;base64,${rec.iconBase64}` : this.#bootProgress.iconUrl,
          };
        }
        const gameSlot = this.#slots.get('game');
        if (rec && gameSlot) {
          gameSlot.name = rec.name;
          if (rec.displayVersion) {
            gameSlot.displayVersion = rec.displayVersion;
          }
          if (!gameSlot.titleIdHex && rec.titleId) {
            gameSlot.titleIdHex = normalizeTitleId(rec.titleId) ?? '';
          }
          if (!gameSlot.stopRequested && !gameSlot.exited) {
            this.#registerGameMetadataOnEmulator(gameSlot.emu, rec);
          }
        }
        this.#emitTelemetry();
      });

      await this.#bootSlot(
        'game',
        {
          kind: 'nsp',
          name: display.title,
          baseNsp: baseFile,
          updateNsp: updateFile,
          preselectedAccountUid: options?.preselectedAccountUid ?? null,
          fromQlaunchPreselected: Boolean(options?.fromQlaunchPreselected),
        },
        gen,
        startedAtMs,
        { keepExistingSlots: keepHomeAlive },
      );
    } catch (err) {
      this.#hideOverlayBootLogo(true);
      if (!this.#isBootCancelled(gen)) {
        this.#errorMessage = this.#formatError(err);
        this.#appendLog('SYS', 'error', `Failed to boot ${display.title}: ${this.#errorMessage}`);
        this.#upsertModule({
          fileName: display.title,
          format: 'NSP',
          buildIdHex: updateFile ? 'Base + Update' : 'Base NSP',
          sizeBytes: baseFile.size + (updateFile?.size ?? 0),
          status: 'error',
          compileMs: null,
          detail: this.#errorMessage,
        });
        if (!this.#getForegroundSlot()) {
          this.#cleanupAfterCrash({
            preserveError: true,
            preserveFatal: true,
            preserveModules: true,
          });
        } else {
          this.#terminateWorkerPool();
        }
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

  #scheduleTimeout(fn: () => void, ms: number): number {
    const id = window.setTimeout(() => {
      this.#pendingTimers.delete(id);
      fn();
    }, ms);
    this.#pendingTimers.add(id);
    return id;
  }

  #clearPendingTimers(): void {
    for (const id of this.#pendingTimers) {
      window.clearTimeout(id);
    }
    this.#pendingTimers.clear();
  }

  #closeMacrotaskChannel(): void {
    this.#macrotaskQueue = [];
    if (this.#macrotaskChannel) {
      this.#macrotaskChannel.port1.onmessage = null;
      this.#macrotaskChannel.port1.close();
      this.#macrotaskChannel.port2.close();
      this.#macrotaskChannel = null;
    }
  }

  #disposeEmulatorModule(emu: WasmNxEmulatorModule | null | undefined): void {
    if (!emu) return;
    emu._ptView = undefined;
    try {
      emu._wasmnx_emu_destroy();
    } catch {
      // Ignore teardown faults on aborted runtimes.
    }
    try {
      emu.PThread?.terminateRuntime?.();
    } catch {
      // Ignore PThread teardown faults if runtime already exited.
    }
  }

  #ensureMacrotaskChannel(): MessageChannel {
    if (!this.#macrotaskChannel) {
      const channel = new MessageChannel();
      channel.port1.onmessage = () => {
        const batch = this.#macrotaskQueue;
        this.#macrotaskQueue = [];
        const now = performance.now();
        for (const slot of this.#slots.values()) {
          slot.sliceStartMs = now;
        }
        for (const task of batch) {
          task();
        }
      };
      this.#macrotaskChannel = channel;
    }
    return this.#macrotaskChannel;
  }

  #scheduleMacrotask(fn: () => void): void {
    if (typeof MessageChannel !== 'undefined') {
      const channel = this.#ensureMacrotaskChannel();
      this.#macrotaskQueue.push(fn);
      if (this.#macrotaskQueue.length === 1) {
        channel.port2.postMessage(null);
      }
    } else {
      setTimeout(() => {
        const now = performance.now();
        for (const slot of this.#slots.values()) {
          slot.sliceStartMs = now;
        }
        fn();
      }, 0);
    }
  }

  #yieldToBrowser(slot?: GuestProcessSlot): Promise<void> {
    if (slot?.stopRequested) {
      return Promise.resolve();
    }
    const now = performance.now();
    // Avoid Chromium's 4 ms clamped setTimeout(0) delay on cooperative fiber yields;
    // yield via MessageChannel macrotask (~0.05 ms) and reserve setTimeout(0) for periodic browser paints.
    if (slot && now - slot.lastPaintYieldMs < 24) {
      return new Promise((resolve) => {
        let settled = false;
        const done = (): void => {
          if (settled) return;
          settled = true;
          const idx = slot.yieldWaiters.indexOf(done);
          if (idx >= 0) slot.yieldWaiters.splice(idx, 1);
          slot.sliceStartMs = performance.now();
          resolve();
        };
        slot.yieldWaiters.push(done);
        this.#scheduleMacrotask(done);
      });
    }
    return new Promise((resolve) => {
      let settled = false;
      let timerId = 0;
      const done = (): void => {
        if (settled) return;
        settled = true;
        if (timerId !== 0) {
          clearTimeout(timerId);
          timerId = 0;
        }
        if (slot) {
          const idx = slot.yieldWaiters.indexOf(done);
          if (idx >= 0) slot.yieldWaiters.splice(idx, 1);
          const t = performance.now();
          slot.sliceStartMs = t;
          slot.lastPaintYieldMs = t;
        }
        resolve();
      };
      if (slot) {
        slot.yieldWaiters.push(done);
      }
      timerId = setTimeout(done, 0) as unknown as number;
    });
  }

  #shouldYieldSlice(slot: GuestProcessSlot): boolean {
    slot.sliceCheckCounter += 1;
    if ((slot.sliceCheckCounter & 31) !== 0) {
      return false;
    }
    return performance.now() - slot.sliceStartMs >= 8;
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

    for (const mod of mods) {
      const weight = Math.max(1, mod.sizeBytes);
      totalWeight += weight;
      doneWeight += weight * COMPILE_STAGE_WEIGHTS[mod.stage];
      if (mod.stage === 'cached' || mod.stage === 'ready') {
        completedCount += 1;
      }
    }

    const percent = 20 + Math.round((62 * doneWeight) / Math.max(1, totalWeight));
    this.#bootProgress = {
      ...this.#bootProgress,
      phase: 'compiling',
      percent: Math.min(82, Math.max(20, percent)),
      detail: `${completedCount} of ${mods.length} parts ready`,
    };
  }

  #ensureWorkerPool(poolSize: number): Worker[] {
    while (this.#workerPool.length < poolSize) {
      this.#workerPool.push(createRecompilerWorker());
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
    shardIndex = 0,
    shardCount = 1,
    keepInStorage = false,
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
          shardIndex,
          shardCount,
          keepInStorage,
        },
        [copy],
      );
    });
  }

  #readBlobSlice(
    slot: GuestProcessSlot,
    blobId: number,
    offset: bigint,
    size: number,
  ): Promise<Uint8Array> {
    const blob = slot.activeBlobs[blobId] ?? null;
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
    const existing = slot.inFlightBlobReads.get(key);
    if (existing) {
      return existing;
    }
    const promise = blob
      .slice(start, end)
      .arrayBuffer()
      .then((buf) => new Uint8Array(buf))
      .finally(() => {
        if (slot.inFlightBlobReads.get(key) === promise) {
          slot.inFlightBlobReads.delete(key);
        }
      });
    slot.inFlightBlobReads.set(key, promise);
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
      const reason = this.#emuLastError(emu, 'blob feed failed');
      throw new Error(`wasmnx_emu_blob_feed_chunk failed: ${reason}`);
    }
  }

  async #fulfillPendingBlobRead(slot: GuestProcessSlot): Promise<number> {
    const emu = slot.emu;
    const blobId = emu._wasmnx_emu_blob_pending_id!();
    const offset = emu._wasmnx_emu_blob_pending_offset!();
    const size = emu._wasmnx_emu_blob_pending_size!();
    const chunk = await this.#readBlobSlice(slot, blobId, offset, size);
    if (this.#slots.get(slot.id) !== slot || slot.stopRequested) {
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

  async #drainPendingBlobSvc(slot: GuestProcessSlot, ctxBig: bigint): Promise<void> {
    const emu = slot.emu;
    const BLOCK_SIZE = 1024 * 1024;
    const SEQ_READAHEAD_BLOCKS = 4;
    const isPending = (): boolean =>
      typeof emu._wasmnx_emu_blob_pending_ctx === 'function'
        ? emu._wasmnx_emu_blob_pending_ctx(ctxBig) !== 0
        : (emu._wasmnx_emu_blob_pending?.() ?? 0) !== 0;
    const readPending = (): { blobId: number; offset: bigint; size: number } => ({
      blobId:
        typeof emu._wasmnx_emu_blob_pending_id_ctx === 'function'
          ? emu._wasmnx_emu_blob_pending_id_ctx(ctxBig)
          : emu._wasmnx_emu_blob_pending_id!(),
      offset:
        typeof emu._wasmnx_emu_blob_pending_offset_ctx === 'function'
          ? emu._wasmnx_emu_blob_pending_offset_ctx(ctxBig)
          : emu._wasmnx_emu_blob_pending_offset!(),
      size:
        typeof emu._wasmnx_emu_blob_pending_size_ctx === 'function'
          ? emu._wasmnx_emu_blob_pending_size_ctx(ctxBig)
          : emu._wasmnx_emu_blob_pending_size!(),
    });

    if (!isPending()) {
      // Another core may have already populated the cache for this block; just retry the pending SVC.
      emu._wasmnx_emu_retry_pending_svc?.(ctxBig);
      if (!isPending()) {
        slot.sliceStartMs = performance.now();
        return;
      }
    }

    let { blobId, offset, size } = readPending();

    while (!slot.stopRequested && this.#slots.get(slot.id) === slot) {
      const blob = slot.activeBlobs[blobId] ?? null;
      const isSequential =
        blob !== null &&
        slot.lastBlobReadId === blobId &&
        offset >= slot.lastBlobReadEnd &&
        offset <= slot.lastBlobReadEnd + BigInt(BLOCK_SIZE);
      const readSize =
        isSequential && size === BLOCK_SIZE && blob
          ? Math.min(BLOCK_SIZE * SEQ_READAHEAD_BLOCKS, Math.max(size, blob.size - Number(offset)))
          : size;

      let chunk: Uint8Array;
      try {
        chunk = await this.#readBlobSlice(slot, blobId, offset, readSize);
      } catch (err) {
        this.#appendLog('SVC', 'error', `Streamed RomFS read failed: ${this.#formatError(err)}`);
        break;
      }
      if (slot.stopRequested || this.#slots.get(slot.id) !== slot) {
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

      // Feed all 1 MiB blocks from the super-chunk so subsequent sequential reads hit cache immediately.
      for (let rel = 0; rel < chunk.byteLength; rel += BLOCK_SIZE) {
        const blkLen = Math.min(BLOCK_SIZE, chunk.byteLength - rel);
        this.#feedBlobChunk(
          emu,
          blobId,
          offset + BigInt(rel),
          chunk.subarray(rel, rel + blkLen),
        );
      }
      slot.lastBlobReadId = blobId;
      slot.lastBlobReadEnd = offset + BigInt(chunk.byteLength);

      const retried = emu._wasmnx_emu_retry_pending_svc!(ctxBig);
      if (retried === 0 || !isPending()) {
        break;
      }
      ({ blobId, offset, size } = readPending());
    }
    slot.sliceStartMs = performance.now();
  }

  async #drainUnloadedDynamicModules(slot: GuestProcessSlot): Promise<void> {
    const emu = slot.emu;
    if (typeof emu._wasmnx_emu_pop_unloaded_dynamic_module !== 'function') return;
    while (true) {
      const baseVa = emu._wasmnx_emu_pop_unloaded_dynamic_module();
      if (baseVa === 0n) break;
      const entry = slot.dynamicModules.get(baseVa);
      if (entry) {
        if (slot.multicore) {
          await slot.multicore.unloadDynamicNro(
            `0x${baseVa.toString(16)}`,
            entry.slotStart,
            entry.slotCount,
          );
        } else if (slot.dispatchTable) {
          const end = Math.min(slot.dispatchTable.length, entry.slotStart + entry.slotCount);
          for (let s = entry.slotStart; s < end; s += 1) {
            slot.dispatchTable.set(s, null);
          }
        }
        slot.dynamicModules.delete(baseVa);
        this.#appendLog(
          'AOT',
          'info',
          `Unloaded dynamic NRO at 0x${baseVa.toString(16)} (${entry.slotCount} dispatch slots cleared).`,
        );
      }
    }
  }

  #compilePendingDynamicModules(slot: GuestProcessSlot): Promise<void> {
    slot.dynamicCompileChain = slot.dynamicCompileChain
      .then(() => this.#compilePendingDynamicModulesInner(slot))
      .catch((err) => {
        this.#appendLog('AOT', 'error', `Dynamic NRO compilation failed: ${this.#formatError(err)}`);
      });
    return slot.dynamicCompileChain;
  }

  async #compilePendingDynamicModulesInner(slot: GuestProcessSlot): Promise<void> {
    const emu = slot.emu;
    if (
      typeof emu._wasmnx_emu_pending_dynamic_module_count !== 'function' ||
      typeof emu._wasmnx_emu_pop_pending_dynamic_module !== 'function' ||
      typeof emu._wasmnx_emu_dynamic_module_meta_json !== 'function' ||
      typeof emu._wasmnx_emu_dynamic_module_raw_ptr !== 'function' ||
      typeof emu._wasmnx_emu_dynamic_module_raw_size !== 'function' ||
      (!slot.multicore && (!slot.dispatchTable || !slot.envImports))
    ) {
      return;
    }

    while (
      !slot.stopRequested &&
      this.#slots.get(slot.id) === slot &&
      emu._wasmnx_emu_pending_dynamic_module_count() > 0
    ) {
      if (emu._wasmnx_emu_pop_pending_dynamic_module() !== 1) break;
      const metaPtr = Number(emu._wasmnx_emu_dynamic_module_meta_json());
      const rawPtr = Number(emu._wasmnx_emu_dynamic_module_raw_ptr());
      const rawSz = emu._wasmnx_emu_dynamic_module_raw_size();
      if (metaPtr === 0 || rawPtr === 0 || rawSz <= 0) continue;

      const metaObj = JSON.parse(emu.UTF8ToString(metaPtr)) as {
        base_va: number;
        total_size: number;
        text_offset: number;
        text_size: number;
        aligned_header: boolean;
        module_id_hex: string;
      };
      const baseVa = BigInt(metaObj.base_va);
      const baseVaHex = `0x${baseVa.toString(16)}`;
      const shortId = (metaObj.module_id_hex || '').slice(0, 12) || baseVaHex;
      const modLabel = `nro-${shortId}`;
      const rawCopy = new Uint8Array(emu.wasmMemory.buffer, rawPtr, rawSz).slice().buffer;

      const tStart = performance.now();
      const textBytes = metaObj.text_size || rawSz;
      const initialShardCount =
        textBytes > 16 * 1024 * 1024
          ? Math.min(12, Math.max(2, Math.ceil(textBytes / (14 * 1024 * 1024))))
          : 1;

      interface DynTask {
        name: string;
        shardIndex: number;
        shardCount: number;
      }
      const tasks: DynTask[] = [];
      for (let s = 0; s < initialShardCount; s += 1) {
        tasks.push({
          name: initialShardCount > 1 ? `${modLabel} [${s + 1}/${initialShardCount}]` : modLabel,
          shardIndex: s,
          shardCount: initialShardCount,
        });
      }

      const hwThreads = hostThreadCount();
      const lowEnd = this.#settingsStore.getSnapshot().resolved.lowEndMode;
      const maxWorkers = lowEnd || rawSz > 20 * 1024 * 1024 ? Math.min(2, hwThreads) : Math.min(4, hwThreads);
      const poolSize = Math.min(Math.max(1, tasks.length), Math.max(1, maxWorkers));
      const workers = Array.from({ length: poolSize }, createRecompilerWorker);

      interface CompiledDynShard {
        wasmBytes: ArrayBuffer;
        meta: GuestModuleMeta;
        cacheHit: boolean;
      }
      const compiledShards: CompiledDynShard[] = [];
      let nextIdx = 0;
      let firstErr: Error | null = null;

      try {
        const runLoop = async (worker: Worker): Promise<void> => {
          while (!firstErr && !slot.stopRequested && this.#slots.get(slot.id) === slot) {
            const idx = nextIdx;
            if (idx >= tasks.length) return;
            nextIdx += 1;
            const task = tasks[idx]!;
            const res = await this.#runTaskOnWorker(
              worker,
              task.name,
              rawCopy,
              baseVaHex,
              () => {},
              task.shardIndex,
              task.shardCount,
            );
            if (res.cancelled || slot.stopRequested) return;
            const resp = res.response;
            if (
              resp &&
              !resp.ok &&
              resp.oversizedShardsNeeded &&
              resp.oversizedShardsNeeded > task.shardCount &&
              task.shardCount === 1
            ) {
              const splitCount = Math.min(16, resp.oversizedShardsNeeded);
              for (let s = 0; s < splitCount; s += 1) {
                tasks.push({
                  name: `${modLabel} [${s + 1}/${splitCount}]`,
                  shardIndex: s,
                  shardCount: splitCount,
                });
              }
              continue;
            }
            if (!resp || !resp.ok || !resp.wasmBytes || !resp.metadataJson) {
              firstErr = new Error(resp?.error ?? `Dynamic NRO compile failed for ${task.name}`);
              return;
            }
            compiledShards.push({
              wasmBytes: resp.wasmBytes,
              meta: JSON.parse(resp.metadataJson) as GuestModuleMeta,
              cacheHit: resp.cacheHit,
            });
          }
        };
        await Promise.all(workers.map((w) => runLoop(w)));
      } finally {
        for (const w of workers) w.terminate();
      }

      if (firstErr) throw firstErr;
      if (slot.stopRequested || this.#slots.get(slot.id) !== slot) return;

      let totalFuncs = 0;
      for (const sh of compiledShards) {
        totalFuncs += sh.meta.functions.length;
      }

      const slotStart = slot.nextDispatchSlot;
      let registered = 0;
      let instances: WebAssembly.Instance[] = [];

      if (slot.multicore) {
        const compiledWasmModules: WebAssembly.Module[] = [];
        const manifest: CoreDispatchManifestEntry[][] = [];
        const pcRegistrations: Array<{ vaddr: bigint; tableSlot: number }> = [];
        for (let i = 0; i < compiledShards.length; i += 1) {
          const sh = compiledShards[i]!;
          const mod = await WebAssembly.compile(sh.wasmBytes);
          sh.wasmBytes = new ArrayBuffer(0);
          compiledWasmModules.push(mod);
          const entries: CoreDispatchManifestEntry[] = [];
          for (const fn of sh.meta.functions) {
            const tableSlot = slot.nextDispatchSlot;
            entries.push({ slot: tableSlot, exportName: fn.dispatch_export });
            pcRegistrations.push({ vaddr: BigInt(fn.vaddr), tableSlot });
            slot.nextDispatchSlot += 1;
            registered += 1;
          }
          manifest.push(entries);
        }
        if (slot.stopRequested || this.#slots.get(slot.id) !== slot || !slot.multicore) return;
        // Install on every Core Worker BEFORE registering PCs in C++ so no core can
        // resolve a new PC before its local dispatchTable holds the function!
        await slot.multicore.installDynamicNro(
          baseVaHex,
          compiledWasmModules,
          manifest,
          slot.nextDispatchSlot,
        );
        if (slot.stopRequested || this.#slots.get(slot.id) !== slot) return;
        for (const reg of pcRegistrations) {
          emu._wasmnx_emu_register_dispatch(reg.vaddr, reg.tableSlot);
        }
      } else {
        instances = await Promise.all(
          compiledShards.map((sh) =>
            WebAssembly.instantiate(sh.wasmBytes, { env: slot.envImports! }).then((r) => r.instance),
          ),
        );
        if (slot.stopRequested || this.#slots.get(slot.id) !== slot) return;

        if (slot.nextDispatchSlot + totalFuncs > slot.dispatchTable!.length) {
          const needed = slot.nextDispatchSlot + totalFuncs - slot.dispatchTable!.length + 256;
          slot.dispatchTable!.grow(needed);
        }

        for (let i = 0; i < compiledShards.length; i += 1) {
          const sh = compiledShards[i]!;
          const inst = instances[i]!;
          for (const fn of sh.meta.functions) {
            const mvFn = inst.exports[fn.dispatch_export];
            if (typeof mvFn === 'function') {
              slot.dispatchTable!.set(slot.nextDispatchSlot, mvFn);
              emu._wasmnx_emu_register_dispatch(BigInt(fn.vaddr), slot.nextDispatchSlot);
              slot.nextDispatchSlot += 1;
              registered += 1;
            }
          }
        }
      }

      slot.dynamicModules.set(baseVa, {
        baseVa,
        endVa: baseVa + BigInt(metaObj.total_size),
        slotStart,
        slotCount: registered,
        instances,
      });

      const allCached = compiledShards.length > 0 && compiledShards.every((s) => s.cacheHit);
      const elapsedMs = Math.round(performance.now() - tStart);
      this.#appendLog(
        'AOT',
        'info',
        `Loaded dynamic NRO ${modLabel} at ${baseVaHex}: ${allCached ? 'cache hit' : 'recompiled'} (${registered} funcs, ${compiledShards.length} shard${compiledShards.length === 1 ? '' : 's'}) in ${elapsedMs} ms.`,
      );
    }
    slot.sliceStartMs = performance.now();
  }

  async #importSaveDataForSlot(slot: GuestProcessSlot): Promise<void> {
    if (slot.isOverlay) return;
    const pid = slot.emu._wasmnx_emu_program_id?.() ?? slot.programId;
    slot.programId = pid;
    const saveKeyBig = slot.isApplication ? pid & ~0xfffn : pid;
    slot.titleIdHex =
      saveKeyBig !== 0n ? saveKeyBig.toString(16).toUpperCase().padStart(16, '0') : '';
    if (slot.id === 'game' && slot.titleIdHex) {
      const name = this.#titleLibrary.getTitle(slot.titleIdHex)?.name ?? slot.name;
      gameOverrides.setRunning({ titleId: slot.titleIdHex, name });
    }
    slot.accountUid = slot.isApplication ? this.#resolveSaveAccountUid(slot.accountUid) : null;
    slot.saveStorageKey = slot.titleIdHex
      ? makeSaveStorageKey(slot.titleIdHex, slot.accountUid)
      : '';
    if (!slot.saveStorageKey || typeof slot.emu._wasmnx_emu_import_savedata !== 'function') {
      return;
    }
    try {
      const accounts = this.#settingsStore.getSnapshot().resolved.accounts;
      const isPrimaryProfile = Boolean(
        slot.accountUid &&
          (slot.accountUid === DEFAULT_ACCOUNT_UID_HEX || accounts[0]?.uid === slot.accountUid),
      );
      const archive = await this.#saveStore.load(slot.saveStorageKey, undefined, {
        fallbackToLegacy: isPrimaryProfile,
      });
      if (!archive || archive.byteLength < 16 || slot.stopRequested) {
        return;
      }
      const ptr = this.#allocBytes(slot.emu, archive);
      let ok = 0;
      try {
        ok = slot.emu._wasmnx_emu_import_savedata(BigInt(ptr), archive.byteLength);
      } finally {
        slot.emu._free(ptr);
      }
      if (ok === 1) {
        const info = inspectSaveArchive(archive);
        this.#appendLog(
          'SYS',
          'info',
          `Loaded saved data for ${slot.name} (${info.fileCount} file${info.fileCount === 1 ? '' : 's'}, ${(
            info.totalBytes / 1024
          ).toFixed(1)} KiB).`,
        );
      }
    } catch (err) {
      this.#appendLog('SYS', 'warn', `SaveData load skipped for ${slot.name}: ${this.#formatError(err)}`);
    }
  }

  /** Hands the emulator and the GPU what this title's earlier runs compiled. */
  async #openShaderCache(slot: GuestProcessSlot): Promise<void> {
    const titleId = slot.programId.toString(16).toUpperCase().padStart(16, '0');
    const { emu } = slot;
    const version = emu.UTF8ToString(Number(emu._wasmnx_emu_shader_cache_version()));
    try {
      const recordedParts: Uint8Array[] = [];
      await Promise.all([
        this.#shaderCacheStore.read(titleId, 'wgsl', version, (part) => {
          if (slot.stopRequested) return;
          const ptr = this.#allocBytes(emu, part);
          emu._wasmnx_emu_load_shader_cache(BigInt(ptr), part.byteLength);
          emu._free(ptr);
        }),
        this.#shaderCacheStore.read(titleId, 'pipelines', version, (part) => recordedParts.push(part)),
      ]);
      if (slot.stopRequested) return;
      const recorded = recordedParts.length > 0 ? concatBytes(recordedParts) : null;

      let pipelines: PipelineCache | null = null;
      if (this.#gpu?.attachPipelineCache) {
        pipelines = new PipelineCache();
        if (recorded) pipelines.load(new TextDecoder().decode(recorded));
        const known = pipelines.size;
        const startedAt = performance.now();
        void this.#gpu.attachPipelineCache(slot.id, pipelines).then((compiled) => {
          if (known === 0 || slot.stopRequested) return;
          const seconds = ((performance.now() - startedAt) / 1000).toFixed(1);
          this.#appendLog(
            'GPU',
            'info',
            `Prepared ${compiled} of ${known} pipelines from earlier runs of ${slot.name} in ${seconds} s.`,
          );
        });
      }
      let dump: ShaderDumpWriter | null = null;
      if (import.meta.env?.DEV) {
        dump = new ShaderDumpWriter(slot.name, 'shaders');
        dump.write('maxwell.bin', new Uint8Array(), false);
        dump.write('pipelines.txt', recorded ?? new Uint8Array(), false);
        emu._wasmnx_emu_enable_shader_dump();
      }
      slot.shaderCache = {
        dump,
        titleId,
        version,
        pipelines,
        flushTimer: window.setInterval(() => this.#flushShaderCache(slot), SHADER_CACHE_FLUSH_MS),
      };
    } catch (err) {
      this.#appendLog('GPU', 'warn', `Shader cache skipped for ${slot.name}: ${this.#formatError(err)}`);
    }
  }

  #flushShaderCache(slot: GuestProcessSlot): void {
    const cache = slot.shaderCache;
    if (!cache) return;
    const { emu } = slot;
    const write = (kind: ShaderCacheKind, parts: Uint8Array[]): void => {
      this.#shaderCacheStore.append(cache.titleId, kind, cache.version, parts).catch((err: unknown) => {
        this.#appendLog('GPU', 'warn', `Could not store shaders of ${slot.name}: ${this.#formatError(err)}`);
      });
    };
    const parts: Uint8Array[] = [];
    for (let size; (size = emu._wasmnx_emu_take_shader_cache()) > 0; ) {
      const ptr = Number(emu._wasmnx_emu_shader_cache_ptr());
      parts.push(new Uint8Array(emu.wasmMemory.buffer, ptr, size).slice());
    }
    if (parts.length > 0) write('wgsl', parts);
    const recorded = cache.pipelines?.takePending();
    if (recorded) {
      const bytes = new TextEncoder().encode(recorded);
      write('pipelines', [bytes]);
      cache.dump?.write('pipelines.txt', bytes, true);
    }
    if (!cache.dump) return;
    const dumped = emu._wasmnx_emu_take_shader_dump();
    if (dumped > 0) {
      const ptr = Number(emu._wasmnx_emu_shader_dump_ptr());
      cache.dump.write('maxwell.bin', new Uint8Array(emu.wasmMemory.buffer, ptr, dumped).slice(), true);
    }
  }

  #scheduleSaveFlush(slot: GuestProcessSlot): void {
    if (!slot.saveStorageKey || slot.isOverlay) return;
    slot.saveDirtyPending = true;
    if (slot.saveFlushTimer !== 0) {
      return;
    }
    slot.saveFlushTimer = window.setTimeout(() => {
      slot.saveFlushTimer = 0;
      void this.#flushSlotSaveNow(slot);
    }, 250);
  }

  async #flushSlotSaveNow(slot: GuestProcessSlot): Promise<void> {
    if (slot.saveFlushTimer !== 0) {
      window.clearTimeout(slot.saveFlushTimer);
      slot.saveFlushTimer = 0;
    }
    if (!slot.saveStorageKey || slot.isOverlay || slot.saveInFlight) {
      return;
    }
    if (
      typeof slot.emu._wasmnx_emu_export_savedata_size !== 'function' ||
      typeof slot.emu._wasmnx_emu_export_savedata_ptr !== 'function'
    ) {
      return;
    }
    slot.saveDirtyPending = false;
    slot.saveInFlight = true;
    try {
      const sz = slot.emu._wasmnx_emu_export_savedata_size();
      if (sz < 16) return;
      const ptr = Number(slot.emu._wasmnx_emu_export_savedata_ptr());
      if (ptr === 0) return;
      const bytes = new Uint8Array(slot.emu.wasmMemory.buffer, ptr, sz).slice();
      const info = inspectSaveArchive(bytes);
      const alreadyStored = this.#saveSummaries.some((s) => s.storageKey === slot.saveStorageKey);
      if (info.fileCount === 0 && !alreadyStored) {
        return;
      }
      await this.#saveStore.save(slot.saveStorageKey, bytes);
      this.#saveSummaries = await this.#saveStore.listSummaries();
      this.#emitTelemetry();
    } catch (err) {
      this.#appendLog('SYS', 'warn', `SaveData flush failed for ${slot.name}: ${this.#formatError(err)}`);
    } finally {
      slot.saveInFlight = false;
      if (slot.saveDirtyPending && !slot.stopRequested) {
        this.#scheduleSaveFlush(slot);
      }
    }
  }

  #flushAllSavesNow(): void {
    for (const slot of this.#slots.values()) {
      const dirty = slot.saveDirtyPending || slot.emu._wasmnx_emu_savedata_dirty?.() === 1;
      if (dirty) {
        void this.#flushSlotSaveNow(slot);
      }
    }
  }

  #formatAppletBuffersSummary(
    buffers: readonly Uint8Array[],
    programId: bigint,
    kind: 'InData' | 'OutData',
  ): string {
    if (buffers.length === 0) return `0 ${kind} buffers`;
    const parts: string[] = [];
    for (let i = 0; i < buffers.length; i += 1) {
      const b = buffers[i]!;
      let detail = `[${i}]=${b.byteLength}B`;
      if (kind === 'InData' && i === 0 && b.byteLength >= 24) {
        const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
        const ver = dv.getUint32(0, true);
        const sz = dv.getUint32(4, true);
        const libVer = dv.getUint32(8, true);
        const theme = dv.getUint32(12, true);
        detail += `(CommonArgs v=${ver} sz=0x${sz.toString(16)} libVer=0x${libVer.toString(16)} theme=${theme})`;
      } else if (
        kind === 'InData' &&
        i === 1 &&
        programId === 0x0100000000001007n &&
        b.byteLength >= 4
      ) {
        const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
        const mode = dv.getUint32(0, true);
        detail += `(UiMode=${mode})`;
      }
      const hexLen = Math.min(b.byteLength, 32);
      if (hexLen > 0) {
        let hex = '';
        for (let j = 0; j < hexLen; j += 1) {
          hex += b[j]!.toString(16).padStart(2, '0');
        }
        detail += ` hex=${hex}${b.byteLength > hexLen ? '...' : ''}`;
      }
      parts.push(detail);
    }
    return `${buffers.length} ${kind}: ${parts.join(', ')}`;
  }

  #syncGpuAstcRecompression(): void {
    if (!this.#gpu) return;
    const mode = this.#settingsStore.getSnapshot().resolved.astcRecompression;
    this.#gpu.setAstcRecompression(mode, (targetFmt, rgba, width, height) =>
      this.#encodeRgba8ToBcn(targetFmt, rgba, width, height),
    );
    this.#gpu.setReducedTextures?.(this.#shouldSaveMemory());
    this.#gpu.setBcTranscoder?.((storage, data, rowBytes, blocksX, blocksY, swizzle) =>
      this.#transcodeBc(storage, data, rowBytes, blocksX, blocksY, swizzle),
    );
  }

  #textureCodecSlot(): GuestProcessSlot | null {
    if (this.#bcnEncodeSlot && !this.#bcnEncodeSlot.stopRequested) return this.#bcnEncodeSlot;
    return (
      this.#getForegroundSlot() ?? Array.from(this.#slots.values()).find((s) => !s.stopRequested) ?? null
    );
  }

  #reserveTextureScratch(slot: GuestProcessSlot, inBytes: number, outBytes: number): boolean {
    const emu = slot.emu;
    if (slot.bcnInCap < inBytes) {
      if (slot.bcnInPtr !== 0) emu._free(slot.bcnInPtr);
      const nextCap = Math.max(inBytes, 256 * 1024);
      slot.bcnInPtr = emu._malloc(nextCap);
      slot.bcnInCap = slot.bcnInPtr !== 0 ? nextCap : 0;
    }
    if (slot.bcnOutCap < outBytes) {
      if (slot.bcnOutPtr !== 0) emu._free(slot.bcnOutPtr);
      const nextCap = Math.max(outBytes, 64 * 1024);
      slot.bcnOutPtr = emu._malloc(nextCap);
      slot.bcnOutCap = slot.bcnOutPtr !== 0 ? nextCap : 0;
    }
    return (inBytes === 0 || slot.bcnInPtr !== 0) && slot.bcnOutPtr !== 0;
  }

  /** The result is only valid until the next conversion. */
  #transcodeBc(
    storage: Parameters<BcTranscodeFn>[0],
    data: Uint8Array,
    rowBytes: number,
    blocksX: number,
    blocksY: number,
    swizzle: number,
  ): Uint8Array | null {
    // Most textures are still in the memory of their program and don't have to be copied first
    const owner = Array.from(this.#slots.values()).find((s) => s.emu.wasmMemory.buffer === data.buffer);
    const slot = owner ?? this.#textureCodecSlot();
    if (!slot) return null;
    if (data.byteLength < rowBytes * blocksY) return null;
    const emu = slot.emu;
    const blockBytes = storage.kind === 'astc' ? 16 : 16 * storage.channels;
    const outBytes = blocksX * blocksY * blockBytes;
    if (!this.#reserveTextureScratch(slot, owner ? 0 : data.byteLength, outBytes)) return null;
    let src = data.byteOffset;
    if (!owner) {
      src = slot.bcnInPtr;
      new Uint8Array(emu.wasmMemory.buffer, src, data.byteLength).set(data);
    }
    const out = BigInt(slot.bcnOutPtr);
    const written =
      storage.kind === 'astc'
        ? emu._wasmnx_bc_to_astc(storage.format, swizzle, BigInt(src), rowBytes, blocksX, blocksY, out, outBytes)
        : emu._wasmnx_bc_unpack(
            storage.channels,
            storage.signed ? 1 : 0,
            BigInt(src),
            rowBytes,
            blocksX,
            blocksY,
            out,
            outBytes,
          );
    return written === outBytes ? new Uint8Array(emu.wasmMemory.buffer, slot.bcnOutPtr, outBytes) : null;
  }

  #encodeRgba8ToBcn(
    mode: 'bc3' | 'bc7',
    rgba: Uint8Array,
    width: number,
    height: number,
  ): Uint8Array | null {
    const slot = this.#textureCodecSlot();
    if (!slot) return null;
    const encodeFn = slot.emu._wasmnx_bcn_encode_rgba8;
    if (typeof encodeFn !== 'function') return null;

    const blocksX = (width + 3) >> 2;
    const blocksY = (height + 3) >> 2;
    const outBytes = blocksX * blocksY * 16;
    if (outBytes <= 0 || rgba.byteLength < width * height * 4) return null;

    const emu = slot.emu;
    if (!this.#reserveTextureScratch(slot, rgba.byteLength, outBytes)) return null;

    new Uint8Array(emu.wasmMemory.buffer, slot.bcnInPtr, rgba.byteLength).set(rgba);
    const written = encodeFn(
      mode === 'bc7' ? 2 : 1,
      BigInt(slot.bcnInPtr),
      width,
      height,
      BigInt(slot.bcnOutPtr),
      outBytes,
    );
    if (written !== outBytes) {
      return null;
    }
    return new Uint8Array(emu.wasmMemory.buffer, slot.bcnOutPtr, written).slice();
  }

  async #captureOutgoingSlot(
    slot: GuestProcessSlot | null,
    isLibraryAppletCaller: boolean,
  ): Promise<void> {
    if (!slot || slot.stopRequested || slot.exited || !this.#gpu || !this.#gpu.isReady) {
      return;
    }
    const rgba = await this.#gpu.capturePresentedFrameRgba(slot.id, 1280, 720);
    if (!rgba || rgba.byteLength === 0) {
      return;
    }
    this.#captureLastForeground = rgba;
    if (slot.isApplication) {
      this.#captureLastApplication = rgba;
    }
    if (isLibraryAppletCaller) {
      this.#captureCallerApplet = rgba;
    }
  }

  /** Drops the picture of an application that is gone, so no later transition fades from it. */
  #forgetApplicationCapture(): void {
    const image = this.#captureLastApplication;
    if (!image) return;
    this.#captureLastApplication = null;
    if (this.#captureCallerApplet === image) this.#captureCallerApplet = null;
    const push = (): void => {
      for (const slot of this.#slots.values()) this.#pushCaptureImagesToSlot(slot);
    };
    const foreground = this.#getForegroundSlot();
    if (this.#captureLastForeground !== image || !foreground || foreground.isApplication) {
      push();
      return;
    }
    this.#captureLastForeground = null;
    void this.#captureOutgoingSlot(foreground, false).then(push);
  }

  #pushCaptureImagesToSlot(slot: GuestProcessSlot): void {
    const fn = slot.emu._wasmnx_emu_set_capture_image;
    if (typeof fn !== 'function' || slot.stopRequested) {
      return;
    }
    const pairs: Array<[number, Uint8Array | null]> = [
      [0, this.#captureLastForeground],
      [1, this.#captureLastApplication],
      [2, this.#captureCallerApplet],
    ];
    for (const [kind, data] of pairs) {
      if (!data || data.byteLength === 0) {
        fn(kind, 0n, 0);
        continue;
      }
      const ptr = this.#allocBytes(slot.emu, data);
      if (ptr === 0) continue;
      try {
        fn(kind, BigInt(ptr), data.byteLength);
      } finally {
        slot.emu._free(ptr);
      }
    }
  }

  #suspendSlot(slot: GuestProcessSlot, sendBackgroundMessage = false): void {
    if (slot.stopRequested) return;
    slot.suspended = true;
    slot.interactiveWakeUntilMs = 0;
    slot.multicore?.setPaused(true);
    if (sendBackgroundMessage) {
      slot.emu._wasmnx_emu_push_applet_message?.(2);  // ChangeIntoBackground
      if (slot.isApplication) {
        slot.emu._wasmnx_emu_push_applet_message?.(15);  // FocusStateChanged
      }
    }
  }

  #resumeSlot(slot: GuestProcessSlot, messages: readonly number[] = []): void {
    if (slot.stopRequested || slot.exited) return;
    slot.suspended = false;
    slot.interactiveWakeUntilMs = 0;
    for (const m of messages) {
      slot.emu._wasmnx_emu_push_applet_message?.(m);
    }
    slot.multicore?.setPaused(this.#paused);
    this.#scheduleSlotPump(slot);
  }

  #isSlotRunnable(slot: GuestProcessSlot | null): boolean {
    if (!slot || slot.stopRequested || slot.exited) return false;
    return !slot.suspended || performance.now() < slot.interactiveWakeUntilMs;
  }

  #bridgeInteractiveAppletChannels(appletSlot: GuestProcessSlot): void {
    if ((appletSlot.id !== 'applet' && appletSlot.id !== 'subapplet') || !appletSlot.callerSlotId) {
      return;
    }
    const caller = this.#slots.get(appletSlot.callerSlotId);
    if (!caller || caller.stopRequested || caller.exited) {
      return;
    }

    // 1. Child applet -> Caller: InteractiveOutData (e.g. swkbd TextCheckCallback payload)
    const appEmu = appletSlot.emu;
    const callerEmu = caller.emu;
    if (
      typeof appEmu._wasmnx_emu_pop_applet_interactive_out_data_size === 'function' &&
      typeof appEmu._wasmnx_emu_pop_applet_interactive_out_data_ptr === 'function' &&
      typeof callerEmu._wasmnx_emu_push_caller_interactive_out_data === 'function'
    ) {
      for (let i = 0; i < 8; i += 1) {
        const sz = appEmu._wasmnx_emu_pop_applet_interactive_out_data_size();
        if (sz <= 0) break;
        const ptr = Number(appEmu._wasmnx_emu_pop_applet_interactive_out_data_ptr());
        if (ptr === 0) break;
        const copy = new Uint8Array(appEmu.wasmMemory.buffer, ptr, sz).slice();
        const dstPtr = this.#allocBytes(callerEmu, copy);
        try {
          callerEmu._wasmnx_emu_push_caller_interactive_out_data(BigInt(dstPtr), copy.byteLength);
        } finally {
          callerEmu._free(dstPtr);
        }
        // Wake caller in background so its TextCheckCallback thread runs and replies
        caller.interactiveWakeUntilMs = performance.now() + 3000;
        this.#scheduleSlotPump(caller);
      }
    }

    // 2. Caller -> Child applet: InteractiveInData (e.g. TextCheckCallback OK/Error reply)
    if (
      typeof callerEmu._wasmnx_emu_pop_caller_interactive_in_data_size === 'function' &&
      typeof callerEmu._wasmnx_emu_pop_caller_interactive_in_data_ptr === 'function' &&
      typeof appEmu._wasmnx_emu_push_applet_interactive_in_data === 'function'
    ) {
      for (let i = 0; i < 8; i += 1) {
        const sz = callerEmu._wasmnx_emu_pop_caller_interactive_in_data_size();
        if (sz <= 0) break;
        const ptr = Number(callerEmu._wasmnx_emu_pop_caller_interactive_in_data_ptr());
        if (ptr === 0) break;
        const copy = new Uint8Array(callerEmu.wasmMemory.buffer, ptr, sz).slice();
        const dstPtr = this.#allocBytes(appEmu, copy);
        try {
          appEmu._wasmnx_emu_push_applet_interactive_in_data(BigInt(dstPtr), copy.byteLength);
        } finally {
          appEmu._free(dstPtr);
        }
        this.#scheduleSlotPump(appletSlot);
      }
    }
  }

  #getSlotRootId(slot: GuestProcessSlot | null): 'game' | 'qlaunch' | null {
    let cur: GuestProcessSlot | null = slot;
    for (let depth = 0; depth < 5 && cur; depth += 1) {
      if (cur.id === 'game' || cur.id === 'qlaunch') {
        return cur.id;
      }
      if (!cur.callerSlotId) {
        return null;
      }
      cur = this.#slots.get(cur.callerSlotId) ?? null;
    }
    return null;
  }

  #getApplicationSubtreeLeaf(): GuestProcessSlot | null {
    const sub = this.#slots.get('subapplet');
    if (sub && !sub.stopRequested && !sub.exited && this.#getSlotRootId(sub) === 'game') {
      return sub;
    }
    const app = this.#slots.get('applet');
    if (app && !app.stopRequested && !app.exited && this.#getSlotRootId(app) === 'game') {
      return app;
    }
    const game = this.#slots.get('game');
    if (game && !game.stopRequested && !game.exited) {
      return game;
    }
    return null;
  }

  #suspendApplicationSubtree(): void {
    for (const id of ['subapplet', 'applet', 'game'] as const) {
      const s = this.#slots.get(id);
      if (!s || s.stopRequested || s.exited) continue;
      if (id !== 'game' && this.#getSlotRootId(s) !== 'game') continue;
      s.emu._wasmnx_emu_set_focus_state?.(s.isApplication ? 3 : 2);
      const suspendMask = s.emu._wasmnx_emu_focus_suspend_mask?.() ?? 2;
      if (!s.isApplication || (suspendMask & 2) !== 0) {
        this.#suspendSlot(s, true);
      } else {
        s.emu._wasmnx_emu_push_applet_message?.(15);
      }
    }
  }

  #switchForegroundSlot(targetId: ProcessSlotId, fromAmEvent = false): void {
    const target = this.#slots.get(targetId);
    if (!target || target.stopRequested || target.exited) return;
    const prev = this.#getForegroundSlot();
    if (prev && prev.id !== targetId) {
      void this.#captureOutgoingSlot(prev, false).then(() => {
        if (this.#slots.get(targetId) === target && !target.stopRequested) {
          this.#pushCaptureImagesToSlot(target);
        }
      });
      if (targetId === 'qlaunch' && this.#getSlotRootId(prev) === 'game') {
        this.#suspendApplicationSubtree();
      } else {
        prev.emu._wasmnx_emu_set_focus_state?.(prev.isApplication ? 3 : 2);
        const prevSuspendMask = prev.emu._wasmnx_emu_focus_suspend_mask?.() ?? 2;
        if (!prev.isApplication || (prevSuspendMask & 2) !== 0) {
          this.#suspendSlot(prev, true);
        } else {
          prev.emu._wasmnx_emu_push_applet_message?.(15);
        }
      }
    }

    const isLibApplet = targetId === 'applet' || targetId === 'subapplet';
    const isPartialMode =
      isLibApplet && (target.libraryAppletMode === 1 || target.libraryAppletMode === 3);
    const caller = target.callerSlotId ? (this.#slots.get(target.callerSlotId) ?? null) : null;
    let restorePartialUnderlay = false;
    if (
      isLibApplet &&
      caller &&
      caller.isApplication &&
      !caller.stopRequested &&
      !caller.exited
    ) {
      const callerSuspendMask = caller.emu._wasmnx_emu_focus_suspend_mask?.() ?? 2;
      const shouldSuspendCaller =
        target.suspendCallerOutOfFocus || (callerSuspendMask & 1) !== 0;
      caller.emu._wasmnx_emu_set_focus_state?.(2);
      if (!shouldSuspendCaller) {
        this.#resumeSlot(caller, caller.suspended ? [1, 15] : [15]);
        restorePartialUnderlay = isPartialMode;
      }
    }

    this.#foregroundSlotId = targetId;
    if (restorePartialUnderlay && caller) {
      this.#partialAppletSlotId = targetId;
      this.#gpu?.setForegroundSlot(caller.id);
      this.#gpu?.setPartialSlot(targetId, true);
    } else {
      this.#partialAppletSlotId = null;
      this.#gpu?.setPartialSlot(null, false);
      this.#gpu?.setForegroundSlot(targetId);
    }
    this.#gpu?.compositeNow();
    target.emu._wasmnx_emu_set_focus_state?.(1);
    this.#pushCaptureImagesToSlot(target);
    // When triggered by AM (IHomeMenuFunctions::RequestToGetForeground / LockForeground),
    // AM has already queued ChangeIntoForeground (1) + RequestToDisplay (51) on qlaunch.
    if (targetId !== 'qlaunch') {
      this.#resumeSlot(target, target.suspended ? [1, 15] : [15]);
    } else {
      this.#resumeSlot(target, fromAmEvent ? [] : [1]);
    }
    this.#emitTelemetry();
  }

  #finalizeSlotDisposal(slot: GuestProcessSlot): void {
    if (slot.emuDisposed) return;
    slot.emuDisposed = true;
    if (slot.disposeFallbackTimer !== 0) {
      window.clearTimeout(slot.disposeFallbackTimer);
      slot.disposeFallbackTimer = 0;
    }
    if (slot.dispatchTable) {
      for (let i = 0; i < slot.dispatchTable.length; i += 1) {
        if (slot.dispatchTable.get(i) !== null) {
          slot.dispatchTable.set(i, null);
        }
      }
      slot.dispatchTable = null;
    }
    slot.envImports = null;
    slot.runFn = null;
    slot.dynamicModules.clear();
    slot.startedThreads.clear();
    slot.dynamicCompileChain = Promise.resolve();
    slot.rpcChain = Promise.resolve();
    slot.emu._ptView = undefined;
    this.#disposeEmulatorModule(slot.emu);
  }

  #destroySlot(slotId: ProcessSlotId): void {
    const slot = this.#slots.get(slotId);
    if (!slot) return;
    if (
      typeof slot.emu._wasmnx_emu_settings_dirty === 'function' &&
      typeof slot.emu._wasmnx_emu_get_settings_json === 'function' &&
      slot.emu._wasmnx_emu_settings_dirty() === 1
    ) {
      try {
        const jsonPtr = Number(slot.emu._wasmnx_emu_get_settings_json());
        if (jsonPtr !== 0) {
          const rawJson = slot.emu.UTF8ToString(jsonPtr);
          if (this.#settingsStore.applyFromGuestJson(rawJson)) {
            this.#pushSettingsToAllSlots(slot.id);
          }
        }
      } catch {
        // Ignore teardown faults when draining dirty settings.
      }
    }
    if (slot.saveDirtyPending || slot.emu._wasmnx_emu_savedata_dirty?.() === 1) {
      void this.#flushSlotSaveNow(slot);
    }
    if (slot.saveFlushTimer !== 0) {
      window.clearTimeout(slot.saveFlushTimer);
      slot.saveFlushTimer = 0;
    }
    if (slot.shaderCache) {
      window.clearInterval(slot.shaderCache.flushTimer);
      this.#flushShaderCache(slot);
      slot.shaderCache = null;
    }
    slot.stopRequested = true;
    this.#wakeReplayWaiters(slot);
    slot.activeBlobs = [];
    slot.inFlightBlobReads.clear();
    slot.bcnInPtr = 0;
    slot.bcnInCap = 0;
    slot.bcnOutPtr = 0;
    slot.bcnOutCap = 0;
    if (this.#bcnEncodeSlot === slot) {
      this.#bcnEncodeSlot = null;
    }
    if (this.#partialAppletSlotId === slotId) {
      this.#partialAppletSlotId = null;
      this.#gpu?.setPartialSlot(null, false);
    }
    this.#wakeAllParked(slot, 1);
    slot.videoBridge.dispose();
    this.#slots.delete(slotId);
    if (slotId === 'game') gameOverrides.setRunning(null);
    this.#gpu?.resetSlot(slotId);
    if (slotId === 'overlay') {
      this.#overlayOpen = false;
      this.#overlayComposited = false;
      this.#clearOverlayLogoState();
      this.#gpu?.setOverlaySlot(null, false);
    }
    if (this.#foregroundSlotId === slotId) {
      this.#foregroundSlotId = null;
    }
    if (slot.isApplication) this.#forgetApplicationCapture();
    const mc = slot.multicore;
    slot.multicore = null;
    slot.gameCode?.stop();
    slot.gameCode = null;
    if (mc) {
      mc.stop(() => this.#finalizeSlotDisposal(slot));
    } else if (slot.activeJspiTasks <= 0) {
      this.#finalizeSlotDisposal(slot);
    } else if (slot.disposeFallbackTimer === 0) {
      // Wait for woken JSPI guest fibers to observe HALT_REASON=1 and unwind before
      // clearing dispatchTable / freeing WASM memory, preventing RuntimeError: null function.
      slot.disposeFallbackTimer = window.setTimeout(() => {
        slot.disposeFallbackTimer = 0;
        this.#finalizeSlotDisposal(slot);
      }, 200);
    }
  }

  /** Hands a finished applet's output to the accessor its caller is waiting on. */
  #completeAppletOn(emu: WasmNxEmulatorModule, result: number, outData: Uint8Array[]): void {
    emu._wasmnx_emu_clear_pending_completion_out_data?.();
    for (const buf of outData) {
      if (buf.byteLength === 0) continue;
      const ptr = this.#allocBytes(emu, buf);
      try {
        emu._wasmnx_emu_push_completion_out_data?.(BigInt(ptr), buf.byteLength);
      } finally {
        emu._free(ptr);
      }
    }
    emu._wasmnx_emu_complete_library_applet?.(result >>> 0);
  }

  #restoreWoundApplet(emu: WasmNxEmulatorModule, unwind: AppletUnwind): void {
    const ptr = this.#allocBytes(emu, unwind.state);
    try {
      if (emu._wasmnx_emu_restore_wound_state(BigInt(ptr), unwind.state.byteLength) !== 1) {
        throw new Error('The saved applet state could not be restored.');
      }
    } finally {
      emu._free(ptr);
    }
    this.#completeAppletOn(emu, unwind.result, unwind.outData);
  }

  /** Starts `caller` again if it closed itself to run the applet that just finished. */
  #relaunchWoundCaller(caller: GuestProcessSlot, result: number, outData: Uint8Array[]): boolean {
    const state = caller.woundState;
    if (!state) return false;
    caller.woundState = null;
    this.#partialAppletSlotId = null;
    this.#gpu?.setPartialSlot(null, false);
    this.#foregroundSlotId = caller.id;
    this.#appendLog('SYS', 'info', `Relaunching ${caller.name} with its saved state.`);
    void this.bootFirmwareApplet(caller.programId, caller.name, {
      callerSlotId: caller.callerSlotId,
      callerAppletId: caller.callerAppletId,
      callerProgramId: caller.callerProgramId,
      libraryAppletMode: caller.libraryAppletMode,
      suspendCallerOutOfFocus: caller.suspendCallerOutOfFocus,
      keepExistingSlots: true,
      unwind: { state, result, outData },
    });
    return true;
  }

  #resumeCallerAfterAppletAbort(callerSlotId: ProcessSlotId): void {
    const caller = this.#slots.get(callerSlotId);
    if (!caller || caller.stopRequested || caller.exited) return;
    if (this.#relaunchWoundCaller(caller, 0, [])) return;
    this.#completeAppletOn(caller.emu, 0, []);
    this.#partialAppletSlotId = null;
    this.#gpu?.setPartialSlot(null, false);
    this.#foregroundSlotId = caller.id;
    this.#gpu?.setForegroundSlot(caller.id);
    this.#gpu?.compositeNow();
    caller.emu._wasmnx_emu_set_focus_state?.(1);
    this.#resumeSlot(caller, caller.isApplication && !caller.suspended ? [15] : [1, 15]);
    this.#emitTelemetry();
  }

  #completeLibraryAppletExit(appletSlot: GuestProcessSlot, result = 0): void {
    if (appletSlot.exited) return;
    // The caller fades from the applet's last frame.
    const captured = this.#captureOutgoingSlot(appletSlot, false);
    appletSlot.exited = true;
    void captured.then(() => {
      if (this.#slots.get(appletSlot.id) === appletSlot) this.#finishLibraryApplet(appletSlot, result);
    });
  }

  #finishLibraryApplet(appletSlot: GuestProcessSlot, result: number): void {

    const outBuffers: Uint8Array[] = [];
    if (
      typeof appletSlot.emu._wasmnx_emu_pop_applet_out_data_size === 'function' &&
      typeof appletSlot.emu._wasmnx_emu_pop_applet_out_data_ptr === 'function'
    ) {
      for (let i = 0; i < 16; i += 1) {
        const sz = appletSlot.emu._wasmnx_emu_pop_applet_out_data_size();
        if (sz <= 0) break;
        const ptr = Number(appletSlot.emu._wasmnx_emu_pop_applet_out_data_ptr());
        if (ptr !== 0) {
          outBuffers.push(new Uint8Array(appletSlot.emu.wasmMemory.buffer, ptr, sz).slice());
        }
      }
    }

    if (
      typeof appletSlot.emu._wasmnx_emu_settings_dirty === 'function' &&
      typeof appletSlot.emu._wasmnx_emu_get_settings_json === 'function' &&
      appletSlot.emu._wasmnx_emu_settings_dirty() === 1
    ) {
      const jsonPtr = Number(appletSlot.emu._wasmnx_emu_get_settings_json());
      if (jsonPtr !== 0) {
        const rawJson = appletSlot.emu.UTF8ToString(jsonPtr);
        if (this.#settingsStore.applyFromGuestJson(rawJson)) {
          this.#pushSettingsToAllSlots(appletSlot.id);
        }
      }
    }

    // If playerSelect returned a chosen account UID (UiReturnArg: u64 result + u8[16] uid), persist it
    if (appletSlot.programId === 0x0100000000001007n && outBuffers.length > 0 && outBuffers[0]!.byteLength >= 24) {
      const buf = outBuffers[0]!;
      const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
      const uiRes = dv.getBigUint64(0, true);
      if (uiRes === 0n) {
        const uidSlice = buf.subarray(8, 24);
        const nonZero = uidSlice.some((b) => b !== 0);
        if (nonZero) {
          const uidHex = bytesToUidHex(uidSlice);
          if (this.#settingsStore.setActiveAccount(uidHex)) {
            this.#pushSettingsToAllSlots();
            this.#appendLog('SYS', 'info', `Player Select chose profile ${uidHex}.`);
          }
        }
      }
    }

    const callerSlotId = appletSlot.callerSlotId;
    const appletName = appletSlot.name;
    const wasStarter = appletSlot.programId === STARTER_PROGRAM_ID;
    this.#destroySlot(appletSlot.id);
    this.#pendingAppletSwitch = false;

    if (callerSlotId) {
      const caller = this.#slots.get(callerSlotId);
      if (caller && !caller.stopRequested && !caller.exited) {
        if (wasStarter && caller.id === 'qlaunch') {
          // qlaunch launches starter via IApplicationCreator/IApplicationAccessor, not ILibraryAppletCreator.
          // Sync updated OOBE settings (initialLaunchFlags + accounts), signal application exit, and
          // restore qlaunch to foreground so it transitions cleanly into the live HOME Menu.
          const framesBefore = this.#gpu ? this.#gpu.getStats().frameCount : 0;
          this.#pushSettingsToAllSlots();
          caller.emu._wasmnx_emu_set_application_running?.(0n, 0);
          this.#foregroundSlotId = caller.id;
          this.#gpu?.setForegroundSlot(caller.id);
          this.#gpu?.compositeNow();
          this.#resumeSlot(caller, [20, 1]);
          this.#appendLog(
            'SYS',
            'info',
            `${appletName} finished; transitioned to ${caller.name}.`,
          );
          this.#emitTelemetry();
          // On FW 23.6.0, qlaunch booted in OOBE mode may not re-enter the Home grid in-place
          // after starter exits; if 0 new frames present within 1500ms, cleanly relaunch qlaunch
          // (from hot AOT cache) with the newly persisted initialLaunchFlags + accounts.
          this.#scheduleTimeout(() => {
            if (
              this.#foregroundSlotId !== 'qlaunch' ||
              this.#slots.get('qlaunch') !== caller ||
              caller.stopRequested ||
              caller.exited ||
              this.#bootProgress.active
            ) {
              return;
            }
            const framesNow = this.#gpu ? this.#gpu.getStats().frameCount : framesBefore;
            if (framesNow === framesBefore) {
              this.#appendLog(
                'SYS',
                'info',
                'Home Menu stayed idle after Initial Setup; relaunching Home Menu into normal mode.',
              );
              void this.bootFirmwareApplet(HOME_MENU_PROGRAM_ID, 'Home Menu', {
                keepExistingSlots: true,
              });
            }
          }, 1500);
          return;
        }
        if (this.#relaunchWoundCaller(caller, result, outBuffers)) return;
        this.#pushCaptureImagesToSlot(caller);
        this.#completeAppletOn(caller.emu, result, outBuffers);
        this.#partialAppletSlotId = null;
        this.#gpu?.setPartialSlot(null, false);
        this.#foregroundSlotId = caller.id;
        this.#gpu?.setForegroundSlot(caller.id);
        this.#gpu?.compositeNow();
        caller.emu._wasmnx_emu_set_focus_state?.(1);
        // qlaunch requests ChangeIntoForeground via IHomeMenuFunctions::LockForeground right after
        // ILibraryAppletAccessor::GetResult; Applications expect FocusStateChanged (and
        // ChangeIntoForeground when previously suspended).
        if (caller.id === 'qlaunch') {
          this.#resumeSlot(caller, []);
        } else {
          this.#resumeSlot(caller, caller.suspended ? [1, 15] : [15]);
        }
        this.#appendLog(
          'SYS',
          'info',
          `${appletName} exited (${this.#formatAppletBuffersSummary(outBuffers, appletSlot.programId, 'OutData')}); resumed ${caller.name}.`,
        );
        this.#emitTelemetry();
        return;
      }
    }

    if (this.#slots.has('qlaunch')) {
      this.#switchForegroundSlot('qlaunch');
    } else if (this.#slots.has('game')) {
      this.#switchForegroundSlot('game');
    } else {
      this.#runMode = 'idle';
      this.#emitTelemetry();
    }
  }

  pressHomeShort(): void {
    if (this.#runMode !== 'guest') return;
    if (this.#settingsStore.getSnapshot().resolved.lowEndMode) return;

    if (this.#overlayOpen) {
      const ov = this.#slots.get('overlay');
      if (ov && !ov.stopRequested) {
        ov.emu._wasmnx_emu_push_applet_message?.(20);  // DetectShortPressingHomeButton
        this.#pumpOverlay(ov);
        return;
      }
    }

    if (this.#getHomeButtonBlockState().shortBlocked) {
      this.#sendHomeProhibitedOverlayNotification(false);
      this.#appendLog('HID', 'info', 'HOME short press blocked by running title (ovln tag=2000).');
      return;
    }

    if (this.#foregroundSlotId === 'applet' || this.#foregroundSlotId === 'subapplet') {
      const app = this.#slots.get(this.#foregroundSlotId);
      if (app) {
        const rootId = this.#getSlotRootId(app);
        // Horizon AM two-subtree lifecycle: when a game's child library applet (e.g. swkbd) is in
        // foreground, HOME switches to Home Menu (qlaunch) and preserves the child applet on top
        // of the suspended game instead of cancelling it back into the game.
        if (rootId === 'game' && app.programId !== STARTER_PROGRAM_ID) {
          const ql = this.#slots.get('qlaunch');
          if (ql && !ql.stopRequested && !ql.exited) {
            const prevFgId = this.#foregroundSlotId;
            app.emu._wasmnx_emu_push_applet_message?.(20);
            this.#resumeSlot(ql, [20]);
            this.#scheduleTimeout(() => {
              if (
                this.#foregroundSlotId === prevFgId &&
                this.#slots.get('qlaunch') === ql &&
                !ql.stopRequested &&
                !ql.exited
              ) {
                this.#switchForegroundSlot('qlaunch', false);
              }
            }, 650);
            return;
          }
          if (this.#firmware && this.#prodKeysText) {
            this.#suspendApplicationSubtree();
            void this.bootFirmwareApplet(HOME_MENU_PROGRAM_ID, 'Home Menu', {
              keepExistingSlots: true,
            });
            return;
          }
        }

        app.emu._wasmnx_emu_push_applet_message?.(20);
        this.#scheduleSlotPump(app);
        // For qlaunch-owned or standalone library applets (or starter once OOBE sets
        // initialLaunchFlags bit 0), fall back cleanly to exiting if it does not invoke
        // ISelfController::Exit within 900ms.
        const targetSlotId = app.id;
        this.#scheduleTimeout(() => {
          const live = this.#slots.get(targetSlotId);
          if (live !== app || app.exited) return;
          const isStarterStillIncomplete =
            app.programId === STARTER_PROGRAM_ID &&
            (this.#settingsStore.getSnapshot().resolved.initialLaunchFlags & 1) === 0;
          if (!isStarterStillIncomplete) {
            this.#completeLibraryAppletExit(app, 0);
          }
        }, 900);
        return;
      }
    }

    if (this.#foregroundSlotId === 'game') {
      const ql = this.#slots.get('qlaunch');
      if (ql && !ql.stopRequested && !ql.exited) {
        // Horizon AM protocol: deliver DetectShortPressingHomeButton (20) to qlaunch (and game).
        // qlaunch responds with IHomeMenuFunctions::RequestToGetForeground -> HostWindowEvent 1.
        const game = this.#slots.get('game');
        if (game && !game.stopRequested && !game.exited) {
          game.emu._wasmnx_emu_push_applet_message?.(20);
        }
        this.#resumeSlot(ql, [20]);
        this.#scheduleTimeout(() => {
          if (this.#foregroundSlotId === 'game' && this.#slots.get('qlaunch') === ql && !ql.stopRequested && !ql.exited) {
            this.#switchForegroundSlot('qlaunch', false);
          }
        }, 650);
        return;
      }
      if (this.#firmware && this.#prodKeysText) {
        const game = this.#slots.get('game');
        if (game) {
          this.#suspendSlot(game, true);
        }
        void this.bootFirmwareApplet(HOME_MENU_PROGRAM_ID, 'Home Menu', {
          keepExistingSlots: true,
        });
        return;
      }
    }

    if (this.#foregroundSlotId === 'qlaunch') {
      const ql = this.#slots.get('qlaunch');
      if (ql && !ql.stopRequested && !ql.exited) {
        // Deliver DetectShortPressingHomeButton (20) to qlaunch so it either returns to the Home
        // grid from a submenu OR calls IApplicationAccessor::RequestForApplicationToGetForeground
        // (HostWindowEvent 2) to resume the running application.
        ql.emu._wasmnx_emu_push_applet_message?.(20);
        this.#scheduleSlotPump(ql);
      }
    }
  }

  pressHomeLong(): void {
    if (this.#runMode !== 'guest') return;
    if (this.#settingsStore.getSnapshot().resolved.lowEndMode) return;
    if (!this.#overlayOpen && this.#getHomeButtonBlockState().longBlocked) {
      this.#sendHomeProhibitedOverlayNotification(true);
      this.#appendLog('HID', 'info', 'HOME long press blocked by running title (ovln tag=2001).');
      return;
    }
    const ov = this.#slots.get('overlay');
    if (ov && !ov.stopRequested && !ov.exited) {
      if (this.#overlayOpen) {
        ov.emu._wasmnx_emu_push_applet_message?.(20);  // Close Quick Settings
      } else {
        ov.emu._wasmnx_emu_push_applet_message?.(21);  // DetectLongPressingHomeButton
      }
      this.#pumpOverlay(ov);
      return;
    }
    if (this.#firmware && this.#prodKeysText && !this.#overlayBooting) {
      void this.#bootOverlayResident(true);
    }
  }

  closeRunningGame(): void {
    const game = this.#slots.get('game');
    if (!game) return;
    this.#hideOverlayBootLogo(true);
    const ov = this.#slots.get('overlay');
    if (ov && !ov.stopRequested && !ov.exited) {
      ov.emu._wasmnx_emu_set_logo_assets?.(0n, 0n, 0, 0n, 0);
      ov.emu._wasmnx_emu_set_application_running?.(0n, 0);
    }
    // Terminate any child library applets belonging to the Application subtree first.
    for (const childId of ['subapplet', 'applet'] as const) {
      const child = this.#slots.get(childId);
      if (child && this.#getSlotRootId(child) === 'game') {
        this.#destroySlot(childId);
      }
    }
    this.#destroySlot('game');
    const ql = this.#slots.get('qlaunch');
    if (ql && !ql.stopRequested && !ql.exited) {
      ql.emu._wasmnx_emu_set_application_running?.(0n, 0);
      if (this.#foregroundSlotId !== 'qlaunch') {
        this.#switchForegroundSlot('qlaunch');
      } else {
        this.#scheduleSlotPump(ql);
        this.#emitTelemetry();
      }
    } else if (this.#slots.size === 0 || !this.#foregroundSlotId) {
      this.#runMode = 'idle';
      this.#emitTelemetry();
    }
  }

  async #bootOverlayResident(openAfterBoot = false): Promise<void> {
    if (this.#settingsStore.getSnapshot().resolved.lowEndMode) return;
    if (
      this.#overlayBooting ||
      this.#slots.has('overlay') ||
      !this.#firmware ||
      !this.#prodKeysText ||
      !this.#gpu?.isReady
    ) {
      return;
    }
    this.#overlayBooting = true;
    const bootGen = this.#bootGeneration;
    try {
      await this.#bootSlot(
        'overlay',
        {
          kind: 'applet',
          name: 'Quick Settings',
          programId: OVERLAY_DISP_PROGRAM_ID,
          callerSlotId: null,
        },
        bootGen,
        performance.now(),
        { keepExistingSlots: true, silent: true },
      );
      const ov = this.#slots.get('overlay');
      if (ov && !ov.stopRequested) {
        this.#appendLog('SYS', 'info', 'Resident overlayDisp (Quick Settings) ready.');
        if (openAfterBoot) {
          this.#scheduleTimeout(() => {
            if (this.#slots.get('overlay') === ov && !ov.stopRequested) {
              ov.emu._wasmnx_emu_push_applet_message?.(21);  // DetectLongPressingHomeButton
              this.#pumpOverlay(ov);
            }
          }, 250);
        }
      }
    } catch (err) {
      this.#appendLog('SYS', 'warn', `overlayDisp startup skipped: ${this.#formatError(err)}`);
    } finally {
      this.#overlayBooting = false;
      this.#emitTelemetry();
    }
  }

  async #bootSlot(
    slotId: ProcessSlotId,
    target: BootTarget,
    gen: number,
    startedAtMs: number,
    options?: { keepExistingSlots?: boolean; silent?: boolean },
  ): Promise<void> {
    const silent = Boolean(options?.silent);
    const keepExisting = Boolean(options?.keepExistingSlots);
    this.#handlingFatalGpuError = false;

    if (!keepExisting) {
      this.#fatalError = null;
      this.stopGuestThreads();
    } else {
      // Replace only the target slot (and if booting a new game, close any stale child applet).
      this.#destroySlot(slotId);
      if (slotId === 'game') {
        this.#destroySlot('applet');
      }
    }

    if (!silent) {
      this.#errorMessage = null;
    }
    if (!this.#gpu) {
      throw new Error(
        'Graphics backend is not initialized. Open Compatibility Check to select WebGPU or WebGL2.',
      );
    }
    const deviceOk = await this.#gpu.ensureDeviceReady();
    if (!deviceOk) {
      const backendLabel = this.#gpuBackend === 'webgl2' ? 'WebGL2' : 'WebGPU';
      throw new Error(
        this.#normalizeErrorText(
          this.#gpu.getStats().lastError,
          `${backendLabel} graphics device is not ready.`,
        ),
      );
    }
    if (!silent) {
      try {
        await this.#audio.start();
        this.#audio.setVolume(this.#muted ? 0 : 0.8);
      } catch (err) {
        this.#appendLog('SYS', 'warn', `Audio output initialization deferred: ${this.#formatError(err)}`);
      }
    }
    if (!silent && this.#isBootCancelled(gen)) return;

    const updateProgress = (patch: Partial<BootProgressState>, loadingMsg?: string): void => {
      if (silent) return;
      if (loadingMsg !== undefined) this.#loadingMessage = loadingMsg;
      this.#bootProgress = { ...this.#bootProgress, ...patch };
      this.#emitTelemetry();
    };

    updateProgress(
      {
        active: true,
        title: this.#bootProgress.title || target.name,
        phase: 'decrypting',
        detail: 'Preparing memory...',
        percent: 12,
        startedAtMs,
        modules: [],
      },
      'Starting WasmNX...',
    );
    if (!silent) await this.#nextPaint();
    if (!silent && this.#isBootCancelled(gen)) return;

    const ptMem = new WebAssembly.Memory({
      initial: 1024n,
      maximum: 1024n,
      shared: true,
      address: 'i64',
    } as unknown as WebAssembly.MemoryDescriptor);
    const ptView = new BigUint64Array(ptMem.buffer);

    const emu = await this.#loadEmulatorModule();
    if (!silent && this.#isBootCancelled(gen)) {
      this.#disposeEmulatorModule(emu);
      return;
    }
    emu._ptView = ptView;

    const ramSize = initialGuestRamBytes(slotId, target);
    const serviceProfile = target.kind === 'applet' ? 1 : 0;

    if (!silent) {
      this.#phaseTimingsMs = {};
      this.#lastErrorDetail = null;
      this.#bootStartedAtMs = performance.now();
      this.#firstPresentLogged = false;
    }
    const tCreate = performance.now();
    if (emu._wasmnx_emu_create(ramSize, serviceProfile) !== 1) {
      const reason = this.#emuLastError(emu, 'runtime creation failed');
      this.#disposeEmulatorModule(emu);
      throw new Error(`wasmnx_emu_create failed: ${reason}`);
    }
    if (slotId !== 'game' || this.#settingsStore.getSnapshot().resolved.lowEndMode) {
      emu._wasmnx_emu_reduce_memory_use();
    }
    if (this.#verboseTrace) {
      emu._wasmnx_emu_set_trace(1);
    }
    this.#pushSettingsToEmulator(emu);
    emu._wasmnx_emu_net_set_enabled?.(featureFlags.isEnabled('localPlay') ? 1 : 0);
    this.#pushRoomFriends(emu);

    const hasFirmwareForLle = Boolean(this.#firmware && this.#prodKeysText);
    if (slotId === 'qlaunch' || slotId === 'game' || slotId === 'applet') {
      emu._wasmnx_emu_set_lle_library_applets_available?.(hasFirmwareForLle ? 1 : 0);
    }
    if (!silent) {
      this.#recordPhaseTiming('emu_create', performance.now() - tCreate);
    }

    const slot: GuestProcessSlot = {
      id: slotId,
      name: target.name,
      displayVersion:
        target.kind === 'applet'
          ? this.#vault.getSummary().firmwareDisplayVersion
          : null,
      programId: target.kind === 'applet' ? target.programId : 0n,
      titleIdHex:
        target.kind === 'applet' && target.programId !== 0n
          ? target.programId.toString(16).toUpperCase().padStart(16, '0')
          : '',
      accountUid:
        target.kind === 'nsp' && target.preselectedAccountUid
          ? normalizeAccountUidHex(target.preselectedAccountUid)
          : null,
      saveStorageKey: '',
      nacpStartupUserAccount: 1,
      nacpLogoHandling: 0,
      firstFramePresented: false,
      isApplication: target.kind !== 'applet',
      isOverlay: slotId === 'overlay',
      callerSlotId: target.kind === 'applet' ? (target.callerSlotId ?? null) : null,
      libraryAppletMode: target.kind === 'applet' ? (target.libraryAppletMode ?? 0) : 0,
      suspendCallerOutOfFocus:
        target.kind === 'applet' ? Boolean(target.suspendCallerOutOfFocus) : false,
      callerAppletId: target.kind === 'applet' ? target.callerAppletId : undefined,
      callerProgramId: target.kind === 'applet' ? target.callerProgramId : undefined,
      woundState: null,
      bcnInPtr: 0,
      bcnInCap: 0,
      bcnOutPtr: 0,
      bcnOutCap: 0,
      emu,
      padTarget: {
        memory: emu.wasmMemory,
        ptr: Number(emu._wasmnx_emu_pad_states_ptr()),
        publish: emu._wasmnx_emu_publish_pads,
        assignment: emu._wasmnx_emu_controller_assignment,
        setAssignment: emu._wasmnx_emu_set_controller_assignment,
        motionPtr: Number(emu._wasmnx_emu_motion_state_ptr()),
        publishMotion: emu._wasmnx_emu_publish_motion,
        takeVibration: emu._wasmnx_emu_take_vibration,
      },
      ptMem,
      dispatchTable: null,
      envImports: null,
      multicore: null,
      gameCode: null,
      rpcChain: Promise.resolve(),
      nextDispatchSlot: 1,
      dynamicModules: new Map(),
      dynamicCompileChain: Promise.resolve(),
      runFn: null,
      stopRequested: false,
      suspended: false,
      interactiveWakeUntilMs: 0,
      exited: false,
      lastLogCursor: 0,
      parkedResolvers: new Map(),
      startedThreads: new Set(),
      pumpScheduled: false,
      activeThreadCount: 0,
      activeJspiTasks: 0,
      emuDisposed: false,
      disposeFallbackTimer: 0,
      presents: new PresentPacer(),
      yieldWaiters: [],
      sliceStartMs: performance.now(),
      lastPaintYieldMs: performance.now(),
      sliceCheckCounter: 0,
      lastBlobReadId: -1,
      lastBlobReadEnd: 0n,
      activeBlobs: target.kind === 'nsp' ? [target.baseNsp, target.updateNsp] : [],
      inFlightBlobReads: new Map(),
      lastGuestCrashLine: null,
      pendingLaunchTitleId: 0n,
      saveDirtyPending: false,
      saveFlushTimer: 0,
      shaderCache: null,
      saveInFlight: false,
      overlayVisible: slotId !== 'overlay',
      overlayWatchingHome: false,
      eagerUntilMs: performance.now() + 5000,
      deferredGpuDrains: 0,
      replayWaiters: [],
      videoBridge: new NvdecWebCodecsBridge((level, msg) => {
        this.#appendLog('GPU', level, `[nvdec] ${msg}`);
      }),
    };
    this.#slots.set(slotId, slot);
    emu.onGpuReplayed = () => this.#wakeReplayWaiters(slot);

    try {
      const attachPreloaded = async (): Promise<boolean> => {
        if (
          !this.#preloadedFirmware ||
          typeof emu._wasmnx_emu_attach_preloaded_firmware !== 'function'
        ) {
          return false;
        }
        const pre = this.#preloadedFirmware;
        const svPtr = pre.systemVersionRaw.byteLength > 0 ? this.#allocBytes(emu, pre.systemVersionRaw) : 0;
        const fontPtr = this.#allocBytes(emu, new Uint8Array(await pre.sharedFont.arrayBuffer()));
        const tblPtr = this.#allocBytes(emu, pre.sharedFontTable);
        try {
          emu._wasmnx_emu_attach_preloaded_firmware(
            BigInt(svPtr),
            pre.systemVersionRaw.byteLength,
            BigInt(fontPtr),
            pre.sharedFont.size,
            BigInt(tblPtr),
          );
        } finally {
          if (svPtr !== 0) emu._free(svPtr);
          emu._free(fontPtr);
          emu._free(tblPtr);
        }
        if (typeof emu._wasmnx_emu_attach_preloaded_sysdata === 'function') {
          for (const entry of pre.sysDataRomFs) {
            if (entry.data.size === 0) continue;
            const sdPtr = this.#allocBytes(emu, new Uint8Array(await entry.data.arrayBuffer()));
            try {
              emu._wasmnx_emu_attach_preloaded_sysdata(
                entry.dataId,
                BigInt(sdPtr),
                entry.data.size,
              );
            } finally {
              emu._free(sdPtr);
            }
          }
        }
        return true;
      };

      if (this.#firmware && this.#prodKeysText && !this.#preloadedFirmware) {
        updateProgress({
          phase: 'decrypting',
          detail: 'Loading system fonts...',
          percent: 14,
        });
        if (!silent) await this.#nextPaint();
        await this.#probeAndPersistFirmwareMetadata();
        if ((!silent && this.#isBootCancelled(gen)) || this.#slots.get(slotId) !== slot) return;
      }
      if (target.kind !== 'applet' && (await attachPreloaded())) {
        this.#appendLog('SYS', 'info', 'Attached the system fonts to pl:u.');
      }

      updateProgress({
        phase: 'decrypting',
        detail: describeExtraction(target),
        percent: 16,
      });
      if (!silent) await this.#nextPaint();
      if (!silent && this.#isBootCancelled(gen)) return;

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
          throw new Error(this.#emuLastError(emu, `Failed to load NSO ${target.name}.`));
        }
      } else if (target.kind === 'applet') {
        if (typeof emu._wasmnx_emu_load_firmware_applet !== 'function') {
          throw new Error(
            'This WASM runtime build does not include firmware applet support. Rebuild wasmnx_emulator.',
          );
        }
        if (!this.#firmware || !this.#prodKeysText) {
          throw new Error('Both prod.keys and a Switch Firmware ZIP archive are required.');
        }

        // Load only the applet and the system data it can open, not the whole archive.
        let appletZip: Blob = this.#firmware;
        if (this.#firmwareManifest && (await attachPreloaded())) {
          const manifest = this.#firmwareManifest;
          const pidHex = target.programId.toString(16).padStart(16, '0');
          const wanted = new Set<string>();
          const primaryEntry = manifest.applets[pidHex];
          if (primaryEntry) {
            wanted.add(primaryEntry);
            if (
              pidHex === '010000000000100a' ||
              pidHex === '010000000000100b' ||
              pidHex === '0100000000001010' ||
              pidHex === '0100000000001011'
            ) {
              if (manifest.applets['0100000000001043']) wanted.add(manifest.applets['0100000000001043']);
              if (manifest.applets['0100000000001042']) wanted.add(manifest.applets['0100000000001042']);
            }
            const isWebKitTarget = isWebKitAppletProgramId(target.programId);
            if (isWebKitTarget) {
              if (manifest.browserCoreDll) wanted.add(manifest.browserCoreDll);
              for (const webDataId of ['0100000000000803', '0100000000000804']) {
                const sd = manifest.sysdata[webDataId];
                if (sd?.entry) wanted.add(sd.entry);
              }
            } else if (pidHex === '0100000000001008') {
              // swkbd mounts both /Iwnn/ IME dictionaries (0805 ~17.3 MiB, 0808 ~18.7 MiB).
              for (const dictId of ['0100000000000805', '0100000000000808']) {
                const sd = manifest.sysdata[dictId];
                if (sd?.entry) wanted.add(sd.entry);
              }
            } else {
              // AvatarImage (080a, ~19 MiB) is opened by qlaunch, playerSelect, myPage, starter, miiEdit, overlayDisp.
              const avatarData = manifest.sysdata['010000000000080a'];
              if (avatarData?.entry) wanted.add(avatarData.entry);
            }
            const preloadedIds = new Set([
              '0100000000000802',
              '0100000000000807',
              '0100000000000809',
              '010000000000080e',
              '0100000000000823',
            ]);
            const webKitOnlySysData = new Set([
              '0100000000000803',
              '0100000000000804',
              '010000000000085d',
            ]);
            const maxExtraSysData = 8 * 1024 * 1024;
            for (const [did, info] of Object.entries(manifest.sysdata)) {
              if (preloadedIds.has(did)) continue;
              if (!isWebKitTarget && webKitOnlySysData.has(did)) continue;
              if (did >= '0100000000000810' && did <= '0100000000000816') continue;
              if (info.size > 0 && info.size <= maxExtraSysData) {
                wanted.add(info.entry);
              }
            }
            appletZip = (await extractZipSubset(this.#firmware, wanted)) ?? appletZip;
          }
        }

        const appletZipBytes = new Uint8Array(await appletZip.arrayBuffer());
        if ((!silent && this.#isBootCancelled(gen)) || this.#slots.get(slotId) !== slot) return;
        const fwPtr = this.#allocBytes(emu, appletZipBytes);
        const pkPtr = this.#allocCString(emu, this.#prodKeysText);
        const tLoad = performance.now();
        let ok = 0;
        if (typeof emu._wasmnx_emu_load_firmware_applet_take === 'function') {
          try {
            ok = emu._wasmnx_emu_load_firmware_applet_take(
              target.programId,
              BigInt(fwPtr),
              BigInt(appletZipBytes.byteLength),
              BigInt(pkPtr),
            );
          } finally {
            emu._free(pkPtr);
          }
        } else {
          try {
            ok = emu._wasmnx_emu_load_firmware_applet(
              target.programId,
              BigInt(fwPtr),
              BigInt(appletZipBytes.byteLength),
              BigInt(pkPtr),
            );
          } finally {
            emu._free(fwPtr);
            emu._free(pkPtr);
          }
        }
        if (!silent) this.#recordPhaseTiming('load_applet', performance.now() - tLoad);
        if (ok !== 1) {
          throw new Error(this.#emuLastError(emu, `Failed to load firmware applet ${target.name}.`));
        }
        const fwInfo = this.#captureFirmwareMetadataFromEmu(emu);
        if (!silent && fwInfo.displayTitle && !this.#bootProgress.subtitle) {
          updateProgress({ subtitle: fwInfo.displayTitle });
        }

        if (target.callerAppletId !== undefined && target.callerProgramId !== undefined) {
          emu._wasmnx_emu_set_caller_applet_identity?.(
            target.callerAppletId,
            target.callerProgramId,
          );
        }

        if (
          target.callerInData &&
          target.callerInData.length > 0 &&
          typeof emu._wasmnx_emu_push_applet_in_data === 'function'
        ) {
          emu._wasmnx_emu_clear_applet_in_data?.();
          for (const buf of target.callerInData) {
            if (buf.byteLength === 0) continue;
            const ptr = this.#allocBytes(emu, buf);
            try {
              emu._wasmnx_emu_push_applet_in_data(BigInt(ptr), buf.byteLength);
            } finally {
              emu._free(ptr);
            }
          }
        }

        if (target.unwind) this.#restoreWoundApplet(emu, target.unwind);

        if (slotId === 'qlaunch' || slotId === 'applet') {
          updateProgress({
            phase: 'decrypting',
            detail: 'Updating the game library...',
            percent: 18,
          });
          await this.#registerVgcTitlesOnEmulator(emu);
          if (!silent && this.#isBootCancelled(gen)) return;
        }
        const runningGame = this.#slots.get('game');
        if (runningGame && !runningGame.stopRequested && runningGame.programId !== 0n) {
          emu._wasmnx_emu_set_application_running?.(runningGame.programId, 1);
        }
      } else {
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
            throw new Error(this.#emuLastError(emu, `Failed to start streaming NSP ${target.name}.`));
          }

          let chunksRead = 0;
          let bytesStreamed = 0;
          let lastUiUpdateMs = performance.now();
          while (true) {
            if ((!silent && this.#isBootCancelled(gen)) || this.#slots.get(slotId) !== slot) return;
            const st = emu._wasmnx_emu_step_load_nsp_streamed!();
            if (st === 1) break;
            if (st === 2) {
              const gotBytes = await this.#fulfillPendingBlobRead(slot);
              if ((!silent && this.#isBootCancelled(gen)) || this.#slots.get(slotId) !== slot) return;
              chunksRead += 1;
              bytesStreamed += gotBytes;
              const now = performance.now();
              if (!silent && now - lastUiUpdateMs >= 80) {
                lastUiUpdateMs = now;
                updateProgress({
                  phase: 'decrypting',
                  detail: `Reading game data (${(bytesStreamed / (1024 * 1024)).toFixed(1)} MiB)...`,
                  percent: Math.min(18, 16 + Math.floor(chunksRead / 8)),
                });
              }
              continue;
            }
            throw new Error(this.#emuLastError(emu, `Failed while streaming NSP ${target.name}.`));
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
          if ((!silent && this.#isBootCancelled(gen)) || this.#slots.get(slotId) !== slot) return;
          const updateBytes = target.updateNsp
            ? new Uint8Array(await target.updateNsp.arrayBuffer())
            : new Uint8Array(0);
          if ((!silent && this.#isBootCancelled(gen)) || this.#slots.get(slotId) !== slot) return;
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
            throw new Error(this.#emuLastError(emu, `Failed to load NSP ${target.name}.`));
          }
        }
        if (!silent) this.#recordPhaseTiming('load_nsp', performance.now() - tLoad);
      }

      // Restore persisted SaveData from IndexedDB before guest starts reading saves!
      await this.#importSaveDataForSlot(slot);
      await this.#openShaderCache(slot);
      if ((!silent && this.#isBootCancelled(gen)) || this.#slots.get(slotId) !== slot) return;

      // Apply NACP StartupUserAccount (0x3025) & LogoHandling (0x30F1) flags, and if resident
      // overlayDisp is alive, immediately start the authentic Nintendo Switch boot logo animation
      // while the game's NSOs compile in parallel workers!
      if (slotId === 'game' && target.kind === 'nsp') {
        const libRec = slot.titleIdHex ? this.#titleLibrary.getTitle(slot.titleIdHex) : null;
        if (libRec) {
          this.#registerGameMetadataOnEmulator(emu, libRec);
        }
        const nacpFlags = this.#extractNacpLaunchFlags(slot.titleIdHex);
        slot.nacpStartupUserAccount = nacpFlags.startupUserAccount;
        slot.nacpLogoHandling = nacpFlags.logoHandling;
        emu._wasmnx_emu_set_nacp_launch_flags?.(
          nacpFlags.startupUserAccount,
          nacpFlags.logoHandling,
          target.fromQlaunchPreselected ? 1 : 0,
        );

        const pngSz = emu._wasmnx_emu_loaded_logo_png_size?.() ?? 0;
        const gifSz = emu._wasmnx_emu_loaded_logo_gif_size?.() ?? 0;
        const pngPtr = pngSz > 0 ? Number(emu._wasmnx_emu_loaded_logo_png_ptr?.() ?? 0n) : 0;
        const gifPtr = gifSz > 0 ? Number(emu._wasmnx_emu_loaded_logo_gif_ptr?.() ?? 0n) : 0;
        if (pngPtr !== 0 && pngSz > 0 && gifPtr !== 0 && gifSz > 0) {
          const pngBytes = new Uint8Array(emu.wasmMemory.buffer, pngPtr, pngSz).slice();
          const gifBytes = new Uint8Array(emu.wasmMemory.buffer, gifPtr, gifSz).slice();
          this.#showOverlayBootLogo(slot.programId, pngBytes, gifBytes);
        }
      }

      const modCount = emu._wasmnx_emu_module_count();
      if (!silent) {
        this.#appendLog('SYS', 'info', `Loaded ${modCount} NSO module(s) from ${target.name}.`);
      }

      updateProgress({
        phase: 'decrypting',
        detail: 'Preparing graphics...',
        percent: 19,
      });
      if (!silent) await this.#nextPaint();
      if (!silent && this.#isBootCancelled(gen)) return;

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
        modIndex: number;
        modName: string;
        name: string;
        baseVaHex: string;
        rawSz: number;
        rawCopy: ArrayBuffer;
        shardIndex: number;
        shardCount: number;
      }

      const tasks: RawModTask[] = [];
      const moduleProgress: BootModuleProgress[] = [];
      if (!silent) {
        this.#devCaptureTitle = target.name;
        this.#devCapturedNsos = [];
      }

      // Automatically shard large NSOs (> 16 MiB decompressed .text) across multiple WASM modules
      // so giant AAA executables (e.g. Splatoon 3) never hit V8's 1 GiB single-module instantiate cap
      // and compile/instantiate in parallel with lower peak worker RAM.
      const NSO_SHARD_THRESHOLD_TEXT_BYTES = 16 * 1024 * 1024;
      const NSO_TARGET_TEXT_PER_SHARD_BYTES = 14 * 1024 * 1024;

      for (let i = 0; i < modCount; i += 1) {
        const modName = emu.UTF8ToString(Number(emu._wasmnx_emu_module_name(i)));
        const baseVa = emu._wasmnx_emu_module_base_va(i);
        const baseVaHex = `0x${baseVa.toString(16)}`;
        const rawPtr = Number(emu._wasmnx_emu_module_raw_ptr(i));
        const rawSz = emu._wasmnx_emu_module_raw_size(i);
        const rawCopy = new ArrayBuffer(rawSz);
        new Uint8Array(rawCopy).set(new Uint8Array(emu.wasmMemory.buffer, rawPtr, rawSz));
        if (!silent && this.#devMode) {
          this.#devCapturedNsos.push({
            index: i,
            name: modName,
            baseVa: baseVaHex,
            bytes: new Uint8Array(rawCopy),
          });
        }

        const nsoHdr = parseNsoHeader(new Uint8Array(rawCopy, 0, Math.min(rawSz, 0x100)));
        const textBytes = nsoHdr?.text.decompressedSize ?? 0;
        const shardCount =
          textBytes > NSO_SHARD_THRESHOLD_TEXT_BYTES
            ? Math.min(8, Math.max(2, Math.ceil(textBytes / NSO_TARGET_TEXT_PER_SHARD_BYTES)))
            : 1;
        if (!silent && shardCount > 1) {
          this.#appendLog(
            'AOT',
            'info',
            `Splitting ${modName} (${(textBytes / (1024 * 1024)).toFixed(1)} MiB .text) into ${shardCount} WASM64 shards.`,
          );
        }

        for (let s = 0; s < shardCount; s += 1) {
          const taskName = shardCount > 1 ? `${modName} [${s + 1}/${shardCount}]` : modName;
          const approxBytes = Math.max(1, Math.round(rawSz / shardCount));
          tasks.push({
            modIndex: i,
            modName,
            name: taskName,
            baseVaHex,
            rawSz: approxBytes,
            rawCopy,
            shardIndex: s,
            shardCount,
          });
          moduleProgress.push({
            name: taskName,
            baseVa: baseVaHex,
            sizeBytes: approxBytes,
            stage: 'queued',
            cacheHit: false,
            elapsedMs: null,
            funcCount: null,
            wasmBytes: null,
          });

          if (!silent) {
            this.#upsertModule({
              fileName: taskName,
              format: 'NSO0',
              buildIdHex: baseVaHex,
              sizeBytes: approxBytes,
              status: 'loading',
              compileMs: null,
              detail:
                shardCount > 1
                  ? `Shard ${s + 1}/${shardCount} queued for parallel AOT compilation.`
                  : 'Queued for parallel AArch64 to WASM64 AOT compilation.',
            });
          }
        }
      }

      // Release raw NSO copies & trampoline staging inside the WASM heap immediately
      // now that JS holds the copies needed for AOT workers.
      emu._wasmnx_emu_release_boot_scratch?.();

      // Schedule largest NSOs first (LPT) so huge modules like `main` start immediately
      // while smaller modules compile in parallel underneath them.
      const taskOrder = tasks
        .map((_, idx) => idx)
        .sort((a, b) => tasks[b]!.rawCopy.byteLength - tasks[a]!.rawCopy.byteLength);
      const maxNsoBytes = taskOrder.length > 0 ? tasks[taskOrder[0]!]!.rawCopy.byteLength : 0;
      const hwThreads = hostThreadCount();
      const lowEnd = this.#settingsStore.getSnapshot().resolved.lowEndMode;
      const maxWorkers =
        lowEnd || maxNsoBytes > 8 * 1024 * 1024 ? Math.min(2, hwThreads) : Math.min(3, hwThreads);
      const poolSize = silent ? 1 : Math.min(Math.max(1, tasks.length), Math.max(1, maxWorkers));

      updateProgress(
        {
          phase: 'compiling',
          detail: `0 of ${tasks.length} parts ready`,
          percent: 20,
          modules: moduleProgress,
        },
        `Compiling ${target.name}...`,
      );
      if (!silent) await this.#nextPaint();
      if (!silent && this.#isBootCancelled(gen)) return;

      interface CompiledMod {
        index: number;
        taskIdx: number;
        shardIndex: number;
        name: string;
        wasmBytes: ArrayBuffer;
        /** Set instead of `wasmBytes` and `meta.functions` when the code stays in storage. */
        stored: StoredCode | null;
        meta: GuestModuleMeta;
      }

      const singleCore = gameOverrides.get(slot.titleIdHex).singleCore === true;
      const canUseMultiCore = slotId === 'game' && !singleCore && isMultiCoreSupported(emu);
      const keepCodeInStorage = canUseMultiCore && this.#shouldSaveMemory();

      const compiledSlots: Array<CompiledMod | undefined> = new Array(tasks.length);
      const workers = silent
        ? [createRecompilerWorker()]
        : this.#ensureWorkerPool(poolSize);
      let nextOrderPos = 0;
      let firstError: Error | null = null;

      const runWorkerLoop = async (worker: Worker): Promise<void> => {
        while (!firstError && (silent || !this.#isBootCancelled(gen))) {
          const orderPos = nextOrderPos;
          if (orderPos >= taskOrder.length) return;
          nextOrderPos += 1;
          const taskIdx = taskOrder[orderPos]!;
          const task = tasks[taskIdx]!;

          const result = await this.#runTaskOnWorker(
            worker,
            task.name,
            task.rawCopy,
            task.baseVaHex,
            (stage) => {
              if (silent || this.#isBootCancelled(gen)) return;
              moduleProgress[taskIdx] = { ...moduleProgress[taskIdx]!, stage };
              this.#bootProgress = { ...this.#bootProgress, modules: moduleProgress };
              this.#recomputeCompileProgress();
              this.#emitTelemetry();
            },
            task.shardIndex,
            task.shardCount,
            keepCodeInStorage,
          );

          if (result.cancelled || (!silent && this.#isBootCancelled(gen))) return;
          const resp = result.response;
          // Reactive safety fallback: if an unsharded module still exceeded V8's safe WASM size cap,
          // dynamically enqueue sub-shards and continue without failing the boot.
          if (
            resp &&
            !resp.ok &&
            resp.oversizedShardsNeeded &&
            resp.oversizedShardsNeeded > task.shardCount &&
            task.shardCount === 1
          ) {
            const splitCount = Math.min(16, resp.oversizedShardsNeeded);
            this.#appendLog(
              'AOT',
              'warn',
              `${task.modName} exceeded single-module WASM cap; automatically splitting into ${splitCount} shards.`,
            );
            moduleProgress[taskIdx] = { ...moduleProgress[taskIdx]!, stage: 'ready', funcCount: 0, wasmBytes: 0 };
            for (let s = 0; s < splitCount; s += 1) {
              const newTaskIdx = tasks.length;
              const shardName = `${task.modName} [${s + 1}/${splitCount}]`;
              const approxBytes = Math.max(1, Math.round(task.rawCopy.byteLength / splitCount));
              tasks.push({
                modIndex: task.modIndex,
                modName: task.modName,
                name: shardName,
                baseVaHex: task.baseVaHex,
                rawSz: approxBytes,
                rawCopy: task.rawCopy,
                shardIndex: s,
                shardCount: splitCount,
              });
              moduleProgress.push({
                name: shardName,
                baseVa: task.baseVaHex,
                sizeBytes: approxBytes,
                stage: 'queued',
                cacheHit: false,
                elapsedMs: null,
                funcCount: null,
                wasmBytes: null,
              });
              compiledSlots.push(undefined);
              taskOrder.push(newTaskIdx);
            }
            if (!silent) {
              this.#bootProgress = { ...this.#bootProgress, modules: moduleProgress };
              this.#recomputeCompileProgress();
              this.#emitTelemetry();
            }
            continue;
          }

          const code = resp?.ok ? readCompiledCode(resp) : null;
          if (!resp || !code) {
            const errMsg = resp?.error ?? `AOT recompilation failed for ${task.name}`;
            if (!silent) {
              moduleProgress[taskIdx] = { ...moduleProgress[taskIdx]!, stage: 'error' };
              this.#bootProgress = { ...this.#bootProgress, modules: moduleProgress };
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
            }
            firstError = new Error(errMsg);
            return;
          }

          const elapsedMs = Math.round(resp.elapsedMs);
          compiledSlots[taskIdx] = {
            index: task.modIndex,
            taskIdx,
            shardIndex: task.shardIndex,
            name: task.name,
            wasmBytes: code.wasmBytes,
            stored: code.stored,
            meta: code.meta,
          };

          if (!silent) {
            moduleProgress[taskIdx] = {
              ...moduleProgress[taskIdx]!,
              stage: resp.cacheHit ? 'cached' : 'ready',
              cacheHit: resp.cacheHit,
              elapsedMs,
              funcCount: code.functionCount,
              wasmBytes: code.byteLength,
            };
            this.#bootProgress = { ...this.#bootProgress, modules: moduleProgress };
            this.#recomputeCompileProgress();
            this.#upsertModule({
              fileName: task.name,
              format: 'NSO0',
              buildIdHex: resp.buildIdHex.slice(0, 16) || task.baseVaHex,
              sizeBytes: code.byteLength,
              status: resp.cacheHit ? 'cached' : 'recompiled',
              compileMs: elapsedMs,
              detail: `${resp.cacheHit ? 'Cached' : 'Recompiled'} (${code.functionCount} funcs, ${(
                code.byteLength /
                (1024 * 1024)
              ).toFixed(2)} MiB) in ${elapsedMs} ms`,
            });
            this.#appendLog(
              'AOT',
              'info',
              `${task.name}: ${resp.cacheHit ? 'cache hit' : 'recompiled'} (${code.functionCount} funcs) in ${elapsedMs} ms.`,
            );
            this.#emitTelemetry();
          }
        }
      };

      const tCompileAll = performance.now();
      try {
        await Promise.all(workers.map((worker) => runWorkerLoop(worker)));
      } finally {
        if (silent) {
          for (const w of workers) w.terminate();
        } else {
          this.#terminateWorkerPool();
        }
      }
      // Drop raw NSO buffers immediately after compilation so they are never retained
      // during WASM instantiation or inside #bootSlot's closure context.
      tasks.length = 0;
      if (!silent) {
        this.#recordPhaseTiming('compile_all', performance.now() - tCompileAll);
      }
      if ((!silent && this.#isBootCancelled(gen)) || this.#slots.get(slotId) !== slot) return;
      if (firstError) throw firstError;

      this.#aotCachedEntries = await this.#aotCache.listEntries();
      if ((!silent && this.#isBootCancelled(gen)) || this.#slots.get(slotId) !== slot) return;

      const compiledMods = compiledSlots.filter((m): m is CompiledMod => Boolean(m));
      compiledSlots.length = 0;
      let totalSlots = trampMeta.next_free_slot + 64;
      for (const cm of compiledMods) {
        totalSlots += cm.meta.functions.length;
      }

      if (!silent) {
        for (let i = 0; i < moduleProgress.length; i += 1) {
          moduleProgress[i] = { ...moduleProgress[i]!, stage: 'instantiating' };
        }
      }
      const lowEndActive = this.#settingsStore.getSnapshot().resolved.lowEndMode;
      const workerCount = canUseMultiCore ? computeMultiCoreWorkerCount(lowEndActive) : 0;

      updateProgress(
        {
          phase: 'instantiating',
          detail: canUseMultiCore
            ? 'Preparing CPU cores...'
            : 'Almost ready...',
          percent: 82,
          modules: moduleProgress,
        },
        canUseMultiCore
          ? 'Preparing CPU cores...'
          : `Starting ${target.name}...`,
      );
      if (!silent) await this.#nextPaint();
      if (!silent && this.#isBootCancelled(gen)) return;

      let entryInst: WebAssembly.Instance | null = null;
      let multiCoreCoordinator: MultiCoreSlotCoordinator | null = null;
      let precompiledTramp: WebAssembly.Module | null = null;
      let precompiledNsoModules: WebAssembly.Module[] | null = null;
      let singleThreadUseJspi = false;
      let singleThreadGetDv = (): DataView => new DataView(emu.wasmMemory.buffer);

      if (canUseMultiCore) {
        try {
          const trampModule = await WebAssembly.compile(trampBytes);
          precompiledTramp = trampModule;
          if ((!silent && this.#isBootCancelled(gen)) || this.#slots.get(slotId) !== slot) return;

          const nsoModules: WebAssembly.Module[] = [];
          const dispatchManifest: CoreDispatchManifestEntry[][] = [];
          let nextSlot = trampMeta.next_free_slot;
          let entryModuleIndex = -1;
          let registeredCount = 0;
          slot.sliceStartMs = performance.now();

          for (let i = 0; i < compiledMods.length; i += 1) {
            const cm = compiledMods[i]!;
            let mod: WebAssembly.Module;
            if (cm.stored) {
              slot.gameCode ??= new GameCode(this.#aotCache);
              const { addresses } = cm.stored;
              mod = await slot.gameCode.add(cm.stored, {
                first: nextSlot,
                firstLoader: nextSlot + addresses.length,
              });
              if ((!silent && this.#isBootCancelled(gen)) || this.#slots.get(slotId) !== slot) return;
              for (let f = 0; f < addresses.length; f += 1) {
                emu._wasmnx_emu_register_dispatch(addresses[f]!, nextSlot + f);
              }
              nextSlot += addresses.length * 2;
            } else {
              mod = await WebAssembly.compile(cm.wasmBytes);
            }
            cm.wasmBytes = new ArrayBuffer(0);
            nsoModules.push(mod);
            if (cm.index === 0 && entryModuleIndex < 0) {
              entryModuleIndex = i;
            }
            const manifest: CoreDispatchManifestEntry[] = [];
            for (const fn of cm.meta.functions) {
              manifest.push({ slot: nextSlot, exportName: fn.dispatch_export });
              emu._wasmnx_emu_register_dispatch(BigInt(fn.vaddr), nextSlot);
              nextSlot += 1;
              registeredCount += 1;
              if ((registeredCount & 8191) === 0 && performance.now() - slot.sliceStartMs >= 8) {
                await this.#yieldToBrowser(slot);
                if ((!silent && this.#isBootCancelled(gen)) || this.#slots.get(slotId) !== slot) return;
              }
            }
            dispatchManifest.push(manifest);
            if (!silent) {
              if (moduleProgress[cm.taskIdx]) {
                moduleProgress[cm.taskIdx] = { ...moduleProgress[cm.taskIdx]!, stage: 'ready' };
              }
              const pct = 82 + Math.round((10 * (i + 1)) / Math.max(1, compiledMods.length));
              updateProgress({
                phase: 'instantiating',
                detail: 'Preparing CPU cores...',
                percent: Math.min(92, pct),
                modules: moduleProgress,
              });
            }
          }
          precompiledNsoModules = nsoModules;

          if (entryModuleIndex < 0) {
            throw new Error('Compiled entry WASM module index was not found.');
          }
          if (!silent) {
            updateProgress({
              phase: 'instantiating',
              detail: 'Starting CPU cores...',
              percent: 94,
              modules: moduleProgress,
            });
          }

          const targetName = target.name;
          multiCoreCoordinator = await MultiCoreSlotCoordinator.create({
            emu,
            ptMem,
            workerCount,
            trampModule,
            trampMeta,
            nsoModules,
            dispatchManifest,
            entryModuleIndex,
            totalSlots: nextSlot,
            code: slot.gameCode?.forCores(partLoaderUrl) ?? null,
            callbacks: {
              onCodePart: (moduleIndex, byteLength) => slot.gameCode?.partLoaded(moduleIndex, byteLength),
              onSvcPostRpc: (rpc, reply) => {
                slot.rpcChain = slot.rpcChain
                  .then(async () => {
                    if (slot.stopRequested || this.#slots.get(slot.id) !== slot) return;
                    if (rpc.checkUnload) {
                      await this.#drainUnloadedDynamicModules(slot);
                    }
                    if (rpc.hasDynLoad) {
                      await this.#compilePendingDynamicModules(slot);
                    }
                    if (rpc.hasBlob && !slot.stopRequested && this.#slots.get(slot.id) === slot) {
                      await this.#drainPendingBlobSvc(slot, rpc.ctxBig);
                    }
                    if (
                      (rpc.hasVideo || emu._wasmnx_emu_video_pending_count() > 0) &&
                      !slot.stopRequested &&
                      this.#slots.get(slot.id) === slot
                    ) {
                      await this.#untilGpuFrameReady(slot, 0);
                      this.#gpu?.setActiveSlot(slot.id);
                      await slot.videoBridge.drainPending(emu, this.#gpu, () =>
                        this.#drainGpuCommandsOnly(slot),
                      );
                    }
                  })
                  .catch((err) => {
                    this.#appendLog('SYS', 'error', `Multi-core SVC RPC fault: ${this.#formatError(err)}`);
                  })
                  .finally(() => {
                    reply();
                  });
              },
              onPresentOrReadbackRpc: async (rpc, reply) => {
                await this.#untilGpuFrameReady(slot, rpc.frame);
                if (slot.stopRequested || this.#slots.get(slot.id) !== slot) {
                  reply();
                  return;
                }
                if (rpc.hasReadback) {
                  slot.rpcChain = slot.rpcChain
                    .then(async () => {
                      if (slot.stopRequested || this.#slots.get(slot.id) !== slot) return;
                      await this.#drainGpuReadbacks(slot);
                      if (rpc.isPresent && !slot.stopRequested && this.#slots.get(slot.id) === slot) {
                        this.#drainSlotOutputs(slot);
                      }
                    })
                    .catch((err) => {
                      this.#appendLog('GPU', 'error', `Multi-core GPU readback fault: ${this.#formatError(err)}`);
                    })
                    .finally(() => {
                      if (rpc.isPresent && !slot.stopRequested && this.#slots.get(slot.id) === slot) {
                        this.#waitForFrame(slot, reply);
                      } else {
                        reply();
                      }
                    });
                  return;
                }
                this.#drainSlotOutputs(slot);
                if (slot.stopRequested || this.#slots.get(slot.id) !== slot) {
                  reply();
                } else {
                  this.#waitForFrame(slot, reply);
                }
              },
              onMainExited: (ev) => {
                this.#handleMainThreadExit(
                  slot,
                  slotId,
                  targetName,
                  ev.haltReason,
                  ev.finalPc,
                  ev.wasStopped,
                  ev.error ?? null,
                );
              },
              onWorkerTrap: (ev) => {
                if (slot.stopRequested || this.#slots.get(slot.id) !== slot) return;
                this.#appendLog(
                  'SYS',
                  'error',
                  `Worker thread trap (${targetName}, core=${ev.coreId}, t=${ev.threadIdx}, ctx=0x${ev.ctxBig.toString(16)}): ${ev.error}`,
                );
                if (!this.#errorMessage) {
                  this.#errorMessage = `${targetName}: Worker thread trap: ${ev.error}`;
                  this.#emitTelemetry();
                }
              },
            },
          });

          if ((!silent && this.#isBootCancelled(gen)) || this.#slots.get(slotId) !== slot) {
            multiCoreCoordinator.stop(() => {});
            return;
          }
          compiledMods.length = 0;
          precompiledTramp = null;
          precompiledNsoModules = null;
          slot.multicore = multiCoreCoordinator;
          slot.gameCode?.start((moduleIndex, module) => multiCoreCoordinator!.installMainCode(moduleIndex, module));
          slot.nextDispatchSlot = nextSlot;
          singleThreadUseJspi = true;
        } catch (mcErr) {
          this.#appendLog(
            'SYS',
            'warn',
            `Multi-core worker initialization failed (${this.#formatError(mcErr)}); falling back to main-thread JSPI.`,
          );
          multiCoreCoordinator = null;
          slot.gameCode?.stop();
          slot.gameCode = null;
          const canFallbackFromPrecompiled =
            precompiledTramp !== null &&
            precompiledNsoModules !== null &&
            precompiledNsoModules.length === compiledMods.length &&
            compiledMods.every((c) => c.stored === null);
          if (
            !canFallbackFromPrecompiled &&
            (compiledMods.length === 0 || compiledMods.some((c) => c.wasmBytes.byteLength === 0))
          ) {
            throw mcErr;
          }
        }
      }

      if (!multiCoreCoordinator) {
        const dispatchTable = new WebAssembly.Table({ initial: totalSlots, element: 'anyfunc' });
        const { envImports, useJspi, getDv } = this.#buildSlotEnvImports(
          slot,
          emu,
          ptMem,
          dispatchTable,
          trampMeta,
        );
        singleThreadUseJspi = useJspi;
        singleThreadGetDv = getDv;

        const trampInst = precompiledTramp
          ? await WebAssembly.instantiate(precompiledTramp, { env: envImports })
          : (await WebAssembly.instantiate(trampBytes, { env: envImports })).instance;
        precompiledTramp = null;
        if ((!silent && this.#isBootCancelled(gen)) || this.#slots.get(slotId) !== slot) return;

        // Instantiate guest WASM64 shards sequentially to avoid multi-GiB peak V8 Liftoff/TurboFan
        // compilation spikes when loading large sharded AAA games.
        let instantiatedCount = 0;
        const guestInsts: WebAssembly.Instance[] = [];
        for (let i = 0; i < compiledMods.length; i += 1) {
          const cm = compiledMods[i]!;
          const preMod = precompiledNsoModules?.[i];
          const inst = preMod
            ? await WebAssembly.instantiate(preMod, { env: envImports })
            : (await WebAssembly.instantiate(cm.wasmBytes, { env: envImports })).instance;
          cm.wasmBytes = new ArrayBuffer(0);
          guestInsts.push(inst);
          instantiatedCount += 1;
          if ((!silent && this.#isBootCancelled(gen)) || this.#slots.get(slotId) !== slot) return;
          if (!silent) {
            if (moduleProgress[cm.taskIdx]) {
              moduleProgress[cm.taskIdx] = { ...moduleProgress[cm.taskIdx]!, stage: 'ready' };
            }
            const pct = 82 + Math.round((14 * instantiatedCount) / Math.max(1, compiledMods.length));
            updateProgress({
              phase: 'instantiating',
              detail: 'Almost ready...',
              percent: Math.min(96, pct),
              modules: moduleProgress,
            });
          }
        }
        precompiledNsoModules = null;

        for (const entry of trampMeta.entries) {
          const fn = trampInst.exports[entry.export];
          if (typeof fn === 'function') {
            dispatchTable.set(entry.slot, fn);
          }
        }

        let nextSlot = trampMeta.next_free_slot;
        let registeredCount = 0;
        slot.sliceStartMs = performance.now();
        for (let i = 0; i < compiledMods.length; i += 1) {
          const cm = compiledMods[i]!;
          const inst = guestInsts[i]!;
          if (cm.index === 0 && !entryInst) {
            entryInst = inst;
          }
          for (const fn of cm.meta.functions) {
            const mvFn = inst.exports[fn.dispatch_export];
            if (typeof mvFn === 'function') {
              dispatchTable.set(nextSlot, mvFn);
              emu._wasmnx_emu_register_dispatch(BigInt(fn.vaddr), nextSlot);
              nextSlot += 1;
              registeredCount += 1;
              if ((registeredCount & 8191) === 0 && performance.now() - slot.sliceStartMs >= 8) {
                await this.#yieldToBrowser(slot);
                if ((!silent && this.#isBootCancelled(gen)) || this.#slots.get(slotId) !== slot) return;
              }
            }
          }
        }
        compiledMods.length = 0;
        guestInsts.length = 0;

        slot.dispatchTable = dispatchTable;
        slot.envImports = envImports;
        slot.nextDispatchSlot = nextSlot;

        if (!entryInst || typeof entryInst.exports.run !== 'function') {
          throw new Error('Recompiled entry WASM module does not export run(ctx).');
        }
      }

      updateProgress({
        phase: 'starting',
        detail: `Starting ${target.name}...`,
        percent: 98,
      });
      if (!silent) await this.#nextPaint();
      if ((!silent && this.#isBootCancelled(gen)) || this.#slots.get(slotId) !== slot) return;

      const ctxPtr = emu._wasmnx_emu_main_ctx_ptr();
      const entryPc = emu._wasmnx_emu_entry_pc();
      singleThreadGetDv().setBigUint64(Number(ctxPtr) + CPU_CTX_OFFSETS.PC, entryPc, true);

      // Update foreground / background / partial / overlay routing
      if (slotId === 'overlay') {
        this.#gpu.setOverlaySlot('overlay', false);
      } else {
        this.#pushCaptureImagesToSlot(slot);
        const prevFg = this.#getForegroundSlot();
        const isLibApplet = slotId === 'applet' || slotId === 'subapplet';
        const isPartialMode =
          isLibApplet && (slot.libraryAppletMode === 1 || slot.libraryAppletMode === 3);
        let keepPrevVisibleUnderPartial = false;

        if (prevFg && prevFg.id !== slotId) {
          if (isLibApplet && prevFg.isApplication) {
            // Retail Horizon OS transitions applications under a library applet to OutOfFocus (2),
            // keeping them running unless they opted in via ISelfController::SetOutOfFocusSuspendingEnabled
            // or ILibraryAppletAccessor::SetOutOfFocusApplicationSuspendingEnabled.
            const prevSuspendMask = prevFg.emu._wasmnx_emu_focus_suspend_mask?.() ?? 2;
            const shouldSuspendApp =
              slot.suspendCallerOutOfFocus || (prevSuspendMask & 1) !== 0;
            prevFg.emu._wasmnx_emu_set_focus_state?.(2);
            if (shouldSuspendApp) {
              this.#suspendSlot(prevFg, true);
            } else {
              prevFg.emu._wasmnx_emu_push_applet_message?.(15); // FocusStateChanged
              keepPrevVisibleUnderPartial = isPartialMode;
            }
          } else {
            prevFg.emu._wasmnx_emu_set_focus_state?.(prevFg.isApplication ? 3 : 2);
            this.#suspendSlot(prevFg, slotId === 'game' || isLibApplet);
          }
        }
        if (slotId === 'game') {
          // If the user already has at least one profile and directly launches a game,
          // mark Initial Setup as configured so pressing HOME later opens the HOME Menu
          // instead of bouncing into starter.
          const curSettings = this.#settingsStore.getSnapshot().resolved;
          if (curSettings.accounts.length > 0 && (curSettings.initialLaunchFlags & 1) === 0) {
            this.updateSystemSettings({ initialLaunchFlags: INITIAL_LAUNCH_COMPLETED_FLAGS });
          }
          const ql = this.#slots.get('qlaunch');
          if (ql && !ql.stopRequested && slot.programId !== 0n) {
            void this.#registerVgcTitlesOnEmulator(ql.emu).finally(() => {
              if (
                this.#slots.get('qlaunch') === ql &&
                !ql.stopRequested &&
                this.#slots.get('game') === slot &&
                !slot.stopRequested &&
                !slot.exited
              ) {
                ql.emu._wasmnx_emu_set_application_running?.(slot.programId, 1);
              }
            });
          }
        } else if (slotId === 'applet' && slot.programId === STARTER_PROGRAM_ID) {
          const ql = this.#slots.get('qlaunch');
          if (ql && !ql.stopRequested) {
            ql.emu._wasmnx_emu_set_application_running?.(STARTER_PROGRAM_ID, 1);
          }
        }
        this.#foregroundSlotId = slotId;
        if (keepPrevVisibleUnderPartial && prevFg) {
          this.#partialAppletSlotId = slotId;
          this.#gpu.setForegroundSlot(prevFg.id);
          this.#gpu.setPartialSlot(slotId, true);
        } else {
          this.#partialAppletSlotId = null;
          this.#gpu.setPartialSlot(null, false);
          this.#gpu.setForegroundSlot(slotId);
        }
        this.#runMode = 'guest';
        this.#paused = false;
        this.#bootProgress = createIdleBootProgress();
        this.#loadingMessage = null;
      }

      slot.activeThreadCount = emu._wasmnx_emu_thread_count();
      let runtimeLabel = singleThreadUseJspi ? 'WASM64+JSPI' : 'WASM64 sync';
      if (multiCoreCoordinator) {
        const { workerCount } = multiCoreCoordinator;
        runtimeLabel = `WASM64+JSPI, ${workerCount} CPU core${workerCount === 1 ? '' : 's'}`;
      }
      this.#appendLog(
        'SYS',
        'info',
        `Booting ${target.name} [${slotId}] at PC=0x${entryPc.toString(16)} (${runtimeLabel}).`,
      );
      this.#emitTelemetry();

      const targetName = target.name;
      const targetKind = target.kind;
      if (multiCoreCoordinator) {
        multiCoreCoordinator.start(ctxPtr);
      } else {
        const entryRun = entryInst!.exports.run as (...args: never[]) => unknown;
        if (
          !this.#launchSlotEntry(
            slot,
            slotId,
            targetName,
            targetKind,
            entryRun,
            ctxPtr,
            singleThreadUseJspi,
            singleThreadGetDv,
          )
        ) {
          return;
        }
      }

      // Schedule safe fallback timeout to hide the boot logo once the game thread is running.
      if (slotId === 'game' && this.#overlayLogoActive) {
        const logoAppId = slot.programId;
        const fallbackMs = slot.nacpLogoHandling === 1 ? 9000 : 1800;
        this.#scheduleTimeout(() => {
          if (
            this.#overlayLogoActive &&
            this.#overlayLogoAppId === logoAppId &&
            !this.#overlayLogoHideSent
          ) {
            this.#hideOverlayBootLogo(false);
          }
        }, fallbackMs);
      }

      // Home Menu and games with firmware present also bring up the resident overlayDisp.
      const needsOverlay = slotId === 'qlaunch' || (slotId === 'game' && hasFirmwareForLle && !this.#slots.has('overlay'));
      if (!lowEndActive && needsOverlay) {
        void this.#bootOverlayResident(false);
      }
    } catch (err) {
      if (slotId === 'game') {
        this.#hideOverlayBootLogo(true);
      }
      if (this.#slots.get(slotId) === slot) {
        this.#destroySlot(slotId);
      }
      throw err;
    }
  }

  #buildSlotEnvImports(
    slot: GuestProcessSlot,
    emu: WasmNxEmulatorModule,
    ptMem: WebAssembly.Memory,
    dispatchTable: WebAssembly.Table,
    trampMeta: TrampolineMetadata,
  ): {
    envImports: WebAssembly.ModuleImports;
    useJspi: boolean;
    getDv: () => DataView;
  } {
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
      interpose_direct: emu._wasmnx_host_interpose_direct,
      interpose_after: () => {},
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

      const haltIfStopped = (ctxBig: bigint): void => {
        if (slot.stopRequested && !slot.emuDisposed) {
          getDv().setUint32(Number(ctxBig) + CPU_CTX_OFFSETS.HALT_REASON, 1, true);
        }
      };
      const yieldSlice = (ctxBig: bigint): Promise<void> =>
        this.#yieldToBrowser(slot).then(() => haltIfStopped(ctxBig));

      // A thread the guest paused with svcSetThreadActivity stays parked until it is resumed.
      const holdWhilePaused = (ctxBig: bigint): Promise<void> | undefined => {
        if (
          slot.stopRequested ||
          slot.emuDisposed ||
          getDv().getUint32(Number(ctxBig) + CPU_CTX_OFFSETS.PAUSED, true) === 0
        ) {
          return undefined;
        }
        return new Promise<void>((resolve) => {
          slot.parkedResolvers.set(this.#findThreadIdx(slot, ctxBig), resolve);
        }).then(() => {
          haltIfStopped(ctxBig);
          return holdWhilePaused(ctxBig);
        });
      };
      const suspending = (handler: (ctxBig: bigint, arg: number) => Promise<void | undefined> | undefined) =>
        new Suspending((ctxBig: bigint, arg: number) =>
          handler(ctxBig, arg)?.then(() => holdWhilePaused(ctxBig)),
        ) as unknown as WebAssembly.ImportValue;

      const maybePark = (ctxBig: bigint): Promise<void> | undefined => {
        if (slot.stopRequested) {
          haltIfStopped(ctxBig);
          return undefined;
        }
        if (getDv().getUint32(Number(ctxBig) + CPU_CTX_OFFSETS.HALT_REASON, true) === 3) {
          const tIdx = this.#findThreadIdx(slot, ctxBig);
          return new Promise<void>((resolve) => {
            slot.parkedResolvers.set(tIdx, resolve);
            this.#scheduleSlotPump(slot);
          }).then(() => haltIfStopped(ctxBig));
        }
        return this.#shouldYieldSlice(slot) ? yieldSlice(ctxBig) : undefined;
      };

      const drainVideo = (ctxBig: bigint): Promise<void> => {
        this.#gpu?.setActiveSlot(slot.id);
        return slot.videoBridge
          .drainPending(emu, this.#gpu, () => this.#drainGpuCommandsOnly(slot))
          .then(() => maybePark(ctxBig));
      };

      envImports.svc = suspending((ctxBig, imm) => {
        (emu._wasmnx_host_svc as (c: bigint, i: number) => void)(ctxBig, imm);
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
          this.#scheduleSlotPump(slot);
        }
        if (slot.stopRequested) {
          getDv().setUint32(Number(ctxBig) + CPU_CTX_OFFSETS.HALT_REASON, 1, true);
          return undefined;
        }
        const isIpcRequest = imm === 0x21 || imm === 0x22;
        if (!isIpcRequest) return maybePark(ctxBig);
        if (typeof emu._wasmnx_emu_pop_unloaded_dynamic_module === 'function') {
          void this.#drainUnloadedDynamicModules(slot);
        }
        if (
          typeof emu._wasmnx_emu_pending_dynamic_module_count === 'function' &&
          emu._wasmnx_emu_pending_dynamic_module_count() > 0
        ) {
          return this.#compilePendingDynamicModules(slot).then(() => {
            if (slot.stopRequested) {
              if (this.#slots.get(slot.id) === slot) {
                getDv().setUint32(Number(ctxBig) + CPU_CTX_OFFSETS.HALT_REASON, 1, true);
              }
              return undefined;
            }
            return maybePark(ctxBig);
          });
        }
        if (
          typeof emu._wasmnx_emu_blob_pending === 'function' &&
          emu._wasmnx_emu_blob_pending() !== 0
        ) {
          return this.#drainPendingBlobSvc(slot, ctxBig).then(() => {
            if (slot.stopRequested) {
              if (this.#slots.get(slot.id) === slot) {
                getDv().setUint32(Number(ctxBig) + CPU_CTX_OFFSETS.HALT_REASON, 1, true);
              }
              return undefined;
            }
            return emu._wasmnx_emu_video_pending_count() > 0 ? drainVideo(ctxBig) : maybePark(ctxBig);
          });
        }
        return emu._wasmnx_emu_video_pending_count() > 0 ? drainVideo(ctxBig) : maybePark(ctxBig);
      });

      const finishHook = (ctxBig: bigint, hookId: number): Promise<void> | undefined => {
        if (slot.stopRequested) {
          haltIfStopped(ctxBig);
          return undefined;
        }
        if (presentHookIds.has(hookId)) {
          this.#drainSlotOutputs(slot);
          return new Promise<void>((resolve) => {
            this.#waitForFrame(slot, () => resolve());
            this.#scheduleSlotPump(slot);
          }).then(() => haltIfStopped(ctxBig));
        }
        return performance.now() - slot.sliceStartMs >= 8 ? yieldSlice(ctxBig) : undefined;
      };

      // Waits for a present or readback after a hook, or lets the browser run when it is time.
      const afterHook = (ctxBig: bigint, hookId: number): Promise<void> | undefined => {
        if (!slot.stopRequested && (emu._wasmnx_emu_gpu_readback_count?.() ?? 0) > 0) {
          return this.#drainGpuReadbacks(slot).then(() => finishHook(ctxBig, hookId));
        }
        return finishHook(ctxBig, hookId);
      };
      envImports.interpose_after = suspending(afterHook);

      envImports.interpose = suspending((ctxBig, hookId) => {
        if (hookId === 0xffff) {
          if (slot.stopRequested) {
            haltIfStopped(ctxBig);
            return undefined;
          }
          return performance.now() - slot.sliceStartMs >= 8 ? yieldSlice(ctxBig) : undefined;
        }
        (emu._wasmnx_host_interpose as (c: bigint, h: number) => void)(ctxBig, hookId);
        return afterHook(ctxBig, hookId);
      });
    }

    return { envImports, useJspi, getDv };
  }

  #handleMainThreadExit(
    slot: GuestProcessSlot,
    slotId: ProcessSlotId,
    targetName: string,
    hr: number,
    finalPc: bigint,
    wasIntentionalStop: boolean,
    trapError: string | null,
  ): void {
    this.#drainSlotOutputs(slot);
    if (this.#fatalError) {
      return;
    }
    const stillOwned = this.#slots.get(slot.id) === slot;
    const intentional = wasIntentionalStop || slot.stopRequested || !stillOwned;
    slot.stopRequested = true;
    this.#wakeReplayWaiters(slot);
    this.#wakeAllParked(slot, 1);
    slot.activeThreadCount = 0;

    if (trapError) {
      if (intentional) {
        if (stillOwned) this.#destroySlot(slot.id);
        return;
      }
      if (slotId === 'overlay') {
        this.#destroySlot('overlay');
        this.#appendLog('SYS', 'warn', `overlayDisp trap: ${trapError}`);
        this.#emitTelemetry();
        return;
      }
      this.#errorMessage = trapError;
      this.#appendLog('SYS', 'error', `Guest execution trap (${targetName}): ${trapError}`);
      if (this.#devMode && this.#devAutoSendNso) {
        void this.sendDevNsoCapture('auto-trap');
      }
      if ((slotId === 'applet' || slotId === 'subapplet') && slot.callerSlotId) {
        this.#completeLibraryAppletExit(slot, 1);
        return;
      }
      if (stillOwned) this.#destroySlot(slot.id);
      if (!this.#getForegroundSlot()) {
        this.#cleanupAfterCrash({ preserveError: true, preserveFatal: true });
      }
      this.#emitTelemetry();
      return;
    }

    let crashMsg: string | null = null;
    if (!intentional) {
      if (slot.lastGuestCrashLine) {
        crashMsg = `${targetName}: ${this.#formatGuestCrash(slot.lastGuestCrashLine)}`;
      } else if (hr === 2) {
        crashMsg = `${targetName}: Guest hit svcBreak at PC=0x${finalPc.toString(16)}`;
      } else if (hr === 4) {
        crashMsg = `${targetName}: Guest memory access fault at PC=0x${finalPc.toString(16)}`;
      } else if (hr === 5) {
        crashMsg = `${targetName}: Unresolved guest PC 0x${finalPc.toString(16)}`;
      } else if (hr === 6) {
        crashMsg = `${targetName}: Unhandled guest CPU exception at PC=0x${finalPc.toString(16)}`;
      }
    }

    if (slotId === 'overlay') {
      this.#destroySlot('overlay');
      if (crashMsg) {
        this.#appendLog('SYS', 'warn', `overlayDisp stopped: ${crashMsg}`);
      }
      this.#emitTelemetry();
      return;
    }

    if (crashMsg && !this.#errorMessage) {
      this.#errorMessage = crashMsg;
    }
    this.#appendLog(
      'SYS',
      crashMsg ? 'error' : 'info',
      `${targetName} main thread exited.`,
    );
    if (crashMsg && this.#devMode && this.#devAutoSendNso) {
      void this.sendDevNsoCapture('auto-crash');
    }

    if ((slotId === 'applet' || slotId === 'subapplet') && stillOwned) {
      this.#completeLibraryAppletExit(slot, crashMsg ? 1 : 0);
      return;
    }

    if (slotId === 'game' && stillOwned) {
      this.#destroySlot('game');
      const ql = this.#slots.get('qlaunch');
      if (!crashMsg && ql && !ql.stopRequested && !ql.exited) {
        ql.emu._wasmnx_emu_set_application_running?.(0n, 0);
        this.#switchForegroundSlot('qlaunch');
        return;
      }
    } else if (stillOwned) {
      this.#destroySlot(slot.id);
    }

    // A boot that replaces this slot leaves no foreground until the new process takes over.
    if (!this.#getForegroundSlot() && !this.#bootProgress.active) {
      this.#cleanupAfterCrash({ preserveError: true, preserveFatal: true });
    }
    this.#emitTelemetry();
  }

  #launchSlotEntry(
    slot: GuestProcessSlot,
    slotId: ProcessSlotId,
    targetName: string,
    targetKind: 'nso' | 'nsp' | 'applet',
    entryRun: (...args: never[]) => unknown,
    ctxPtr: bigint,
    useJspi: boolean,
    getDv: () => DataView,
  ): boolean {
    const wa = WebAssembly as unknown as WasmJspiNamespace;
    if (useJspi && wa.promising) {
      const promisingRun = wa.promising(entryRun) as (ctx: bigint) => Promise<void>;
      const finishJspiTask = (): void => {
        slot.activeJspiTasks = Math.max(0, slot.activeJspiTasks - 1);
        if (slot.stopRequested && slot.activeJspiTasks === 0 && !slot.multicore) {
          this.#finalizeSlotDisposal(slot);
        }
      };
      slot.runFn = (ctx: bigint) => {
        if (slot.stopRequested) return;
        slot.activeJspiTasks += 1;
        void promisingRun(ctx)
          .catch((err) => {
            if (slot.stopRequested || this.#slots.get(slot.id) !== slot) {
              return;
            }
            const msg = this.#formatError(err);
            const rawDetail = this.#emuLastError(slot.emu, '');
            const fullMsg = rawDetail && !msg.includes(rawDetail) ? `${msg} (${rawDetail})` : msg;
            this.#appendLog(
              'SYS',
              'error',
              `Worker thread trap (${targetName}, ctx=0x${ctx.toString(16)}): ${fullMsg}`,
            );
            if (!this.#errorMessage && slotId !== 'overlay') {
              this.#errorMessage = `${targetName}: Worker thread trap: ${fullMsg}`;
              this.#emitTelemetry();
            }
          })
          .finally(finishJspiTask);
      };
      slot.startedThreads.add(0);
      slot.activeJspiTasks += 1;
      void promisingRun(ctxPtr)
        .then(() => {
          const stillOwned = this.#slots.get(slot.id) === slot;
          const hr = stillOwned
            ? getDv().getUint32(Number(ctxPtr) + CPU_CTX_OFFSETS.HALT_REASON, true)
            : 1;
          const finalPc = stillOwned
            ? getDv().getBigUint64(Number(ctxPtr) + CPU_CTX_OFFSETS.PC, true)
            : 0n;
          this.#handleMainThreadExit(slot, slotId, targetName, hr, finalPc, slot.stopRequested, null);
        })
        .catch((err) => {
          if (slot.stopRequested || this.#slots.get(slot.id) !== slot) {
            return;
          }
          const msg = this.#formatError(err);
          this.#handleMainThreadExit(slot, slotId, targetName, 2, 0n, slot.stopRequested, msg);
        })
        .finally(finishJspiTask);
      return true;
    } else {
      const syncRun = entryRun as (ctx: bigint) => void;
      slot.runFn = syncRun;
      if (targetKind === 'nsp') {
        this.#appendLog(
          'SYS',
          'warn',
          'Browser lacks WebAssembly JSPI (Chrome 137+ recommended for multi-threaded NSPs); running single-thread step.',
        );
      }
      try {
        syncRun(ctxPtr);
        this.#drainSlotOutputs(slot);
        this.#appendLog('SYS', 'info', `${targetName} finished synchronous execution.`);
      } catch (err) {
        this.#errorMessage = this.#formatError(err);
        this.#appendLog('SYS', 'error', `Guest execution trap: ${this.#errorMessage}`);
      }
      this.#destroySlot(slot.id);
      if (!this.#getForegroundSlot()) {
        this.#runMode = 'idle';
      }
      this.#emitTelemetry();
      return false;
    }
  }

  #findThreadIdx(slot: GuestProcessSlot, ctxBig: bigint): number {
    const emu = slot.emu;
    const count = emu._wasmnx_emu_thread_count();
    for (let i = 0; i < count; i += 1) {
      if (emu._wasmnx_emu_thread_ctx_ptr(i) === ctxBig) {
        return i;
      }
    }
    return -1;
  }

  #scheduleSlotPump(slot: GuestProcessSlot): void {
    if (!this.#isSlotRunnable(slot)) {
      return;
    }
    if (slot.multicore) {
      slot.multicore.wakeAllCores();
      return;
    }
    if (slot.pumpScheduled) {
      return;
    }
    slot.pumpScheduled = true;
    if (performance.now() - slot.sliceStartMs >= 8) {
      this.#scheduleTimeout(() => {
        slot.sliceStartMs = performance.now();
        this.#pumpSlotScheduler(slot);
      }, 0);
    } else {
      this.#scheduleMacrotask(() => this.#pumpSlotScheduler(slot));
    }
  }

  /** Use after handing the overlay something to react to. */
  #pumpOverlay(ov: GuestProcessSlot): void {
    ov.eagerUntilMs = performance.now() + 1000;
    this.#scheduleSlotPump(ov);
  }

  #pumpSlotScheduler(slot: GuestProcessSlot): void {
    slot.pumpScheduled = false;
    if (this.#slots.get(slot.id) !== slot || !this.#isSlotRunnable(slot) || this.#paused) {
      return;
    }

    const emu = slot.emu;
    const count = emu._wasmnx_emu_thread_count();
    slot.activeThreadCount = count;

    for (let i = 0; i < count; i += 1) {
      if (slot.startedThreads.has(i)) continue;
      if (emu._wasmnx_emu_thread_state(i) === 1 && slot.runFn) {
        slot.startedThreads.add(i);
        const tCtx = emu._wasmnx_emu_thread_ctx_ptr(i);
        slot.runFn(tCtx);
      }
    }

    emu._wasmnx_emu_poll_scheduler(0);
    const dv = new DataView(emu.wasmMemory.buffer);
    let wokeAny = false;
    for (const [tIdx, resolve] of slot.parkedResolvers) {
      if (emu._wasmnx_emu_thread_state(tIdx) === 1) {
        slot.parkedResolvers.delete(tIdx);
        const tCtx = emu._wasmnx_emu_thread_ctx_ptr(tIdx);
        dv.setUint32(Number(tCtx) + CPU_CTX_OFFSETS.HALT_REASON, 0, true);
        resolve();
        wokeAny = true;
      }
    }

    if (!wokeAny && slot.parkedResolvers.size > 0 && !slot.presents.waiting) {
      let anyActive = false;
      for (let i = 0; i < count; i += 1) {
        if (emu._wasmnx_emu_thread_state(i) === 1 && !slot.parkedResolvers.has(i)) {
          anyActive = true;
          break;
        }
      }
      if (!anyActive) {
        // The overlay stays resident while a game runs and its threads only sleep and poll.
        // Expiring those waits back to back kept the main thread spinning, and the vsync tick
        // steps the overlay once per frame anyway.
        if (slot.isOverlay && !this.#overlayComposited && performance.now() >= slot.eagerUntilMs) {
          return;
        }
        this.#scheduleTimeout(() => {
          if (
            this.#slots.get(slot.id) !== slot ||
            !this.#isSlotRunnable(slot) ||
            this.#paused
          ) {
            return;
          }
          if (slot.presents.waiting) return;
          if (slot.emu._wasmnx_emu_poll_scheduler(1) > 0) {
            this.#scheduleSlotPump(slot);
          }
        }, 0);
      }
    }
  }

  #wakeAllParked(slot: GuestProcessSlot, haltReason: number): void {
    const emu = slot.emu;
    const i32 = !slot.emuDisposed ? new Int32Array(emu.wasmMemory.buffer) : null;
    if (i32 && haltReason !== 0) {
      const mainCtx = emu._wasmnx_emu_main_ctx_ptr();
      if (mainCtx !== 0n) {
        Atomics.store(i32, (Number(mainCtx) + CPU_CTX_OFFSETS.HALT_REASON) >>> 2, haltReason);
      }
      const count = emu._wasmnx_emu_thread_count();
      for (let i = 0; i < count; i += 1) {
        const tCtx = emu._wasmnx_emu_thread_ctx_ptr(i);
        if (tCtx !== 0n) {
          Atomics.store(i32, (Number(tCtx) + CPU_CTX_OFFSETS.HALT_REASON) >>> 2, haltReason);
        }
      }
    }
    for (const [tIdx, resolve] of slot.parkedResolvers) {
      if (i32) {
        const tCtx = emu._wasmnx_emu_thread_ctx_ptr(tIdx);
        if (tCtx !== 0n) {
          Atomics.store(i32, (Number(tCtx) + CPU_CTX_OFFSETS.HALT_REASON) >>> 2, haltReason);
        }
      }
      resolve();
    }
    slot.parkedResolvers.clear();
    slot.presents.releaseAll();
    const yieldWaiters = slot.yieldWaiters;
    slot.yieldWaiters = [];
    for (const yw of yieldWaiters) {
      yw();
    }
  }

  /** Returns false when a replay is in the middle of a submit, so that nothing could be drained. */
  #drainGpuCommandsOnly(slot: GuestProcessSlot): boolean {
    if (!this.#gpu || !this.#gpu.isReady || slot.stopRequested) return true;
    const emu = slot.emu;
    const gpuBytes = emu._wasmnx_emu_drain_gpu_cmds();
    if (gpuBytes < 0) return false;
    const gpuBank = emu._wasmnx_emu_last_gpu_bank?.() ?? 0;
    try {
      if (gpuBytes > 16) {
        const gpuPtr = Number(
          emu._wasmnx_emu_gpu_cmds_ptr_bank
            ? emu._wasmnx_emu_gpu_cmds_ptr_bank(gpuBank)
            : emu._wasmnx_emu_gpu_cmds_ptr(),
        );
        const ramBytes = new Uint8Array(emu.wasmMemory.buffer);
        try {
          this.#bcnEncodeSlot = slot;
          this.#gpu.setActiveSlot(slot.id);
          this.#gpu.executeStream(emu.wasmMemory.buffer, ramBytes, gpuPtr, gpuBytes);
        } catch (err) {
          const msg = this.#formatError(err);
          const backendLabel = this.#gpuBackend === 'webgl2' ? 'WebGL2' : 'WebGPU';
          this.#appendLog('GPU', 'error', `${backendLabel} executeStream fault (${slot.id}): ${msg}`);
        } finally {
          this.#bcnEncodeSlot = null;
        }
      }
    } finally {
      emu._wasmnx_emu_gpu_drain_complete?.(gpuBank);
    }
    return true;
  }

  async #drainGpuReadbacks(slot: GuestProcessSlot): Promise<void> {
    const emu = slot.emu;
    if (
      typeof emu._wasmnx_emu_gpu_readback_count !== 'function' ||
      typeof emu._wasmnx_emu_gpu_pop_readback_json !== 'function'
    ) {
      return;
    }

    // Flush all pending GPU draws/copies issued before CopyTextureToBuffer
    while (!this.#drainGpuCommandsOnly(slot)) await this.#untilGpuFrameReady(slot, 0);

    while (
      !slot.stopRequested &&
      this.#slots.get(slot.id) === slot &&
      emu._wasmnx_emu_gpu_readback_count() > 0
    ) {
      const jsonPtr = Number(emu._wasmnx_emu_gpu_pop_readback_json());
      if (jsonPtr === 0) break;
      const jsonStr = emu.UTF8ToString(jsonPtr);
      if (!jsonStr || jsonStr === '{}') break;

      let job: {
        texId: number;
        x: number;
        y: number;
        width: number;
        height: number;
        mip: number;
        layer: number;
        dstCpuVa: number | string;
        dstMaxBytes?: number;
        rowStride: number;
        flags: number;
        format: number;
        bpp?: number;
        reports?: boolean;
      };
      try {
        job = JSON.parse(jsonStr);
      } catch {
        continue;
      }

      if (job.reports) {
        await this.#gpu?.finishReports(slot.id);
        continue;
      }

      if (!this.#gpu || !this.#gpu.isReady || job.width <= 0 || job.height <= 0) {
        continue;
      }
      const dstVa = BigInt(job.dstCpuVa ?? 0);
      if (dstVa === 0n) continue;

      const raw = await this.#gpu.readbackTexture(
        slot.id,
        job.texId,
        job.x,
        job.y,
        job.width,
        job.height,
        job.mip,
        job.layer,
      );
      if (!raw || raw.byteLength === 0 || slot.stopRequested || this.#slots.get(slot.id) !== slot) {
        continue;
      }

      const bpp = Math.max(
        1,
        Math.floor(raw.byteLength / Math.max(1, job.width * job.height)) || job.bpp || 4,
      );
      const tightRowBytes = job.width * bpp;
      const outRowStride = job.rowStride > 0 ? job.rowStride : tightRowBytes;
      const mirrorX = (job.flags & 0x04) !== 0;
      const mirrorY = (job.flags & 0x08) !== 0;

      let outBytes: Uint8Array;
      if (!mirrorX && !mirrorY && outRowStride === tightRowBytes) {
        outBytes = raw;
      } else {
        outBytes = new Uint8Array(outRowStride * job.height);
        for (let row = 0; row < job.height; row += 1) {
          const srcRow = mirrorY ? job.height - 1 - row : row;
          const srcOff = srcRow * tightRowBytes;
          const dstOff = row * outRowStride;
          if (!mirrorX) {
            outBytes.set(raw.subarray(srcOff, srcOff + tightRowBytes), dstOff);
          } else {
            for (let col = 0; col < job.width; col += 1) {
              const sIdx = srcOff + (job.width - 1 - col) * bpp;
              const dIdx = dstOff + col * bpp;
              for (let c = 0; c < bpp; c += 1) {
                outBytes[dIdx + c] = raw[sIdx + c]!;
              }
            }
          }
        }
      }

      const maxWrite =
        typeof job.dstMaxBytes === 'number' && job.dstMaxBytes > 0
          ? Math.min(outBytes.byteLength, job.dstMaxBytes)
          : outBytes.byteLength;
      if (maxWrite <= 0) continue;

      const ptr = emu._malloc(maxWrite);
      if (ptr === 0) continue;
      try {
        new Uint8Array(emu.wasmMemory.buffer, ptr, maxWrite).set(
          maxWrite === outBytes.byteLength ? outBytes : outBytes.subarray(0, maxWrite),
        );
        emu._wasmnx_emu_video_write_guest_bytes(dstVa, BigInt(ptr), maxWrite);
      } finally {
        emu._free(ptr);
      }
    }
  }

  #checkSlotFatalError(slot: GuestProcessSlot): boolean {
    if (this.#fatalError) return true;
    const emu = slot.emu;
    if (typeof emu._wasmnx_emu_fatal_error_json !== 'function') {
      return false;
    }
    const ptr = Number(emu._wasmnx_emu_fatal_error_json());
    if (ptr === 0) return false;
    const raw = emu.UTF8ToString(ptr).trim();
    if (!raw) return false;
    try {
      const parsed = JSON.parse(raw) as {
        codeText?: string;
        rawHex?: string;
        module?: number;
        description?: number;
        policy?: number;
        programId?: string;
        pc?: string;
        lr?: string;
        sp?: string;
        startAddress?: string;
        backtrace?: string[];
      };
      const codeText = parsed.codeText || '2000-0000';
      const rawHex = parsed.rawHex || '0x00000000';
      const programId = (parsed.programId || slot.titleIdHex || '0000000000000000').toUpperCase();
      const nonZeroHex = (v: string | undefined): string | null =>
        v && v !== '0x0' && v !== '0x00000000' ? v : null;
      const fwVer = this.#vault.getSummary().firmwareDisplayVersion ?? null;
      this.#fatalError = {
        codeText,
        rawHex,
        module: parsed.module ?? 0,
        description: parsed.description ?? 0,
        policy: parsed.policy ?? 0,
        programId,
        processName: slot.name,
        slotId: slot.id,
        firmwareVersion: fwVer,
        pc: nonZeroHex(parsed.pc),
        lr: nonZeroHex(parsed.lr),
        sp: nonZeroHex(parsed.sp),
        startAddress: nonZeroHex(parsed.startAddress),
        backtrace: Array.isArray(parsed.backtrace) ? parsed.backtrace.slice(0, 16) : [],
      };
      this.#appendLog(
        'SYS',
        'error',
        `System Fatal Error ${codeText} (${rawHex}) in ${slot.name} [Program ${programId}]${this.#fatalError.pc ? ` at PC=${this.#fatalError.pc}` : ''}. Backtrace: ${this.#fatalError.backtrace.join(' ') || 'none'}`,
      );
      this.#cleanupAfterCrash({ preserveError: false, preserveFatal: true });
      this.#emitTelemetry();
      return true;
    } catch {
      return false;
    }
  }

  /** `mayDefer` lets a frame tick leave the GPU commands for later while a guest core writes them. */
  #drainSlotOutputs(slot: GuestProcessSlot, mayDefer = false): void {
    const emu = slot.emu;
    if (this.#checkSlotFatalError(slot)) {
      return;
    }

    if (slot.isOverlay && typeof emu._wasmnx_emu_overlay_status === 'function') {
      const mask = emu._wasmnx_emu_overlay_status();
      slot.overlayVisible = (mask & 1) !== 0;
      slot.overlayWatchingHome = (mask & 2) !== 0 || (mask & 4) !== 0;
      const toastActive = performance.now() < this.#overlayToastUntilMs;
      const nextComposited =
        slot.overlayVisible || slot.overlayWatchingHome || this.#overlayLogoActive || toastActive;
      const nextOpen = slot.overlayWatchingHome;
      let changed = false;
      if (nextComposited !== this.#overlayComposited) {
        this.#overlayComposited = nextComposited;
        this.#gpu?.setOverlaySlot('overlay', nextComposited);
        this.#gpu?.compositeNow();
        changed = true;
      }
      if (nextOpen !== this.#overlayOpen) {
        this.#overlayOpen = nextOpen;
        changed = true;
      }
      if (changed) {
        this.#emitTelemetry();
      }
    }

    const homeBlockState = this.#getHomeButtonBlockState();
    const homeBlockMask =
      (homeBlockState.shortBlocked ? 1 : 0) | (homeBlockState.longBlocked ? 2 : 0);
    if (homeBlockMask !== this.#lastHomeBlockMask) {
      this.#lastHomeBlockMask = homeBlockMask;
      this.#emitTelemetry();
    }

    this.#drainSlotGpu(slot, mayDefer);
    this.#drainSlotLogs(slot);
  }

  #drainSlotGpu(slot: GuestProcessSlot, mayDefer: boolean): void {
    const emu = slot.emu;
    // The main thread can only wait for a lock by spinning, so a tick skips a few turns first.
    if (mayDefer && slot.deferredGpuDrains < 3 && emu._wasmnx_emu_gpu_drain_ready?.() === 0) {
      slot.deferredGpuDrains += 1;
      return;
    }
    slot.deferredGpuDrains = 0;
    const gpuBytes = emu._wasmnx_emu_drain_gpu_cmds();
    if (gpuBytes < 0) return;
    const gpuBank = emu._wasmnx_emu_last_gpu_bank?.() ?? 0;
    try {
      if (gpuBytes > 16 && this.#gpu && this.#gpu.isReady) {
        const gpuPtr = Number(
          emu._wasmnx_emu_gpu_cmds_ptr_bank
            ? emu._wasmnx_emu_gpu_cmds_ptr_bank(gpuBank)
            : emu._wasmnx_emu_gpu_cmds_ptr(),
        );
        const ramBytes = new Uint8Array(emu.wasmMemory.buffer);
        const prevFrames = this.#gpu.getStats().frameCount;
        try {
          this.#gpu.setActiveSlot(slot.id);
          this.#gpu.executeStream(emu.wasmMemory.buffer, ramBytes, gpuPtr, gpuBytes);
          const presented = this.#gpu.getStats().frameCount - prevFrames;
          if (presented > 0 && slot.id === 'game' && !slot.firstFramePresented) {
            slot.firstFramePresented = true;
            if (this.#overlayLogoActive && slot.nacpLogoHandling === 0) {
              this.#hideOverlayBootLogo(false);
            }
          }
          if (slot.id === this.#foregroundSlotId) {
            for (let i = 0; i < presented; i += 1) {
              this.#countPresentedFrame();
            }
          }
        } catch (err) {
          const msg = this.#formatError(err);
          this.#handleGpuError(`executeStream fault (${slot.id}): ${msg}`);
        }
      }
    } finally {
      emu._wasmnx_emu_gpu_drain_complete?.(gpuBank);
    }
  }

  #drainSlotLogs(slot: GuestProcessSlot): void {
    const emu = slot.emu;
    const logCount = emu._wasmnx_emu_log_count();
    while (slot.lastLogCursor < logCount) {
      const line = emu.UTF8ToString(Number(emu._wasmnx_emu_get_log(slot.lastLogCursor))).trim();
      slot.lastLogCursor += 1;
      if (line.length === 0) continue;
      const isCrashLine =
        line.startsWith('[fatal:') ||
        line.startsWith('[svcBreak]') ||
        line.startsWith('[cpu] Unresolved') ||
        line.startsWith('[cpu] MemFault') ||
        line.startsWith('[cpu] Exception') ||
        line.startsWith('[mem] READ') ||
        line.startsWith('[mem] WRITE');
      if (isCrashLine) {
        slot.lastGuestCrashLine = line;
        this.#appendLog('SVC', 'error', `[${slot.id}] ${line}`);
        continue;
      }
      if (!this.#inspectorVisible && !this.#devMode) {
        continue;
      }
      if (!this.#verboseTrace && line.startsWith('[lm] File not found:')) {
        continue;
      }
      this.#appendLog('SVC', 'info', slot.isOverlay ? `[overlay] ${line}` : line);
    }
  }

  #tickActiveSlot(
    slot: GuestProcessSlot,
    receivesInput: boolean,
  ): void {
    const emu = slot.emu;
    // Only the slot bound to the HID driver holds live pad state; the others publish neutral samples.
    emu._wasmnx_emu_publish_pads();
    if (receivesInput) {
      if (this.#touchActive || this.#touchDirty) {
        emu._wasmnx_emu_set_touch_input?.(this.#touchActive ? 1 : 0, this.#touchX, this.#touchY);
        this.#touchDirty = false;
      }
    }

    if (slot.id === this.#foregroundSlotId || slot.isOverlay) {
      emu._wasmnx_emu_set_audio_buffered?.(this.#audio.bufferedFrames);
    }
    emu._wasmnx_emu_signal_vsync();
    emu._wasmnx_emu_poll_scheduler(1);
    if (slot.multicore) {
      slot.activeThreadCount = emu._wasmnx_emu_thread_count();
      slot.multicore.wakeAllCores();
    }
    this.#drainSlotOutputs(slot, slot.multicore !== null);

    // Sync guest-mutated System Settings back to browser store & other live slots
    if (
      typeof emu._wasmnx_emu_settings_dirty === 'function' &&
      typeof emu._wasmnx_emu_get_settings_json === 'function' &&
      emu._wasmnx_emu_settings_dirty() === 1
    ) {
      const jsonPtr = Number(emu._wasmnx_emu_get_settings_json());
      if (jsonPtr !== 0) {
        const rawJson = emu.UTF8ToString(jsonPtr);
        if (this.#settingsStore.applyFromGuestJson(rawJson)) {
          this.#pushSettingsToAllSlots(slot.id);
          this.#appendLog('SYS', 'info', 'Persisted system settings updated by guest.');
        }
      }
    }

    // Persist SaveData when guest writes / commits
    if (typeof emu._wasmnx_emu_savedata_dirty === 'function' && emu._wasmnx_emu_savedata_dirty() === 1) {
      this.#scheduleSaveFlush(slot);
    }

    // Drain HostWindowEvents emitted by Horizon AM services
    if (typeof emu._wasmnx_emu_pop_host_window_event === 'function') {
      for (let i = 0; i < 8; i += 1) {
        const ev = emu._wasmnx_emu_pop_host_window_event();
        if (ev === 0) break;
        if (ev === 1 && this.#slots.has('qlaunch') && this.#foregroundSlotId !== 'qlaunch') {
          this.#switchForegroundSlot('qlaunch', true);
        } else if (ev === 2) {
          const appLeaf = this.#getApplicationSubtreeLeaf();
          if (appLeaf && this.#foregroundSlotId !== appLeaf.id) {
            this.#switchForegroundSlot(appLeaf.id, true);
          }
        } else if (ev === 3 && this.#slots.has('game')) {
          this.closeRunningGame();
        } else if (ev === 4 && (slot.id === 'subapplet' || slot.id === 'applet')) {
          this.#completeLibraryAppletExit(slot, 0);
        } else if (ev === 4 && (this.#slots.has('subapplet') || this.#slots.has('applet'))) {
          const app = this.#slots.get('subapplet') ?? this.#slots.get('applet');
          if (app) this.#completeLibraryAppletExit(app, 0);
        } else if (ev === 6) {
          // HostWindowEvent::StartupLogoDisappeared from overlayDisp (cmd 71)
          this.#clearOverlayLogoState();
          const game = this.#slots.get('game');
          if (game && !game.stopRequested && !game.exited) {
            game.emu._wasmnx_emu_push_applet_message?.(95); // AppletMessage::StartupLogoDisappeared
            this.#scheduleSlotPump(game);
          }
          this.#emitTelemetry();
        } else if (ev === 7 && slot.id === 'game') {
          // HostWindowEvent::ApplicationNotifyRunning from game (IApplicationFunctions::NotifyRunning)
          this.#hideOverlayBootLogo(false);
        }
      }
    }

    // Handle Home Menu launching an application
    if (
      slot.id === 'qlaunch' &&
      typeof emu._wasmnx_emu_requested_launch_title_id === 'function'
    ) {
      const requestedTid = emu._wasmnx_emu_requested_launch_title_id();
      if (requestedTid !== 0n && requestedTid !== slot.pendingLaunchTitleId) {
        slot.pendingLaunchTitleId = requestedTid;
        emu._wasmnx_emu_clear_requested_launch_title_id?.();
        let chosenUid: string | null = null;
        if (typeof emu._wasmnx_emu_consume_requested_launch_user_uid === 'function') {
          const uidPtr = Number(emu._wasmnx_emu_consume_requested_launch_user_uid());
          if (uidPtr !== 0) {
            chosenUid = normalizeAccountUidHex(emu.UTF8ToString(uidPtr));
          }
        }
        if (chosenUid) {
          this.#settingsStore.setActiveAccount(chosenUid);
          this.#pushSettingsToAllSlots();
        }
        const tidHex = requestedTid.toString(16).toUpperCase().padStart(16, '0');
        this.#appendLog(
          'SYS',
          'info',
          `Home Menu requested launch for title ${tidHex}${chosenUid ? ` (profile ${chosenUid.slice(-6)})` : ''}.`,
        );
        void this.#handleAppletRequestedLaunch(tidHex, chosenUid).finally(() => {
          slot.pendingLaunchTitleId = 0n;
        });
      }
    }

    // Handle caller (qlaunch, game, OR parent applet like My Page / starter) launching an LLE Library Applet
    if (
      !this.#pendingAppletSwitch &&
      (slot.id === 'qlaunch' || slot.id === 'game' || slot.id === 'applet') &&
      typeof emu._wasmnx_emu_pop_pending_applet === 'function'
    ) {
      const appletId = emu._wasmnx_emu_pop_pending_applet();
      if (appletId !== 0) {
        const appletMode = emu._wasmnx_emu_pending_applet_mode?.() ?? 0;
        const suspendCaller = (emu._wasmnx_emu_pending_applet_suspend_caller?.() ?? 0) !== 0;
        const woundBytes = emu._wasmnx_emu_take_wound_state();
        if (woundBytes > 0) {
          const ptr = Number(emu._wasmnx_emu_wound_state_ptr());
          slot.woundState = new Uint8Array(emu.wasmMemory.buffer, ptr, woundBytes).slice();
        }
        const targetApplet = HORIZON_APPLET_ID_MAP[appletId];
        const inData: Uint8Array[] = [];
        if (
          typeof emu._wasmnx_emu_pending_applet_in_data_count === 'function' &&
          typeof emu._wasmnx_emu_pending_applet_in_data_ptr === 'function' &&
          typeof emu._wasmnx_emu_pending_applet_in_data_size === 'function'
        ) {
          const count = emu._wasmnx_emu_pending_applet_in_data_count();
          for (let i = 0; i < count; i += 1) {
            const ptr = Number(emu._wasmnx_emu_pending_applet_in_data_ptr(i));
            const sz = emu._wasmnx_emu_pending_applet_in_data_size(i);
            if (ptr !== 0 && sz > 0) {
              inData.push(new Uint8Array(emu.wasmMemory.buffer, ptr, sz).slice());
            }
          }
        }
        if (
          targetApplet &&
          (isWebKitAppletProgramId(targetApplet.programId) ||
            (this.#firmware && this.#prodKeysText))
        ) {
          this.#pendingAppletSwitch = true;
          this.#appendLog(
            'SYS',
            'info',
            `Launching library applet ${targetApplet.label} from ${slot.name} (id=0x${appletId.toString(16)}, mode=${appletMode}, ${this.#formatAppletBuffersSummary(inData, targetApplet.programId, 'InData')}).`,
          );
          void this.bootFirmwareApplet(targetApplet.programId, targetApplet.label, {
            callerInData: inData,
            callerSlotId: slot.id,
            callerAppletId: slot.isApplication ? 1 : 3,
            callerProgramId: slot.programId || HOME_MENU_PROGRAM_ID,
            libraryAppletMode: appletMode,
            suspendCallerOutOfFocus: suspendCaller,
            keepExistingSlots: true,
          });
        } else {
          this.#appendLog(
            'SYS',
            'warn',
            `Requested library applet id=0x${appletId.toString(16)} is unavailable; returned immediately.`,
          );
          if (this.#relaunchWoundCaller(slot, 0, [])) return;
          this.#completeAppletOn(emu, 0, []);
        }
      }
    }

    // Bridge interactive library applet channels (e.g. swkbd TextCheckCallback)
    if (slot.id === 'applet' || slot.id === 'subapplet') {
      this.#bridgeInteractiveAppletChannels(slot);
    }

    // Handle Library Applet requesting clean exit back to its suspended caller
    if (
      (slot.id === 'applet' || slot.id === 'subapplet') &&
      !slot.exited &&
      typeof emu._wasmnx_emu_applet_exit_requested === 'function' &&
      emu._wasmnx_emu_applet_exit_requested() === 1
    ) {
      this.#completeLibraryAppletExit(slot, 0);
      return;
    }

    slot.presents.nextFrame();
    this.#scheduleSlotPump(slot);
  }

  /** Holds a guest that presented for as long as its frame stays up, unless it is already behind. */
  #waitForFrame(slot: GuestProcessSlot, resume: (hadTime: boolean) => void): void {
    const startedAt = performance.now();
    slot.presents.present(slot.emu._wasmnx_emu_present_interval(), () => {
      resume(performance.now() - startedAt >= SPARE_FRAME_TIME_MS);
    });
  }

  #wakeReplayWaiters(slot: GuestProcessSlot): void {
    for (const wake of slot.replayWaiters.splice(0)) wake();
  }

  /** Waits until the replay thread has put this frame into the command stream. */
  async #untilGpuFrameReady(slot: GuestProcessSlot, frame: number): Promise<void> {
    const { emu } = slot;
    while (!slot.stopRequested && emu._wasmnx_emu_gpu_frame_ready?.(frame) === 0) {
      await new Promise<void>((resolve) => slot.replayWaiters.push(resolve));
    }
  }

  get hidDriver(): HidDriver {
    return this.#hid;
  }

  setVirtualPadInput(state: Readonly<VirtualPadState>): void {
    this.#hid.setVirtualInput(state);
    // A short Home tap must reach the loop even while it is slowed down.
    this.#wakeVsyncTick();
  }

  setTouchInput(active: boolean, x: number, y: number): void {
    const cx = Math.max(0, Math.min(1279, Math.round(x)));
    const cy = Math.max(0, Math.min(719, Math.round(y)));
    const changed = this.#touchActive !== active || (active && (this.#touchX !== cx || this.#touchY !== cy));
    this.#touchActive = active;
    this.#touchX = cx;
    this.#touchY = cy;
    if (changed) {
      this.#touchDirty = true;
      const target = this.#getInputTargetSlot();
      if (this.#runMode === 'guest' && !this.#paused && target) {
        target.emu._wasmnx_emu_set_touch_input?.(active ? 1 : 0, cx, cy);
        this.#touchDirty = false;
      }
    }
  }

  togglePause(): void {
    if (this.#runMode === 'idle') {
      return;
    }
    this.#paused = !this.#paused;
    for (const slot of this.#slots.values()) {
      slot.multicore?.setPaused(this.#paused || slot.suspended);
    }
    if (this.#paused) {
      void this.#audio.pause();
    } else {
      void this.#audio.resume();
      const fg = this.#getForegroundSlot();
      if (fg) this.#scheduleSlotPump(fg);
      const ov = this.#slots.get('overlay');
      if (ov) this.#pumpOverlay(ov);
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
    this.#loadedModules = this.#loadedModules.filter((m) => m.format === 'FW');
    for (const listener of this.#moduleListeners) {
      listener(this.#loadedModules);
    }
    this.#runMode = 'idle';
    this.#paused = false;
    this.#fps = 0;
    this.#errorMessage = null;
    this.#fatalError = null;
    this.#handlingFatalGpuError = false;
    this.#lastLogKey = '';
    this.#lastLogBase = '';
    this.#lastLogRepeat = 0;
    void this.#audio.stop();
    this.#appendLog('SYS', 'info', 'Runtime state reset.');
    this.#emitTelemetry();
  }

  stopGuestThreads(): void {
    this.#clearPendingTimers();
    this.#closeMacrotaskChannel();
    this.#pendingAppletSwitch = false;
    this.#activeWebApplet = null;
    this.#overlayOpen = false;
    this.#overlayComposited = false;
    this.#overlayBooting = false;
    this.#lastHomeBlockMask = 0;
    this.#clearOverlayLogoState();
    for (const slotId of Array.from(this.#slots.keys())) {
      this.#destroySlot(slotId);
    }
    this.#foregroundSlotId = null;
    this.#partialAppletSlotId = null;
    this.#captureLastForeground = null;
    this.#captureLastApplication = null;
    this.#captureCallerApplet = null;
    this.#devCapturedNsos = [];
    this.#gpu?.setPartialSlot(null, false);
    this.#gpu?.setOverlaySlot(null, false);
    this.#gpu?.resetGuestResources();
  }

  #drainSlotAudioPcm(slot: GuestProcessSlot | null, keepSamples: boolean): Float32Array | null {
    if (!slot || slot.stopRequested || slot.suspended || slot.exited) {
      return null;
    }
    const emu = slot.emu;
    let firstChunk: Float32Array | null = null;
    let chunks: Float32Array[] | null = null;
    let totalSamples = 0;

    for (let iter = 0; iter < 8; iter += 1) {
      const audioFrames = emu._wasmnx_emu_drain_audio_f32(2048);
      if (audioFrames <= 0) break;
      if (!keepSamples || this.#muted) continue;
      const audioPtr = Number(emu._wasmnx_emu_audio_ptr());
      const copy = new Float32Array(emu.wasmMemory.buffer, audioPtr, audioFrames * 2).slice();
      totalSamples += copy.length;
      if (!firstChunk) {
        firstChunk = copy;
      } else {
        if (!chunks) chunks = [firstChunk];
        chunks.push(copy);
      }
    }

    if (!keepSamples || this.#muted || totalSamples === 0) {
      return null;
    }
    if (!chunks) {
      return firstChunk;
    }
    const merged = new Float32Array(totalSamples);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }
    return merged;
  }

  #mixAndFlushAudio(
    fg: GuestProcessSlot | null,
    ov: GuestProcessSlot | null,
    caller: GuestProcessSlot | null = null,
  ): void {
    const fgPcm = this.#drainSlotAudioPcm(fg, true);
    const callerPcm =
      caller && caller !== fg && !caller.suspended ? this.#drainSlotAudioPcm(caller, true) : null;
    const ovPcm = this.#drainSlotAudioPcm(ov, this.#overlayOpen || this.#overlayComposited);

    const active = [fgPcm, callerPcm, ovPcm].filter((b): b is Float32Array => b !== null);
    if (active.length === 0) return;
    if (active.length === 1) {
      this.#audio.writeInterleavedPcm(active[0]!);
      return;
    }
    let maxLen = 0;
    for (const buf of active) {
      if (buf.length > maxLen) maxLen = buf.length;
    }
    const mixed = new Float32Array(maxLen);
    for (let i = 0; i < maxLen; i += 1) {
      let sum = 0;
      for (const buf of active) {
        if (i < buf.length) sum += buf[i]!;
      }
      mixed[i] = Math.max(-1, Math.min(1, sum));
    }
    this.#audio.writeInterleavedPcm(mixed);
  }

  #startVsyncLoop(): void {
    if (this.#vsyncTick) {
      return;
    }
    this.#fpsWindowStart = performance.now();

    const tick = (now: number): void => {
      try {
        const guestActive = this.#runMode === 'guest' && !this.#paused;
        this.#hid.bindTarget(guestActive ? (this.#getInputTargetSlot()?.padTarget ?? null) : null);
        this.#hid.poll();
        this.#hid.trackAssignment();
        this.#hid.updateRumble(now);
        if (this.#hid.homePressed) {
          if (this.#gamepadHomeDownAtMs === null) {
            this.#gamepadHomeDownAtMs = now;
            this.#gamepadHomeLongFired = false;
          } else if (!this.#gamepadHomeLongFired && now - this.#gamepadHomeDownAtMs >= 650) {
            this.#gamepadHomeLongFired = true;
            this.pressHomeLong();
          }
        } else if (this.#gamepadHomeDownAtMs !== null) {
          const wasLong = this.#gamepadHomeLongFired;
          this.#gamepadHomeDownAtMs = null;
          this.#gamepadHomeLongFired = false;
          if (!wasLong) {
            this.pressHomeShort();
          }
        }

        if (this.#runMode === 'guest' && !this.#paused) {
          const fg = this.#getForegroundSlot();
          const ov = this.#slots.get('overlay') ?? null;
          const ql = this.#slots.get('qlaunch') ?? null;
          let activeCaller: GuestProcessSlot | null = null;

          if (fg && !fg.stopRequested && !fg.suspended && !fg.exited) {
            this.#tickActiveSlot(fg, !this.#overlayOpen);
          }
          // Step caller underneath a library applet while active in OutOfFocus (or interactive-awake)
          if (fg && (fg.id === 'applet' || fg.id === 'subapplet') && fg.callerSlotId) {
            const caller = this.#slots.get(fg.callerSlotId) ?? null;
            if (caller && caller !== fg && caller !== ql && this.#isSlotRunnable(caller)) {
              activeCaller = caller;
              this.#tickActiveSlot(caller, false);
              this.#bridgeInteractiveAppletChannels(fg);
            }
          }
          // Allow background qlaunch to process AM messages (e.g. DetectShortPressingHomeButton
          // or FloatingApplicationDetected) while woken temporarily.
          if (ql && ql !== fg && this.#isSlotRunnable(ql)) {
            this.#tickActiveSlot(ql, false);
            if (fg && (fg.id === 'applet' || fg.id === 'subapplet') && fg.callerSlotId === 'qlaunch') {
              this.#bridgeInteractiveAppletChannels(fg);
            }
          }
          if (ov && !ov.stopRequested && !ov.suspended && !ov.exited) {
            this.#tickActiveSlot(ov, this.#overlayOpen);
          }
          this.#mixAndFlushAudio(fg, ov, activeCaller);
        }

        const elapsed = now - this.#fpsWindowStart;
        if (elapsed >= 500) {
          this.#fps = Math.round((this.#fpsFrameAccum * 1000) / elapsed);
          this.#fpsFrameAccum = 0;
          this.#fpsWindowStart = now;
          this.#emitTelemetry(true);
        }
      } catch (err) {
        this.#appendLog('SYS', 'error', `VSync tick fault: ${this.#formatError(err)}`);
      }

      this.#scheduleVsyncTick();
    };

    this.#vsyncTick = tick;
    this.#scheduleVsyncTick();
  }

  #onFrameSignal(now: number, isDisplayFrame: boolean): void {
    if (isDisplayFrame) {
      this.#rafId = 0;
      this.#frameClock.noteDisplayFrame(now);
    }
    if (this.#frameClock.take(now, isDisplayFrame)) {
      this.#vsyncTick?.(now);
      return;
    }
    this.#scheduleVsyncTick();
  }

  /** The loop runs per frame while a guest does, and otherwise only often enough to notice input. */
  #scheduleVsyncTick(): void {
    const tick = this.#vsyncTick;
    if (!tick) return;
    const perFrame =
      this.#runMode === 'guest' && (!this.#paused || this.#hid.getLastSnapshot().gamepadConnected);
    window.clearTimeout(this.#idleTickTimer);
    this.#idleTickTimer = 0;
    if (perFrame) {
      this.#rafId ||= requestAnimationFrame((now) => this.#onFrameSignal(now, true));
      if (this.#frameClock.locked || document.hidden) return;
      this.#idleTickTimer = window.setTimeout(() => {
        this.#idleTickTimer = 0;
        this.#onFrameSignal(performance.now(), false);
      }, this.#frameClock.delay(performance.now()));
    } else {
      this.#idleTickTimer = window.setTimeout(() => {
        this.#idleTickTimer = 0;
        tick(performance.now());
      }, 250);
    }
  }

  /** Runs the next tick on the next frame when the loop has slowed down. */
  #wakeVsyncTick(): void {
    if (this.#idleTickTimer === 0 || !this.#vsyncTick) return;
    this.#cancelVsyncTick();
    this.#idleTickTimer = 0;
    this.#rafId ||= requestAnimationFrame((now) => this.#onFrameSignal(now, true));
  }

  #cancelVsyncTick(): void {
    if (this.#rafId !== 0) cancelAnimationFrame(this.#rafId);
    if (this.#idleTickTimer !== 0) window.clearTimeout(this.#idleTickTimer);
    this.#rafId = 0;
    this.#idleTickTimer = 0;
  }

  #recordPhaseTiming(phase: string, elapsedMs: number): void {
    const rounded = Math.round(elapsedMs);
    this.#phaseTimingsMs[phase] = rounded;
    if (this.#devMode) {
      let heapBytes = 0;
      for (const slot of this.#slots.values()) {
        heapBytes += slot.emu.wasmMemory.buffer.byteLength;
      }
      const heapMb = (heapBytes / (1024 * 1024)).toFixed(1);
      this.#appendLog('DEV', 'info', `phase=${phase} elapsed=${rounded}ms heap=${heapMb}MiB`);
    }
  }

  #countPresentedFrame(): void {
    this.#fpsFrameAccum += 1;
    if (!this.#firstPresentLogged && this.#runMode === 'guest' && this.#bootStartedAtMs > 0) {
      this.#firstPresentLogged = true;
      this.#recordPhaseTiming('first_present', performance.now() - this.#bootStartedAtMs);
      this.#scheduleFrameTraces();
      this.#scheduleThreadReports();
    }
  }

  #upsertModule(info: LoadedModuleInfo): void {
    const idx = this.#loadedModules.findIndex(
      (m) => m.fileName === info.fileName && m.buildIdHex === info.buildIdHex,
    );
    if (idx >= 0) {
      this.#loadedModules[idx] = info;
    } else {
      this.#loadedModules = [info, ...this.#loadedModules].slice(0, 64);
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

  /** `periodic` marks the regular report, as opposed to one made because something changed. */
  #emitTelemetry(periodic = false): void {
    // Leaving idle or pause is always reported, so this also gets the loop back to full rate.
    if (!periodic) this.#wakeVsyncTick();
    const snapshot = this.getTelemetry();
    for (const listener of this.#telemetryListeners) {
      listener(snapshot, periodic);
    }
  }

  /**
   * Frees guest memory, workers and GPU resources when the page goes away. The browser can keep an
   * unloaded document for long, and after a few reloads the leftovers made it collect garbage nonstop.
   */
  #releasePage(): void {
    this.#flushAllSavesNow();
    const slots = [...this.#slots.values()];
    this.destroy();
    for (const slot of slots) this.#finalizeSlotDisposal(slot);
  }

  destroy(): void {
    this.#cancelVsyncTick();
    this.#vsyncTick = null;
    this.#bootGeneration += 1;
    this.#terminateWorkerPool();
    this.stopGuestThreads();
    this.#closeMacrotaskChannel();
    this.#unsubGameOverrides();
    this.#unsubSettings?.();
    this.#unsubSettings = null;
    this.#settingsStore.destroy();
    this.#hid.detach(window);
    if (typeof window !== 'undefined' && this.#audioUnlockHandler) {
      window.removeEventListener('pointerdown', this.#audioUnlockHandler);
      window.removeEventListener('keydown', this.#audioUnlockHandler);
      this.#audioUnlockHandler = null;
    }
    if (typeof window !== 'undefined' && this.#pageHideHandler) {
      window.removeEventListener('pagehide', this.#pageHideHandler);
      this.#pageHideHandler = null;
    }
    if (typeof document !== 'undefined' && this.#visibilityHandler) {
      document.removeEventListener('visibilitychange', this.#visibilityHandler);
      this.#visibilityHandler = null;
    }
    void this.#audio.stop();
    if (this.#gpu) {
      this.#gpu.setErrorCallback(null);
      this.#gpu.destroy();
      this.#gpu = null;
    }
    this.#firmware = null;
    this.#firmwareManifest = null;
    this.#preloadedFirmware = null;
    this.#stagedNspPair = null;
    this.#devCapturedNsos = [];
    this.#loadedModules = [];
    this.#logs = [];
    this.#aotCachedEntries = [];
    this.#saveSummaries = [];
    this.#telemetryListeners.clear();
    this.#logListeners.clear();
    this.#moduleListeners.clear();
  }
}
