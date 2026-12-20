import type { JSX } from 'preact';
import { useCallback, useEffect, useRef, useState } from 'preact/hooks';
import {
  COMPAT_ACCEPTED_STORAGE_KEY,
  EmulatorHost,
  GPU_BACKEND_STORAGE_KEY,
  type GpuBackendKind,
  type LoadedModuleInfo,
  type LogEntry,
  type PlatformCapabilities,
  type TelemetrySnapshot,
} from '../runtime/emulator_host';
import { BootOverlay } from './BootOverlay';
import { CompatGate } from './CompatGate';
import {
  ConsoleWorkspace,
  type SaveFeedbackNotice,
  type WorkspaceSection,
} from './ConsoleWorkspace';
import {
  IconDocked,
  IconExitFullscreen,
  IconFolder,
  IconFullscreen,
  IconHandheld,
  IconHome,
  IconInspector,
  IconMoon,
  IconOpenFile,
  IconPause,
  IconPlay,
  IconQuickSettings,
  IconReset,
  IconSettings,
  IconSun,
  IconVolume,
  IconVolumeMuted,
} from './Icons';
import { InspectorDrawer, type InspectorTab } from './InspectorDrawer';

function readCompatAccepted(): boolean {
  try {
    return (
      typeof window !== 'undefined' &&
      window.localStorage.getItem(COMPAT_ACCEPTED_STORAGE_KEY) === '1'
    );
  } catch {
    return false;
  }
}

function readExplicitSavedBackend(capabilities: PlatformCapabilities): GpuBackendKind | null {
  try {
    if (typeof window === 'undefined') {
      return null;
    }
    const saved = window.localStorage.getItem(GPU_BACKEND_STORAGE_KEY);
    if (saved === 'webgpu' && capabilities.webgpu) {
      return 'webgpu';
    }
    if (saved === 'webgl2' && capabilities.webgl2) {
      return 'webgl2';
    }
  } catch {
    // Ignore storage access restrictions.
  }
  return null;
}

function saveCompatAccepted(): void {
  try {
    if (typeof window !== 'undefined') {
      window.localStorage.setItem(COMPAT_ACCEPTED_STORAGE_KEY, '1');
    }
  } catch {
    // Ignore storage access restrictions.
  }
}

function formatGpuVendorSummary(backend: GpuBackendKind, adapter: string, initialized: boolean): string {
  const prefix = backend === 'webgl2' ? 'WebGL2' : 'WebGPU';
  if (!initialized) {
    return `${prefix} (not ready)`;
  }
  const clean = adapter.trim();
  if (!clean || clean === 'uninitialized' || clean === 'Not initialized') {
    return prefix;
  }
  const parts = clean
    .split('/')
    .map((p) => p.trim())
    .filter(Boolean)
    .map((part) => {
      const upper = part.toUpperCase();
      if (upper === 'AMD' || upper === 'NVIDIA' || upper === 'INTEL' || upper === 'APPLE' || upper === 'ARM') {
        return upper;
      }
      if (/^rdna/i.test(part)) return part.toUpperCase();
      return part.charAt(0).toUpperCase() + part.slice(1);
    });
  return `${prefix} · ${parts.join(' ')}`;
}

interface GpuInitRequest {
  backend: GpuBackendKind;
  seq: number;
  fromCompatGate: boolean;
}

export function App() {
  const hostRef = useRef<EmulatorHost | null>(null);
  if (!hostRef.current) {
    hostRef.current = new EmulatorHost(null);
  }
  const host = hostRef.current;

  const initialCaps = host.getTelemetry().capabilities;
  const initialSavedBackend = readCompatAccepted() ? readExplicitSavedBackend(initialCaps) : null;
  const initialAutoAccepted = Boolean(initialSavedBackend);

  const [compatAccepted, setCompatAccepted] = useState<boolean>(initialAutoAccepted);
  const [compatGateOpen, setCompatGateOpen] = useState<boolean>(!initialAutoAccepted);
  const [diagnosticsOnly, setDiagnosticsOnly] = useState<boolean>(false);
  const [switchingBackend, setSwitchingBackend] = useState<boolean>(false);
  const [compatError, setCompatError] = useState<string | null>(null);

  const [canvasBackendKey, setCanvasBackendKey] = useState<GpuBackendKind>(
    initialSavedBackend ?? host.getGpuBackend(),
  );
  const [canvasGen, setCanvasGen] = useState<number>(1);
  const [gpuInitRequest, setGpuInitRequest] = useState<GpuInitRequest | null>(
    initialSavedBackend
      ? { backend: initialSavedBackend, seq: 1, fromCompatGate: false }
      : null,
  );

  const [drawerOpen, setDrawerOpen] = useState<boolean>(false);
  const [activeTab, setActiveTab] = useState<InspectorTab>('console');
  const [pageSection, setPageSection] = useState<WorkspaceSection>('library');
  const [modalSection, setModalSection] = useState<WorkspaceSection | null>(null);
  const [saveNotice, setSaveNotice] = useState<SaveFeedbackNotice | null>(null);
  const [dragOver, setDragOver] = useState<boolean>(false);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);

  const [telemetry, setTelemetry] = useState<TelemetrySnapshot>(() => host.getTelemetry());
  const [logs, setLogs] = useState<readonly LogEntry[]>([]);
  const [modules, setModules] = useState<readonly LoadedModuleInfo[]>([]);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dropZoneRef = useRef<HTMLDivElement | null>(null);
  const viewportFrameRef = useRef<HTMLElement | null>(null);
  const inputFilesRef = useRef<HTMLInputElement | null>(null);
  const inputKeysRef = useRef<HTMLInputElement | null>(null);
  const inputFirmwareRef = useRef<HTMLInputElement | null>(null);
  const inputFolderRef = useRef<HTMLInputElement | null>(null);
  const inputSaveZipRef = useRef<HTMLInputElement | null>(null);
  const inputSaveFolderRef = useRef<HTMLInputElement | null>(null);
  const pendingSaveTargetRef = useRef<string | undefined>(undefined);

  // Sync Horizon theme (Basic White / Basic Black) to document root
  const uiTheme = telemetry.settings.resolved.colorSetId === 1 ? 'dark' : 'light';
  useEffect(() => {
    document.documentElement.dataset.theme = uiTheme;
  }, [uiTheme]);

  useEffect(() => {
    const unsubTelemetry = host.subscribeTelemetry((snap) => {
      setTelemetry(snap);
    });
    const unsubModules = host.subscribeModules((mods) => {
      setModules(mods);
    });

    void host.initialize({ initGpu: false });

    return () => {
      unsubTelemetry();
      unsubModules();
      host.destroy();
    };
  }, [host]);

  useEffect(() => {
    host.setInspectorVisible(drawerOpen);
    if (!drawerOpen) {
      return;
    }
    const unsubLogs = host.subscribeLogs((entries) => {
      setLogs(entries);
    });
    return () => {
      unsubLogs();
    };
  }, [host, drawerOpen]);

  useEffect(() => {
    if (!gpuInitRequest) {
      return;
    }
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }

    let cancelled = false;
    setSwitchingBackend(true);
    setCompatError(null);

    void host
      .switchGpuBackend(canvas, gpuInitRequest.backend)
      .then((stats) => {
        if (cancelled) {
          return;
        }
        setSwitchingBackend(false);
        if (stats.initialized) {
          saveCompatAccepted();
          setCompatAccepted(true);
          setCompatGateOpen(false);
          setCompatError(null);
          setDiagnosticsOnly(false);
        } else {
          const fallbackErr =
            stats.lastError?.trim() ||
            host.getTelemetry().errorMessage?.trim() ||
            `Failed to initialize ${
              gpuInitRequest.backend === 'webgl2' ? 'WebGL2 fallback' : 'WebGPU'
            } graphics backend.`;
          if (gpuInitRequest.fromCompatGate) {
            setCompatError(fallbackErr);
          }
        }
      })
      .catch((err) => {
        if (cancelled) {
          return;
        }
        setSwitchingBackend(false);
        const message =
          err instanceof Error && err.message.trim().length > 0
            ? err.message
            : 'Graphics backend initialization failed.';
        if (gpuInitRequest.fromCompatGate) {
          setCompatError(message);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [host, gpuInitRequest]);

  useEffect(() => {
    const onFullscreenChange = (): void => {
      setIsFullscreen(
        Boolean(viewportFrameRef.current && document.fullscreenElement === viewportFrameRef.current),
      );
    };
    document.addEventListener('fullscreenchange', onFullscreenChange);
    return () => document.removeEventListener('fullscreenchange', onFullscreenChange);
  }, []);

  useEffect(() => {
    if (compatGateOpen || modalSection !== null) {
      return;
    }
    const onKeyDown = (event: KeyboardEvent): void => {
      const target = event.target as HTMLElement | null;
      const isTextInput =
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable);
      if (event.key === 'Escape' && drawerOpen && window.innerWidth < 1120) {
        setDrawerOpen(false);
        return;
      }
      if (isTextInput || host.getSystemSettings().resolved.lowEndMode) {
        return;
      }
      if (event.key === 'Home') {
        event.preventDefault();
        if (event.shiftKey) {
          host.pressHomeLong();
        } else {
          host.pressHomeShort();
        }
      } else if (event.key === 'F9') {
        event.preventDefault();
        host.pressHomeLong();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [host, drawerOpen, compatGateOpen, modalSection]);

  const openCompatGate = useCallback(() => {
    host.probeCapabilities();
    setCompatError(null);
    setCompatGateOpen(true);
  }, [host]);

  const handleSelectBackend = useCallback((backend: GpuBackendKind) => {
    setDiagnosticsOnly(false);
    setCompatError(null);
    setCanvasBackendKey(backend);
    setCanvasGen((prev) => prev + 1);
    setGpuInitRequest((prev) => ({
      backend,
      seq: (prev?.seq ?? 0) + 1,
      fromCompatGate: true,
    }));
  }, []);

  const handleContinueDiagnosticsOnly = useCallback(() => {
    saveCompatAccepted();
    setCompatAccepted(true);
    setDiagnosticsOnly(true);
    setCompatError(null);
    setCompatGateOpen(false);
  }, []);

  const handleOpenGameFolderPicker = useCallback(() => {
    if (host.supportsDirectoryPicker()) {
      void host.selectNspFolder();
    } else {
      inputFolderRef.current?.click();
    }
  }, [host]);

  const handleToggleTheme = useCallback(() => {
    const isDarkNow = host.getSystemSettings().resolved.colorSetId === 1;
    host.updateSystemSettings({ themeMode: isDarkNow ? 'light' : 'dark' });
  }, [host]);

  const handleToggleOperationMode = useCallback(() => {
    const cur = host.getSystemSettings().resolved.operationMode;
    host.updateSystemSettings({ operationMode: cur === 'docked' ? 'handheld' : 'docked' });
  }, [host]);

  const handleCanvasPointer = useCallback(
    (event: JSX.TargetedPointerEvent<HTMLCanvasElement>, active: boolean): void => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const x = ((event.clientX - rect.left) / rect.width) * 1280;
      const y = ((event.clientY - rect.top) / rect.height) * 720;
      host.setTouchInput(active, x, y);
    },
    [host],
  );

  const handleToggleFullscreen = useCallback(async () => {
    if (!document.fullscreenEnabled || !viewportFrameRef.current) {
      return;
    }
    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
      } else {
        await viewportFrameRef.current.requestFullscreen();
      }
    } catch {
      // Ignore fullscreen request rejections.
    }
  }, []);

  const handleFileInputChange = (input: HTMLInputElement | null): void => {
    if (!input) return;
    const files = input.files;
    if (files && files.length > 0) {
      void host.loadFiles(Array.from(files));
      input.value = '';
    }
  };

  const handleFolderInputChange = (input: HTMLInputElement | null): void => {
    if (!input) return;
    const files = input.files;
    if (files && files.length > 0) {
      void host.mountNspFolderFiles(Array.from(files));
      input.value = '';
    }
  };

  const handleExportSave = useCallback(
    async (titleId: string): Promise<void> => {
      try {
        const res = await host.exportSaveDataZip(titleId);
        const blobBytes = new Uint8Array(res.bytes.byteLength);
        blobBytes.set(res.bytes);
        const blob = new Blob([blobBytes], { type: 'application/zip' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = res.fileName;
        document.body.appendChild(a);
        a.click();
        a.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 5000);
        setSaveNotice({
          tone: 'ok',
          text: `Exported ${res.fileName} (${res.fileCount} file${res.fileCount === 1 ? '' : 's'}).`,
        });
      } catch (err) {
        setSaveNotice({
          tone: 'err',
          text: err instanceof Error ? err.message : String(err),
        });
      }
    },
    [host],
  );

  const handleRequestImportSaveZip = useCallback((targetTitleId?: string): void => {
    pendingSaveTargetRef.current = targetTitleId;
    inputSaveZipRef.current?.click();
  }, []);

  const handleRequestImportSaveFolder = useCallback((targetTitleId?: string): void => {
    pendingSaveTargetRef.current = targetTitleId;
    inputSaveFolderRef.current?.click();
  }, []);

  const handleSaveZipInputChange = (input: HTMLInputElement | null): void => {
    if (!input) return;
    const files = input.files;
    if (!files || files.length === 0) return;
    const target = pendingSaveTargetRef.current;
    pendingSaveTargetRef.current = undefined;
    const fileList = Array.from(files);
    input.value = '';
    void (async () => {
      try {
        const res =
          fileList.length === 1
            ? await host.importSaveDataZip(fileList[0]!, target)
            : await host.importSaveDataFiles(fileList, target);
        setSaveNotice({
          tone: res.warning ? 'warn' : 'ok',
          text: `Imported ${res.fileCount} file${res.fileCount === 1 ? '' : 's'} for ${res.titleId}.${res.warning ? ` ${res.warning}` : ''}`,
        });
      } catch (err) {
        setSaveNotice({
          tone: 'err',
          text: err instanceof Error ? err.message : String(err),
        });
      }
    })();
  };

  const handleSaveFolderInputChange = (input: HTMLInputElement | null): void => {
    if (!input) return;
    const files = input.files;
    if (!files || files.length === 0) return;
    const target = pendingSaveTargetRef.current;
    pendingSaveTargetRef.current = undefined;
    const fileList = Array.from(files);
    input.value = '';
    void (async () => {
      try {
        const res = await host.importSaveDataFiles(fileList, target);
        setSaveNotice({
          tone: res.warning ? 'warn' : 'ok',
          text: `Imported ${res.fileCount} file${res.fileCount === 1 ? '' : 's'} for ${res.titleId}.${res.warning ? ` ${res.warning}` : ''}`,
        });
      } catch (err) {
        setSaveNotice({
          tone: 'err',
          text: err instanceof Error ? err.message : String(err),
        });
      }
    })();
  };

  const handleDragOver = (event: JSX.TargetedDragEvent<HTMLElement>): void => {
    event.preventDefault();
    if (!dragOver) {
      setDragOver(true);
    }
  };

  const handleDragLeave = (event: JSX.TargetedDragEvent<HTMLElement>): void => {
    if (!dropZoneRef.current?.contains(event.relatedTarget as Node | null)) {
      setDragOver(false);
    }
  };

  const handleDrop = (event: JSX.TargetedDragEvent<HTMLElement>): void => {
    event.preventDefault();
    setDragOver(false);
    const files = event.dataTransfer?.files;
    if (!files || files.length === 0) {
      return;
    }
    void host.loadFiles(Array.from(files));
  };

  const isRunning = telemetry.runMode !== 'idle';
  const lowEndMode = telemetry.settings.resolved.lowEndMode;
  const isDocked = telemetry.settings.resolved.operationMode === 'docked';
  const isDark = uiTheme === 'dark';
  const gpuCapLabel = telemetry.gpuBackend === 'webgl2' ? 'WebGL2' : 'WebGPU';
  const isInitializing =
    !telemetry.initialized ||
    (compatAccepted && switchingBackend && !compatGateOpen && !diagnosticsOnly);
  const initDetail = telemetry.initialized
    ? `Initializing ${gpuCapLabel}...`
    : telemetry.initDetail;
  const initPercent = telemetry.initialized
    ? 92
    : Math.min(88, Math.max(8, telemetry.initPercent));

  let stateLabel = 'Idle';
  let stateAttr = 'idle';
  if (isInitializing) {
    stateLabel = 'Initializing';
    stateAttr = 'booting';
  } else if (telemetry.bootProgress.active) {
    stateLabel = 'Booting';
    stateAttr = 'booting';
  } else if (telemetry.paused && telemetry.runMode !== 'idle') {
    stateLabel = 'Paused';
    stateAttr = 'paused';
  } else if (telemetry.runMode === 'guest') {
    const fgName = telemetry.processes.foregroundName;
    stateLabel = fgName
      ? `${fgName} · ${telemetry.fps} FPS`
      : `Running · ${telemetry.fps} FPS`;
    stateAttr = 'running';
  } else if (telemetry.runMode === 'self-test-loop') {
    stateLabel = `Self-Test · ${telemetry.fps} FPS`;
    stateAttr = 'self-test';
  } else if (telemetry.runMode === 'self-test-static') {
    stateLabel = 'Self-Test';
    stateAttr = 'self-test';
  }

  const showInit = isInitializing && !telemetry.bootProgress.active && !isRunning;
  const showHomePage = !isInitializing && !telemetry.bootProgress.active && !isRunning;
  const hasOverlay = telemetry.bootProgress.active || showInit;
  const fullscreenSupported = typeof document !== 'undefined' && Boolean(document.fullscreenEnabled);
  const errorText = telemetry.errorMessage?.trim() || null;

  const openSection = useCallback(
    (sec: WorkspaceSection) => {
      if (showHomePage) {
        setPageSection(sec);
      } else {
        setModalSection(sec);
      }
    },
    [showHomePage],
  );

  const gpuStatusText = diagnosticsOnly
    ? 'Diagnostics Only'
    : formatGpuVendorSummary(
        telemetry.gpuBackend,
        telemetry.gpu.adapterDescription,
        telemetry.gpu.initialized,
      );
  const fwStatusText = telemetry.vault.firmwareDisplayVersion
    ? `FW ${telemetry.vault.firmwareDisplayVersion}`
    : telemetry.vault.firmwarePersisted
      ? 'FW Ready'
      : 'No FW';
  const audioStatusText = telemetry.muted
    ? 'Muted'
    : telemetry.audio.running
      ? `${Math.round(telemetry.audio.sampleRate / 1000)} kHz`
      : 'Idle';

  const workspaceSharedProps = {
    telemetry,
    saveNotice,
    onOpenFiles: () => inputFilesRef.current?.click(),
    onLaunchHomeMenu: () => {
      void host.bootFirmwareApplet(0x0100000000001000n, 'Home Menu');
    },
    onSelectFolder: handleOpenGameFolderPicker,
    onRemountFolder: () => {
      void host.remountSavedFolder();
    },
    onRescanFolder: () => {
      void host.rescanMountedFolder();
    },
    onClearLibrary: () => {
      void host.clearCachedLibrary();
    },
    onBootVgcTitle: (titleId: string) => {
      void host.bootVgcTitle(titleId);
    },
    onBootApplet: (programId: bigint, label: string) => {
      void host.bootFirmwareApplet(programId, label);
    },
    onAddKeys: () => inputKeysRef.current?.click(),
    onForgetKeys: () => {
      void host.forgetKeys();
    },
    onAddFirmware: () => inputFirmwareRef.current?.click(),
    onForgetFirmware: () => {
      void host.forgetFirmware();
    },
    onClearAotCache: () => {
      void host.clearAotCache();
    },
    onExportSave: (titleId: string) => {
      void handleExportSave(titleId);
    },
    onImportSaveZip: handleRequestImportSaveZip,
    onImportSaveFolder: handleRequestImportSaveFolder,
    onDeleteSave: (titleId: string) => {
      setSaveNotice(null);
      void host.deleteSaveData(titleId);
    },
    onOpenCompatGate: openCompatGate,
    onUpdateSettings: (patch: Parameters<EmulatorHost['updateSystemSettings']>[0]) =>
      host.updateSystemSettings(patch),
    onResetSettings: () => host.resetSystemSettings(),
  };

  return (
    <div class="shell" id="app-shell" data-theme={uiTheme}>
      <header class="topbar">
        <div class="brand">
          <span class="wordmark">WasmNX</span>
          <span class="state-readout" id="topbar-state" data-state={stateAttr}>
            {stateLabel}
          </span>
        </div>

        <nav class="toolbar" aria-label="Runtime controls">
          <button
            type="button"
            class="icon-btn is-accent"
            id="btn-open-files"
            disabled={isInitializing}
            aria-label="Open Game File"
            data-tooltip="Open File"
            title="Open NSP, XCI, or NSO file"
            onClick={() => inputFilesRef.current?.click()}
          >
            <IconOpenFile size={18} />
          </button>

          <button
            type="button"
            class={`icon-btn ${showHomePage && pageSection === 'library' ? 'is-active' : ''}`.trim()}
            id="btn-topbar-library"
            disabled={isInitializing}
            aria-label="Game Library"
            data-tooltip="Library"
            title="Game Library & Virtual Game Cards"
            onClick={() => openSection('library')}
          >
            <IconFolder size={18} />
          </button>

          {telemetry.runMode === 'guest' && !lowEndMode && (
            <>
              <span class="toolbar-sep" aria-hidden="true" />
              <button
                type="button"
                class="icon-btn"
                id="btn-home"
                aria-label="Home Menu"
                data-tooltip="Home (Home key)"
                title="Short press HOME (Home key or Gamepad Guide)"
                onClick={() => host.pressHomeShort()}
              >
                <IconHome size={18} />
              </button>
              {(telemetry.processes.overlayAlive ||
                (telemetry.vault.keysPersisted && telemetry.vault.firmwarePersisted)) && (
                <button
                  type="button"
                  class={`icon-btn ${telemetry.processes.overlayOpen ? 'is-active' : ''}`.trim()}
                  id="btn-overlay"
                  aria-label="Quick Settings"
                  aria-pressed={telemetry.processes.overlayOpen}
                  data-tooltip="Quick Settings (F9)"
                  title="Long press HOME (F9, Shift+Home, or hold Gamepad Guide)"
                  onClick={() => host.pressHomeLong()}
                >
                  <IconQuickSettings size={18} />
                </button>
              )}
            </>
          )}

          <span class="toolbar-sep" aria-hidden="true" />

          <button
            type="button"
            class={`icon-btn ${telemetry.paused && isRunning ? 'is-active' : ''}`.trim()}
            id="btn-pause"
            disabled={!isRunning}
            aria-label={telemetry.paused ? 'Resume' : 'Pause'}
            data-tooltip={telemetry.paused ? 'Resume' : 'Pause'}
            title={telemetry.paused ? 'Resume emulation' : 'Pause emulation'}
            onClick={() => host.togglePause()}
          >
            {telemetry.paused ? <IconPlay size={18} /> : <IconPause size={18} />}
          </button>

          <button
            type="button"
            class="icon-btn"
            id="btn-reset"
            disabled={!isRunning && !telemetry.bootProgress.active}
            aria-label="Stop and Return to Library"
            data-tooltip="Stop / Return to Library"
            title="Stop emulation and return to Library"
            onClick={() => host.reset()}
          >
            <IconReset size={18} />
          </button>

          <button
            type="button"
            class={`icon-btn ${telemetry.muted ? 'is-active' : ''}`.trim()}
            id="btn-mute"
            aria-label={telemetry.muted ? 'Unmute Audio' : 'Mute Audio'}
            aria-pressed={telemetry.muted}
            data-tooltip={telemetry.muted ? 'Unmute' : 'Mute'}
            title={telemetry.muted ? 'Unmute audio' : 'Mute audio'}
            onClick={() => host.toggleMute()}
          >
            {telemetry.muted ? <IconVolumeMuted size={18} /> : <IconVolume size={18} />}
          </button>

          <button
            type="button"
            class={`icon-btn ${isFullscreen ? 'is-active' : ''}`.trim()}
            id="btn-fullscreen"
            disabled={!fullscreenSupported || showHomePage}
            aria-label={isFullscreen ? 'Exit Fullscreen' : 'Fullscreen'}
            aria-pressed={isFullscreen}
            data-tooltip={isFullscreen ? 'Exit Fullscreen' : 'Fullscreen'}
            title={isFullscreen ? 'Exit fullscreen' : 'Enter fullscreen'}
            onClick={() => {
              void handleToggleFullscreen();
            }}
          >
            {isFullscreen ? <IconExitFullscreen size={18} /> : <IconFullscreen size={18} />}
          </button>

          <span class="toolbar-sep" aria-hidden="true" />

          <button
            type="button"
            class="icon-btn"
            id="btn-topbar-theme"
            aria-label={isDark ? 'Switch to Basic White theme' : 'Switch to Basic Black theme'}
            data-tooltip={isDark ? 'Basic White' : 'Basic Black'}
            title={isDark ? 'Switch to Basic White theme' : 'Switch to Basic Black theme'}
            onClick={handleToggleTheme}
          >
            {isDark ? <IconSun size={18} /> : <IconMoon size={18} />}
          </button>

          <button
            type="button"
            class={`icon-btn ${
              (showHomePage && pageSection === 'settings') || modalSection === 'settings'
                ? 'is-active'
                : ''
            }`.trim()}
            id="btn-topbar-settings"
            disabled={isInitializing}
            aria-label="Console Settings"
            data-tooltip="Settings"
            title="Console Settings, Theme, Low-End Mode & Backend"
            onClick={() => openSection('settings')}
          >
            <IconSettings size={18} />
          </button>

          <button
            type="button"
            class={`icon-btn ${drawerOpen ? 'is-active' : ''}`.trim()}
            id="btn-toggle-drawer"
            disabled={isInitializing}
            aria-label={drawerOpen ? 'Close Inspector' : 'Open Inspector'}
            aria-expanded={drawerOpen}
            aria-controls="inspector-drawer"
            data-tooltip={drawerOpen ? 'Close Inspector' : 'Inspector'}
            title="Runtime Console Logs & GPU Inspector"
            onClick={() => setDrawerOpen((prev) => !prev)}
          >
            <IconInspector size={18} />
          </button>
        </nav>

        <input
          ref={inputFilesRef}
          type="file"
          id="input-files"
          accept=".nso,.nsp,.xci,.wasm,.keys,.txt,.zip"
          multiple
          hidden
          onChange={(event) => handleFileInputChange(event.currentTarget)}
        />
        <input
          ref={inputKeysRef}
          type="file"
          id="input-keys"
          accept=".keys,.txt"
          multiple
          hidden
          onChange={(event) => handleFileInputChange(event.currentTarget)}
        />
        <input
          ref={inputFirmwareRef}
          type="file"
          id="input-firmware"
          accept=".zip"
          hidden
          onChange={(event) => handleFileInputChange(event.currentTarget)}
        />
        <input
          ref={inputFolderRef}
          type="file"
          id="input-folder"
          {...({ webkitdirectory: '' } as Record<string, string>)}
          multiple
          accept=".nsp,.xci"
          hidden
          onChange={(event) => handleFolderInputChange(event.currentTarget)}
        />
        <input
          ref={inputSaveZipRef}
          type="file"
          id="input-save-zip"
          accept=".zip,.bin"
          multiple
          hidden
          onChange={(event) => handleSaveZipInputChange(event.currentTarget)}
        />
        <input
          ref={inputSaveFolderRef}
          type="file"
          id="input-save-folder"
          {...({ webkitdirectory: '' } as Record<string, string>)}
          multiple
          hidden
          onChange={(event) => handleSaveFolderInputChange(event.currentTarget)}
        />
      </header>

      <div class={`workspace ${drawerOpen ? '' : 'drawer-collapsed'}`.trim()} id="workspace">
        <main class="stage-column">
          <div
            ref={dropZoneRef}
            class={`stage-body ${dragOver ? 'is-dragover' : ''}`.trim()}
            id="drop-zone"
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
          >
            <div class="viewport-stage">
              <div class="viewport-measure">
                <section
                  ref={viewportFrameRef}
                  class={`viewport-frame ${hasOverlay ? 'has-overlay' : ''}`.trim()}
                  aria-label={`Nintendo Switch ${gpuCapLabel} viewport`}
                >
                  <canvas
                    key={`${canvasBackendKey}-${canvasGen}`}
                    ref={canvasRef}
                    id="gpu-canvas"
                    width={1280}
                    height={720}
                    style={{ touchAction: 'none' }}
                    onPointerDown={(event) => {
                      if (event.button !== 0 && event.pointerType === 'mouse') return;
                      event.currentTarget.setPointerCapture?.(event.pointerId);
                      handleCanvasPointer(event, true);
                    }}
                    onPointerMove={(event) => {
                      if (event.buttons === 0 && event.pointerType === 'mouse') return;
                      handleCanvasPointer(event, true);
                    }}
                    onPointerUp={(event) => {
                      handleCanvasPointer(event, false);
                    }}
                    onPointerCancel={(event) => {
                      handleCanvasPointer(event, false);
                    }}
                    onLostPointerCapture={(event) => {
                      handleCanvasPointer(event, false);
                    }}
                  />

                  {showInit && (
                    <div class="viewport-overlay" id="init-overlay" role="status" aria-live="polite">
                      <div class="init-card">
                        <div class="init-head">
                          <span class="init-spinner" aria-hidden="true" />
                          <div class="init-copy">
                            <h2 class="init-title">Initializing WasmNX</h2>
                            <p class="init-detail">{initDetail}</p>
                          </div>
                          <span class="boot-percent">{initPercent}%</span>
                        </div>
                        <div
                          class="progress-track"
                          role="progressbar"
                          aria-label="Initialization progress"
                          aria-valuemin={0}
                          aria-valuemax={100}
                          aria-valuenow={initPercent}
                        >
                          <div class="progress-fill" style={{ width: `${initPercent}%` }} />
                        </div>
                      </div>
                    </div>
                  )}

                  {telemetry.bootProgress.active && (
                    <BootOverlay
                      progress={telemetry.bootProgress}
                      onCancel={() => host.abortBoot()}
                    />
                  )}
                </section>
              </div>
            </div>

            {showHomePage && (
              <ConsoleWorkspace
                mode="page"
                section={pageSection}
                onSelectSection={setPageSection}
                {...workspaceSharedProps}
              />
            )}

            {errorText && !compatGateOpen && (
              <div class="error-toast" id="error-banner" role="alert">
                <span class="error-toast-label">Error</span>
                <span class="error-toast-text" id="error-text">
                  {errorText}
                </span>
                <button
                  type="button"
                  class="btn-inline"
                  id="btn-error-logs"
                  onClick={() => {
                    setDrawerOpen(true);
                    setActiveTab('console');
                  }}
                >
                  View Logs
                </button>
                <button
                  type="button"
                  class="btn-inline"
                  id="btn-dismiss-error"
                  onClick={() => host.clearError()}
                >
                  Dismiss
                </button>
              </div>
            )}

            <div class="drop-scrim" id="drop-scrim" aria-hidden="true">
              <span class="drop-scrim-label">Drop Switch files to load</span>
            </div>
          </div>

          <footer class="status-strip" aria-label="Emulator status bar">
            <div class="status-left" id="ryu-status-bar">
              <button
                type="button"
                class={`status-seg ${telemetry.gpuBackend === 'webgl2' ? 'is-warn' : ''}`.trim()}
                id="status-backend"
                title="Click to switch graphics backend or run compatibility check"
                onClick={openCompatGate}
              >
                {gpuStatusText}
              </button>
              <span class="status-div" aria-hidden="true" />
              <button
                type="button"
                class="status-seg"
                id="status-opmode"
                title="Click to toggle Docked / Handheld mode"
                onClick={handleToggleOperationMode}
              >
                {isDocked ? <IconDocked size={14} /> : <IconHandheld size={14} />}
                <span>{isDocked ? 'Docked' : 'Handheld'}</span>
              </button>
              <span class="status-div" aria-hidden="true" />
              <button
                type="button"
                class={`status-seg ${telemetry.vault.firmwarePersisted ? '' : 'is-muted'}`.trim()}
                id="status-firmware"
                title={
                  telemetry.vault.firmwareDisplayTitle
                    ? `${telemetry.vault.firmwareDisplayTitle} (click to manage)`
                    : 'Firmware 23.6.0 recommended (click to add)'
                }
                onClick={() => openSection('keys')}
              >
                {fwStatusText}
              </button>
              {lowEndMode && (
                <>
                  <span class="status-div" aria-hidden="true" />
                  <button
                    type="button"
                    class="status-seg is-accent"
                    id="status-lowend"
                    title="Low-End Device Mode active (Home Menu & Quick Settings disabled)"
                    onClick={() => openSection('settings')}
                  >
                    Low-End
                  </button>
                </>
              )}
            </div>

            <dl class="metric-strip">
              <div class="metric">
                <dt>FPS</dt>
                <dd id="metric-fps">{telemetry.fps}</dd>
              </div>
              <div class="metric">
                <dt>Draws</dt>
                <dd id="metric-draws">{telemetry.gpu.drawsLastFrame}</dd>
              </div>
              <div class="metric">
                <dt>Threads</dt>
                <dd id="metric-threads">{telemetry.activeThreads}</dd>
              </div>
              <div class="metric metric-hide-sm">
                <dt>Audio</dt>
                <dd id="metric-audio">{audioStatusText}</dd>
              </div>
              <div class="metric">
                <dt>Input</dt>
                <dd id="metric-gamepad">
                  {telemetry.hid.gamepadConnected ? 'Gamepad' : 'Keyboard'}
                </dd>
              </div>
            </dl>
          </footer>
        </main>

        {drawerOpen && (
          <InspectorDrawer
            activeTab={activeTab}
            onSelectTab={setActiveTab}
            telemetry={telemetry}
            logs={logs}
            modules={modules}
            onToggleDevMode={() => host.toggleDevMode()}
            onToggleDevAutoSendNso={(enabled) => host.setDevAutoSendNso(enabled)}
            onSendDevNsos={() => {
              void host.sendDevNsoCapture('manual');
            }}
            onExportDiagnostics={() => host.exportDiagnosticsJson()}
            onClearLogs={() => host.clearLogs()}
            onSelectFolder={handleOpenGameFolderPicker}
            onRemountFolder={() => {
              void host.remountSavedFolder();
            }}
            onRescanFolder={() => {
              void host.rescanMountedFolder();
            }}
            onClearLibrary={() => {
              void host.clearCachedLibrary();
            }}
            onBootVgcTitle={(titleId) => {
              void host.bootVgcTitle(titleId);
            }}
            onBootApplet={(programId, label) => {
              void host.bootFirmwareApplet(programId, label);
            }}
            onAddKeys={() => inputKeysRef.current?.click()}
            onForgetKeys={() => {
              void host.forgetKeys();
            }}
            onAddFirmware={() => inputFirmwareRef.current?.click()}
            onForgetFirmware={() => {
              void host.forgetFirmware();
            }}
            onClearAotCache={() => {
              void host.clearAotCache();
            }}
            onExportSave={(titleId) => {
              void handleExportSave(titleId);
            }}
            onImportSaveZip={handleRequestImportSaveZip}
            onDeleteSave={(titleId) => {
              setSaveNotice(null);
              void host.deleteSaveData(titleId);
            }}
            onOpenCompatGate={openCompatGate}
            onUpdateSettings={(patch) => host.updateSystemSettings(patch)}
            onResetSettings={() => host.resetSystemSettings()}
          />
        )}
      </div>

      {modalSection !== null && !showHomePage && (
        <ConsoleWorkspace
          mode="modal"
          section={modalSection}
          onSelectSection={setModalSection}
          onClose={() => setModalSection(null)}
          {...workspaceSharedProps}
        />
      )}

      {compatGateOpen && telemetry.initialized && (
        <CompatGate
          capabilities={telemetry.capabilities}
          activeBackend={telemetry.gpuBackend}
          gpuReady={telemetry.gpu.initialized}
          gpuAdapter={telemetry.gpu.adapterDescription}
          isFirstLoad={!compatAccepted}
          lowEndMode={lowEndMode}
          onToggleLowEndMode={(enabled) => host.updateSystemSettings({ lowEndMode: enabled })}
          switching={switchingBackend}
          switchError={compatError}
          onSelectBackend={handleSelectBackend}
          onContinueDiagnosticsOnly={handleContinueDiagnosticsOnly}
          onCancel={compatAccepted ? () => setCompatGateOpen(false) : undefined}
        />
      )}
    </div>
  );
}
