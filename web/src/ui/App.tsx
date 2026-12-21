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
  type PreparedSaveImport,
  type TelemetrySnapshot,
} from '../runtime/emulator_host';
import {
  isRunningStandalonePwa,
  readStoragePersistence,
  requestStoragePersistence,
  type BeforeInstallPromptEvent,
  type StoragePersistenceInfo,
} from '../runtime/storage_persistence';
import { TabInstanceLock, type TabLockState } from '../runtime/tab_lock';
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
import { SaveImportModal } from './SaveImportModal';
import { SetupWizard } from './SetupWizard';
import { WebAppletModal } from './WebAppletModal';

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
  const [wizardOpen, setWizardOpen] = useState<boolean>(false);
  const [wizardAutoChecked, setWizardAutoChecked] = useState<boolean>(false);
  const [saveNotice, setSaveNotice] = useState<SaveFeedbackNotice | null>(null);
  const [pendingSaveImport, setPendingSaveImport] = useState<PreparedSaveImport | null>(null);
  const [saveImportBusy, setSaveImportBusy] = useState<boolean>(false);
  const [saveImportError, setSaveImportError] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState<boolean>(false);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);
  const tabLockRef = useRef<TabInstanceLock | null>(null);
  const [tabLockState, setTabLockState] = useState<TabLockState>('acquiring');

  useEffect(() => {
    const lock = new TabInstanceLock(() => {
      host.stopGuestThreads();
    });
    tabLockRef.current = lock;
    const unsub = lock.subscribe((next) => setTabLockState(next));
    lock.start();
    return () => {
      unsub();
      lock.dispose();
      tabLockRef.current = null;
    };
  }, [host]);

  const [telemetry, setTelemetry] = useState<TelemetrySnapshot>(() => host.getTelemetry());
  const [logs, setLogs] = useState<readonly LogEntry[]>([]);
  const [modules, setModules] = useState<readonly LoadedModuleInfo[]>([]);
  const [storagePersistence, setStoragePersistence] = useState<StoragePersistenceInfo>({
    supported: false,
    persisted: false,
    usageBytes: null,
    quotaBytes: null,
  });
  const [deferredInstallPrompt, setDeferredInstallPrompt] =
    useState<BeforeInstallPromptEvent | null>(null);
  const [pwaInstalled, setPwaInstalled] = useState<boolean>(() => isRunningStandalonePwa());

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

  // Sync Horizon theme (Basic White / Basic Black) to document root & PWA theme-color
  const uiTheme = telemetry.settings.resolved.colorSetId === 1 ? 'dark' : 'light';
  useEffect(() => {
    document.documentElement.dataset.theme = uiTheme;
    const themeMeta = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');
    if (themeMeta) {
      themeMeta.content = uiTheme === 'dark' ? '#1c1c1c' : '#e2e2e2';
    }
  }, [uiTheme]);

  // Monitor Persistent Storage & PWA installability
  useEffect(() => {
    let active = true;
    const refreshStorage = () => {
      void readStoragePersistence().then((info) => {
        if (active) setStoragePersistence(info);
      });
    };
    refreshStorage();

    const onBeforeInstallPrompt = (event: Event) => {
      event.preventDefault();
      if (active) setDeferredInstallPrompt(event as BeforeInstallPromptEvent);
    };
    const onAppInstalled = () => {
      if (active) {
        setDeferredInstallPrompt(null);
        setPwaInstalled(true);
        // Installed PWAs get automatic persistent storage in Chromium
        void requestStoragePersistence().then((info) => {
          if (active) setStoragePersistence(info);
        });
      }
    };
    window.addEventListener('beforeinstallprompt', onBeforeInstallPrompt);
    window.addEventListener('appinstalled', onAppInstalled);
    return () => {
      active = false;
      window.removeEventListener('beforeinstallprompt', onBeforeInstallPrompt);
      window.removeEventListener('appinstalled', onAppInstalled);
    };
  }, []);

  // Re-check storage usage whenever keys, firmware, saves, or AOT cache changes
  useEffect(() => {
    void readStoragePersistence().then(setStoragePersistence);
  }, [
    telemetry.vault.keysPersisted,
    telemetry.vault.firmwarePersisted,
    telemetry.saves.length,
    telemetry.aotCachedCount,
  ]);

  const handleRequestPersistentStorage = useCallback(() => {
    void requestStoragePersistence().then((info) => {
      setStoragePersistence(info);
    });
  }, []);

  const handleInstallPwa = useCallback(() => {
    const promptEvent = deferredInstallPrompt;
    if (!promptEvent) return;
    void promptEvent.prompt().then(async () => {
      try {
        const choice = await promptEvent.userChoice;
        if (choice.outcome === 'accepted') {
          setDeferredInstallPrompt(null);
        }
      } catch {
        // Ignore dismissed prompt errors.
      }
    });
  }, [deferredInstallPrompt]);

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
    if (
      wizardAutoChecked ||
      !telemetry.initialized ||
      !compatAccepted ||
      compatGateOpen ||
      telemetry.runMode !== 'idle'
    ) {
      return;
    }
    setWizardAutoChecked(true);
    if (
      !telemetry.settings.stored.setupWizardCompleted &&
      !telemetry.vault.keysPersisted &&
      !telemetry.vault.firmwarePersisted
    ) {
      setWizardOpen(true);
    }
  }, [
    wizardAutoChecked,
    telemetry.initialized,
    telemetry.runMode,
    telemetry.settings.stored.setupWizardCompleted,
    telemetry.vault.keysPersisted,
    telemetry.vault.firmwarePersisted,
    compatAccepted,
    compatGateOpen,
  ]);

  useEffect(() => {
    if (
      compatGateOpen ||
      modalSection !== null ||
      wizardOpen ||
      pendingSaveImport !== null ||
      telemetry.activeWebApplet !== null
    ) {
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
  }, [
    host,
    drawerOpen,
    compatGateOpen,
    modalSection,
    wizardOpen,
    pendingSaveImport,
    telemetry.activeWebApplet,
  ]);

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

  const handleKeysInputChange = (input: HTMLInputElement | null): void => {
    if (!input) return;
    const files = input.files;
    if (files && files.length > 0) {
      const list = Array.from(files);
      input.value = '';
      void (async () => {
        for (const f of list) {
          await host.loadProdKeys(f);
        }
      })();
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
    async (storageKeyOrTitleId: string): Promise<void> => {
      try {
        const res = await host.exportSaveDataZip(storageKeyOrTitleId);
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

  const handleExportAllSaves = useCallback(async (): Promise<void> => {
    try {
      const res = await host.exportAllSaveDataZip();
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
        text: `Exported ${res.saveCount} save${res.saveCount === 1 ? '' : 's'} (${res.fileCount} file${res.fileCount === 1 ? '' : 's'}) to ${res.fileName}.`,
      });
    } catch (err) {
      setSaveNotice({
        tone: 'err',
        text: err instanceof Error ? err.message : String(err),
      });
    }
  }, [host]);

  const handleRequestImportSaveZip = useCallback((targetTitleId?: string): void => {
    pendingSaveTargetRef.current = targetTitleId;
    inputSaveZipRef.current?.click();
  }, []);

  const handleRequestImportSaveFolder = useCallback((targetTitleId?: string): void => {
    pendingSaveTargetRef.current = targetTitleId;
    inputSaveFolderRef.current?.click();
  }, []);

  const handlePrepareSaveImportFiles = useCallback(
    async (fileList: File[], targetStorageKey?: string): Promise<void> => {
      setSaveNotice(null);
      setSaveImportError(null);
      try {
        const prepared = await host.prepareSaveImport(fileList, targetStorageKey);
        setPendingSaveImport(prepared);
      } catch (err) {
        setSaveNotice({
          tone: 'err',
          text: err instanceof Error ? err.message : String(err),
        });
      }
    },
    [host],
  );

  const handleConfirmSaveImport = useCallback(
    async (targetTitleId: string, targetAccountUid: string | null): Promise<void> => {
      if (!pendingSaveImport || saveImportBusy) return;
      setSaveImportBusy(true);
      setSaveImportError(null);
      try {
        const res = await host.commitPreparedSaveImport(
          pendingSaveImport,
          targetTitleId,
          targetAccountUid,
        );
        setPendingSaveImport(null);
        setSaveNotice({
          tone: res.warning ? 'warn' : 'ok',
          text: `Imported ${res.fileCount} file${res.fileCount === 1 ? '' : 's'} for ${res.titleId}.${res.warning ? ` ${res.warning}` : ''}`,
        });
      } catch (err) {
        setSaveImportError(err instanceof Error ? err.message : String(err));
      } finally {
        setSaveImportBusy(false);
      }
    },
    [host, pendingSaveImport, saveImportBusy],
  );

  const handleCancelSaveImport = useCallback((): void => {
    if (saveImportBusy) return;
    setPendingSaveImport(null);
    setSaveImportError(null);
  }, [saveImportBusy]);

  const handleSaveZipInputChange = (input: HTMLInputElement | null): void => {
    if (!input) return;
    const files = input.files;
    if (!files || files.length === 0) return;
    const target = pendingSaveTargetRef.current;
    pendingSaveTargetRef.current = undefined;
    const fileList = Array.from(files);
    input.value = '';
    void handlePrepareSaveImportFiles(fileList, target);
  };

  const handleSaveFolderInputChange = (input: HTMLInputElement | null): void => {
    if (!input) return;
    const files = input.files;
    if (!files || files.length === 0) return;
    const target = pendingSaveTargetRef.current;
    pendingSaveTargetRef.current = undefined;
    const fileList = Array.from(files);
    input.value = '';
    void handlePrepareSaveImportFiles(fileList, target);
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

  const isGuestActive = telemetry.runMode === 'guest';
  const hideWordmark = isGuestActive;
  const formatGuestTitle = (): string => {
    const fgName = telemetry.processes.foregroundName?.trim() || 'Running';
    const fgVer = telemetry.processes.foregroundVersion?.trim() || null;
    const fgTid = telemetry.processes.foregroundTitleId?.trim() || null;
    const verPart = fgVer ? (fgVer.startsWith('v') || fgVer.startsWith('V') ? fgVer : `v${fgVer}`) : null;
    const base = verPart ? `${fgName} ${verPart}` : fgName;
    return fgTid ? `${base} [${fgTid}]` : base;
  };
  const guestTitle = isGuestActive ? formatGuestTitle() : null;

  let stateLabel = 'Idle';
  let stateAttr = 'idle';
  if (isInitializing) {
    stateLabel = 'Initializing';
    stateAttr = 'booting';
  } else if (telemetry.bootProgress.active && !isGuestActive) {
    stateLabel = 'Booting';
    stateAttr = 'booting';
  } else if (telemetry.paused && telemetry.runMode !== 'idle') {
    stateLabel = 'Paused';
    stateAttr = 'paused';
  } else if (isGuestActive) {
    stateLabel = 'Running';
    stateAttr = 'running';
  } else if (telemetry.runMode === 'self-test-loop' || telemetry.runMode === 'self-test-static') {
    stateLabel = 'Self-Test';
    stateAttr = 'self-test';
  }

  const showInit = isInitializing && !telemetry.bootProgress.active && !isRunning;
  const showBlockingBootOverlay =
    telemetry.bootProgress.active && !telemetry.bootProgress.immersive;
  const showImmersiveCompilePill =
    telemetry.bootProgress.active && telemetry.bootProgress.immersive;
  const showHomePage = !isInitializing && !telemetry.bootProgress.active && !isRunning;
  const hasOverlay = showBlockingBootOverlay || showInit;
  const homeShortBlocked =
    telemetry.processes.homeShortBlocked && !telemetry.processes.overlayOpen;
  const homeLongBlocked =
    telemetry.processes.homeLongBlocked && !telemetry.processes.overlayOpen;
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
    onExportSave: (storageKey: string) => {
      void handleExportSave(storageKey);
    },
    onExportAllSaves: () => {
      void handleExportAllSaves();
    },
    onImportSaveZip: handleRequestImportSaveZip,
    onImportSaveFolder: handleRequestImportSaveFolder,
    onDeleteSave: (storageKey: string) => {
      setSaveNotice(null);
      void host.deleteSaveData(storageKey);
    },
    onAddAccount: (nickname: string, bgColorId?: number) => {
      host.addUserAccount(nickname, bgColorId);
    },
    onUpdateAccount: (
      uid: string,
      patch: { nickname?: string; bgColorId?: number; iconId?: number; avatarJpegBase64?: string },
    ) => {
      host.updateUserAccount(uid, patch);
    },
    onDeleteAccount: (uid: string) => {
      host.deleteUserAccount(uid);
    },
    onSetActiveAccount: (uid: string) => {
      host.setActiveUserAccount(uid);
    },
    onEditAccountIconInHorizon: (uid: string) => {
      setModalSection(null);
      void host.launchUserIconEditor(uid);
    },
    onLaunchStarter: () => {
      void host.launchSwitchInitialSetup();
    },
    onOpenSetupWizard: () => {
      setWizardOpen(true);
    },
    onOpenCompatGate: openCompatGate,
    storagePersistence,
    onRequestPersistentStorage: handleRequestPersistentStorage,
    pwaCanInstall: deferredInstallPrompt !== null,
    pwaInstalled,
    onInstallPwa: handleInstallPwa,
    onUpdateSettings: (patch: Parameters<EmulatorHost['updateSystemSettings']>[0]) =>
      host.updateSystemSettings(patch),
    onResetSettings: () => host.resetSystemSettings(),
  };

  return (
    <div class="shell" id="app-shell" data-theme={uiTheme}>
      <header class="topbar">
        <div class="brand">
          <img class="brand-logo" src="/icons/icon.svg" alt="WasmNX" width={22} height={22} />
          {!hideWordmark && <span class="wordmark">WasmNX</span>}
          {guestTitle && (
            <span class="topbar-title" id="topbar-title" title={guestTitle}>
              {guestTitle}
            </span>
          )}
          <span class="state-readout" id="topbar-state" data-state={stateAttr} title={stateLabel}>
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
                disabled={homeShortBlocked}
                aria-label={homeShortBlocked ? 'Home button blocked by running title' : 'Home Menu'}
                data-tooltip={homeShortBlocked ? 'HOME blocked' : 'Home (Home key)'}
                title={
                  homeShortBlocked
                    ? 'Home button is blocked by the running title'
                    : 'Short press HOME (Home key or Gamepad Guide)'
                }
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
                  disabled={homeLongBlocked}
                  aria-label={
                    homeLongBlocked ? 'Quick Settings blocked by running title' : 'Quick Settings'
                  }
                  aria-pressed={telemetry.processes.overlayOpen}
                  data-tooltip={homeLongBlocked ? 'Quick Settings blocked' : 'Quick Settings (F9)'}
                  title={
                    homeLongBlocked
                      ? 'Quick Settings is blocked by the running title'
                      : 'Long press HOME (F9, Shift+Home, or hold Gamepad Guide)'
                  }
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
          multiple
          hidden
          onChange={(event) => handleFileInputChange(event.currentTarget)}
        />
        <input
          ref={inputKeysRef}
          type="file"
          id="input-keys"
          multiple
          hidden
          onChange={(event) => handleKeysInputChange(event.currentTarget)}
        />
        <input
          ref={inputFirmwareRef}
          type="file"
          id="input-firmware"
          accept=".zip,application/zip,application/x-zip-compressed"
          hidden
          onChange={(event) => handleFileInputChange(event.currentTarget)}
        />
        <input
          ref={(el) => {
            inputFolderRef.current = el;
            if (el) {
              el.setAttribute('webkitdirectory', '');
              el.setAttribute('directory', '');
            }
          }}
          type="file"
          id="input-folder"
          multiple
          hidden
          onChange={(event) => handleFolderInputChange(event.currentTarget)}
        />
        <input
          ref={inputSaveZipRef}
          type="file"
          id="input-save-zip"
          multiple
          hidden
          onChange={(event) => handleSaveZipInputChange(event.currentTarget)}
        />
        <input
          ref={(el) => {
            inputSaveFolderRef.current = el;
            if (el) {
              el.setAttribute('webkitdirectory', '');
              el.setAttribute('directory', '');
            }
          }}
          type="file"
          id="input-save-folder"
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

                  {showBlockingBootOverlay && (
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
              {showImmersiveCompilePill && (
                <>
                  <span class="status-div" aria-hidden="true" />
                  <div
                    class="status-compile-pill"
                    id="status-compile-pill"
                    role="status"
                    aria-live="polite"
                    title={telemetry.bootProgress.detail}
                  >
                    <span class="status-compile-dot" aria-hidden="true" />
                    <span class="status-compile-text">
                      {`${telemetry.bootProgress.title || 'Launching'} ${Math.max(0, Math.min(100, Math.round(telemetry.bootProgress.percent)))}%`}
                    </span>
                    <button
                      type="button"
                      class="status-compile-cancel"
                      id="btn-status-cancel-boot"
                      aria-label="Cancel launch"
                      title="Cancel launch"
                      onClick={() => host.abortBoot()}
                    >
                      ×
                    </button>
                  </div>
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

      {wizardOpen && !compatGateOpen && (
        <SetupWizard
          telemetry={telemetry}
          onAddKeys={() => inputKeysRef.current?.click()}
          onAddFirmware={() => inputFirmwareRef.current?.click()}
          onSelectFolder={handleOpenGameFolderPicker}
          onUpdateSettings={(patch) => host.updateSystemSettings(patch)}
          onUpdateAccount={(uid, patch) => host.updateUserAccount(uid, patch)}
          onFinish={(launchStarter) => {
            host.updateSystemSettings({ setupWizardCompleted: true });
            setWizardOpen(false);
            handleRequestPersistentStorage();
            if (launchStarter) {
              void host.launchSwitchInitialSetup();
            }
          }}
          onSkip={() => {
            host.updateSystemSettings({ setupWizardCompleted: true });
            setWizardOpen(false);
          }}
        />
      )}

      {pendingSaveImport && (
        <SaveImportModal
          key={`${pendingSaveImport.preview.sourceName}:${pendingSaveImport.presetTitleId ?? ''}:${pendingSaveImport.presetAccountUid ?? ''}:${pendingSaveImport.preview.fileCount}`}
          prepared={pendingSaveImport}
          telemetry={telemetry}
          busy={saveImportBusy}
          error={saveImportError}
          onConfirm={(targetTitleId, targetAccountUid) => {
            void handleConfirmSaveImport(targetTitleId, targetAccountUid);
          }}
          onCancel={handleCancelSaveImport}
        />
      )}

      {telemetry.activeWebApplet && (
        <WebAppletModal
          session={telemetry.activeWebApplet}
          onComplete={(exitReason, lastUrl) => host.completeWebApplet(exitReason, lastUrl)}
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

      {(tabLockState === 'conflict' || tabLockState === 'taken-over') && (
        <div
          class="sysmodal-backdrop"
          id="tab-lock-modal"
          role="dialog"
          aria-modal="true"
          aria-labelledby="tab-lock-title"
        >
          <div class="sysmodal" style={{ maxWidth: '460px', height: 'auto' }}>
            <header class="sysmodal-header">
              <div class="sysmodal-title" id="tab-lock-title">
                {tabLockState === 'taken-over'
                  ? 'Control Moved to Another Tab'
                  : 'Another WasmNX Tab Is Open'}
              </div>
            </header>
            <div class="sysmodal-body" style={{ padding: '20px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
              <p class="sys-meta" style={{ fontSize: '13.5px', lineHeight: 1.5, margin: 0 }}>
                {tabLockState === 'taken-over'
                  ? 'Another browser tab took over the active WasmNX session and this tab was stopped to prevent conflicting save data or cache writes.'
                  : 'Another browser tab is already running WasmNX. Running two instances simultaneously can corrupt save data, settings, or cached modules.'}
              </p>
              <div class="sys-actions" style={{ justifyContent: 'flex-end' }}>
                <button
                  type="button"
                  class="btn"
                  id="btn-tab-lock-retry"
                  onClick={() => void tabLockRef.current?.tryAcquire()}
                >
                  Check Again
                </button>
                <button
                  type="button"
                  class="btn btn-primary"
                  id="btn-tab-lock-takeover"
                  onClick={() => tabLockRef.current?.requestTakeover()}
                >
                  Use This Tab
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
