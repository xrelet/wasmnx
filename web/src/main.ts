import { DEFAULT_KEY_BINDINGS, formatPressedButtons } from './input/hid_driver';
import {
  EmulatorHost,
  SYSTEM_APPLETS,
  type BootModuleProgress,
  type BootModuleStage,
  type BootPhase,
  type BootProgressState,
  type LibrarySnapshot,
  type LoadedModuleInfo,
  type LogEntry,
  type TelemetrySnapshot,
  type VgcTitleRecord,
} from './runtime/emulator_host';
import type { VaultSummary } from './runtime/key_vault';

type InspectorTab = 'console' | 'storage' | 'gpu' | 'controls';
type LogFilter = 'ALL' | LogEntry['source'];

const PHASE_LABELS: Record<BootPhase, string> = {
  reading: 'Reading',
  decrypting: 'Decrypting',
  compiling: 'Compiling',
  instantiating: 'Instantiating',
  starting: 'Starting',
};

const STAGE_LABELS: Record<BootModuleStage, string> = {
  queued: 'Queued',
  'cache-check': 'Cache check',
  'loading-compiler': 'Compiler',
  compiling: 'Compiling',
  caching: 'Caching',
  cached: 'Cached',
  instantiating: 'Instantiating',
  ready: 'Ready',
  error: 'Error',
};

function requireEl<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Missing required DOM element: #${id}`);
  }
  return el as T;
}

function formatSize(bytes: number): string {
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
  }
  if (bytes >= 1024) {
    return `${(bytes / 1024).toFixed(1)} KiB`;
  }
  return `${bytes} B`;
}

function getTitleMonogram(name: string, titleId: string): string {
  const words = name
    .replace(/[^A-Za-z0-9\s]/g, ' ')
    .trim()
    .split(/\s+/)
    .filter((w) => w.length > 0);
  if (words.length >= 2) {
    return `${words[0]![0]!}${words[1]![0]!}`.toUpperCase();
  }
  if (words.length === 1 && words[0]!.length >= 2) {
    return words[0]!.slice(0, 2).toUpperCase();
  }
  return titleId.slice(-2).toUpperCase();
}

function buildLibrarySignature(lib: LibrarySnapshot, bootActive: boolean): string {
  const parts = [
    lib.mountedFolderName ?? '',
    lib.savedFolderName ?? '',
    lib.hasSavedFolderHandle ? '1' : '0',
    lib.scanning ? '1' : '0',
    lib.scanDetail ?? '',
    bootActive ? '1' : '0',
  ];
  for (const t of lib.titles) {
    parts.push(
      `${t.titleId}:${t.status}:${t.name}:${t.displayVersion}:${t.updateFileName ?? ''}:${t.iconBase64.length}:${t.cnmtBase64.length}:${t.nacpBase64.length}`,
    );
  }
  return parts.join('|');
}

class WasmNxShell {
  #host: EmulatorHost;
  #activeTab: InspectorTab = 'console';
  #logFilter: LogFilter = 'ALL';
  #drawerOpen = false;
  #lastLogs: readonly LogEntry[] = [];
  #lastModules: readonly LoadedModuleInfo[] = [];
  #lastVault: VaultSummary | null = null;
  #lastLibrarySig = '';
  #appletButtons: HTMLButtonElement[] = [];
  #bootTimerRaf = 0;
  #bootStartedAtMs = 0;

  #workspaceEl = requireEl<HTMLDivElement>('workspace');
  #topbarStateEl = requireEl<HTMLSpanElement>('topbar-state');
  #canvasEl = requireEl<HTMLCanvasElement>('gpu-canvas');
  #dropZoneEl = requireEl<HTMLElement>('drop-zone');
  #emptyOverlayEl = requireEl<HTMLDivElement>('empty-overlay');
  #bootOverlayEl = requireEl<HTMLDivElement>('boot-overlay');
  #errorBannerEl = requireEl<HTMLDivElement>('error-banner');
  #errorTextEl = requireEl<HTMLSpanElement>('error-text');

  #inputFilesEl = requireEl<HTMLInputElement>('input-files');
  #inputKeysEl = requireEl<HTMLInputElement>('input-keys');
  #inputFirmwareEl = requireEl<HTMLInputElement>('input-firmware');
  #inputFolderEl = requireEl<HTMLInputElement>('input-folder');

  #btnOpenFiles = requireEl<HTMLButtonElement>('btn-open-files');
  #btnPause = requireEl<HTMLButtonElement>('btn-pause');
  #btnReset = requireEl<HTMLButtonElement>('btn-reset');
  #btnMute = requireEl<HTMLButtonElement>('btn-mute');
  #btnFullscreen = requireEl<HTMLButtonElement>('btn-fullscreen');
  #btnToggleDrawer = requireEl<HTMLButtonElement>('btn-toggle-drawer');
  #btnErrorLogs = requireEl<HTMLButtonElement>('btn-error-logs');
  #btnDismissError = requireEl<HTMLButtonElement>('btn-dismiss-error');

  #btnLauncherOpen = requireEl<HTMLButtonElement>('btn-launcher-open');
  #btnLauncherHome = requireEl<HTMLButtonElement>('btn-launcher-home');
  #btnLauncherFolder = requireEl<HTMLButtonElement>('btn-launcher-folder');
  #btnLauncherSelfTest = requireEl<HTMLButtonElement>('btn-launcher-selftest');
  #launcherHomeHintEl = requireEl<HTMLParagraphElement>('launcher-home-hint');
  #launcherVgcSectionEl = requireEl<HTMLElement>('launcher-vgc-section');
  #launcherVgcMetaEl = requireEl<HTMLSpanElement>('launcher-vgc-meta');
  #btnLauncherRemount = requireEl<HTMLButtonElement>('btn-launcher-remount');
  #btnLauncherRescan = requireEl<HTMLButtonElement>('btn-launcher-rescan');
  #btnLauncherViewAll = requireEl<HTMLButtonElement>('btn-launcher-view-all');
  #launcherVgcScanningEl = requireEl<HTMLDivElement>('launcher-vgc-scanning');
  #launcherVgcGridEl = requireEl<HTMLDivElement>('launcher-vgc-grid');
  #btnLauncherKeysAdd = requireEl<HTMLButtonElement>('btn-launcher-keys-add');
  #btnLauncherKeysAction = requireEl<HTMLButtonElement>('btn-launcher-keys-action');
  #btnLauncherFwAction = requireEl<HTMLButtonElement>('btn-launcher-fw-action');
  #btnLauncherClearCache = requireEl<HTMLButtonElement>('btn-launcher-clear-cache');
  #launcherKeysStatusEl = requireEl<HTMLSpanElement>('launcher-keys-status');
  #launcherFwStatusEl = requireEl<HTMLSpanElement>('launcher-fw-status');
  #launcherAotStatusEl = requireEl<HTMLSpanElement>('launcher-aot-status');

  #bootTitleEl = requireEl<HTMLHeadingElement>('boot-title');
  #bootElapsedEl = requireEl<HTMLSpanElement>('boot-elapsed');
  #bootPhaseEl = requireEl<HTMLSpanElement>('boot-phase');
  #bootDetailEl = requireEl<HTMLSpanElement>('boot-detail');
  #bootPercentEl = requireEl<HTMLSpanElement>('boot-percent');
  #bootProgressBarEl = requireEl<HTMLDivElement>('boot-progress-bar');
  #bootProgressFillEl = requireEl<HTMLDivElement>('boot-progress-fill');
  #bootModulesWrapEl = requireEl<HTMLDivElement>('boot-modules-wrap');
  #bootModulesTbodyEl = requireEl<HTMLTableSectionElement>('boot-modules-tbody');
  #btnBootCancel = requireEl<HTMLButtonElement>('btn-boot-cancel');

  #capWebGpu = requireEl<HTMLSpanElement>('cap-webgpu');
  #capWasm64 = requireEl<HTMLSpanElement>('cap-wasm64');
  #capSab = requireEl<HTMLSpanElement>('cap-sab');
  #capSimd = requireEl<HTMLSpanElement>('cap-simd');
  #capJspi = requireEl<HTMLSpanElement>('cap-jspi');
  #metricFps = requireEl<HTMLElement>('metric-fps');
  #metricDraws = requireEl<HTMLElement>('metric-draws');
  #metricThreads = requireEl<HTMLElement>('metric-threads');
  #metricGamepad = requireEl<HTMLElement>('metric-gamepad');

  #btnDevMode = requireEl<HTMLButtonElement>('btn-dev-mode');
  #btnCopyDiag = requireEl<HTMLButtonElement>('btn-copy-diag');
  #btnClearLogs = requireEl<HTMLButtonElement>('btn-clear-logs');
  #devTelemetryBarEl = requireEl<HTMLDivElement>('dev-telemetry-bar');
  #devStatSvcsEl = requireEl<HTMLElement>('dev-stat-svcs');
  #devStatNvnEl = requireEl<HTMLElement>('dev-stat-nvn');
  #devStatHeapEl = requireEl<HTMLElement>('dev-stat-heap');
  #devStatVideoEl = requireEl<HTMLElement>('dev-stat-video');
  #devStatTimingsEl = requireEl<HTMLDivElement>('dev-stat-timings');
  #logStreamEl = requireEl<HTMLDivElement>('log-stream');

  #storageFolderMetaEl = requireEl<HTMLSpanElement>('storage-folder-meta');
  #btnStorageSelectFolder = requireEl<HTMLButtonElement>('btn-storage-select-folder');
  #btnStorageRemountFolder = requireEl<HTMLButtonElement>('btn-storage-remount-folder');
  #btnStorageRescanFolder = requireEl<HTMLButtonElement>('btn-storage-rescan-folder');
  #btnStorageClearLibrary = requireEl<HTMLButtonElement>('btn-storage-clear-library');
  #storageVgcScanningEl = requireEl<HTMLDivElement>('storage-vgc-scanning');
  #storageVgcListEl = requireEl<HTMLDivElement>('storage-vgc-list');
  #storageAppletsMetaEl = requireEl<HTMLSpanElement>('storage-applets-meta');
  #storageAppletGridEl = requireEl<HTMLDivElement>('storage-applet-grid');

  #storageVaultBackendEl = requireEl<HTMLSpanElement>('storage-vault-backend');
  #storageKeysSummaryEl = requireEl<HTMLDivElement>('storage-keys-summary');
  #storageTitleKeysSummaryEl = requireEl<HTMLDivElement>('storage-titlekeys-summary');
  #storageRootKeysEl = requireEl<HTMLUListElement>('storage-root-keys');
  #storageFwSummaryEl = requireEl<HTMLDivElement>('storage-fw-summary');
  #aotSummaryEl = requireEl<HTMLDivElement>('aot-cache-summary');
  #btnStorageAddKeys = requireEl<HTMLButtonElement>('btn-storage-add-keys');
  #btnStorageForgetKeys = requireEl<HTMLButtonElement>('btn-storage-forget-keys');
  #btnStorageAddFw = requireEl<HTMLButtonElement>('btn-storage-add-fw');
  #btnStorageForgetFw = requireEl<HTMLButtonElement>('btn-storage-forget-fw');
  #btnClearCache = requireEl<HTMLButtonElement>('btn-clear-cache');
  #moduleListEl = requireEl<HTMLDivElement>('module-list');

  #btnGpuStep = requireEl<HTMLButtonElement>('btn-gpu-step');
  #btnGpuLoop = requireEl<HTMLButtonElement>('btn-gpu-loop');
  #gpuAdapterEl = requireEl<HTMLElement>('gpu-adapter');
  #gpuFormatEl = requireEl<HTMLElement>('gpu-format');
  #gpuCompressionEl = requireEl<HTMLElement>('gpu-compression');
  #gpuFramesEl = requireEl<HTMLElement>('gpu-frames');
  #gpuPacketsEl = requireEl<HTMLElement>('gpu-packets');
  #gpuTotalDrawsEl = requireEl<HTMLElement>('gpu-total-draws');
  #gpuPoolsEl = requireEl<HTMLElement>('gpu-pools');
  #gpuTexturesEl = requireEl<HTMLElement>('gpu-textures');
  #gpuSamplersEl = requireEl<HTMLElement>('gpu-samplers');
  #gpuShadersEl = requireEl<HTMLElement>('gpu-shaders');
  #gpuPipelinesEl = requireEl<HTMLElement>('gpu-pipelines');

  #gamepadStatusEl = requireEl<HTMLSpanElement>('gamepad-status');
  #hidLiveEl = requireEl<HTMLDivElement>('hid-live-readout');
  #controlsTbodyEl = requireEl<HTMLTableSectionElement>('controls-tbody');

  constructor() {
    this.#host = new EmulatorHost(this.#canvasEl);
    this.#renderControlsTable();
    this.#renderSystemAppletStrip();
    this.#bindEvents();
    this.#setDrawerOpen(false);
    this.#syncFullscreenButton();
  }

  async start(): Promise<void> {
    this.#host.subscribeTelemetry((snap) => this.#renderTelemetry(snap));
    this.#host.subscribeLogs((entries) => {
      this.#lastLogs = entries;
      if (this.#drawerOpen) {
        this.#renderLogs();
      }
    });
    this.#host.subscribeModules((modules) => {
      this.#lastModules = modules;
      this.#renderModules();
    });

    await this.#host.initialize();
    this.#renderModules();
  }

  #bindEvents(): void {
    const wireFileInput = (input: HTMLInputElement): void => {
      input.addEventListener('change', () => {
        const files = input.files;
        if (files && files.length > 0) {
          void this.#host.loadFiles(Array.from(files));
          input.value = '';
        }
      });
    };

    wireFileInput(this.#inputFilesEl);
    wireFileInput(this.#inputKeysEl);
    wireFileInput(this.#inputFirmwareEl);

    this.#inputFolderEl.addEventListener('change', () => {
      const files = this.#inputFolderEl.files;
      if (files && files.length > 0) {
        void this.#host.mountNspFolderFiles(Array.from(files));
        this.#inputFolderEl.value = '';
      }
    });

    this.#btnOpenFiles.addEventListener('click', () => this.#inputFilesEl.click());
    this.#btnLauncherOpen.addEventListener('click', () => this.#inputFilesEl.click());
    this.#btnLauncherHome.addEventListener('click', () => {
      void this.#host.bootFirmwareApplet(0x0100000000001000n, 'Home Menu');
    });
    this.#btnLauncherFolder.addEventListener('click', () => this.#openGameFolderPicker());
    this.#btnLauncherRemount.addEventListener('click', () => {
      void this.#host.remountSavedFolder();
    });
    this.#btnLauncherRescan.addEventListener('click', () => {
      void this.#host.rescanMountedFolder();
    });
    this.#btnLauncherViewAll.addEventListener('click', () => {
      this.#setDrawerOpen(true);
      this.#setActiveTab('storage');
    });
    this.#btnLauncherSelfTest.addEventListener('click', () => this.#host.runGpuSelfTest(true));

    this.#btnStorageSelectFolder.addEventListener('click', () => this.#openGameFolderPicker());
    this.#btnStorageRemountFolder.addEventListener('click', () => {
      void this.#host.remountSavedFolder();
    });
    this.#btnStorageRescanFolder.addEventListener('click', () => {
      void this.#host.rescanMountedFolder();
    });
    this.#btnStorageClearLibrary.addEventListener('click', () => {
      void this.#host.clearCachedLibrary();
    });

    this.#btnLauncherKeysAdd.addEventListener('click', () => this.#inputKeysEl.click());
    this.#btnLauncherKeysAction.addEventListener('click', () => {
      if (this.#lastVault?.keysPersisted || (this.#lastVault?.titleKeyCount ?? 0) > 0) {
        void this.#host.forgetKeys();
      } else {
        this.#inputKeysEl.click();
      }
    });

    this.#btnLauncherFwAction.addEventListener('click', () => {
      if (this.#lastVault?.firmwarePersisted) {
        void this.#host.forgetFirmware();
      } else {
        this.#inputFirmwareEl.click();
      }
    });

    this.#btnLauncherClearCache.addEventListener('click', () => {
      void this.#host.clearAotCache();
    });

    this.#btnStorageAddKeys.addEventListener('click', () => this.#inputKeysEl.click());
    this.#btnStorageForgetKeys.addEventListener('click', () => {
      void this.#host.forgetKeys();
    });
    this.#btnStorageAddFw.addEventListener('click', () => this.#inputFirmwareEl.click());
    this.#btnStorageForgetFw.addEventListener('click', () => {
      void this.#host.forgetFirmware();
    });
    this.#btnClearCache.addEventListener('click', () => {
      void this.#host.clearAotCache();
    });

    this.#btnPause.addEventListener('click', () => this.#host.togglePause());
    this.#btnReset.addEventListener('click', () => this.#host.reset());
    this.#btnMute.addEventListener('click', () => this.#host.toggleMute());
    this.#btnFullscreen.addEventListener('click', () => {
      void this.#toggleFullscreen();
    });
    this.#btnToggleDrawer.addEventListener('click', () => this.#setDrawerOpen(!this.#drawerOpen));
    this.#btnErrorLogs.addEventListener('click', () => {
      this.#setDrawerOpen(true);
      this.#setActiveTab('console');
    });
    this.#btnDismissError.addEventListener('click', () => this.#host.clearError());
    this.#btnBootCancel.addEventListener('click', () => this.#host.abortBoot());

    this.#btnDevMode.addEventListener('click', () => this.#host.toggleDevMode());
    this.#btnCopyDiag.addEventListener('click', () => {
      void this.#copyDiagnostics();
    });
    this.#btnClearLogs.addEventListener('click', () => this.#host.clearLogs());
    this.#btnGpuStep.addEventListener('click', () => this.#host.runGpuSelfTest(false));
    this.#btnGpuLoop.addEventListener('click', () => this.#host.runGpuSelfTest(true));

    document.addEventListener('fullscreenchange', () => this.#syncFullscreenButton());

    const tabs = Array.from(document.querySelectorAll<HTMLButtonElement>('.tab'));
    for (const tabBtn of tabs) {
      tabBtn.addEventListener('click', () => {
        const target = tabBtn.dataset.tab as InspectorTab | undefined;
        if (target) {
          this.#setActiveTab(target);
        }
      });
      tabBtn.addEventListener('keydown', (event) => {
        if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight' && event.key !== 'Home' && event.key !== 'End') {
          return;
        }
        event.preventDefault();
        const idx = tabs.indexOf(tabBtn);
        let nextIdx = idx;
        if (event.key === 'ArrowRight') nextIdx = (idx + 1) % tabs.length;
        else if (event.key === 'ArrowLeft') nextIdx = (idx + tabs.length - 1) % tabs.length;
        else if (event.key === 'Home') nextIdx = 0;
        else if (event.key === 'End') nextIdx = tabs.length - 1;
        const nextTab = tabs[nextIdx];
        if (nextTab?.dataset.tab) {
          this.#setActiveTab(nextTab.dataset.tab as InspectorTab);
          nextTab.focus();
        }
      });
    }

    const filters = Array.from(document.querySelectorAll<HTMLButtonElement>('.filter-btn'));
    for (const btn of filters) {
      btn.addEventListener('click', () => {
        const filter = btn.dataset.filter as LogFilter | undefined;
        if (!filter) {
          return;
        }
        this.#logFilter = filter;
        for (const item of filters) {
          item.classList.toggle('is-active', item === btn);
        }
        this.#renderLogs();
      });
    }

    this.#dropZoneEl.addEventListener('dragover', (event) => {
      event.preventDefault();
      this.#dropZoneEl.classList.add('is-dragover');
    });
    this.#dropZoneEl.addEventListener('dragleave', (event) => {
      if (!this.#dropZoneEl.contains(event.relatedTarget as Node | null)) {
        this.#dropZoneEl.classList.remove('is-dragover');
      }
    });
    this.#dropZoneEl.addEventListener('drop', (event) => {
      event.preventDefault();
      this.#dropZoneEl.classList.remove('is-dragover');
      const files = event.dataTransfer?.files;
      if (!files || files.length === 0) {
        return;
      }
      void this.#host.loadFiles(Array.from(files));
    });

    window.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && this.#drawerOpen && window.innerWidth < 1120) {
        this.#setDrawerOpen(false);
      }
    });
  }

  async #toggleFullscreen(): Promise<void> {
    if (!document.fullscreenEnabled) {
      return;
    }
    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
      } else {
        await this.#dropZoneEl.requestFullscreen();
      }
    } catch {
      // Ignore fullscreen request rejections from user gesture checks.
    }
  }

  #syncFullscreenButton(): void {
    if (!document.fullscreenEnabled) {
      this.#btnFullscreen.disabled = true;
      this.#btnFullscreen.textContent = 'Fullscreen';
      return;
    }
    const active = document.fullscreenElement === this.#dropZoneEl;
    this.#btnFullscreen.textContent = active ? 'Exit Fullscreen' : 'Fullscreen';
    this.#btnFullscreen.setAttribute('aria-pressed', String(active));
  }

  #setDrawerOpen(open: boolean): void {
    this.#drawerOpen = open;
    this.#workspaceEl.classList.toggle('drawer-collapsed', !open);
    this.#btnToggleDrawer.setAttribute('aria-expanded', String(open));
    this.#btnToggleDrawer.textContent = open ? 'Close Inspector' : 'Inspector';
    this.#host.setInspectorVisible(open);
    if (open) {
      this.#renderLogs();
    }
  }

  #setActiveTab(tab: InspectorTab): void {
    this.#activeTab = tab;
    const allTabs: InspectorTab[] = ['console', 'storage', 'gpu', 'controls'];
    for (const id of allTabs) {
      const btn = document.getElementById(`tab-btn-${id}`);
      const panel = document.getElementById(`panel-${id}`);
      const active = id === tab;
      if (btn) {
        btn.classList.toggle('is-active', active);
        btn.setAttribute('aria-selected', String(active));
      }
      if (panel) {
        panel.hidden = !active;
        panel.classList.toggle('is-active', active);
      }
    }
  }

  #setCapabilityItem(el: HTMLSpanElement, label: string, status: 'ok' | 'warn' | 'err', suffix: string): void {
    el.textContent = suffix ? `${label} ${suffix}` : label;
    el.className = `cap-item is-${status}`;
  }

  #startBootTimer(startedAtMs: number): void {
    this.#bootStartedAtMs = startedAtMs;
    if (this.#bootTimerRaf !== 0) {
      return;
    }
    const tick = (): void => {
      const elapsedSec = Math.max(0, (performance.now() - this.#bootStartedAtMs) / 1000);
      this.#bootElapsedEl.textContent = `${elapsedSec.toFixed(1)}s`;
      this.#bootTimerRaf = requestAnimationFrame(tick);
    };
    this.#bootTimerRaf = requestAnimationFrame(tick);
  }

  #stopBootTimer(): void {
    if (this.#bootTimerRaf !== 0) {
      cancelAnimationFrame(this.#bootTimerRaf);
      this.#bootTimerRaf = 0;
    }
  }

  #renderBootProgress(progress: BootProgressState): void {
    if (!progress.active) {
      this.#bootOverlayEl.hidden = true;
      this.#stopBootTimer();
      return;
    }

    this.#bootOverlayEl.hidden = false;
    this.#startBootTimer(progress.startedAtMs);
    this.#bootTitleEl.textContent = progress.title || 'Booting';
    this.#bootPhaseEl.textContent = PHASE_LABELS[progress.phase];
    this.#bootDetailEl.textContent = progress.detail;
    const clamped = Math.max(0, Math.min(100, Math.round(progress.percent)));
    this.#bootPercentEl.textContent = `${clamped}%`;
    this.#bootProgressBarEl.setAttribute('aria-valuenow', String(clamped));
    this.#bootProgressFillEl.style.width = `${clamped}%`;

    if (progress.modules.length === 0) {
      this.#bootModulesWrapEl.hidden = true;
      this.#bootModulesTbodyEl.replaceChildren();
      return;
    }

    this.#bootModulesWrapEl.hidden = false;
    const frag = document.createDocumentFragment();
    for (const mod of progress.modules) {
      frag.appendChild(this.#buildBootModuleRow(mod));
    }
    this.#bootModulesTbodyEl.replaceChildren(frag);
  }

  #buildBootModuleRow(mod: BootModuleProgress): HTMLTableRowElement {
    const tr = document.createElement('tr');

    const tdName = document.createElement('td');
    tdName.className = 'boot-mod-name';
    tdName.textContent = mod.name;

    const tdSize = document.createElement('td');
    tdSize.className = 'boot-mod-size';
    tdSize.textContent = formatSize(mod.sizeBytes);

    const tdStage = document.createElement('td');
    const stageClass =
      mod.stage === 'cached' || mod.stage === 'ready'
        ? 'is-done'
        : mod.stage === 'error'
          ? 'is-error'
          : mod.stage === 'queued'
            ? ''
            : 'is-active';
    tdStage.className = `boot-mod-stage ${stageClass}`.trim();
    tdStage.textContent = STAGE_LABELS[mod.stage];

    const tdOut = document.createElement('td');
    tdOut.className = 'boot-mod-output';
    if (mod.funcCount !== null && mod.elapsedMs !== null) {
      tdOut.textContent = `${mod.funcCount} funcs · ${mod.elapsedMs} ms`;
    } else if (mod.wasmBytes !== null) {
      tdOut.textContent = formatSize(mod.wasmBytes);
    } else {
      tdOut.textContent = mod.baseVa;
    }

    tr.append(tdName, tdSize, tdStage, tdOut);
    return tr;
  }

  #renderVault(vault: VaultSummary, aotCachedCount: number): void {
    this.#lastVault = vault;
    const hasAnyKeys = vault.keysPersisted || vault.titleKeyCount > 0;

    // Launcher Keys row
    if (vault.keysPersisted) {
      const genText =
        vault.highestMasterKeyGen !== null
          ? ` · gen 0x${vault.highestMasterKeyGen.toString(16).padStart(2, '0')}`
          : '';
      const consoleText =
        vault.consoleKeypairCount > 0
          ? ` · ${vault.consoleKeypairCount} console${vault.consoleKeypairCount === 1 ? '' : 's'}`
          : '';
      const titleText = vault.titleKeyCount > 0 ? ` · ${vault.titleKeyCount} title` : '';
      this.#launcherKeysStatusEl.textContent = `Saved: ${vault.rootKeyCount} root keys${genText}${consoleText}${titleText}`;
      this.#launcherKeysStatusEl.className = 'vault-row-value is-ready';
      this.#btnLauncherKeysAdd.textContent = 'Add Keys';
      this.#btnLauncherKeysAction.hidden = false;
      this.#btnLauncherKeysAction.textContent = 'Forget';
    } else if (vault.titleKeyCount > 0) {
      this.#launcherKeysStatusEl.textContent = `${vault.titleKeyCount} title keys (add prod.keys)`;
      this.#launcherKeysStatusEl.className = 'vault-row-value is-muted';
      this.#btnLauncherKeysAdd.textContent = 'Add prod.keys';
      this.#btnLauncherKeysAction.hidden = false;
      this.#btnLauncherKeysAction.textContent = 'Forget';
    } else {
      this.#launcherKeysStatusEl.textContent = 'Not loaded';
      this.#launcherKeysStatusEl.className = 'vault-row-value is-muted';
      this.#btnLauncherKeysAdd.textContent = 'Add prod.keys';
      this.#btnLauncherKeysAction.hidden = true;
    }

    // Launcher Firmware row
    if (vault.firmwarePersisted && vault.firmwareFileName) {
      this.#launcherFwStatusEl.textContent = `${vault.firmwareFileName} (${formatSize(
        vault.firmwareByteLength,
      )})`;
      this.#launcherFwStatusEl.className = 'vault-row-value is-ready';
      this.#btnLauncherFwAction.textContent = 'Remove';
    } else {
      this.#launcherFwStatusEl.textContent = 'Optional';
      this.#launcherFwStatusEl.className = 'vault-row-value is-muted';
      this.#btnLauncherFwAction.textContent = 'Add Firmware';
    }

    // Launcher AOT row
    this.#launcherAotStatusEl.textContent =
      aotCachedCount > 0
        ? `${aotCachedCount} cached NSO${aotCachedCount === 1 ? '' : 's'}`
        : 'Empty';
    this.#launcherAotStatusEl.className =
      aotCachedCount > 0 ? 'vault-row-value is-ready' : 'vault-row-value is-muted';
    this.#btnLauncherClearCache.disabled = aotCachedCount === 0;

    // Storage tab vault cards
    this.#storageVaultBackendEl.textContent = 'Saved locally';
    this.#btnStorageForgetKeys.disabled = !hasAnyKeys;
    this.#btnStorageForgetFw.disabled = !vault.firmwarePersisted;
    this.#btnClearCache.disabled = aotCachedCount === 0;

    if (vault.keysPersisted) {
      const genText =
        vault.highestMasterKeyGen !== null
          ? `, highest master_key_0x${vault.highestMasterKeyGen.toString(16).padStart(2, '0')} (${
              vault.derivedGenerationsEstimate
            } generations derived)`
          : '';
      const consoleText =
        vault.consoleKeypairCount > 0
          ? `, ${vault.consoleKeypairCount} console keypair${vault.consoleKeypairCount === 1 ? '' : 's'}`
          : '';
      const sourcesLabel =
        vault.prodKeysFileNames.length > 0
          ? vault.prodKeysFileNames.join(', ')
          : (vault.prodKeysFileName ?? 'prod.keys');
      this.#storageKeysSummaryEl.textContent = `${vault.rootKeyCount} minimal root keys from ${sourcesLabel}${genText}${consoleText}.`;
      this.#storageRootKeysEl.hidden = vault.rootKeyNames.length === 0;
      const frag = document.createDocumentFragment();
      for (const name of vault.rootKeyNames) {
        const li = document.createElement('li');
        li.textContent = name;
        frag.appendChild(li);
      }
      this.#storageRootKeysEl.replaceChildren(frag);
    } else {
      this.#storageKeysSummaryEl.textContent =
        'No prod.keys saved. Add prod.keys to decrypt retail NSP packages.';
      this.#storageRootKeysEl.hidden = true;
      this.#storageRootKeysEl.replaceChildren();
    }

    this.#storageTitleKeysSummaryEl.textContent =
      vault.titleKeyCount > 0
        ? `Optional title.keys override: ${vault.titleKeyCount} saved (${vault.titleKeysFileName ?? 'title.keys'})`
        : 'Title keys: derived automatically from NSP .tik tickets';

    if (vault.firmwarePersisted && vault.firmwareFileName) {
      this.#storageFwSummaryEl.textContent = `${vault.firmwareFileName} (${formatSize(
        vault.firmwareByteLength,
      )}) saved locally.`;
    } else {
      this.#storageFwSummaryEl.textContent =
        'No firmware archive saved. Optional for SharedFonts and Home Menu.';
    }

    this.#aotSummaryEl.textContent =
      aotCachedCount > 0
        ? `${aotCachedCount} compiled NSO module${aotCachedCount === 1 ? '' : 's'} cached locally.`
        : 'No compiled NSO modules cached yet.';
  }

  #renderTelemetry(snap: TelemetrySnapshot): void {
    const cap = snap.capabilities;
    this.#setCapabilityItem(
      this.#capWebGpu,
      'WebGPU',
      snap.gpu.initialized ? 'ok' : cap.webgpu ? 'warn' : 'err',
      snap.gpu.initialized ? 'ok' : cap.webgpu ? 'init err' : 'off',
    );
    this.#setCapabilityItem(
      this.#capWasm64,
      'WASM64',
      cap.wasm64 ? 'ok' : 'warn',
      cap.wasm64 ? 'ok' : '32-bit',
    );
    this.#setCapabilityItem(
      this.#capSab,
      'SAB',
      cap.sharedArrayBuffer && cap.crossOriginIsolated ? 'ok' : 'err',
      cap.sharedArrayBuffer && cap.crossOriginIsolated ? 'ok' : 'missing',
    );
    this.#setCapabilityItem(
      this.#capSimd,
      'SIMD',
      cap.wasmSimd ? 'ok' : 'warn',
      cap.wasmSimd ? 'ok' : 'off',
    );
    this.#setCapabilityItem(
      this.#capJspi,
      'JSPI',
      cap.jspi ? 'ok' : 'warn',
      cap.jspi ? 'ok' : 'sync',
    );

    // Topbar state readout
    let stateLabel = 'Idle';
    let stateAttr = 'idle';
    if (snap.bootProgress.active) {
      stateLabel = 'Booting';
      stateAttr = 'booting';
    } else if (snap.paused && snap.runMode !== 'idle') {
      stateLabel = 'Paused';
      stateAttr = 'paused';
    } else if (snap.runMode === 'guest') {
      stateLabel = 'Running';
      stateAttr = 'running';
    } else if (snap.runMode === 'self-test-static' || snap.runMode === 'self-test-loop') {
      stateLabel = 'Self-Test';
      stateAttr = 'self-test';
    }
    this.#topbarStateEl.textContent = stateLabel;
    this.#topbarStateEl.dataset.state = stateAttr;

    // Toolbar controls
    const active = snap.runMode !== 'idle';
    this.#btnPause.disabled = !active;
    this.#btnPause.textContent = snap.paused ? 'Resume' : 'Pause';
    this.#btnReset.disabled = !active && !snap.bootProgress.active;
    this.#btnMute.textContent = snap.muted ? 'Unmute' : 'Mute';
    this.#btnMute.setAttribute('aria-pressed', String(snap.muted));

    // Viewport overlays
    this.#renderBootProgress(snap.bootProgress);
    const showEmpty = !snap.bootProgress.active && !active;
    this.#emptyOverlayEl.hidden = !showEmpty;
    this.#dropZoneEl.classList.toggle('has-overlay', snap.bootProgress.active || showEmpty);

    if (snap.errorMessage) {
      this.#errorTextEl.textContent = snap.errorMessage;
      this.#errorBannerEl.hidden = false;
    } else {
      this.#errorBannerEl.hidden = true;
    }

    // Dev Mode telemetry bar
    this.#btnDevMode.setAttribute('aria-pressed', String(snap.dev.enabled));
    this.#btnDevMode.textContent = snap.dev.enabled ? 'Dev Mode: On' : 'Dev Mode';
    this.#devTelemetryBarEl.hidden = !snap.dev.enabled;
    if (snap.dev.enabled) {
      this.#devStatSvcsEl.textContent = String(snap.dev.svcCount);
      this.#devStatNvnEl.textContent = String(snap.dev.interposeCount);
      this.#devStatHeapEl.textContent = `${(snap.dev.wasmHeapBytes / (1024 * 1024)).toFixed(0)} MiB`;
      this.#devStatVideoEl.textContent = String(snap.dev.videoPending);
      const timingEntries = Object.entries(snap.dev.phaseTimingsMs);
      this.#devStatTimingsEl.textContent =
        timingEntries.length > 0
          ? `Timings: ${timingEntries.map(([k, v]) => `${k}=${v}ms`).join(' · ')}`
          : 'Timings: waiting for boot';
    }

    // Status strip metrics
    this.#metricFps.textContent = String(snap.fps);
    this.#metricDraws.textContent = String(snap.gpu.drawsLastFrame);
    this.#metricThreads.textContent = String(snap.activeThreads);
    this.#metricGamepad.textContent = snap.hid.gamepadConnected ? 'Connected' : 'None';

    // Local Vault & Storage tab
    this.#renderVault(snap.vault, snap.aotCachedCount);
    this.#renderAppletReadiness(snap.vault, snap.bootProgress.active);
    this.#renderLibrary(snap.library, snap.bootProgress.active);

    // GPU tab
    this.#gpuAdapterEl.textContent = snap.gpu.adapterDescription;
    this.#gpuFormatEl.textContent = snap.gpu.canvasFormat;
    this.#gpuCompressionEl.textContent = `BC=${snap.gpu.supportsBc ? 'HW' : 'SW'}, ASTC=${
      snap.gpu.supportsAstc ? 'HW' : 'SW'
    }`;
    this.#gpuFramesEl.textContent = String(snap.gpu.frameCount);
    this.#gpuPacketsEl.textContent = String(snap.gpu.packetsLastStream);
    this.#gpuTotalDrawsEl.textContent = String(snap.gpu.totalDraws);
    this.#gpuPoolsEl.textContent = String(snap.gpu.bufferPools);
    this.#gpuTexturesEl.textContent = String(snap.gpu.textures);
    this.#gpuSamplersEl.textContent = String(snap.gpu.samplers);
    this.#gpuShadersEl.textContent = String(snap.gpu.shaders);
    this.#gpuPipelinesEl.textContent = String(snap.gpu.renderPipelines);

    // Controls tab
    this.#gamepadStatusEl.textContent = snap.hid.gamepadConnected
      ? `Gamepad: ${snap.hid.gamepadName}`
      : 'Gamepad: None detected';
    const pressed = formatPressedButtons(snap.hid.buttons);
    this.#hidLiveEl.textContent = `Active buttons: ${
      pressed.length > 0 ? pressed.join(', ') : 'None'
    } | L=(${snap.hid.stickLX}, ${snap.hid.stickLY})`;

    void this.#activeTab;
  }

  async #copyDiagnostics(): Promise<void> {
    const json = this.#host.exportDiagnosticsJson();
    try {
      await navigator.clipboard.writeText(json);
      this.#btnCopyDiag.textContent = 'Copied';
      setTimeout(() => {
        this.#btnCopyDiag.textContent = 'Copy JSON';
      }, 1500);
    } catch {
      console.info('[WasmNX Diagnostics]\n', json);
      this.#btnCopyDiag.textContent = 'Logged';
      setTimeout(() => {
        this.#btnCopyDiag.textContent = 'Copy JSON';
      }, 1500);
    }
  }

  #renderLogs(): void {
    if (!this.#drawerOpen) {
      return;
    }
    const filtered =
      this.#logFilter === 'ALL'
        ? this.#lastLogs
        : this.#lastLogs.filter((entry) => entry.source === this.#logFilter);

    this.#logStreamEl.replaceChildren();
    if (filtered.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'empty-state';
      empty.textContent =
        this.#logFilter === 'ALL'
          ? 'No runtime events yet. Open a game file or run the WebGPU self-test.'
          : `No ${this.#logFilter} log entries recorded.`;
      this.#logStreamEl.appendChild(empty);
      return;
    }

    const fragment = document.createDocumentFragment();
    for (const entry of filtered) {
      const row = document.createElement('div');
      row.className = `log-line level-${entry.level}`;

      const ts = document.createElement('span');
      ts.className = 'log-time';
      ts.textContent = entry.timestamp;

      const src = document.createElement('span');
      src.className = 'log-src';
      src.textContent = entry.source;

      const msg = document.createElement('span');
      msg.className = 'log-msg';
      msg.textContent = entry.message;

      row.append(ts, src, msg);
      fragment.appendChild(row);
    }
    this.#logStreamEl.appendChild(fragment);
    this.#logStreamEl.scrollTop = this.#logStreamEl.scrollHeight;
  }

  #renderModules(): void {
    this.#moduleListEl.replaceChildren();
    if (this.#lastModules.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'empty-state';
      empty.textContent =
        'No NSO or NSP modules loaded yet. Use Open Files or drop files on the viewport.';
      this.#moduleListEl.appendChild(empty);
      return;
    }

    const fragment = document.createDocumentFragment();
    for (const mod of this.#lastModules) {
      const card = document.createElement('article');
      card.className = 'module-card';

      const head = document.createElement('div');
      head.className = 'module-card-head';

      const name = document.createElement('span');
      name.className = 'module-name';
      name.textContent = `${mod.fileName} (${mod.format})`;

      const status = document.createElement('span');
      status.className = `module-status status-${mod.status}`;
      status.textContent =
        mod.compileMs !== null
          ? `${mod.status.toUpperCase()} (${mod.compileMs} ms)`
          : mod.status.toUpperCase();

      head.append(name, status);

      const meta = document.createElement('div');
      meta.className = 'module-meta';
      meta.textContent = `${mod.buildIdHex} · ${formatSize(mod.sizeBytes)}`;

      const detail = document.createElement('div');
      detail.className = 'module-detail';
      detail.textContent = mod.detail;

      card.append(head, meta, detail);
      fragment.appendChild(card);
    }
    this.#moduleListEl.appendChild(fragment);
  }

  #openGameFolderPicker(): void {
    if (this.#host.supportsDirectoryPicker()) {
      void this.#host.selectNspFolder();
    } else {
      this.#inputFolderEl.click();
    }
  }

  #renderSystemAppletStrip(): void {
    const frag = document.createDocumentFragment();
    this.#appletButtons = [];
    for (const applet of SYSTEM_APPLETS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'applet-btn';
      btn.disabled = true;

      const labelEl = document.createElement('span');
      labelEl.className = 'applet-btn-label';
      labelEl.textContent = applet.label;

      const idEl = document.createElement('span');
      idEl.className = 'applet-btn-id';
      idEl.textContent = applet.shortName;

      btn.append(labelEl, idEl);
      btn.addEventListener('click', () => {
        void this.#host.bootFirmwareApplet(applet.programId, applet.label);
      });
      this.#appletButtons.push(btn);
      frag.appendChild(btn);
    }
    this.#storageAppletGridEl.replaceChildren(frag);
  }

  #renderAppletReadiness(vault: VaultSummary, bootActive: boolean): void {
    const canLaunchApplets = vault.keysPersisted && vault.firmwarePersisted;
    this.#btnLauncherHome.disabled = !canLaunchApplets || bootActive;
    if (canLaunchApplets) {
      this.#launcherHomeHintEl.hidden = true;
      this.#storageAppletsMetaEl.textContent = 'Ready';
    } else {
      this.#launcherHomeHintEl.hidden = false;
      if (!vault.keysPersisted && !vault.firmwarePersisted) {
        this.#launcherHomeHintEl.textContent =
          'Add prod.keys and a Firmware ZIP to enable Home Menu and System Applets.';
        this.#storageAppletsMetaEl.textContent = 'Needs Keys and Firmware';
      } else if (!vault.keysPersisted) {
        this.#launcherHomeHintEl.textContent =
          'Add prod.keys to enable Home Menu and System Applets.';
        this.#storageAppletsMetaEl.textContent = 'Needs Keys';
      } else {
        this.#launcherHomeHintEl.textContent =
          'Add a Switch Firmware ZIP archive to enable Home Menu and System Applets.';
        this.#storageAppletsMetaEl.textContent = 'Needs Firmware';
      }
    }

    for (const btn of this.#appletButtons) {
      btn.disabled = !canLaunchApplets || bootActive;
    }
  }

  #renderLibrary(lib: LibrarySnapshot, bootActive: boolean): void {
    const sig = buildLibrarySignature(lib, bootActive);
    if (sig === this.#lastLibrarySig) {
      return;
    }
    this.#lastLibrarySig = sig;

    const insertedCount = lib.titles.filter((t) => t.status === 'inserted').length;
    const ejectedCount = lib.titles.length - insertedCount;
    const canRemount = lib.hasSavedFolderHandle && !lib.mountedFolderName;
    const isMounted = Boolean(lib.mountedFolderName);

    // Launcher Virtual Game Cards shelf
    const showLauncherShelf = lib.titles.length > 0 || lib.scanning || canRemount;
    this.#launcherVgcSectionEl.hidden = !showLauncherShelf;
    if (showLauncherShelf) {
      const metaParts: string[] = [];
      if (lib.mountedFolderName) {
        metaParts.push(lib.mountedFolderName);
      } else if (lib.savedFolderName) {
        metaParts.push(`${lib.savedFolderName} (remount to insert)`);
      }
      if (lib.titles.length > 0) {
        const counts = [`${insertedCount} inserted`];
        if (ejectedCount > 0) {
          counts.push(`${ejectedCount} not inserted`);
        }
        metaParts.push(counts.join(', '));
      }
      this.#launcherVgcMetaEl.textContent = metaParts.join(' · ');

      this.#btnLauncherRemount.hidden = !canRemount;
      this.#btnLauncherRemount.disabled = lib.scanning;
      this.#btnLauncherRescan.hidden = !isMounted;
      this.#btnLauncherRescan.disabled = lib.scanning;
      this.#btnLauncherViewAll.hidden = lib.titles.length <= 8;
      if (lib.titles.length > 8) {
        this.#btnLauncherViewAll.textContent = `View All (${lib.titles.length})`;
      }

      if (lib.scanning && lib.scanDetail) {
        this.#launcherVgcScanningEl.hidden = false;
        this.#launcherVgcScanningEl.textContent = lib.scanDetail;
      } else {
        this.#launcherVgcScanningEl.hidden = true;
      }

      const shelfFrag = document.createDocumentFragment();
      const shelfSlice = lib.titles.slice(0, 8);
      for (const title of shelfSlice) {
        shelfFrag.appendChild(this.#buildLauncherVgcCard(title, bootActive));
      }
      this.#launcherVgcGridEl.replaceChildren(shelfFrag);
    }

    // Storage tab Virtual Game Cards section
    if (lib.mountedFolderName) {
      this.#storageFolderMetaEl.textContent =
        lib.mountedFolderName === 'Game Folder'
          ? 'Folder mounted'
          : `Folder: ${lib.mountedFolderName}`;
    } else if (lib.savedFolderName) {
      this.#storageFolderMetaEl.textContent = `Saved: ${lib.savedFolderName}`;
    } else {
      this.#storageFolderMetaEl.textContent = 'No folder selected';
    }

    this.#btnStorageSelectFolder.disabled = lib.scanning;
    this.#btnStorageRemountFolder.hidden = !canRemount;
    this.#btnStorageRemountFolder.disabled = lib.scanning;
    this.#btnStorageRescanFolder.disabled = !isMounted || lib.scanning;
    this.#btnStorageClearLibrary.disabled =
      lib.scanning || (lib.titles.length === 0 && !lib.hasSavedFolderHandle && !lib.mountedFolderName);

    if (lib.scanning && lib.scanDetail) {
      this.#storageVgcScanningEl.hidden = false;
      this.#storageVgcScanningEl.textContent = lib.scanDetail;
    } else {
      this.#storageVgcScanningEl.hidden = true;
    }

    if (lib.titles.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'empty-state';
      empty.textContent = lib.mountedFolderName
        ? `No Switch NSP titles found in "${lib.mountedFolderName}". Choose a folder containing Base NSP files.`
        : 'No Virtual Game Cards cached yet. Select a Game Folder containing NSP files or load a game to populate your library.';
      this.#storageVgcListEl.replaceChildren(empty);
      return;
    }

    const listFrag = document.createDocumentFragment();
    for (const title of lib.titles) {
      listFrag.appendChild(this.#buildStorageVgcItem(title, bootActive));
    }
    this.#storageVgcListEl.replaceChildren(listFrag);
  }

  #buildLauncherVgcCard(record: VgcTitleRecord, bootActive: boolean): HTMLButtonElement {
    const card = document.createElement('button');
    card.type = 'button';
    card.className = 'vgc-card';
    card.dataset.status = record.status;
    card.disabled = bootActive;
    card.title =
      record.status === 'inserted'
        ? `Launch ${record.name}`
        : `${record.name} is not inserted. Mount your Game Folder to launch.`;

    const art = document.createElement('div');
    art.className = 'vgc-art';
    if (record.iconBase64) {
      const img = document.createElement('img');
      img.className = 'vgc-cover';
      img.src = `data:image/jpeg;base64,${record.iconBase64}`;
      img.alt = '';
      img.loading = 'lazy';
      art.appendChild(img);
    } else {
      const mono = document.createElement('div');
      mono.className = 'vgc-monogram';
      const letters = document.createElement('span');
      letters.className = 'vgc-monogram-letters';
      letters.textContent = getTitleMonogram(record.name, record.titleId);
      const tid = document.createElement('span');
      tid.className = 'vgc-monogram-tid';
      tid.textContent = record.titleId.slice(-6);
      mono.append(letters, tid);
      art.appendChild(mono);
    }

    const body = document.createElement('div');
    body.className = 'vgc-card-body';

    const nameEl = document.createElement('span');
    nameEl.className = 'vgc-name';
    nameEl.textContent = record.name;

    const pill = document.createElement('span');
    pill.className = `vgc-pill ${record.status === 'inserted' ? 'is-inserted' : 'is-ejected'}`;
    pill.textContent = record.status === 'inserted' ? 'Inserted' : 'Not Inserted';

    body.append(nameEl, pill);
    card.append(art, body);
    card.addEventListener('click', () => {
      void this.#host.bootVgcTitle(record.titleId);
    });
    return card;
  }

  #buildStorageVgcItem(record: VgcTitleRecord, bootActive: boolean): HTMLElement {
    const item = document.createElement('article');
    item.className = 'vgc-list-item';

    const thumb = document.createElement('div');
    thumb.className = 'vgc-thumb';
    if (record.iconBase64) {
      const img = document.createElement('img');
      img.className = 'vgc-cover';
      img.src = `data:image/jpeg;base64,${record.iconBase64}`;
      img.alt = '';
      img.loading = 'lazy';
      thumb.appendChild(img);
    } else {
      const letters = document.createElement('span');
      letters.className = 'vgc-thumb-letters';
      letters.textContent = getTitleMonogram(record.name, record.titleId);
      thumb.appendChild(letters);
    }

    const info = document.createElement('div');
    info.className = 'vgc-item-info';

    const titleEl = document.createElement('div');
    titleEl.className = 'vgc-item-title';
    titleEl.textContent = record.name;
    titleEl.title = record.name;

    const metaParts = [record.titleId];
    if (record.displayVersion) metaParts.push(record.displayVersion);
    if (record.updateFileName) metaParts.push('+ Update');
    const metaEl = document.createElement('div');
    metaEl.className = 'vgc-item-meta';
    metaEl.textContent = metaParts.join(' · ');

    const badges = document.createElement('div');
    badges.className = 'vgc-item-badges';

    const pill = document.createElement('span');
    pill.className = `vgc-pill ${record.status === 'inserted' ? 'is-inserted' : 'is-ejected'}`;
    pill.textContent = record.status === 'inserted' ? 'Inserted' : 'Not Inserted';
    badges.appendChild(pill);

    if (record.cnmtBase64 || record.nacpBase64 || record.iconBase64) {
      const cachedTag = document.createElement('span');
      cachedTag.className = 'vgc-item-tag';
      cachedTag.textContent = 'Cached';
      badges.appendChild(cachedTag);
    }

    info.append(titleEl, metaEl, badges);

    const launchBtn = document.createElement('button');
    launchBtn.type = 'button';
    launchBtn.className = 'btn-inline vgc-item-launch';
    launchBtn.textContent = 'Launch';
    launchBtn.disabled = record.status !== 'inserted' || bootActive;
    launchBtn.setAttribute(
      'aria-label',
      record.status === 'inserted'
        ? `Launch ${record.name}`
        : `${record.name} is not inserted`,
    );
    launchBtn.addEventListener('click', () => {
      void this.#host.bootVgcTitle(record.titleId);
    });

    item.append(thumb, info, launchBtn);
    return item;
  }

  #renderControlsTable(): void {
    const seen = new Set<string>();
    const fragment = document.createDocumentFragment();
    for (const binding of DEFAULT_KEY_BINDINGS) {
      if (seen.has(binding.action)) {
        continue;
      }
      seen.add(binding.action);
      const tr = document.createElement('tr');
      const keyCell = document.createElement('td');
      keyCell.textContent = binding.label;
      const actionCell = document.createElement('td');
      actionCell.textContent = binding.action;
      tr.append(keyCell, actionCell);
      fragment.appendChild(tr);
    }
    this.#controlsTbodyEl.replaceChildren(fragment);
  }
}

const shell = new WasmNxShell();
void shell.start();
