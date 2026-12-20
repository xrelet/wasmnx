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
import { InspectorDrawer, type InspectorTab } from './InspectorDrawer';
import { LauncherOverlay } from './LauncherOverlay';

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
  const [dragOver, setDragOver] = useState<boolean>(false);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);

  const [telemetry, setTelemetry] = useState<TelemetrySnapshot>(() => host.getTelemetry());
  const [logs, setLogs] = useState<readonly LogEntry[]>([]);
  const [modules, setModules] = useState<readonly LoadedModuleInfo[]>([]);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dropZoneRef = useRef<HTMLElement | null>(null);
  const inputFilesRef = useRef<HTMLInputElement | null>(null);
  const inputKeysRef = useRef<HTMLInputElement | null>(null);
  const inputFirmwareRef = useRef<HTMLInputElement | null>(null);
  const inputFolderRef = useRef<HTMLInputElement | null>(null);

  // Core host initialization (without locking the GPU canvas before CompatGate completes).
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

  // Only receive and render log streams while the Inspector drawer is open.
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

  // Attach the freshly mounted <canvas> element and initialize the chosen GPU backend.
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

  // Fullscreen state synchronization.
  useEffect(() => {
    const onFullscreenChange = (): void => {
      setIsFullscreen(Boolean(dropZoneRef.current && document.fullscreenElement === dropZoneRef.current));
    };
    document.addEventListener('fullscreenchange', onFullscreenChange);
    return () => document.removeEventListener('fullscreenchange', onFullscreenChange);
  }, []);

  // Close mobile/tablet drawer on Escape when CompatGate is not open, and handle HOME / Quick Settings shortcuts.
  useEffect(() => {
    if (compatGateOpen) {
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
      if (isTextInput) {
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
  }, [host, drawerOpen, compatGateOpen]);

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
    if (!document.fullscreenEnabled || !dropZoneRef.current) {
      return;
    }
    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
      } else {
        await dropZoneRef.current.requestFullscreen();
      }
    } catch {
      // Ignore fullscreen request rejections from user gesture checks.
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

  // Topbar state readout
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
    stateLabel = `Running · ${telemetry.fps} FPS`;
    stateAttr = 'running';
  } else if (telemetry.runMode === 'self-test-loop') {
    stateLabel = `Self-Test · ${telemetry.fps} FPS`;
    stateAttr = 'self-test';
  } else if (telemetry.runMode === 'self-test-static') {
    stateLabel = 'Self-Test';
    stateAttr = 'self-test';
  }

  const showInit = isInitializing && !telemetry.bootProgress.active && !isRunning;
  const showEmpty = !isInitializing && !telemetry.bootProgress.active && !isRunning;
  const hasOverlay = telemetry.bootProgress.active || showInit || showEmpty;
  const cap = telemetry.capabilities;
  const sabOk = cap.sharedArrayBuffer && cap.crossOriginIsolated;
  const fullscreenSupported = typeof document !== 'undefined' && Boolean(document.fullscreenEnabled);

  const gpuCapAvailable = telemetry.gpuBackend === 'webgl2' ? cap.webgl2 : cap.webgpu;
  const gpuCapStatus = telemetry.gpu.initialized
    ? 'ok'
    : diagnosticsOnly
      ? 'warn'
      : gpuCapAvailable
        ? 'warn'
        : 'err';
  const gpuCapSuffix = telemetry.gpu.initialized
    ? 'ok'
    : diagnosticsOnly
      ? 'diag'
      : gpuCapAvailable
        ? 'init err'
        : 'off';

  const errorText = telemetry.errorMessage?.trim() || null;

  return (
    <div class="shell" id="app-shell">
      <header class="topbar">
        <div class="brand">
          <span class="wordmark">WasmNX</span>
          <span class="state-readout" id="topbar-state" data-state={stateAttr}>
            {stateLabel}
          </span>
          {telemetry.gpuBackend === 'webgl2' && !diagnosticsOnly && (
            <button
              type="button"
              class="backend-tag is-webgl2"
              id="topbar-backend-tag"
              title="WebGL2 fallback active. Select to change graphics backend."
              onClick={openCompatGate}
            >
              WebGL2 · Limited 2D
            </button>
          )}
        </div>

        <nav class="toolbar" aria-label="Runtime controls">
          <button
            type="button"
            class="btn btn-primary"
            id="btn-open-files"
            disabled={isInitializing}
            onClick={() => inputFilesRef.current?.click()}
          >
            Open File
          </button>
          {telemetry.runMode === 'guest' && (
            <>
              <button
                type="button"
                class="btn"
                id="btn-home"
                title="Short press HOME (Home key) to toggle Home Menu and running game"
                onClick={() => host.pressHomeShort()}
              >
                Home
              </button>
              {(telemetry.processes.overlayAlive ||
                (telemetry.vault.keysPersisted && telemetry.vault.firmwarePersisted)) && (
                <button
                  type="button"
                  class="btn"
                  id="btn-overlay"
                  aria-pressed={telemetry.processes.overlayOpen}
                  title="Long press HOME (F9 or Shift+Home) to toggle Quick Settings overlay"
                  onClick={() => host.pressHomeLong()}
                >
                  Quick Settings
                </button>
              )}
            </>
          )}
          <button
            type="button"
            class="btn"
            id="btn-pause"
            disabled={!isRunning}
            onClick={() => host.togglePause()}
          >
            {telemetry.paused ? 'Resume' : 'Pause'}
          </button>
          <button
            type="button"
            class="btn"
            id="btn-reset"
            disabled={!isRunning && !telemetry.bootProgress.active}
            onClick={() => host.reset()}
          >
            Reset
          </button>
          <button
            type="button"
            class="btn"
            id="btn-mute"
            aria-pressed={telemetry.muted}
            onClick={() => host.toggleMute()}
          >
            {telemetry.muted ? 'Unmute' : 'Mute'}
          </button>
          <button
            type="button"
            class="btn"
            id="btn-fullscreen"
            disabled={!fullscreenSupported}
            aria-pressed={isFullscreen}
            onClick={() => {
              void handleToggleFullscreen();
            }}
          >
            {isFullscreen ? 'Exit Fullscreen' : 'Fullscreen'}
          </button>
          <button
            type="button"
            class="btn"
            id="btn-toggle-drawer"
            disabled={isInitializing}
            aria-expanded={drawerOpen}
            aria-controls="inspector-drawer"
            onClick={() => setDrawerOpen((prev) => !prev)}
          >
            {drawerOpen ? 'Close Inspector' : 'Inspector'}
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
      </header>

      <div class={`workspace ${drawerOpen ? '' : 'drawer-collapsed'}`.trim()} id="workspace">
        <main class="stage-column">
          <div class="viewport-stage">
            <div class="viewport-measure">
              <section
                ref={dropZoneRef}
                class={`viewport-frame ${dragOver ? 'is-dragover' : ''} ${
                  hasOverlay ? 'has-overlay' : ''
                }`.trim()}
                id="drop-zone"
                aria-label={`Nintendo Switch ${gpuCapLabel} viewport`}
                onDragOver={handleDragOver}
                onDragLeave={handleDragLeave}
                onDrop={handleDrop}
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

                {showEmpty && (
                  <LauncherOverlay
                    vault={telemetry.vault}
                    library={telemetry.library}
                    settings={telemetry.settings}
                    aotCachedCount={telemetry.aotCachedCount}
                    gpuBackend={telemetry.gpuBackend}
                    gpu={telemetry.gpu}
                    diagnosticsOnly={diagnosticsOnly}
                    bootActive={telemetry.bootProgress.active}
                    onOpenFiles={() => inputFilesRef.current?.click()}
                    onLaunchHomeMenu={() => {
                      void host.bootFirmwareApplet(0x0100000000001000n, 'Home Menu');
                    }}
                    onSelectFolder={handleOpenGameFolderPicker}
                    onRemountFolder={() => {
                      void host.remountSavedFolder();
                    }}
                    onRescanFolder={() => {
                      void host.rescanMountedFolder();
                    }}
                    onViewAllTitles={() => {
                      setDrawerOpen(true);
                      setActiveTab('storage');
                    }}
                    onBootVgcTitle={(titleId) => {
                      void host.bootVgcTitle(titleId);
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
                    onOpenCompatGate={openCompatGate}
                    onOpenSettings={() => {
                      setDrawerOpen(true);
                      setActiveTab('settings');
                    }}
                  />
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

          <footer class="status-strip" aria-label="Platform capabilities and telemetry">
            <div class="capability-group" id="capability-list">
              <span class={`cap-item is-${gpuCapStatus}`} id="cap-gpu">
                {gpuCapLabel} {gpuCapSuffix}
              </span>
              <span class="cap-sep" aria-hidden="true">
                ·
              </span>
              <span class={`cap-item is-${cap.wasm64 ? 'ok' : 'warn'}`} id="cap-wasm64">
                WASM64 {cap.wasm64 ? 'ok' : '32-bit'}
              </span>
              <span class="cap-sep" aria-hidden="true">
                ·
              </span>
              <span class={`cap-item is-${sabOk ? 'ok' : 'err'}`} id="cap-sab">
                SAB {sabOk ? 'ok' : 'missing'}
              </span>
              <span class="cap-sep" aria-hidden="true">
                ·
              </span>
              <span class={`cap-item is-${cap.wasmSimd ? 'ok' : 'warn'}`} id="cap-simd">
                SIMD {cap.wasmSimd ? 'ok' : 'off'}
              </span>
              <span class="cap-sep" aria-hidden="true">
                ·
              </span>
              <span class={`cap-item is-${cap.jspi ? 'ok' : 'warn'}`} id="cap-jspi">
                JSPI {cap.jspi ? 'ok' : 'sync'}
              </span>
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
              <div class="metric">
                <dt>Gamepad</dt>
                <dd id="metric-gamepad">
                  {telemetry.hid.gamepadConnected ? 'Connected' : 'None'}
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
            onDeleteSave={(titleId) => {
              void host.deleteSaveData(titleId);
            }}
            onOpenCompatGate={openCompatGate}
            onUpdateSettings={(patch) => host.updateSystemSettings(patch)}
            onResetSettings={() => host.resetSystemSettings()}
          />
        )}
      </div>

      {compatGateOpen && telemetry.initialized && (
        <CompatGate
          capabilities={telemetry.capabilities}
          activeBackend={telemetry.gpuBackend}
          gpuReady={telemetry.gpu.initialized}
          gpuAdapter={telemetry.gpu.adapterDescription}
          isFirstLoad={!compatAccepted}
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
