import { useCallback, useEffect, useRef, useState } from 'preact/hooks';
import type { VirtualPadState } from '../input/hid_driver';
import {
  loadTouchLayouts,
  saveTouchLayouts,
  type TouchGroup,
  type TouchLayout,
  type TouchLayouts,
  type TouchOffset,
  type TouchOrientation,
} from '../input/touch_layout';
import { LdnRoomPanel } from '../net/LdnRoomPanel';
import { RoomNoticeOverlay } from '../net/RoomNoticeOverlay';
import type { SystemSettingsPatch } from '../runtime/emulator_host';
import { CompatGate } from './CompatGate';
import { ConsoleWorkspace, type WorkspaceSection } from './ConsoleWorkspace';
import { browserStorage } from '../runtime/browser_storage';
import { markTourSeen, TOUR_STEPS, unseenTourSteps, type TourStep } from '../runtime/tour';
import { Tour } from './Tour';
import { InspectorDrawer, type InspectorTab } from './InspectorDrawer';
import { IconGamepad } from './Icons';
import { prefersTouchControls, ScreenWakeLock } from './immersive';
import { PlayToolbar } from './PlayToolbar';
import { SaveImportModal } from './SaveImportModal';
import { SetupWizard } from './SetupWizard';
import { StatusBar } from './StatusBar';
import { TabLockModal } from './TabLockModal';
import { TopBar } from './TopBar';
import { TouchController, touchOrientation } from './TouchController';
import { ViewportStage } from './ViewportStage';
import { WebAppletModal } from './WebAppletModal';
import { useEmulatorFiles } from './useEmulatorFiles';
import { useEmulatorHost } from './useEmulatorHost';
import { useFeatureFlags } from './useFeatureFlags';
import { useGpuBackend } from './useGpuBackend';
import { useStorageAndPwa } from './useStorageAndPwa';
import { useViewportControls } from './useViewportControls';

const TOUCH_CONTROLS_KEY = 'wasmnx.touchControls';

const SHRINK_PICTURE_KEY = 'wasmnx.shrinkPicture';
const INSPECTOR_KEY = 'wasmnx.inspector';

function readPreference(key: string, fallback: boolean): boolean {
  const saved = browserStorage()?.getItem(key);
  return saved ? saved === 'on' : fallback;
}

function savePreference(key: string, enabled: boolean): void {
  try {
    browserStorage()?.setItem(key, enabled ? 'on' : 'off');
  } catch {
    // Storage is optional.
  }
}

export function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [touchCapable] = useState<boolean>(prefersTouchControls);
  const [touchControlsOn, setTouchControlsOn] = useState<boolean>(() =>
    readPreference(TOUCH_CONTROLS_KEY, true),
  );
  const [pictureShrunk, setPictureShrunk] = useState<boolean>(() =>
    readPreference(SHRINK_PICTURE_KEY, false),
  );
  const [touchLayouts, setTouchLayouts] = useState<TouchLayouts>(() => loadTouchLayouts(browserStorage()));
  const [movingControls, setMovingControls] = useState<boolean>(false);
  const wakeLockRef = useRef<ScreenWakeLock | null>(null);

  const [inspectorEnabled, setInspectorEnabled] = useState<boolean>(() => readPreference(INSPECTOR_KEY, false));
  const [tourSteps, setTourSteps] = useState<readonly TourStep[]>(() =>
    unseenTourSteps(browserStorage()),
  );
  const [drawerOpen, setDrawerOpen] = useState<boolean>(false);
  const [activeTab, setActiveTab] = useState<InspectorTab>('console');
  const [pageSection, setPageSection] = useState<WorkspaceSection>('library');
  const [modalSection, setModalSection] = useState<WorkspaceSection | null>(null);
  const [wizardOpen, setWizardOpen] = useState<boolean>(false);
  const [wizardAutoChecked, setWizardAutoChecked] = useState<boolean>(false);

  const {
    host,
    telemetry,
    logs,
    modules,
    uiTheme,
    tabLockState,
    retryTabLock,
    takeoverTabLock,
  } = useEmulatorHost(drawerOpen);

  const flags = useFeatureFlags();
  const gpu = useGpuBackend(host, canvasRef);
  const files = useEmulatorFiles(host);
  const storagePwa = useStorageAndPwa(
    telemetry.vault.keysPersisted,
    telemetry.vault.firmwarePersisted,
    telemetry.saves.length,
    telemetry.aotCachedCount,
  );

  const closeDrawer = useCallback(() => setDrawerOpen(false), []);
  const shortcutsDisabled =
    gpu.compatGateOpen ||
    modalSection !== null ||
    wizardOpen ||
    files.pendingSaveImport !== null ||
    telemetry.activeWebApplet !== null;

  const viewport = useViewportControls({
    host,
    canvasRef,
    drawerOpen,
    shortcutsDisabled,
    onCloseDrawer: closeDrawer,
  });

  useEffect(() => {
    if (
      wizardAutoChecked ||
      !telemetry.initialized ||
      !gpu.compatAccepted ||
      gpu.compatGateOpen ||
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
    gpu.compatAccepted,
    gpu.compatGateOpen,
  ]);

  const handleToggleTheme = useCallback(() => {
    const isDarkNow = host.getSystemSettings().resolved.colorSetId === 1;
    host.updateSystemSettings({ themeMode: isDarkNow ? 'light' : 'dark' });
  }, [host]);

  const handleToggleOperationMode = useCallback(() => {
    const cur = host.getSystemSettings().resolved.operationMode;
    host.updateSystemSettings({ operationMode: cur === 'docked' ? 'handheld' : 'docked' });
  }, [host]);

  const isRunning = telemetry.runMode !== 'idle';
  const lowEndMode = telemetry.settings.resolved.lowEndMode;
  const { accounts, activeAccountUid } = telemetry.settings.resolved;
  const activeAccount = accounts.find(({ uid }) => uid === activeAccountUid);
  const isDark = uiTheme === 'dark';
  const gpuCapLabel = telemetry.gpuBackend === 'webgl2' ? 'WebGL2' : 'WebGPU';
  const isInitializing =
    !telemetry.initialized ||
    (gpu.compatAccepted && gpu.switchingBackend && !gpu.compatGateOpen && !gpu.diagnosticsOnly);
  const initDetail = telemetry.initialized
    ? `Initializing ${gpuCapLabel}...`
    : telemetry.initDetail;
  const initPercent = telemetry.initialized
    ? 92
    : Math.min(88, Math.max(8, telemetry.initPercent));
  const showInit = isInitializing && !telemetry.bootProgress.active && !isRunning;
  const showHomePage =
    !isInitializing && !telemetry.bootProgress.active && !isRunning && !telemetry.fatalError;
  const errorText = gpu.compatGateOpen ? null : telemetry.errorMessage?.trim() || null;
  const playing = viewport.playMode !== 'off';
  const showTouchControls =
    playing && isRunning && touchCapable && touchControlsOn && !telemetry.hid.gamepadConnected;

  // Leave play mode when the game ends so the library is reachable again.
  useEffect(() => {
    if (playing && showHomePage) {
      void viewport.exitPlayMode();
    }
  }, [playing, showHomePage, viewport.exitPlayMode]);

  // Keep the display awake while a game runs.
  useEffect(() => {
    wakeLockRef.current ??= new ScreenWakeLock();
    wakeLockRef.current.setActive(isRunning && !telemetry.paused);
  }, [isRunning, telemetry.paused]);
  useEffect(() => () => wakeLockRef.current?.setActive(false), []);

  const handleVirtualPad = useCallback(
    (state: VirtualPadState) => host.setVirtualPadInput(state),
    [host],
  );

  useEffect(() => {
    if (!showTouchControls) setMovingControls(false);
  }, [showTouchControls]);

  const updateTouchLayout = useCallback(
    (orientation: TouchOrientation, change: (layout: TouchLayout) => TouchLayout) => {
      setTouchLayouts((prev) => {
        const next = { ...prev, [orientation]: change(prev[orientation]) };
        saveTouchLayouts(browserStorage(), next);
        return next;
      });
    },
    [],
  );
  const moveTouchGroup = useCallback(
    (orientation: TouchOrientation, group: TouchGroup, offset: TouchOffset) =>
      updateTouchLayout(orientation, (layout) => ({ ...layout, [group]: offset })),
    [updateTouchLayout],
  );

  const toggleTouchControls = useCallback(() => {
    setTouchControlsOn((prev) => {
      const next = !prev;
      savePreference(TOUCH_CONTROLS_KEY, next);
      return next;
    });
  }, []);

  const toggleShrinkPicture = useCallback(() => {
    setPictureShrunk((prev) => {
      savePreference(SHRINK_PICTURE_KEY, !prev);
      return !prev;
    });
  }, []);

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

  const closeTour = useCallback(() => {
    markTourSeen(browserStorage());
    setTourSteps([]);
    setPageSection('library');
  }, []);

  const setInspector = useCallback((enabled: boolean) => {
    setInspectorEnabled(enabled);
    if (!enabled) setDrawerOpen(false);
    savePreference(INSPECTOR_KEY, enabled);
  }, []);

  const handleViewErrorLogs = useCallback(() => {
    setDrawerOpen(true);
    setActiveTab('console');
  }, []);

  const workspaceSharedProps = {
    onSelectFolder: files.openGameFolderPicker,
    onRemountFolder: () => void host.remountSavedFolder(),
    onRescanFolder: () => void host.rescanMountedFolder(),
    onClearLibrary: () => void host.clearCachedLibrary(),
    onBootVgcTitle: (titleId: string) => void host.bootVgcTitle(titleId),
    getGameVersions: (titleId: string) => host.getGameVersions(titleId),
    onCombineGameFiles: (titleId: string) => void host.combineGameFiles(titleId),
    onBootApplet: (programId: bigint, label: string) => void host.bootFirmwareApplet(programId, label),
    onAddKeys: files.openKeys,
    onForgetKeys: () => void host.forgetKeys(),
    onAddFirmware: files.openFirmware,
    onForgetFirmware: () => void host.forgetFirmware(),
    onClearAotCache: () => void host.clearAotCache(),
    onExportSave: (storageKey: string) => void files.exportSave(storageKey),
    onImportSaveZip: files.requestImportSaveZip,
    onDeleteSave: (storageKey: string) => {
      files.clearSaveNotice();
      void host.deleteSaveData(storageKey);
    },
    onOpenCompatGate: gpu.openCompatGate,
    onUpdateSettings: (patch: SystemSettingsPatch) => host.updateSystemSettings(patch),
    onResetSettings: () => host.resetSystemSettings(),
    telemetry,
    hidDriver: host.hidDriver,
    saveNotice: files.saveNotice,
    onOpenFiles: files.openFiles,
    onLaunchHomeMenu: () => void host.bootFirmwareApplet(0x0100000000001000n, 'Home Menu'),
    onExportAllSaves: () => void files.exportAllSaves(),
    onImportSaveFolder: files.requestImportSaveFolder,
    onAddAccount: (nickname: string, bgColorId?: number) => host.addUserAccount(nickname, bgColorId),
    onUpdateAccount: (
      uid: string,
      patch: { nickname?: string; bgColorId?: number; iconId?: number; avatarJpegBase64?: string },
    ) => host.updateUserAccount(uid, patch),
    onDeleteAccount: (uid: string) => host.deleteUserAccount(uid),
    onSetActiveAccount: (uid: string) => host.setActiveUserAccount(uid),
    onEditAccountIconInHorizon: (uid: string) => {
      setModalSection(null);
      void host.launchUserIconEditor(uid);
    },
    onLaunchStarter: () => void host.launchSwitchInitialSetup(),
    onOpenSetupWizard: () => setWizardOpen(true),
    storagePersistence: storagePwa.storagePersistence,
    onRequestPersistentStorage: storagePwa.requestPersistentStorage,
    pwaCanInstall: storagePwa.pwaCanInstall,
    pwaInstalled: storagePwa.pwaInstalled,
    onInstallPwa: storagePwa.installPwa,
    onStartTour: () => setTourSteps(TOUR_STEPS),
    inspectorEnabled,
    onSetInspectorEnabled: setInspector,
  };

  return (
    <div class="shell" id="app-shell" data-theme={uiTheme}>
      <TopBar
        telemetry={telemetry}
        isInitializing={isInitializing}
        isDark={isDark}
        isFullscreen={viewport.isFullscreen}
        fullscreenSupported={viewport.fullscreenSupported}
        showHomePage={showHomePage}
        pageSection={pageSection}
        modalSection={modalSection}
        drawerOpen={drawerOpen}
        showInspector={inspectorEnabled || drawerOpen}
        fileInputs={files.fileInputs}
        onOpenFiles={files.openFiles}
        onOpenSection={openSection}
        onPressHomeShort={() => host.pressHomeShort()}
        onPressHomeLong={() => host.pressHomeLong()}
        onTogglePause={() => host.togglePause()}
        onReset={() => host.reset()}
        onToggleMute={() => host.toggleMute()}
        onToggleFullscreen={() => void viewport.toggleFullscreen()}
        onToggleTheme={handleToggleTheme}
        onToggleDrawer={() => setDrawerOpen((prev) => !prev)}
      />

      <div class={`workspace ${drawerOpen ? '' : 'drawer-collapsed'}`.trim()} id="workspace">
        <main class="stage-column">
          <ViewportStage
            showBootModules={inspectorEnabled}
            dropZoneRef={files.dropZoneRef}
            viewportFrameRef={viewport.viewportFrameRef}
            canvasRef={canvasRef}
            canvasKey={gpu.canvasKey}
            gpuCapLabel={gpuCapLabel}
            dragOver={files.dragOver}
            showInit={showInit}
            initDetail={initDetail}
            initPercent={initPercent}
            bootProgress={telemetry.bootProgress}
            fatalError={telemetry.fatalError}
            errorText={errorText}
            onDragOver={files.handleDragOver}
            onDragLeave={files.handleDragLeave}
            onDrop={files.handleDrop}
            onCanvasPointer={viewport.handleCanvasPointer}
            onCancelBoot={() => host.abortBoot()}
            onDismissFatal={() => host.dismissFatalError()}
            onViewErrorLogs={handleViewErrorLogs}
            onDismissError={() => host.clearError()}
            playMode={viewport.playMode}
            touchControls={showTouchControls}
            frameOverlay={
              <>
                {flags.enabled.localPlay && <RoomNoticeOverlay />}
                {playing && (
                  <PlayToolbar
                    isFullscreen={viewport.playMode === 'fullscreen'}
                    fullscreenSupported={viewport.elementFullscreen}
                    touchCapable={touchCapable && !telemetry.hid.gamepadConnected}
                    touchControlsOn={touchControlsOn}
                    onOpenControls={() => openSection('controls')}
                    onExit={() => void viewport.exitPlayMode()}
                    onRequestFullscreen={() => void viewport.requestElementFullscreen()}
                    onToggleTouchControls={toggleTouchControls}
                    pictureShrunk={pictureShrunk}
                    onToggleShrinkPicture={toggleShrinkPicture}
                    movingControls={movingControls}
                    onMoveControls={() => setMovingControls(true)}
                    onMoveControlsDone={() => setMovingControls(false)}
                    onResetControls={() => updateTouchLayout(touchOrientation(), () => ({}))}
                  />
                )}
                {playing && showTouchControls && (
                  <TouchController
                    haptics
                    layouts={touchLayouts}
                    shrinkPicture={pictureShrunk}
                    editing={movingControls}
                    onInput={handleVirtualPad}
                    onMove={moveTouchGroup}
                  />
                )}
              </>
            }
          >
            {isRunning && touchCapable && !playing && (
              <div class="play-cta">
                <button
                  type="button"
                  class="btn"
                  id="btn-enter-play"
                  onClick={() => void viewport.toggleFullscreen()}
                >
                  <IconGamepad size={20} />
                  {telemetry.hid.gamepadConnected ? 'Play fullscreen' : 'Play with touch controls'}
                </button>
              </div>
            )}
            {showHomePage && (
              <ConsoleWorkspace
                mode="page"
                section={pageSection}
                onSelectSection={setPageSection}
                {...workspaceSharedProps}
              />
            )}
          </ViewportStage>

          <StatusBar
            host={host}
            telemetry={telemetry}
            diagnosticsOnly={gpu.diagnosticsOnly}
            onOpenCompatGate={gpu.openCompatGate}
            onToggleOperationMode={handleToggleOperationMode}
            onOpenSection={openSection}
            touchCapable={touchCapable}
            localPlay={
              flags.enabled.localPlay && (
                <LdnRoomPanel
                  host={host}
                  playerName={telemetry.settings.resolved.nickname}
                  avatar={activeAccount?.avatarJpegBase64 ?? null}
                  gameName={telemetry.processes.gameName}
                  titleId={telemetry.processes.gameTitleId}
                />
              )
            }
          />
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
            onSendDevNsos={() => void host.sendDevNsoCapture('manual')}
            onExportDiagnostics={() => host.exportDiagnosticsJson()}
            onClearLogs={() => host.clearLogs()}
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

      {tourSteps.length > 0 && showHomePage && wizardAutoChecked && !wizardOpen && !gpu.compatGateOpen && (
        <Tour steps={tourSteps} onShowSection={setPageSection} onClose={closeTour} />
      )}

      {wizardOpen && !gpu.compatGateOpen && (
        <SetupWizard
          telemetry={telemetry}
          onAddKeys={files.openKeys}
          onAddFirmware={files.openFirmware}
          onSelectFolder={files.openGameFolderPicker}
          onUpdateSettings={(patch) => host.updateSystemSettings(patch)}
          onUpdateAccount={(uid, patch) => host.updateUserAccount(uid, patch)}
          onFinish={(launchStarter) => {
            host.updateSystemSettings({ setupWizardCompleted: true });
            setWizardOpen(false);
            storagePwa.requestPersistentStorage();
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

      {files.pendingSaveImport && (
        <SaveImportModal
          key={`${files.pendingSaveImport.preview.sourceName}:${files.pendingSaveImport.presetTitleId ?? ''}:${files.pendingSaveImport.presetAccountUid ?? ''}:${files.pendingSaveImport.preview.fileCount}`}
          prepared={files.pendingSaveImport}
          telemetry={telemetry}
          busy={files.saveImportBusy}
          error={files.saveImportError}
          onConfirm={(targetTitleId, targetAccountUid) => {
            void files.confirmSaveImport(targetTitleId, targetAccountUid);
          }}
          onCancel={files.cancelSaveImport}
        />
      )}

      {telemetry.activeWebApplet && (
        <WebAppletModal
          session={telemetry.activeWebApplet}
          onComplete={(exitReason, lastUrl) => host.completeWebApplet(exitReason, lastUrl)}
        />
      )}

      {gpu.compatGateOpen && telemetry.initialized && (
        <CompatGate
          capabilities={telemetry.capabilities}
          activeBackend={telemetry.gpuBackend}
          gpuReady={telemetry.gpu.initialized}
          gpuAdapter={telemetry.gpu.adapterDescription}
          isFirstLoad={!gpu.compatAccepted}
          lowEndMode={lowEndMode}
          onToggleLowEndMode={(enabled) => host.updateSystemSettings({ lowEndMode: enabled })}
          switching={gpu.switchingBackend}
          switchError={gpu.compatError}
          onSelectBackend={gpu.selectBackend}
          onContinueDiagnosticsOnly={gpu.continueDiagnosticsOnly}
          onCancel={gpu.compatAccepted ? gpu.closeCompatGate : undefined}
        />
      )}

      <TabLockModal
        state={tabLockState}
        onRetry={retryTabLock}
        onTakeover={takeoverTabLock}
      />
    </div>
  );
}
