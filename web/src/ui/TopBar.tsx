import type { TelemetrySnapshot } from '../runtime/emulator_host';
import type { WorkspaceSection } from './ConsoleWorkspace';
import {
  IconExitFullscreen,
  IconFolder,
  IconFullscreen,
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
import type { EmulatorFileInputs } from './useEmulatorFiles';

function formatGuestTitle(processes: TelemetrySnapshot['processes']): string {
  const fgName = processes.foregroundName?.trim() || 'Running';
  const fgVer = processes.foregroundVersion?.trim() || null;
  const fgTid = processes.foregroundTitleId?.trim() || null;
  const verPart = fgVer
    ? fgVer.startsWith('v') || fgVer.startsWith('V')
      ? fgVer
      : `v${fgVer}`
    : null;
  const base = verPart ? `${fgName} ${verPart}` : fgName;
  return fgTid ? `${base} [${fgTid}]` : base;
}

function resolveTopBarState(
  telemetry: TelemetrySnapshot,
  isInitializing: boolean,
): { label: string; attr: string } {
  const isGuestActive = telemetry.runMode === 'guest';
  if (isInitializing) {
    return { label: 'Initializing', attr: 'booting' };
  }
  if (telemetry.bootProgress.active && !isGuestActive) {
    return { label: 'Booting', attr: 'booting' };
  }
  if (telemetry.paused && telemetry.runMode !== 'idle') {
    return { label: 'Paused', attr: 'paused' };
  }
  if (isGuestActive) {
    return { label: 'Running', attr: 'running' };
  }
  if (telemetry.runMode === 'self-test-loop' || telemetry.runMode === 'self-test-static') {
    return { label: 'Self-Test', attr: 'self-test' };
  }
  return { label: 'Idle', attr: 'idle' };
}

export interface TopBarProps {
  telemetry: TelemetrySnapshot;
  isInitializing: boolean;
  isDark: boolean;
  isFullscreen: boolean;
  fullscreenSupported: boolean;
  showHomePage: boolean;
  pageSection: WorkspaceSection;
  modalSection: WorkspaceSection | null;
  drawerOpen: boolean;
  /** The Inspector is opt-in, but stays reachable while it is open. */
  showInspector: boolean;
  fileInputs: EmulatorFileInputs;
  onOpenFiles: () => void;
  onOpenSection: (section: WorkspaceSection) => void;
  onPressHomeShort: () => void;
  onPressHomeLong: () => void;
  onTogglePause: () => void;
  onReset: () => void;
  onToggleMute: () => void;
  onToggleFullscreen: () => void;
  onToggleTheme: () => void;
  onToggleDrawer: () => void;
}

export function TopBar({
  telemetry,
  isInitializing,
  isDark,
  isFullscreen,
  fullscreenSupported,
  showHomePage,
  pageSection,
  modalSection,
  drawerOpen,
  showInspector,
  fileInputs,
  onOpenFiles,
  onOpenSection,
  onPressHomeShort,
  onPressHomeLong,
  onTogglePause,
  onReset,
  onToggleMute,
  onToggleFullscreen,
  onToggleTheme,
  onToggleDrawer,
}: TopBarProps) {
  const isRunning = telemetry.runMode !== 'idle';
  const lowEndMode = telemetry.settings.resolved.lowEndMode;
  const isGuestActive = telemetry.runMode === 'guest';
  const hideWordmark = isGuestActive;
  const guestTitle = isGuestActive ? formatGuestTitle(telemetry.processes) : null;
  const { label: stateLabel, attr: stateAttr } = resolveTopBarState(telemetry, isInitializing);

  const homeShortBlocked =
    telemetry.processes.homeShortBlocked && !telemetry.processes.overlayOpen;
  const homeLongBlocked =
    telemetry.processes.homeLongBlocked && !telemetry.processes.overlayOpen;

  return (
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
          onClick={onOpenFiles}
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
          onClick={() => onOpenSection('library')}
        >
          <IconFolder size={18} />
        </button>

        {isGuestActive && !lowEndMode && (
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
              onClick={onPressHomeShort}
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
                onClick={onPressHomeLong}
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
          onClick={onTogglePause}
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
          onClick={onReset}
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
          onClick={onToggleMute}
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
          onClick={onToggleFullscreen}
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
          onClick={onToggleTheme}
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
          onClick={() => onOpenSection('settings')}
        >
          <IconSettings size={18} />
        </button>

        {showInspector && (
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
            onClick={onToggleDrawer}
          >
            <IconInspector size={18} />
          </button>
        )}
      </nav>

      <input
        ref={fileInputs.filesRef}
        type="file"
        id="input-files"
        multiple
        hidden
        onChange={(event) => fileInputs.onFilesChange(event.currentTarget)}
      />
      <input
        ref={fileInputs.keysRef}
        type="file"
        id="input-keys"
        multiple
        hidden
        onChange={(event) => fileInputs.onKeysChange(event.currentTarget)}
      />
      <input
        ref={fileInputs.firmwareRef}
        type="file"
        id="input-firmware"
        accept=".zip,application/zip,application/x-zip-compressed"
        hidden
        onChange={(event) => fileInputs.onFirmwareChange(event.currentTarget)}
      />
      <input
        ref={(el) => {
          fileInputs.folderRef.current = el;
          if (el) {
            el.setAttribute('webkitdirectory', '');
            el.setAttribute('directory', '');
          }
        }}
        type="file"
        id="input-folder"
        multiple
        hidden
        onChange={(event) => fileInputs.onFolderChange(event.currentTarget)}
      />
      <input
        ref={fileInputs.saveZipRef}
        type="file"
        id="input-save-zip"
        multiple
        hidden
        onChange={(event) => fileInputs.onSaveZipChange(event.currentTarget)}
      />
      <input
        ref={(el) => {
          fileInputs.saveFolderRef.current = el;
          if (el) {
            el.setAttribute('webkitdirectory', '');
            el.setAttribute('directory', '');
          }
        }}
        type="file"
        id="input-save-folder"
        multiple
        hidden
        onChange={(event) => fileInputs.onSaveFolderChange(event.currentTarget)}
      />
    </header>
  );
}
