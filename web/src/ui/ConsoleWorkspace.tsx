import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import { formatGpuAdapterLabel } from '../gpu/adapter_label';
import type { HidDriver } from '../input/hid_driver';
import { LdnServerSettings } from '../net/LdnServerSettings';
import { RoomNoticeSettings } from '../net/RoomNoticeOverlay';
import { encodeProfileAvatarJpeg } from '../runtime/avatar_encoder';
import {
  COMPAT_BADGES,
  lookupCompatBadge,
  type CompatBadge as CompatBadgeKind,
} from '../runtime/compat_db';
import { CHANGELOG } from '../runtime/changelog';
import { featureFlags } from '../runtime/feature_flags';
import { gameOverrides, type GameRef } from '../runtime/game_overrides';
import {
  SYSTEM_APPLETS,
  type SystemSettingsPatch,
  type TelemetrySnapshot,
  type VgcTitleRecord,
} from '../runtime/emulator_host';
import {
  COMMON_TIMEZONES,
  MAX_USER_ACCOUNTS,
  SWITCH_LANGUAGES,
  SWITCH_REGIONS,
  getAccountColorHex,
  type AstcRecompressionSetting,
  type OperationModeSetting,
  type SwitchLanguageCode,
  type ThemeModeSetting,
} from '../runtime/system_settings';
import { isSystemSaveTitleId } from '../runtime/save_store';
import { getSystemTitleInfo } from '../runtime/system_titles';
import type { StoragePersistenceInfo } from '../runtime/storage_persistence';
import { formatByteSize } from './BootOverlay';
import { ControllerSettings } from './ControllerSettings';
import { GameSettingsModal } from './GameSettingsModal';
import {
  HomeMenuCoverArt,
  IconAlertCircle,
  IconCheckCircle,
  IconClose,
  IconExport,
  IconExternalLink,
  IconFlask,
  IconFolder,
  IconGamepad,
  IconImport,
  IconInfo,
  IconKeys,
  IconOpenFile,
  IconSaves,
  IconSettings,
  IconUser,
} from './Icons';
import { useFeatureFlags } from './useFeatureFlags';
import { useGameOverrides } from './useGameOverrides';

const COMMUNITY_URL = 'https://fluxer.gg/SXQp5Yzz';

export function isTestedFirmwareVersion(
  displayVersion: string | null | undefined,
  displayTitle: string | null | undefined,
  fileName: string | null | undefined,
): boolean {
  const candidates = [displayVersion, displayTitle, fileName].filter(
    (s): s is string => typeof s === 'string' && s.trim().length > 0,
  );
  return candidates.some((s) => /(^|[^0-9])23\.6\.0([^0-9]|$)/.test(s));
}

export type WorkspaceSection =
  | 'library'
  | 'users'
  | 'keys'
  | 'saves'
  | 'settings'
  | 'controls'
  | 'about'
  | 'experimental';

const SECTIONS: readonly { id: WorkspaceSection; label: string }[] = [
  { id: 'library', label: 'Library' },
  { id: 'users', label: 'Users' },
  { id: 'keys', label: 'Keys & Firmware' },
  { id: 'saves', label: 'Save Data' },
  { id: 'settings', label: 'Console Settings' },
  { id: 'controls', label: 'Controls' },
  { id: 'about', label: 'About' },
  { id: 'experimental', label: 'Experimental' },
];

/** Sections with options that need the console to be stopped. */
const LOCKABLE_SECTIONS: ReadonlySet<WorkspaceSection> = new Set(['keys', 'saves', 'settings', 'about']);

export function getTitleMonogram(name: string, titleId: string): string {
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

function formatUtcOffsetLabel(offsetSeconds: number): string {
  const sign = offsetSeconds >= 0 ? '+' : '-';
  const abs = Math.abs(Math.trunc(offsetSeconds));
  const hrs = Math.floor(abs / 3600)
    .toString()
    .padStart(2, '0');
  const mins = Math.floor((abs % 3600) / 60)
    .toString()
    .padStart(2, '0');
  return `UTC${sign}${hrs}:${mins}`;
}

const BUILD_VERSION_LABEL =
  typeof __WASMNX_BUILD_LABEL__ === 'string' && __WASMNX_BUILD_LABEL__.length > 0
    ? __WASMNX_BUILD_LABEL__
    : 'dev';
const BUILD_VERSION_TITLE =
  typeof __WASMNX_BUILD_TITLE__ === 'string' && __WASMNX_BUILD_TITLE__.length > 0
    ? __WASMNX_BUILD_TITLE__
    : BUILD_VERSION_LABEL;

function formatDateTimeLocalInput(epochMs: number): string {
  const d = new Date(epochMs);
  const pad = (n: number) => n.toString().padStart(2, '0');
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function formatConsoleClock(epochMs: number, utcOffsetSeconds: number): string {
  const shifted = new Date(epochMs + utcOffsetSeconds * 1000);
  const pad = (n: number) => n.toString().padStart(2, '0');
  return `${shifted.getUTCFullYear()}-${pad(shifted.getUTCMonth() + 1)}-${pad(shifted.getUTCDate())} ${pad(shifted.getUTCHours())}:${pad(shifted.getUTCMinutes())}:${pad(shifted.getUTCSeconds())} ${formatUtcOffsetLabel(utcOffsetSeconds)}`;
}

export function formatRelativePlayed(lastPlayedMs: number | undefined): string | null {
  if (!lastPlayedMs || lastPlayedMs <= 0) return null;
  const diffSec = Math.max(0, Math.floor((Date.now() - lastPlayedMs) / 1000));
  if (diffSec < 60) return 'Played just now';
  if (diffSec < 3600) return `Played ${Math.floor(diffSec / 60)}m ago`;
  if (diffSec < 86400) return `Played ${Math.floor(diffSec / 3600)}h ago`;
  const days = Math.floor(diffSec / 86400);
  return `Played ${days}d ago`;
}

export interface SaveFeedbackNotice {
  tone: 'ok' | 'warn' | 'err';
  text: string;
}

export interface ConsoleWorkspaceProps {
  mode: 'page' | 'modal';
  section: WorkspaceSection;
  telemetry: TelemetrySnapshot;
  hidDriver: HidDriver;
  saveNotice?: SaveFeedbackNotice | null;
  onSelectSection: (section: WorkspaceSection) => void;
  onClose?: () => void;
  onOpenFiles: () => void;
  onLaunchHomeMenu: () => void;
  onSelectFolder: () => void;
  onRemountFolder: () => void;
  onRescanFolder: () => void;
  onClearLibrary: () => void;
  onBootVgcTitle: (titleId: string) => void;
  onBootApplet: (programId: bigint, label: string) => void;
  onAddKeys: () => void;
  onForgetKeys: () => void;
  onAddFirmware: () => void;
  onForgetFirmware: () => void;
  onClearAotCache: () => void;
  onExportSave: (storageKey: string) => void;
  onExportAllSaves: () => void;
  onImportSaveZip: (targetStorageKey?: string) => void;
  onImportSaveFolder: (targetStorageKey?: string) => void;
  onDeleteSave: (storageKey: string) => void;
  onAddAccount: (nickname: string, bgColorId?: number) => void;
  onUpdateAccount: (
    uid: string,
    patch: { nickname?: string; bgColorId?: number; iconId?: number; avatarJpegBase64?: string },
  ) => void;
  onDeleteAccount: (uid: string) => void;
  onSetActiveAccount: (uid: string) => void;
  onEditAccountIconInHorizon: (uid: string) => void;
  onLaunchStarter: () => void;
  onOpenSetupWizard: () => void;
  onOpenCompatGate: () => void;
  storagePersistence: StoragePersistenceInfo;
  onRequestPersistentStorage: () => void;
  pwaCanInstall: boolean;
  pwaInstalled: boolean;
  onInstallPwa: () => void;
  onUpdateSettings: (patch: SystemSettingsPatch) => void;
  onResetSettings: () => void;
  onStartTour: () => void;
  inspectorEnabled: boolean;
  onSetInspectorEnabled: (enabled: boolean) => void;
}

function CompatBadgeIcon({ kind }: { kind: CompatBadgeKind }) {
  if (kind === 'playable' || kind === 'webgl2') {
    return (
      <svg width="12" height="12" viewBox="0 0 16 16" fill="none" aria-hidden="true">
        <path
          d="M3.2 8.4L6.4 11.6L12.8 4.8"
          stroke="currentColor"
          stroke-width="2.4"
          stroke-linecap="round"
          stroke-linejoin="round"
        />
      </svg>
    );
  }
  if (kind === 'glitches') {
    return (
      <svg width="12" height="12" viewBox="0 0 16 16" fill="none" aria-hidden="true">
        <path
          d="M8 3.6V9.2"
          stroke="currentColor"
          stroke-width="2.4"
          stroke-linecap="round"
        />
        <circle cx="8" cy="12.3" r="1.35" fill="currentColor" />
      </svg>
    );
  }
  return (
    <svg width="12" height="12" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path
        d="M4.5 4.5L11.5 11.5M11.5 4.5L4.5 11.5"
        stroke="currentColor"
        stroke-width="2.3"
        stroke-linecap="round"
      />
    </svg>
  );
}

// The empty title keeps the tile's own native tooltip from covering the badge tooltip.
function CompatBadge({ kind }: { kind: CompatBadgeKind }) {
  const description = COMPAT_BADGES[kind];
  return (
    <span
      class={`sys-vgc-compat is-${kind}`}
      role="img"
      aria-label={description}
      data-tooltip={description}
      title=""
    >
      <CompatBadgeIcon kind={kind} />
    </span>
  );
}

function CompatLegend() {
  return (
    <details class="compat-legend" id="compat-legend">
      <summary class="compat-legend-head">What the badges mean</summary>
      <ul class="compat-legend-list">
        {(Object.keys(COMPAT_BADGES) as CompatBadgeKind[]).map((kind) => (
          <li key={kind}>
            <span class={`sys-vgc-compat is-${kind}`} aria-hidden="true">
              <CompatBadgeIcon kind={kind} />
            </span>
            {COMPAT_BADGES[kind]}
          </li>
        ))}
      </ul>
    </details>
  );
}

export function ConsoleWorkspace({
  mode,
  section,
  telemetry,
  hidDriver,
  saveNotice,
  onSelectSection,
  onClose,
  onOpenFiles,
  onLaunchHomeMenu,
  onSelectFolder,
  onRemountFolder,
  onRescanFolder,
  onClearLibrary,
  onBootVgcTitle,
  onBootApplet,
  onAddKeys,
  onForgetKeys,
  onAddFirmware,
  onForgetFirmware,
  onClearAotCache,
  onExportSave,
  onExportAllSaves,
  onImportSaveZip,
  onImportSaveFolder,
  onDeleteSave,
  onAddAccount,
  onUpdateAccount,
  onDeleteAccount,
  onSetActiveAccount,
  onEditAccountIconInHorizon,
  onLaunchStarter,
  onOpenSetupWizard,
  onOpenCompatGate,
  storagePersistence,
  onRequestPersistentStorage,
  pwaCanInstall,
  pwaInstalled,
  onInstallPwa,
  onUpdateSettings,
  onResetSettings,
  onStartTour,
  inspectorEnabled,
  onSetInspectorEnabled,
}: ConsoleWorkspaceProps) {
  const { vault, library, saves, settings, gpu, gpuBackend, bootProgress, aotCachedCount } =
    telemetry;
  const [clockNowMs, setClockNowMs] = useState<number>(() => Date.now());
  const [searchQuery, setSearchQuery] = useState<string>('');
  const gameSettings = useGameOverrides();
  const [settingsGame, setSettingsGame] = useState<GameRef | null>(null);
  const paneRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (paneRef.current) paneRef.current.scrollTop = 0;
  }, [section]);
  const [showSystemSaves, setShowSystemSaves] = useState<boolean>(false);
  const [newUserName, setNewUserName] = useState<string>('');
  const [accountNameDrafts, setAccountNameDrafts] = useState<Record<string, string>>({});
  const [avatarNotice, setAvatarNotice] = useState<SaveFeedbackNotice | null>(null);
  const avatarUploadUidRef = useRef<string | null>(null);
  const avatarInputRef = useRef<HTMLInputElement | null>(null);
  const [nicknameDraft, setNicknameDraft] = useState<string>(() => settings.stored.nickname);
  const [customDateTimeDraft, setCustomDateTimeDraft] = useState<string>(() =>
    formatDateTimeLocalInput(Date.now() + settings.resolved.rtcOffsetSeconds * 1000),
  );

  useEffect(() => {
    setNicknameDraft(settings.stored.nickname);
  }, [settings.stored.nickname]);

  useEffect(() => {
    if (mode !== 'modal' || !onClose) return;
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [mode, onClose]);

  // Typing here or testing a controller must not reach the game.
  const holdsInput = mode === 'modal' || section === 'controls';
  useEffect(() => {
    if (!holdsInput) return;
    hidDriver.setGuestInputPaused(true);
    return () => hidDriver.setGuestInputPaused(false);
  }, [holdsInput, hidDriver]);

  useEffect(() => {
    if (section !== 'settings') return;
    setClockNowMs(Date.now());
    const id = window.setInterval(() => setClockNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [section]);

  const timezoneOptions = useMemo(() => {
    const set = new Set<string>(COMMON_TIMEZONES);
    if (settings.browserDetected.timezone) set.add(settings.browserDetected.timezone);
    if (settings.stored.timezoneMode !== 'auto') set.add(settings.stored.timezoneMode);
    return Array.from(set);
  }, [settings.browserDetected.timezone, settings.stored.timezoneMode]);

  const filteredTitles = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return library.titles;
    return library.titles.filter(
      (t) =>
        t.name.toLowerCase().includes(q) ||
        t.titleId.toLowerCase().includes(q) ||
        t.author.toLowerCase().includes(q),
    );
  }, [library.titles, searchQuery]);

  const showHomeTitleCard = useMemo(() => {
    if (settings.resolved.lowEndMode) return false;
    const q = searchQuery.trim().toLowerCase();
    if (!q) return true;
    return 'home menu horizon os qlaunch system 0100000000001000'.includes(q);
  }, [settings.resolved.lowEndMode, searchQuery]);

  const browserLangLabel =
    SWITCH_LANGUAGES.find((l) => l.code === settings.browserDetected.language)?.label ??
    settings.browserDetected.language;
  const browserRegionLabel =
    SWITCH_REGIONS.find((r) => r.code === settings.browserDetected.regionCode)?.label ?? 'Americas';
  const browserThemeLabel =
    settings.browserDetected.colorSetId === 1 ? 'Basic Black' : 'Basic White';
  const liveConsoleEpochMs = clockNowMs + settings.resolved.rtcOffsetSeconds * 1000;
  const bootActive = bootProgress.active;
  // Changing these under a running console would break it or be overwritten by it.
  const locked = telemetry.runMode !== 'idle' || bootActive;
  const lowEndMode = settings.resolved.lowEndMode;
  const hasAnyKeys = vault.keysPersisted || vault.titleKeyCount > 0;
  const canLaunchApplets = vault.keysPersisted && vault.firmwarePersisted;
  const homeBadge = lookupCompatBadge('0100000000001000');
  // Low-End mode leaves out only the Home Menu.
  const applets = lowEndMode ? SYSTEM_APPLETS.filter((a) => a.id !== 'qlaunch') : SYSTEM_APPLETS;
  const canRemount = library.hasSavedFolderHandle && !library.mountedFolderName;
  const isMounted = Boolean(library.mountedFolderName);
  const needsSetup = !vault.keysPersisted || !vault.firmwarePersisted;

  const { visibleSaves, systemSaveCount } = useMemo(() => {
    let sysCount = 0;
    for (const s of saves) {
      if (isSystemSaveTitleId(s.titleId)) sysCount += 1;
    }
    const list = showSystemSaves
      ? saves
      : saves.filter((s) => !isSystemSaveTitleId(s.titleId));
    return { visibleSaves: list, systemSaveCount: sysCount };
  }, [saves, showSystemSaves]);

  const insertedCount = library.titles.filter((t) => t.status === 'inserted').length;
  const ejectedCount = library.titles.length - insertedCount;

  const folderMeta = (() => {
    const parts: string[] = [];
    if (library.mountedFolderName) {
      parts.push(`Mounted: ${library.mountedFolderName}`);
    } else if (library.savedFolderName) {
      parts.push(`Saved: ${library.savedFolderName} (remount to insert)`);
    } else {
      parts.push('Drop NSP, XCI, or NSO files anywhere');
    }
    if (library.titles.length > 0) {
      parts.push(`${insertedCount} inserted`);
      if (ejectedCount > 0) parts.push(`${ejectedCount} ejected`);
    }
    return parts.join(' · ');
  })();

  const keysSummary = (() => {
    if (!vault.keysPersisted) {
      return 'Add prod.keys to decrypt NSP and XCI files.';
    }
    const parts = [
      vault.prodKeysFileNames.length > 0
        ? vault.prodKeysFileNames.join(', ')
        : (vault.prodKeysFileName ?? 'prod.keys'),
      `${vault.rootKeyCount} root keys`,
    ];
    if (vault.highestMasterKeyGen !== null) {
      parts.push(`mk 0x${vault.highestMasterKeyGen.toString(16).padStart(2, '0')}`);
    }
    if (vault.consoleKeypairCount > 0) {
      parts.push(
        `${vault.consoleKeypairCount} console${vault.consoleKeypairCount === 1 ? '' : 's'}`,
      );
    }
    return parts.join(' · ');
  })();

  const flags = useFeatureFlags();
  const openExperimental = (): void => {
    featureFlags.unlock();
    onSelectSection('experimental');
  };

  const sectionIcon = (id: WorkspaceSection) => {
    switch (id) {
      case 'library':
        return <IconFolder size={18} />;
      case 'users':
        return <IconUser size={18} />;
      case 'keys':
        return <IconKeys size={18} />;
      case 'saves':
        return <IconSaves size={18} />;
      case 'settings':
        return <IconSettings size={18} />;
      case 'controls':
        return <IconGamepad size={18} />;
      case 'about':
        return <IconInfo size={18} />;
      case 'experimental':
        return <IconFlask size={18} />;
    }
  };

  const closeIfModal = (): void => {
    if (mode === 'modal' && onClose) {
      onClose();
    }
  };

  const shellContent = (
    <div
      class={mode === 'modal' ? 'sysmodal-shell' : 'console-shell'}
      id={mode === 'modal' ? 'system-modal-shell' : 'empty-overlay'}
    >
      {mode === 'modal' && (
        <header class="sysmodal-header">
          <h2 class="sysmodal-title" id="sysmodal-title">
            {SECTIONS.find((s) => s.id === section)?.label ?? 'System Settings'}
          </h2>
          {onClose && (
            <button
              type="button"
              class="icon-btn"
              id="btn-sysmodal-close"
              aria-label="Close dialog"
              title="Close (Esc)"
              onClick={onClose}
            >
              <IconClose size={18} />
            </button>
          )}
        </header>
      )}

      <div class="sysmodal-body">
        <aside class="sysmodal-sidebar">
          <nav class="sysmodal-nav" aria-label="Emulator sections">
            {SECTIONS.filter((item) => item.id !== 'experimental' || flags.unlocked).map((item) => {
              const active = section === item.id;
              const badge =
                item.id === 'library' && library.titles.length > 0
                  ? String(library.titles.length)
                  : item.id === 'users' && settings.resolved.accounts.length > 0
                    ? String(settings.resolved.accounts.length)
                    : item.id === 'saves' && saves.length > 0
                      ? String(saves.length)
                      : null;
              const showAlertDot = item.id === 'keys' && !vault.keysPersisted;
              const fwTested =
                vault.firmwarePersisted &&
                isTestedFirmwareVersion(
                  vault.firmwareDisplayVersion,
                  vault.firmwareDisplayTitle,
                  vault.firmwareFileName,
                );
              const showFwStatusIcon = item.id === 'keys' && vault.keysPersisted && vault.firmwarePersisted;
              return (
                <button
                  key={item.id}
                  type="button"
                  id={`sysnav-${item.id}`}
                  class={`sysmodal-nav-item ${active ? 'is-active' : ''}`.trim()}
                  aria-current={active ? 'page' : undefined}
                  onClick={() => onSelectSection(item.id)}
                >
                  {sectionIcon(item.id)}
                  <span class="sysnav-label">{item.label}</span>
                  {badge && <span class="sysnav-count">{badge}</span>}
                  {showAlertDot && <span class="sysnav-dot" aria-label="Setup required" />}
                  {showFwStatusIcon && (
                    <span
                      class={`sysnav-status-icon ${fwTested ? 'is-tested' : 'is-untested'}`}
                      title={
                        fwTested
                          ? 'Tested firmware (23.6.0)'
                          : 'Untested firmware version (23.6.0 recommended)'
                      }
                      aria-label={fwTested ? 'Tested firmware' : 'Untested firmware'}
                    >
                      {fwTested ? <IconCheckCircle size={15} /> : <IconAlertCircle size={15} />}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>
          <div class="sidebar-footer">
            <div class="sidebar-links" aria-label="Project links">
              <a
                href="https://relet.dev"
                target="_blank"
                rel="noopener noreferrer"
                class="sidebar-link"
              >
                relet.dev
              </a>
              <span aria-hidden="true">·</span>
              <a
                href="https://github.com/xrelet/wasmnx"
                target="_blank"
                rel="noopener noreferrer"
                class="sidebar-link"
              >
                GitHub
              </a>
              <span aria-hidden="true">·</span>
              <a
                href={COMMUNITY_URL}
                target="_blank"
                rel="noopener noreferrer"
                class="sidebar-link"
              >
                Community
              </a>
            </div>
            <div
              class="sidebar-build mono-val"
              id="build-version-label"
              title={BUILD_VERSION_TITLE}
            >
              {BUILD_VERSION_LABEL}
            </div>
          </div>
        </aside>

        <div class="sysmodal-pane" ref={paneRef}>
          {locked && LOCKABLE_SECTIONS.has(section) && (
            <p class="sys-note is-emphasis" id="locked-note" role="note">
              Grayed out options can't change while the console is running. Stop it first.
            </p>
          )}
          {section === 'library' && (
            <div class="sys-stack" id="launcher-vgc-section">
              <div class="sys-row-head">
                <div>
                  <h1 class="sys-page-heading">Game Library & Virtual Game Cards</h1>
                  <p class="sys-meta">{folderMeta}</p>
                </div>
                <div class="sys-actions">
                  <button
                    type="button"
                    class="btn btn-primary btn-with-icon"
                    id="btn-launcher-open"
                    onClick={() => {
                      closeIfModal();
                      onOpenFiles();
                    }}
                  >
                    <IconOpenFile size={15} />
                    <span>Open File</span>
                  </button>
                  <button
                    type="button"
                    class="btn"
                    id="btn-launcher-folder"
                    disabled={library.scanning}
                    onClick={onSelectFolder}
                  >
                    Select Folder
                  </button>
                  {canRemount && (
                    <button
                      type="button"
                      class="btn"
                      id="btn-launcher-remount"
                      disabled={library.scanning}
                      onClick={onRemountFolder}
                    >
                      Remount
                    </button>
                  )}
                  {isMounted && (
                    <button
                      type="button"
                      class="btn"
                      id="btn-launcher-rescan"
                      disabled={library.scanning}
                      onClick={onRescanFolder}
                    >
                      Rescan
                    </button>
                  )}
                  {library.titles.length > 0 && (
                    <button
                      type="button"
                      class="btn"
                      id="btn-modal-clear-library"
                      disabled={locked || library.scanning}
                      onClick={onClearLibrary}
                    >
                      Clear
                    </button>
                  )}
                </div>
              </div>

              {needsSetup && (
                <div class="setup-strip" role="status">
                  <span class="setup-strip-text">
                    {!vault.keysPersisted && !vault.firmwarePersisted
                      ? 'Add prod.keys to decrypt games and Firmware 23.6.0 (recommended; other versions may not work) for fonts and Home Menu.'
                      : !vault.keysPersisted
                        ? 'Add prod.keys to decrypt NSP and XCI files.'
                        : 'Firmware 23.6.0 is recommended (other versions may not work) for system fonts and Home Menu.'}
                  </span>
                  <div class="sys-actions">
                    {!vault.keysPersisted && (
                      <button
                        type="button"
                        class="btn btn-primary"
                        id="btn-launcher-keys-add"
                        onClick={onAddKeys}
                      >
                        Add prod.keys
                      </button>
                    )}
                    {!vault.firmwarePersisted && (
                      <button
                        type="button"
                        class="btn"
                        id="btn-launcher-fw-action"
                        onClick={onAddFirmware}
                      >
                        Add Firmware
                      </button>
                    )}
                  </div>
                </div>
              )}

              {library.scanning && library.scanDetail && (
                <div class="sys-banner" role="status" aria-live="polite">
                  {library.scanDetail}
                </div>
              )}

              {library.titles.length >= 6 && (
                <div class="library-filter-row">
                  <input
                    type="search"
                    class="library-search"
                    id="input-library-search"
                    placeholder="Filter games by title, author, or Title ID..."
                    aria-label="Filter games"
                    value={searchQuery}
                    onInput={(event) =>
                      setSearchQuery((event.currentTarget as HTMLInputElement).value)
                    }
                  />
                </div>
              )}

              {!showHomeTitleCard && library.titles.length === 0 ? (
                <div class="sys-empty-hero">
                  <div class="sys-empty-copy">
                    <h2 class="sys-empty-title">No Switch games in your library yet</h2>
                    <p class="sys-empty-desc">
                      Select a Game Folder containing NSP or XCI files to show cover art and track recently played games, or open a single file directly.
                    </p>
                  </div>
                  <div class="sys-actions">
                    <button type="button" class="btn btn-primary" onClick={onSelectFolder}>
                      Select Game Folder
                    </button>
                    <button
                      type="button"
                      class="btn"
                      onClick={() => {
                        closeIfModal();
                        onOpenFiles();
                      }}
                    >
                      Open Game File
                    </button>
                  </div>
                </div>
              ) : !showHomeTitleCard && filteredTitles.length === 0 ? (
                <div class="sys-empty">No titles match "{searchQuery}".</div>
              ) : (
                <>
                  <CompatLegend />
                  <div class="sys-vgc-grid" role="list" aria-label="Game list ordered by recently played">
                    {showHomeTitleCard && (
                      <button
                        key="wasmnx-home-menu"
                        type="button"
                        role="listitem"
                        id="btn-launcher-home"
                        class={`sys-vgc-tile sys-vgc-home-tile ${canLaunchApplets ? '' : 'is-ejected'}`.trim()}
                        data-title-id="0100000000001000"
                        data-status={canLaunchApplets ? 'inserted' : 'ejected'}
                        disabled={!canLaunchApplets || bootActive}
                        title={
                          canLaunchApplets
                            ? 'Launch Nintendo Switch Home Menu (qlaunch)'
                            : 'Add prod.keys and Firmware 23.6.0 to launch Home Menu'
                        }
                        onClick={() => {
                          closeIfModal();
                          onLaunchHomeMenu();
                        }}
                      >
                        <div class="sys-vgc-art">
                          <HomeMenuCoverArt />
                          {homeBadge && (
                            <span class="sys-vgc-badges">
                              <CompatBadge kind={homeBadge} />
                            </span>
                          )}
                          {vault.firmwareDisplayVersion && (
                            <span class="sys-vgc-ver">{vault.firmwareDisplayVersion}</span>
                          )}
                        </div>
                        <div class="sys-vgc-info">
                          <span class="sys-vgc-name">Home Menu</span>
                          <span class="sys-vgc-sub">
                            {canLaunchApplets ? 'Horizon OS · System' : 'Needs prod.keys & FW 23.6.0'}
                          </span>
                        </div>
                      </button>
                    )}

                    {filteredTitles.map((record: VgcTitleRecord) => {
                      const playedLabel = formatRelativePlayed(record.lastPlayedMs);
                      const badge = lookupCompatBadge(record.titleId);
                      const verLabel = record.displayVersion
                        ? /^[0-9]/.test(record.displayVersion)
                          ? `v${record.displayVersion}`
                          : record.displayVersion
                        : null;
                      const subParts: string[] = [];
                      if (record.status === 'ejected') {
                        subParts.push('Not Inserted');
                      } else if (playedLabel) {
                        subParts.push(playedLabel);
                      } else {
                        subParts.push('Inserted');
                      }
                      if (record.updateFileName) {
                        subParts.push('+ Update');
                      }
                      const baseTitle =
                        record.status === 'inserted'
                          ? `Launch ${record.name}`
                          : `${record.name} is not inserted. Remount Game Folder to launch.`;
                      return (
                        <div key={record.titleId} class="sys-vgc-cell" role="listitem">
                          <button
                            type="button"
                            class={`sys-vgc-tile ${record.status === 'ejected' ? 'is-ejected' : ''}`.trim()}
                            data-title-id={record.titleId}
                            data-status={record.status}
                            data-compat={badge ?? undefined}
                            disabled={record.status !== 'inserted' || bootActive}
                            title={badge ? `${baseTitle} (${COMPAT_BADGES[badge]})` : baseTitle}
                            onClick={() => {
                              closeIfModal();
                              onBootVgcTitle(record.titleId);
                            }}
                          >
                            <div class="sys-vgc-art">
                              {record.iconBase64 ? (
                                <img
                                  src={`data:image/jpeg;base64,${record.iconBase64}`}
                                  alt=""
                                  loading="lazy"
                                />
                              ) : (
                                <span class="sys-vgc-mono">
                                  {getTitleMonogram(record.name, record.titleId)}
                                </span>
                              )}
                              {badge && (
                                <span class="sys-vgc-badges">
                                  <CompatBadge kind={badge} />
                                </span>
                              )}
                              {verLabel && <span class="sys-vgc-ver">{verLabel}</span>}
                            </div>
                            <div class="sys-vgc-info">
                              <span class="sys-vgc-name">{record.name}</span>
                              <span class="sys-vgc-sub">{subParts.join(' · ')}</span>
                            </div>
                          </button>
                          <button
                            type="button"
                            class={`sys-vgc-gear ${gameSettings.games[record.titleId] ? 'is-set' : ''}`.trim()}
                            aria-label={`Settings for ${record.name}`}
                            title="Game settings"
                            onClick={() => setSettingsGame({ titleId: record.titleId, name: record.name })}
                          >
                            <IconSettings size={16} />
                          </button>
                        </div>
                      );
                    })}
                  </div>

                  {library.titles.length === 0 && (
                    <div class="sys-empty-hero">
                      <div class="sys-empty-copy">
                        <h2 class="sys-empty-title">Add Switch games to your library</h2>
                        <p class="sys-empty-desc">
                          Select a Game Folder containing NSP or XCI files to show cover art and track recently played titles, or open a single file directly.
                        </p>
                      </div>
                      <div class="sys-actions">
                        <button type="button" class="btn btn-primary" onClick={onSelectFolder}>
                          Select Game Folder
                        </button>
                        <button
                          type="button"
                          class="btn"
                          onClick={() => {
                            closeIfModal();
                            onOpenFiles();
                          }}
                        >
                          Open Game File
                        </button>
                      </div>
                    </div>
                  )}
                </>
              )}

              {settingsGame && (
                <GameSettingsModal
                  game={settingsGame}
                  onEditControls={() => {
                    gameOverrides.setEdited(settingsGame);
                    setSettingsGame(null);
                    onSelectSection('controls');
                  }}
                  onClose={() => setSettingsGame(null)}
                />
              )}

              <div class="mobile-page-links" aria-label="Project links">
                <a
                  href="https://relet.dev"
                  target="_blank"
                  rel="noopener noreferrer"
                  class="sidebar-link"
                >
                  relet.dev
                </a>
                <span aria-hidden="true">·</span>
                <a
                  href="https://github.com/xrelet/wasmnx"
                  target="_blank"
                  rel="noopener noreferrer"
                  class="sidebar-link"
                >
                  GitHub
                </a>
                <span aria-hidden="true">·</span>
                <a
                  href={COMMUNITY_URL}
                  target="_blank"
                  rel="noopener noreferrer"
                  class="sidebar-link"
                >
                  Community
                </a>
                <span class="mobile-build mono-val" title={BUILD_VERSION_TITLE}>
                  {BUILD_VERSION_LABEL}
                </span>
              </div>
            </div>
          )}

          {section === 'users' && (
            <div class="sys-stack" id="users-section">
              <div class="sys-row-head">
                <div>
                  <h1 class="sys-page-heading">User Profiles</h1>
                  <p class="sys-meta">
                    {settings.resolved.accounts.length} of {MAX_USER_ACCOUNTS} Switch profiles · Custom icons encode to 256x256 JPEG (128 KiB max)
                  </p>
                </div>
              </div>

              <input
                ref={avatarInputRef}
                id="input-user-avatar"
                type="file"
                accept="image/png,image/jpeg,image/webp,image/gif"
                hidden
                onChange={async (event) => {
                  const input = event.currentTarget as HTMLInputElement;
                  const file = input.files?.[0];
                  const targetUid = avatarUploadUidRef.current;
                  input.value = '';
                  if (!file || !targetUid) return;
                  setAvatarNotice(null);
                  try {
                    const encoded = await encodeProfileAvatarJpeg(file);
                    onUpdateAccount(targetUid, { avatarJpegBase64: encoded.base64 });
                    setAvatarNotice({
                      tone: 'ok',
                      text: `Updated profile icon (${(encoded.byteLength / 1024).toFixed(1)} KiB, 256x256 JPEG).`,
                    });
                  } catch (err) {
                    setAvatarNotice({
                      tone: 'err',
                      text: err instanceof Error ? err.message : String(err),
                    });
                  }
                }}
              />

              {avatarNotice && (
                <div
                  class={`save-notice is-${avatarNotice.tone}`}
                  id="users-avatar-notice"
                  role="status"
                >
                  {avatarNotice.text}
                </div>
              )}

              <div class="sys-card">
                <h3 class="sys-heading">Add Profile</h3>
                <div class="user-add-form">
                  <input
                    id="input-new-user-name"
                    type="text"
                    class="setting-input"
                    placeholder="New profile nickname..."
                    maxLength={32}
                    value={newUserName}
                    onInput={(event) =>
                      setNewUserName((event.currentTarget as HTMLInputElement).value)
                    }
                    onKeyDown={(event) => {
                      if (
                        event.key === 'Enter' &&
                        settings.resolved.accounts.length < MAX_USER_ACCOUNTS
                      ) {
                        onAddAccount(
                          newUserName.trim() || `Player ${settings.resolved.accounts.length + 1}`,
                        );
                        setNewUserName('');
                      }
                    }}
                  />
                  <button
                    type="button"
                    class="btn btn-primary"
                    id="btn-add-user"
                    disabled={settings.resolved.accounts.length >= MAX_USER_ACCOUNTS}
                    onClick={() => {
                      onAddAccount(
                        newUserName.trim() || `Player ${settings.resolved.accounts.length + 1}`,
                      );
                      setNewUserName('');
                    }}
                  >
                    Add Profile
                  </button>
                </div>
              </div>

              {settings.resolved.accounts.length === 0 ? (
                <div class="setup-strip" id="users-empty-oobe-banner" role="status">
                  <span class="setup-strip-text">
                    0 user profiles configured. Booting Home Menu will automatically run Nintendo Switch Initial Setup (starter) to create a profile, or add a profile above.
                  </span>
                </div>
              ) : (
                <ul class="user-list" aria-label="Configured user profiles">
                  {settings.resolved.accounts.map((acc) => {
                    const isActive = acc.uid === settings.resolved.activeAccountUid;
                    return (
                      <li
                        key={acc.uid}
                        class={`user-card ${isActive ? 'is-active' : ''}`.trim()}
                        data-uid={acc.uid}
                      >
                        <div class="user-card-lead">
                          <button
                            type="button"
                            class="user-avatar-btn"
                            title="Upload custom 256x256 JPEG profile icon"
                            aria-label={`Change icon for ${acc.nickname}`}
                            onClick={() => {
                              avatarUploadUidRef.current = acc.uid;
                              avatarInputRef.current?.click();
                            }}
                          >
                            <span
                              class="user-avatar-circle"
                              style={{ backgroundColor: getAccountColorHex(acc.bgColorId) }}
                              aria-hidden="true"
                            >
                              {acc.avatarJpegBase64 ? (
                                <img
                                  class="user-avatar-img"
                                  src={`data:image/jpeg;base64,${acc.avatarJpegBase64}`}
                                  alt=""
                                />
                              ) : (
                                (acc.nickname.slice(0, 2) || 'WX').toUpperCase()
                              )}
                            </span>
                          </button>
                          <div class="user-card-info">
                            <input
                              type="text"
                              class="user-name-input"
                              aria-label={`Nickname for ${acc.nickname}`}
                              maxLength={32}
                              value={accountNameDrafts[acc.uid] ?? acc.nickname}
                              onInput={(event) => {
                                const val = (event.currentTarget as HTMLInputElement).value;
                                setAccountNameDrafts((prev) => ({ ...prev, [acc.uid]: val }));
                              }}
                              onBlur={(event) => {
                                const val = (event.currentTarget as HTMLInputElement).value.trim();
                                setAccountNameDrafts((prev) => {
                                  if (!(acc.uid in prev)) return prev;
                                  const next = { ...prev };
                                  delete next[acc.uid];
                                  return next;
                                });
                                if (val && val !== acc.nickname) {
                                  onUpdateAccount(acc.uid, { nickname: val });
                                }
                              }}
                              onKeyDown={(event) => {
                                if (event.key === 'Enter') {
                                  (event.currentTarget as HTMLInputElement).blur();
                                } else if (event.key === 'Escape') {
                                  setAccountNameDrafts((prev) => {
                                    if (!(acc.uid in prev)) return prev;
                                    const next = { ...prev };
                                    delete next[acc.uid];
                                    return next;
                                  });
                                  (event.currentTarget as HTMLInputElement).blur();
                                }
                              }}
                            />
                            <span class="save-item-meta">
                              {isActive ? 'Active Profile · ' : ''}UID {acc.uid.slice(0, 8)}...{acc.uid.slice(-6)}
                            </span>
                          </div>
                        </div>

                        <div class="user-card-actions">
                          <div class="sys-actions">
                            <button
                              type="button"
                              class="btn"
                              onClick={() => {
                                avatarUploadUidRef.current = acc.uid;
                                avatarInputRef.current?.click();
                              }}
                            >
                              {acc.avatarJpegBase64 ? 'Change Icon' : 'Set Icon'}
                            </button>
                            {canLaunchApplets && (
                              <button
                                type="button"
                                class="btn"
                                disabled={bootActive}
                                title="Open Nintendo Switch user icon editor (playerSelect mode 3)"
                                onClick={() => {
                                  closeIfModal();
                                  onEditAccountIconInHorizon(acc.uid);
                                }}
                              >
                                Edit in Horizon
                              </button>
                            )}
                            {acc.avatarJpegBase64 && (
                              <button
                                type="button"
                                class="btn"
                                onClick={() => {
                                  setAvatarNotice(null);
                                  onUpdateAccount(acc.uid, { avatarJpegBase64: '' });
                                }}
                              >
                                Reset Icon
                              </button>
                            )}
                            {!isActive && (
                              <button
                                type="button"
                                class="btn"
                                onClick={() => onSetActiveAccount(acc.uid)}
                              >
                                Set Active
                              </button>
                            )}
                            <button
                              type="button"
                              class="btn"
                              onClick={() => onDeleteAccount(acc.uid)}
                            >
                              Delete
                            </button>
                          </div>
                        </div>
                      </li>
                    );
                  })}
                </ul>
              )}

              {!lowEndMode && (
                <div class="sys-card">
                  <div class="sys-row-head">
                    <div>
                      <h3 class="sys-heading">Nintendo Switch Initial Setup</h3>
                      <p class="sys-meta">
                        Resets InitialLaunchFlags to 0 and boots Home Menu so qlaunch runs starter cleanly from start to finish.
                      </p>
                    </div>
                    <div class="sys-actions">
                      <button
                        type="button"
                        class="btn btn-primary"
                        id="btn-launch-starter-qlaunch"
                        disabled={!canLaunchApplets || bootActive}
                        onClick={() => {
                          closeIfModal();
                          onLaunchStarter();
                        }}
                      >
                        Run Initial Setup
                      </button>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {section === 'keys' && (
            <div class="sys-stack">
              <div class="sys-card">
                <div class="sys-row-head">
                  <div>
                    <h3 class="sys-heading">Console Keys</h3>
                    <p class="sys-meta">{keysSummary}</p>
                  </div>
                  <div class="sys-actions">
                    <button
                      type="button"
                      class="btn btn-primary"
                      id="btn-modal-add-keys"
                      onClick={onAddKeys}
                    >
                      Add Keys
                    </button>
                    <button
                      type="button"
                      class="btn"
                      id="btn-modal-forget-keys"
                      disabled={locked || !hasAnyKeys}
                      onClick={onForgetKeys}
                    >
                      Forget
                    </button>
                  </div>
                </div>
                <p class="sys-note">
                  Load one or more console prod.keys dumps (merged automatically) and optional title.keys.
                  {vault.titleKeyCount > 0 ? ` Currently storing ${vault.titleKeyCount} title keys.` : ''}
                </p>
                {vault.keysPersisted && vault.rootKeyNames.length > 0 && (
                  <ul class="root-key-list" aria-label="Stored root key names">
                    {vault.rootKeyNames.map((name) => (
                      <li key={name}>{name}</li>
                    ))}
                  </ul>
                )}
              </div>

              <div class="sys-card">
                <div class="sys-row-head">
                  <div>
                    <div class="fw-heading-row">
                      <h3 class="sys-heading">System Firmware</h3>
                      {vault.firmwarePersisted && (() => {
                        const tested = isTestedFirmwareVersion(
                          vault.firmwareDisplayVersion,
                          vault.firmwareDisplayTitle,
                          vault.firmwareFileName,
                        );
                        return (
                          <span
                            id="firmware-compat-badge"
                            class={`fw-compat-badge ${tested ? 'is-tested' : 'is-untested'}`}
                            title={
                              tested
                                ? 'Firmware 23.6.0 is verified with WasmNX'
                                : 'Only firmware 23.6.0 has been tested; other versions may have issues'
                            }
                          >
                            {tested ? <IconCheckCircle size={14} /> : <IconAlertCircle size={14} />}
                            <span>{tested ? 'Tested (23.6.0)' : 'Untested firmware'}</span>
                          </span>
                        );
                      })()}
                    </div>
                    <p class="sys-meta" id="modal-firmware-status">
                      {vault.firmwarePersisted && (vault.firmwareDisplayTitle || vault.firmwareFileName)
                        ? `${vault.firmwareDisplayTitle || vault.firmwareFileName} (${formatByteSize(vault.firmwareByteLength)})`
                        : 'Not loaded'}
                    </p>
                  </div>
                  <div class="sys-actions">
                    <button
                      type="button"
                      class="btn btn-primary"
                      id="btn-modal-add-fw"
                      disabled={locked}
                      onClick={onAddFirmware}
                    >
                      {vault.firmwarePersisted ? 'Replace Firmware' : 'Add Firmware'}
                    </button>
                    <button
                      type="button"
                      class="btn"
                      id="btn-modal-remove-fw"
                      disabled={locked || !vault.firmwarePersisted}
                      onClick={onForgetFirmware}
                    >
                      Remove
                    </button>
                  </div>
                </div>
                <p class="sys-note is-emphasis" id="firmware-recommended-note">
                  Firmware 23.6.0 is recommended; other versions may not work. Provides system fonts, Home Menu, and system applets.
                </p>
              </div>

              <div class="sys-card">
                <div class="sys-row-head">
                  <div>
                    <h3 class="sys-heading">AOT Module Cache</h3>
                    <p class="sys-meta">
                      {aotCachedCount > 0
                        ? `${aotCachedCount} compiled NSO module${aotCachedCount === 1 ? '' : 's'} cached (${telemetry.aotBackend.toUpperCase()})`
                        : `Empty (${telemetry.aotBackend.toUpperCase()})`}
                    </p>
                  </div>
                  <button
                    type="button"
                    class="btn"
                    id="btn-modal-clear-cache"
                    disabled={locked || aotCachedCount === 0}
                    onClick={onClearAotCache}
                  >
                    Clear Cache
                  </button>
                </div>
              </div>

              <div class="sys-card">
                <div class="sys-row-head">
                  <div>
                    <h3 class="sys-heading">Persistent Storage & App Install</h3>
                    <p class="sys-meta" id="storage-persist-status">
                      {storagePersistence.persisted
                        ? 'Protected (persistent storage granted; browser will not auto-evict keys, firmware, or saves)'
                        : storagePersistence.supported
                          ? 'Best-effort storage (browser may clear data under disk pressure unless protected or installed as an app)'
                          : 'Persistent storage API unavailable in this browser'}
                      {storagePersistence.usageBytes !== null
                        ? ` · ${formatByteSize(storagePersistence.usageBytes)} used`
                        : ''}
                      {storagePersistence.quotaBytes !== null
                        ? ` of ${formatByteSize(storagePersistence.quotaBytes)}`
                        : ''}
                    </p>
                  </div>
                  <div class="sys-actions">
                    {storagePersistence.supported && !storagePersistence.persisted && (
                      <button
                        type="button"
                        class="btn btn-primary"
                        id="btn-request-persist"
                        onClick={onRequestPersistentStorage}
                      >
                        Protect Storage
                      </button>
                    )}
                    {pwaCanInstall && !pwaInstalled && (
                      <button
                        type="button"
                        class="btn"
                        id="btn-install-pwa-keys"
                        onClick={onInstallPwa}
                      >
                        Install App
                      </button>
                    )}
                  </div>
                </div>
              </div>

              <div class="sys-card">
                <div class="sys-row-head">
                  <div>
                    <h3 class="sys-heading">System Applets</h3>
                    <p class="sys-meta">
                      {canLaunchApplets ? 'Ready' : 'Requires prod.keys and Firmware 23.6.0'}
                    </p>
                  </div>
                </div>
                <div class="applet-grid">
                  {applets.map((applet) => (
                    <button
                      key={applet.id}
                      type="button"
                      class="applet-btn"
                      disabled={!canLaunchApplets || bootActive}
                      onClick={() => {
                        closeIfModal();
                        onBootApplet(applet.programId, applet.label);
                      }}
                    >
                      <span class="applet-btn-label">{applet.label}</span>
                      <span class="applet-btn-id">{applet.shortName}</span>
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}

          {section === 'saves' && (
            <div class="sys-stack">
              <div class="sys-row-head">
                <div>
                  <h1 class="sys-page-heading">Save Data</h1>
                  <p class="sys-meta">
                    {visibleSaves.length > 0
                      ? `${visibleSaves.length} save${visibleSaves.length === 1 ? '' : 's'} shown · JKSV .zip export & import supported`
                      : systemSaveCount > 0
                        ? `No game saves yet (${systemSaveCount} system save${systemSaveCount === 1 ? '' : 's'} hidden) · JKSV .zip import supported`
                        : 'No save data stored yet · Import JKSV .zip backups or save folders'}
                  </p>
                </div>
                <div class="sys-actions">
                  <button
                    type="button"
                    class="btn btn-with-icon"
                    id="btn-save-export-all"
                    disabled={saves.length === 0}
                    onClick={onExportAllSaves}
                  >
                    <IconExport size={15} />
                    <span>Export All</span>
                  </button>
                  <button
                    type="button"
                    class="btn btn-primary btn-with-icon"
                    id="btn-save-import-zip"
                    disabled={locked}
                    onClick={() => onImportSaveZip()}
                  >
                    <IconImport size={15} />
                    <span>Import ZIP</span>
                  </button>
                  <button
                    type="button"
                    class="btn btn-with-icon"
                    id="btn-save-import-folder"
                    disabled={locked}
                    onClick={() => onImportSaveFolder()}
                  >
                    <IconFolder size={15} />
                    <span>Import Folder</span>
                  </button>
                </div>
              </div>

              {saveNotice && (
                <div
                  id="save-feedback-banner"
                  class={`save-notice is-${saveNotice.tone}`}
                  role={saveNotice.tone === 'err' ? 'alert' : 'status'}
                >
                  {saveNotice.text}
                </div>
              )}

              {visibleSaves.length === 0 ? (
                <div class="sys-empty">
                  {systemSaveCount > 0 && !showSystemSaves
                    ? 'No game save data stored yet. Enable "Show system saves" below to inspect Horizon OS system saves.'
                    : 'Game save data is stored automatically when titles commit changes, or imported from JKSV .zip backups and save folders.'}
                </div>
              ) : (
                <ul class="save-list">
                  {visibleSaves.map((save) => {
                    const titleRec = library.titles.find(
                      (t) => t.titleId.toUpperCase() === save.titleId.toUpperCase(),
                    );
                    const sysInfo = getSystemTitleInfo(save.titleId);
                    const displayName = titleRec?.name ?? sysInfo?.name ?? save.titleId;
                    const isHomeMenuSave = save.titleId.toUpperCase() === '0100000000001000';
                    const saveProfile = save.accountUid
                      ? settings.resolved.accounts.find((a) => a.uid === save.accountUid)
                      : null;
                    const profileLabel = save.accountUid
                      ? (saveProfile?.nickname ?? `User ${save.accountUid.slice(-6)}`)
                      : sysInfo
                        ? 'System'
                        : 'Shared';
                    const profileColor = saveProfile
                      ? getAccountColorHex(saveProfile.bgColorId)
                      : undefined;
                    return (
                      <li
                        key={save.storageKey}
                        class="save-item"
                        data-title-id={save.titleId}
                        data-storage-key={save.storageKey}
                      >
                        <div class="save-item-lead">
                          <div class="save-item-thumb" aria-hidden="true">
                            {titleRec?.iconBase64 ? (
                              <img
                                src={`data:image/jpeg;base64,${titleRec.iconBase64}`}
                                alt=""
                                loading="lazy"
                              />
                            ) : isHomeMenuSave ? (
                              <HomeMenuCoverArt />
                            ) : (
                              <span>
                                {getTitleMonogram(displayName, save.titleId)}
                              </span>
                            )}
                          </div>
                          <div class="save-item-info">
                            <div class="save-item-title-row">
                              <span class="save-item-name">{displayName}</span>
                              <span class="save-user-badge">
                                {profileColor && (
                                  <span
                                    class="save-user-dot"
                                    style={{ backgroundColor: profileColor }}
                                    aria-hidden="true"
                                  />
                                )}
                                <span>{profileLabel}</span>
                              </span>
                            </div>
                            <span class="save-item-meta">
                              {sysInfo ? `${sysInfo.shortName} · ` : ''}
                              {save.titleId} · {save.fileCount} file{save.fileCount === 1 ? '' : 's'} ·{' '}
                              {formatByteSize(save.totalBytes)}
                            </span>
                          </div>
                        </div>
                        <div class="sys-actions">
                          <button
                            type="button"
                            class="btn btn-with-icon"
                            id={`btn-export-save-${save.storageKey.replace(/:/g, '-')}`}
                            onClick={() => onExportSave(save.storageKey)}
                          >
                            <IconExport size={14} />
                            <span>Export ZIP</span>
                          </button>
                          <button
                            type="button"
                            class="btn"
                            id={`btn-replace-save-${save.storageKey.replace(/:/g, '-')}`}
                            disabled={locked}
                            onClick={() => onImportSaveZip(save.storageKey)}
                          >
                            Replace
                          </button>
                          <button
                            type="button"
                            class="btn"
                            id={`btn-delete-save-${save.storageKey.replace(/:/g, '-')}`}
                            disabled={locked}
                            onClick={() => onDeleteSave(save.storageKey)}
                          >
                            Delete
                          </button>
                        </div>
                      </li>
                    );
                  })}
                </ul>
              )}

              <div class="save-manager-footer">
                <label class="save-system-toggle" for="chk-show-system-saves">
                  <input
                    type="checkbox"
                    id="chk-show-system-saves"
                    checked={showSystemSaves}
                    onChange={(e) => setShowSystemSaves((e.currentTarget as HTMLInputElement).checked)}
                  />
                  <span>
                    Show system saves
                    {systemSaveCount > 0 ? ` (${systemSaveCount})` : ''}
                  </span>
                </label>
              </div>
            </div>
          )}

          {section === 'settings' && (
            <div class="sys-stack">
              <div class="sys-card">
                <div class="sys-row-head">
                  <div>
                    <h3 class="sys-heading">Performance & Mode</h3>
                    <p class="sys-meta">Device profile, dock state, theme, and graphics backend</p>
                  </div>
                  <div class="sys-actions">
                    <button
                      type="button"
                      class="btn"
                      id="btn-open-setup-wizard"
                      disabled={locked}
                      onClick={() => {
                        closeIfModal();
                        onOpenSetupWizard();
                      }}
                    >
                      Run Setup Wizard
                    </button>
                    <button
                      type="button"
                      class="btn"
                      id="btn-modal-reset-settings"
                      disabled={locked}
                      onClick={onResetSettings}
                    >
                      Reset Defaults
                    </button>
                  </div>
                </div>

                <div class="sys-field-list">
                  <label class="sys-toggle-row" htmlFor="chk-low-end-mode">
                    <div class="sys-toggle-copy">
                      <span class="sys-field-label">Low-End Device Mode</span>
                      <span class="sys-field-desc">
                        Disables Home Menu (qlaunch) and Quick Settings (overlayDisp), hides Home and Quick Menu buttons, and caps compile workers to reduce memory usage.
                      </span>
                    </div>
                    <input
                      type="checkbox"
                      id="chk-low-end-mode"
                      disabled={locked}
                      checked={settings.stored.lowEndMode}
                      onChange={(event) => {
                        onUpdateSettings({
                          lowEndMode: (event.currentTarget as HTMLInputElement).checked,
                        });
                      }}
                    />
                  </label>

                  <div class="sys-field-row">
                    <div class="sys-toggle-copy">
                      <span class="sys-field-label">Console Mode</span>
                      <span class="sys-field-desc">
                        Switches between TV (Docked) and Handheld mode live.
                      </span>
                    </div>
                    <div class="segmented" role="group" aria-label="Console mode">
                      {(['docked', 'handheld'] as readonly OperationModeSetting[]).map((opMode) => (
                        <button
                          key={opMode}
                          type="button"
                          class={`seg-btn ${settings.resolved.operationMode === opMode ? 'is-active' : ''}`.trim()}
                          aria-pressed={settings.resolved.operationMode === opMode}
                          onClick={() => onUpdateSettings({ operationMode: opMode })}
                        >
                          {opMode === 'docked' ? 'Docked' : 'Handheld'}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div class="sys-field-row">
                    <div class="sys-toggle-copy">
                      <span class="sys-field-label">ASTC Texture Recompression</span>
                      <span class="sys-field-desc">
                        Recompresses ASTC textures into BC7 or BC3 on GPUs without native ASTC to cut VRAM usage by 4x.
                      </span>
                    </div>
                    <select
                      id="set-astc-recompression"
                      class="setting-select"
                      value={settings.stored.astcRecompression}
                      onChange={(event) => {
                        onUpdateSettings({
                          astcRecompression: (event.currentTarget as HTMLSelectElement)
                            .value as AstcRecompressionSetting,
                        });
                      }}
                    >
                      <option value="bc7">BC7 (High Quality)</option>
                      <option value="bc3">BC3 (Fast)</option>
                      <option value="off">Off (RGBA8)</option>
                    </select>
                  </div>

                  <div class="sys-field-row">
                    <div class="sys-toggle-copy">
                      <span class="sys-field-label">Theme</span>
                      <span class="sys-field-desc">
                        Applies Horizon Basic White or Basic Black to both this interface and Home Menu.
                      </span>
                    </div>
                    <select
                      id="set-theme"
                      class="setting-select"
                      value={settings.stored.themeMode}
                      onChange={(event) => {
                        onUpdateSettings({
                          themeMode: (event.currentTarget as HTMLSelectElement).value as ThemeModeSetting,
                        });
                      }}
                    >
                      <option value="auto">Auto ({browserThemeLabel})</option>
                      <option value="light">Basic White</option>
                      <option value="dark">Basic Black</option>
                    </select>
                  </div>

                  <div class="sys-field-row">
                    <div class="sys-toggle-copy">
                      <span class="sys-field-label">Graphics Backend</span>
                      <span class="sys-field-desc" title={gpu.adapterDescription || undefined}>
                        {gpuBackend === 'webgl2'
                          ? `WebGL2 (Limited 2D)${formatGpuAdapterLabel(gpu.adapterDescription) ? ` · ${formatGpuAdapterLabel(gpu.adapterDescription)}` : ''}`
                          : `WebGPU · ${formatGpuAdapterLabel(gpu.adapterDescription) || 'Ready'}`}
                      </span>
                    </div>
                    <button
                      type="button"
                      class="btn"
                      id="btn-modal-change-backend"
                      disabled={locked}
                      onClick={() => {
                        closeIfModal();
                        onOpenCompatGate();
                      }}
                    >
                      Change Backend
                    </button>
                  </div>
                </div>
              </div>

              <div class="sys-card">
                <h3 class="sys-heading">System & Region</h3>
                <div class="sys-field-list">
                  <div class="sys-field-row">
                    <label class="sys-field-label" htmlFor="set-nickname">
                      Console Nickname
                    </label>
                    <input
                      id="set-nickname"
                      type="text"
                      class="setting-input"
                      maxLength={32}
                      value={nicknameDraft}
                      onInput={(event) =>
                        setNicknameDraft((event.currentTarget as HTMLInputElement).value)
                      }
                      onBlur={() => onUpdateSettings({ nickname: nicknameDraft })}
                      onKeyDown={(event) => {
                        if (event.key === 'Enter') {
                          onUpdateSettings({ nickname: nicknameDraft });
                        }
                      }}
                    />
                  </div>

                  <div class="sys-field-row">
                    <label class="sys-field-label" htmlFor="set-language">
                      Language
                    </label>
                    <select
                      id="set-language"
                      class="setting-select"
                      value={settings.stored.languageMode}
                      onChange={(event) => {
                        onUpdateSettings({
                          languageMode: (event.currentTarget as HTMLSelectElement).value as
                            | 'auto'
                            | SwitchLanguageCode,
                        });
                      }}
                    >
                      <option value="auto">Auto ({browserLangLabel})</option>
                      {SWITCH_LANGUAGES.map((opt) => (
                        <option key={opt.code} value={opt.code}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div class="sys-field-row">
                    <label class="sys-field-label" htmlFor="set-region">
                      Region
                    </label>
                    <select
                      id="set-region"
                      class="setting-select"
                      value={
                        settings.stored.regionMode === 'auto'
                          ? 'auto'
                          : String(settings.stored.regionMode)
                      }
                      onChange={(event) => {
                        const raw = (event.currentTarget as HTMLSelectElement).value;
                        onUpdateSettings({
                          regionMode: raw === 'auto' ? 'auto' : Number.parseInt(raw, 10),
                        });
                      }}
                    >
                      <option value="auto">Auto ({browserRegionLabel})</option>
                      {SWITCH_REGIONS.map((reg) => (
                        <option key={reg.code} value={String(reg.code)}>
                          {reg.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div class="sys-field-row">
                    <label class="sys-field-label" htmlFor="set-timezone">
                      Time Zone
                    </label>
                    <select
                      id="set-timezone"
                      class="setting-select"
                      value={settings.stored.timezoneMode}
                      onChange={(event) => {
                        onUpdateSettings({
                          timezoneMode: (event.currentTarget as HTMLSelectElement).value,
                        });
                      }}
                    >
                      <option value="auto">Auto ({settings.browserDetected.timezone})</option>
                      {timezoneOptions.map((tz) => (
                        <option key={tz} value={tz}>
                          {tz}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div class="sys-field-row">
                    <div class="sys-toggle-copy">
                      <span class="sys-field-label">Console Clock (RTC)</span>
                      <span class="sys-field-desc mono-val">
                        {formatConsoleClock(liveConsoleEpochMs, settings.resolved.utcOffsetSeconds)}
                      </span>
                    </div>
                    <select
                      aria-label="RTC clock source"
                      class="setting-select"
                      value={settings.stored.rtcMode}
                      onChange={(event) => {
                        const nextMode = (event.currentTarget as HTMLSelectElement).value as
                          | 'auto'
                          | 'custom';
                        if (nextMode === 'auto') {
                          onUpdateSettings({ rtcMode: 'auto', rtcOffsetSeconds: 0 });
                        } else {
                          setCustomDateTimeDraft(formatDateTimeLocalInput(liveConsoleEpochMs));
                          onUpdateSettings({ rtcMode: 'custom' });
                        }
                      }}
                    >
                      <option value="auto">Sync with Browser</option>
                      <option value="custom">Custom Offset</option>
                    </select>
                  </div>

                  {settings.stored.rtcMode === 'custom' && (
                    <div class="sys-field-row">
                      <label class="sys-field-label" htmlFor="set-rtc-custom">
                        Set Date & Time
                      </label>
                      <div class="sys-actions">
                        <input
                          id="set-rtc-custom"
                          type="datetime-local"
                          class="setting-input"
                          value={customDateTimeDraft}
                          onInput={(event) =>
                            setCustomDateTimeDraft((event.currentTarget as HTMLInputElement).value)
                          }
                        />
                        <button
                          type="button"
                          class="btn"
                          onClick={() => {
                            const parsed = Date.parse(customDateTimeDraft);
                            if (Number.isFinite(parsed)) {
                              onUpdateSettings({
                                rtcMode: 'custom',
                                rtcOffsetSeconds: Math.round((parsed - Date.now()) / 1000),
                              });
                            }
                          }}
                        >
                          Apply
                        </button>
                      </div>
                    </div>
                  )}

                  <label class="sys-toggle-row" htmlFor="chk-skip-account">
                    <span class="sys-field-label">Skip Account Selection</span>
                    <input
                      type="checkbox"
                      id="chk-skip-account"
                      checked={settings.stored.skipAccountSelection}
                      onChange={(event) =>
                        onUpdateSettings({
                          skipAccountSelection: (event.currentTarget as HTMLInputElement).checked,
                        })
                      }
                    />
                  </label>

                  <label class="sys-toggle-row" htmlFor="chk-battery-pct">
                    <span class="sys-field-label">Show Battery Percentage</span>
                    <input
                      type="checkbox"
                      id="chk-battery-pct"
                      checked={settings.stored.batteryPercent}
                      onChange={(event) =>
                        onUpdateSettings({
                          batteryPercent: (event.currentTarget as HTMLInputElement).checked,
                        })
                      }
                    />
                  </label>
                </div>
              </div>

              <div class="sys-card">
                <h3 class="sys-heading">Developer</h3>
                <div class="sys-field-list">
                  <label class="sys-toggle-row" htmlFor="chk-inspector">
                    <div class="sys-toggle-copy">
                      <span class="sys-field-label">Inspector</span>
                      <span class="sys-field-desc">
                        Adds a button to the top bar for logs, GPU stats, and loaded modules.
                      </span>
                    </div>
                    <input
                      type="checkbox"
                      id="chk-inspector"
                      checked={inspectorEnabled}
                      onChange={(event) =>
                        onSetInspectorEnabled((event.currentTarget as HTMLInputElement).checked)
                      }
                    />
                  </label>
                </div>
              </div>
            </div>
          )}

          {section === 'controls' && (
            <ControllerSettings
              driver={hidDriver}
              lowEndMode={lowEndMode}
              operationMode={settings.resolved.operationMode}
              onSetOperationMode={(operationMode) => onUpdateSettings({ operationMode })}
            />
          )}

          {section === 'experimental' && (
            <div class="sys-stack" id="experimental-section">
              <div class="sys-card">
                <div class="sys-row-head">
                  <div>
                    <h3 class="sys-heading">Experimental</h3>
                    <p class="sys-meta">Early features you can turn on now</p>
                  </div>
                  <div class="sys-actions">
                    <button
                      type="button"
                      class="btn"
                      id="btn-experimental-reset"
                      onClick={() => {
                        featureFlags.reset();
                        onSelectSection('about');
                      }}
                    >
                      Turn Off and Hide
                    </button>
                  </div>
                </div>

                <div class="sys-field-list">
                  <label class="sys-toggle-row" htmlFor="chk-flag-local-play">
                    <div class="sys-toggle-copy">
                      <span class="sys-field-label">Local Wireless Play</span>
                      <span class="sys-field-desc">
                        Adds a Local play button to the status bar for sharing a room with friends in other browsers. Applies the next time a game starts.
                      </span>
                    </div>
                    <input
                      type="checkbox"
                      id="chk-flag-local-play"
                      checked={flags.enabled.localPlay}
                      onChange={(event) =>
                        featureFlags.setEnabled(
                          'localPlay',
                          (event.currentTarget as HTMLInputElement).checked,
                        )
                      }
                    />
                  </label>
                </div>
              </div>
              {flags.enabled.localPlay && <RoomNoticeSettings />}
              {flags.enabled.localPlay && <LdnServerSettings />}
            </div>
          )}

          {section === 'about' && (
            <div class="sys-stack" id="about-section">
              <div class="sys-row-head">
                <div class="about-brand-head">
                  <img class="about-brand-logo" src="/icons/icon.svg" alt="WasmNX logo" width={48} height={48} />
                  <div>
                    <h1 class="sys-page-heading">WasmNX</h1>
                    <p class="sys-meta">
                      An experimental, high-performance Nintendo Switch emulator for the web platform.
                    </p>
                  </div>
                </div>
              </div>

              <div class="sys-card">
                <div class="about-link-list">
                  <a
                    href="https://relet.dev"
                    target="_blank"
                    rel="noopener noreferrer"
                    class="about-link-row"
                    id="link-about-relet"
                  >
                    <div class="about-link-copy">
                      <span class="about-link-title">relet.dev</span>
                      <span class="about-link-url mono-val">https://relet.dev</span>
                    </div>
                    <IconExternalLink size={16} />
                  </a>

                  <a
                    href="https://github.com/xrelet/wasmnx"
                    target="_blank"
                    rel="noopener noreferrer"
                    class="about-link-row"
                    id="link-about-github"
                  >
                    <div class="about-link-copy">
                      <span class="about-link-title">GitHub</span>
                      <span class="about-link-url mono-val">https://github.com/xrelet/wasmnx</span>
                    </div>
                    <IconExternalLink size={16} />
                  </a>

                  <a
                    href={COMMUNITY_URL}
                    target="_blank"
                    rel="noopener noreferrer"
                    class="about-link-row"
                    id="link-about-community"
                  >
                    <div class="about-link-copy">
                      <span class="about-link-title">Community on Fluxer</span>
                      <span class="about-link-url mono-val">{COMMUNITY_URL}</span>
                    </div>
                    <IconExternalLink size={16} />
                  </a>
                </div>
              </div>

              <div class="sys-card" id="about-changelog">
                <h2 class="sys-heading">What's New</h2>
                {CHANGELOG.map((entry, idx) => (
                  <details key={entry.title} class="changelog-entry" open={idx === 0}>
                    <summary>{entry.title}</summary>
                    <ul>
                      {entry.changes.map((change) => (
                        <li key={change}>{change}</li>
                      ))}
                    </ul>
                  </details>
                ))}
              </div>

              <div class="sys-card">
                <div class="sys-row-head">
                  <h2 class="sys-heading">Runtime</h2>
                  <div class="sys-actions">
                    {pwaCanInstall && !pwaInstalled && (
                      <button
                        type="button"
                        class="btn btn-primary"
                        id="btn-install-pwa-about"
                        onClick={onInstallPwa}
                      >
                        Install App
                      </button>
                    )}
                    <button
                      type="button"
                      class="btn"
                      disabled={locked}
                      onClick={onOpenCompatGate}
                    >
                      Compatibility
                    </button>
                    <button
                      type="button"
                      class="btn"
                      disabled={locked}
                      onClick={onOpenSetupWizard}
                    >
                      Setup
                    </button>
                    <button
                      type="button"
                      class="btn"
                      id="btn-start-tour"
                      disabled={locked}
                      onClick={onStartTour}
                    >
                      Take the Tour
                    </button>
                  </div>
                </div>

                <div class="sys-form">
                  <div class="sys-field-row">
                    <span class="sys-field-label">Version</span>
                    <span class="mono-val" title={BUILD_VERSION_TITLE}>
                      {BUILD_VERSION_LABEL}
                    </span>
                  </div>
                  <div class="sys-field-row">
                    <span class="sys-field-label">Graphics</span>
                    <span
                      class="mono-val"
                      title={
                        gpu.initialized &&
                        gpu.adapterDescription &&
                        gpu.adapterDescription !== 'uninitialized'
                          ? gpu.adapterDescription
                          : undefined
                      }
                    >
                      {gpuBackend === 'webgl2' ? 'WebGL2' : 'WebGPU'}
                      {gpu.initialized && formatGpuAdapterLabel(gpu.adapterDescription)
                        ? ` · ${formatGpuAdapterLabel(gpu.adapterDescription)}`
                        : ''}
                    </span>
                  </div>
                  <div class="sys-field-row">
                    <span class="sys-field-label">Firmware</span>
                    <span class="mono-val">
                      {vault.firmwarePersisted
                        ? vault.firmwareDisplayTitle ||
                          vault.firmwareDisplayVersion ||
                          'Installed'
                        : 'Not installed'}
                    </span>
                  </div>
                  <div class="sys-field-row">
                    <span class="sys-field-label">AOT Cache</span>
                    <span class="mono-val">
                      {aotCachedCount} {aotCachedCount === 1 ? 'module' : 'modules'}
                    </span>
                  </div>
                  <div class="sys-field-row">
                    <span class="sys-field-label">Storage</span>
                    <span class="mono-val">
                      {storagePersistence.persisted ? 'Persistent' : 'Temporary'}
                      {storagePersistence.usageBytes !== null
                        ? ` · ${formatByteSize(storagePersistence.usageBytes)} used`
                        : ''}
                    </span>
                  </div>
                  <div class="sys-field-row">
                    <span class="sys-field-label">License</span>
                    <span class="mono-val">GPL-2.0-or-later</span>
                  </div>
                </div>
              </div>

              <div class="sys-card">
                <h2 class="sys-heading">Credits</h2>
                <div class="about-link-list">
                  <a
                    href="https://git.eden-emu.dev/eden-emu/eden"
                    target="_blank"
                    rel="noopener noreferrer"
                    class="about-link-row"
                    id="link-about-eden"
                  >
                    <div class="about-link-copy">
                      <span class="about-link-title">Eden</span>
                      <span class="about-link-url mono-val">
                        https://git.eden-emu.dev/eden-emu/eden
                      </span>
                    </div>
                    <IconExternalLink size={16} />
                  </a>
                  <a
                    href="https://github.com/alula/Ryujinx"
                    target="_blank"
                    rel="noopener noreferrer"
                    class="about-link-row"
                    id="link-about-ryujinx-alula"
                  >
                    <div class="about-link-copy">
                      <span class="about-link-title">Ryujinx (alula)</span>
                      <span class="about-link-url mono-val">
                        https://github.com/alula/Ryujinx
                      </span>
                    </div>
                    <IconExternalLink size={16} />
                  </a>
                  <a
                    href="https://git.ryujinx.app/projects/Ryubing"
                    target="_blank"
                    rel="noopener noreferrer"
                    class="about-link-row"
                    id="link-about-ryujinx-ryubing"
                  >
                    <div class="about-link-copy">
                      <span class="about-link-title">Ryujinx (Ryubing)</span>
                      <span class="about-link-url mono-val">
                        https://git.ryujinx.app/projects/Ryubing
                      </span>
                    </div>
                    <IconExternalLink size={16} />
                  </a>
                  <a
                    href="https://github.com/KKiiya/Ryujinx-OpenPak"
                    target="_blank"
                    rel="noopener noreferrer"
                    class="about-link-row"
                    id="link-about-ryujinx-openpak"
                  >
                    <div class="about-link-copy">
                      <span class="about-link-title">Ryujinx (OpenPak)</span>
                      <span class="about-link-url mono-val">
                        https://github.com/KKiiya/Ryujinx-OpenPak
                      </span>
                    </div>
                    <IconExternalLink size={16} />
                  </a>
                </div>
                <p class="sys-note">
                  Vendors yuzu shader_recompiler (GPL-2.0-or-later), dynarmic (0BSD), and stb. References Atmosphere, SwitchBrew, and JKSV. See{' '}
                  <a
                    href="https://github.com/xrelet/wasmnx/blob/main/THIRD_PARTY_NOTICES.md"
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    THIRD_PARTY_NOTICES.md
                  </a>
                  .
                </p>
              </div>

              {!flags.unlocked && (
                <button
                  type="button"
                  class="btn"
                  id="btn-enable-experimental"
                  onClick={openExperimental}
                >
                  Enable Experimental Options
                </button>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );

  if (mode === 'modal') {
    return (
      <div
        class="sysmodal-backdrop"
        id="system-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="sysmodal-title"
        onClick={(event) => {
          if (event.target === event.currentTarget && onClose) {
            onClose();
          }
        }}
      >
        {shellContent}
      </div>
    );
  }

  return shellContent;
}
