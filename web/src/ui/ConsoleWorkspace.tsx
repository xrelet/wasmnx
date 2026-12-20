import { useEffect, useMemo, useState } from 'preact/hooks';
import { DEFAULT_KEY_BINDINGS, formatPressedButtons } from '../input/hid_driver';
import {
  SYSTEM_APPLETS,
  type SystemSettingsPatch,
  type TelemetrySnapshot,
  type VgcTitleRecord,
} from '../runtime/emulator_host';
import {
  COMMON_TIMEZONES,
  SWITCH_LANGUAGES,
  SWITCH_REGIONS,
  type OperationModeSetting,
  type SwitchLanguageCode,
  type ThemeModeSetting,
} from '../runtime/system_settings';
import { formatByteSize } from './BootOverlay';
import {
  HomeMenuCoverArt,
  IconClose,
  IconExport,
  IconFolder,
  IconGamepad,
  IconImport,
  IconKeys,
  IconOpenFile,
  IconSaves,
  IconSettings,
} from './Icons';

export type WorkspaceSection = 'library' | 'keys' | 'saves' | 'settings' | 'controls';

const SECTIONS: readonly { id: WorkspaceSection; label: string }[] = [
  { id: 'library', label: 'Library' },
  { id: 'keys', label: 'Keys & Firmware' },
  { id: 'saves', label: 'Save Data' },
  { id: 'settings', label: 'Console Settings' },
  { id: 'controls', label: 'Controls' },
];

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
  onExportSave: (titleId: string) => void;
  onImportSaveZip: (targetTitleId?: string) => void;
  onImportSaveFolder: (targetTitleId?: string) => void;
  onDeleteSave: (titleId: string) => void;
  onOpenCompatGate: () => void;
  onUpdateSettings: (patch: SystemSettingsPatch) => void;
  onResetSettings: () => void;
}

export function ConsoleWorkspace({
  mode,
  section,
  telemetry,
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
  onImportSaveZip,
  onImportSaveFolder,
  onDeleteSave,
  onOpenCompatGate,
  onUpdateSettings,
  onResetSettings,
}: ConsoleWorkspaceProps) {
  const { vault, library, saves, settings, gpu, gpuBackend, hid, bootProgress, aotCachedCount } =
    telemetry;
  const [clockNowMs, setClockNowMs] = useState<number>(() => Date.now());
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [importTargetMode, setImportTargetMode] = useState<string>('');
  const [customImportTitleId, setCustomImportTitleId] = useState<string>('');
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

  const uniqueBindings = useMemo(() => {
    const seen = new Set<string>();
    return DEFAULT_KEY_BINDINGS.filter((binding) => {
      if (seen.has(binding.action)) return false;
      seen.add(binding.action);
      return true;
    });
  }, []);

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

  const saveTargetOptions = useMemo(() => {
    const map = new Map<string, string>();
    for (const t of library.titles) {
      map.set(t.titleId.toUpperCase(), t.name);
    }
    for (const s of saves) {
      const id = s.titleId.toUpperCase();
      if (!map.has(id)) {
        map.set(id, id);
      }
    }
    return Array.from(map.entries()).map(([titleId, name]) => ({ titleId, name }));
  }, [library.titles, saves]);

  const resolvedImportTargetId =
    importTargetMode === '__custom__'
      ? customImportTitleId.trim() || undefined
      : importTargetMode || undefined;

  const browserLangLabel =
    SWITCH_LANGUAGES.find((l) => l.code === settings.browserDetected.language)?.label ??
    settings.browserDetected.language;
  const browserRegionLabel =
    SWITCH_REGIONS.find((r) => r.code === settings.browserDetected.regionCode)?.label ?? 'Americas';
  const browserThemeLabel =
    settings.browserDetected.colorSetId === 1 ? 'Basic Black' : 'Basic White';
  const liveConsoleEpochMs = clockNowMs + settings.resolved.rtcOffsetSeconds * 1000;
  const bootActive = bootProgress.active;
  const lowEndMode = settings.resolved.lowEndMode;
  const hasAnyKeys = vault.keysPersisted || vault.titleKeyCount > 0;
  const canLaunchApplets = !lowEndMode && vault.keysPersisted && vault.firmwarePersisted;
  const canRemount = library.hasSavedFolderHandle && !library.mountedFolderName;
  const isMounted = Boolean(library.mountedFolderName);
  const pressedButtons = formatPressedButtons(hid.buttons);
  const needsSetup = !vault.keysPersisted || !vault.firmwarePersisted;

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

  const sectionIcon = (id: WorkspaceSection) => {
    switch (id) {
      case 'library':
        return <IconFolder size={18} />;
      case 'keys':
        return <IconKeys size={18} />;
      case 'saves':
        return <IconSaves size={18} />;
      case 'settings':
        return <IconSettings size={18} />;
      case 'controls':
        return <IconGamepad size={18} />;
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
            {SECTIONS.map((item) => {
              const active = section === item.id;
              const badge =
                item.id === 'library' && library.titles.length > 0
                  ? String(library.titles.length)
                  : item.id === 'saves' && saves.length > 0
                    ? String(saves.length)
                    : null;
              const showAlertDot = item.id === 'keys' && !vault.keysPersisted;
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
                </button>
              );
            })}
          </nav>

          <div class="sysmodal-sidebar-foot">
            <div class="sidebar-fw-summary" id="sidebar-fw-summary">
              {vault.firmwarePersisted && vault.firmwareDisplayTitle
                ? vault.firmwareDisplayTitle
                : 'Firmware 23.6.0 recommended'}
            </div>
          </div>
        </aside>

        <div class="sysmodal-pane">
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
                      disabled={library.scanning}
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
                      return (
                        <button
                          key={record.titleId}
                          type="button"
                          role="listitem"
                          class={`sys-vgc-tile ${record.status === 'ejected' ? 'is-ejected' : ''}`.trim()}
                          data-title-id={record.titleId}
                          data-status={record.status}
                          disabled={record.status !== 'inserted' || bootActive}
                          title={
                            record.status === 'inserted'
                              ? `Launch ${record.name}`
                              : `${record.name} is not inserted. Remount Game Folder to launch.`
                          }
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
                            {verLabel && <span class="sys-vgc-ver">{verLabel}</span>}
                          </div>
                          <div class="sys-vgc-info">
                            <span class="sys-vgc-name">{record.name}</span>
                            <span class="sys-vgc-sub">{subParts.join(' · ')}</span>
                          </div>
                        </button>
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
                      disabled={!hasAnyKeys}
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
                    <h3 class="sys-heading">System Firmware</h3>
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
                      onClick={onAddFirmware}
                    >
                      {vault.firmwarePersisted ? 'Replace Firmware' : 'Add Firmware'}
                    </button>
                    <button
                      type="button"
                      class="btn"
                      id="btn-modal-remove-fw"
                      disabled={!vault.firmwarePersisted}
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
                    disabled={aotCachedCount === 0}
                    onClick={onClearAotCache}
                  >
                    Clear Cache
                  </button>
                </div>
              </div>

              <div class="sys-card">
                <div class="sys-row-head">
                  <div>
                    <h3 class="sys-heading">System Applets</h3>
                    <p class="sys-meta">
                      {lowEndMode
                        ? 'Disabled while Low-End Device Mode is active'
                        : canLaunchApplets
                          ? 'Ready'
                          : 'Requires prod.keys and Firmware 23.6.0'}
                    </p>
                  </div>
                </div>
                {!lowEndMode && (
                  <div class="applet-grid">
                    {SYSTEM_APPLETS.map((applet) => (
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
                )}
              </div>
            </div>
          )}

          {section === 'saves' && (
            <div class="sys-stack">
              <div class="sys-row-head">
                <div>
                  <h1 class="sys-page-heading">Save Data</h1>
                  <p class="sys-meta">
                    {saves.length > 0
                      ? `${saves.length} title${saves.length === 1 ? '' : 's'} saved · JKSV .zip export & import supported`
                      : 'No save data stored yet · Import JKSV .zip backups or save folders'}
                  </p>
                </div>
                <div class="sys-actions">
                  <button
                    type="button"
                    class="btn btn-primary btn-with-icon"
                    id="btn-save-import-zip"
                    onClick={() => onImportSaveZip(resolvedImportTargetId)}
                  >
                    <IconImport size={15} />
                    <span>Import ZIP</span>
                  </button>
                  <button
                    type="button"
                    class="btn btn-with-icon"
                    id="btn-save-import-folder"
                    onClick={() => onImportSaveFolder(resolvedImportTargetId)}
                  >
                    <IconFolder size={15} />
                    <span>Import Folder</span>
                  </button>
                </div>
              </div>

              <div class="sys-card">
                <div class="sys-field-row">
                  <div class="sys-toggle-copy">
                    <label class="sys-field-label" htmlFor="select-save-import-target">
                      Import Target Title
                    </label>
                    <span class="sys-field-desc">
                      JKSV backups include .nx_save_meta.bin and auto-detect the game. Pick a game for plain Ryujinx/Yuzu ZIPs or raw folders.
                    </span>
                  </div>
                  <select
                    id="select-save-import-target"
                    class="setting-select"
                    value={importTargetMode}
                    onChange={(event) =>
                      setImportTargetMode((event.currentTarget as HTMLSelectElement).value)
                    }
                  >
                    <option value="">Auto-detect (JKSV metadata / filename)</option>
                    {saveTargetOptions.map((opt) => (
                      <option key={opt.titleId} value={opt.titleId}>
                        {opt.name === opt.titleId ? opt.titleId : `${opt.name} (${opt.titleId})`}
                      </option>
                    ))}
                    <option value="__custom__">Custom Title ID...</option>
                  </select>
                </div>

                {importTargetMode === '__custom__' && (
                  <div class="sys-field-row">
                    <label class="sys-field-label" htmlFor="input-save-custom-tid">
                      16-Hex Title ID
                    </label>
                    <input
                      id="input-save-custom-tid"
                      type="text"
                      class="setting-input mono-val"
                      placeholder="0100A55003B5C000"
                      maxLength={18}
                      value={customImportTitleId}
                      onInput={(event) =>
                        setCustomImportTitleId((event.currentTarget as HTMLInputElement).value)
                      }
                    />
                  </div>
                )}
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

              {saves.length === 0 ? (
                <div class="sys-empty">
                  Game save data is stored automatically when titles commit changes, or imported from JKSV .zip backups and save folders.
                </div>
              ) : (
                <ul class="save-list">
                  {saves.map((save) => {
                    const titleRec = library.titles.find(
                      (t) => t.titleId.toUpperCase() === save.titleId.toUpperCase(),
                    );
                    return (
                      <li key={save.titleId} class="save-item" data-title-id={save.titleId}>
                        <div class="save-item-lead">
                          <div class="save-item-thumb" aria-hidden="true">
                            {titleRec?.iconBase64 ? (
                              <img
                                src={`data:image/jpeg;base64,${titleRec.iconBase64}`}
                                alt=""
                                loading="lazy"
                              />
                            ) : (
                              <span>
                                {getTitleMonogram(titleRec?.name ?? save.titleId, save.titleId)}
                              </span>
                            )}
                          </div>
                          <div class="save-item-info">
                            <span class="save-item-name">{titleRec?.name ?? save.titleId}</span>
                            <span class="save-item-meta">
                              {save.titleId} · {save.fileCount} file{save.fileCount === 1 ? '' : 's'} ·{' '}
                              {formatByteSize(save.totalBytes)}
                            </span>
                          </div>
                        </div>
                        <div class="sys-actions">
                          <button
                            type="button"
                            class="btn btn-with-icon"
                            id={`btn-export-save-${save.titleId}`}
                            onClick={() => onExportSave(save.titleId)}
                          >
                            <IconExport size={14} />
                            <span>Export ZIP</span>
                          </button>
                          <button
                            type="button"
                            class="btn"
                            id={`btn-replace-save-${save.titleId}`}
                            onClick={() => onImportSaveZip(save.titleId)}
                          >
                            Replace
                          </button>
                          <button
                            type="button"
                            class="btn"
                            id={`btn-delete-save-${save.titleId}`}
                            onClick={() => onDeleteSave(save.titleId)}
                          >
                            Delete
                          </button>
                        </div>
                      </li>
                    );
                  })}
                </ul>
              )}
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
                  <button
                    type="button"
                    class="btn"
                    id="btn-modal-reset-settings"
                    onClick={onResetSettings}
                  >
                    Reset Defaults
                  </button>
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
                      <span class="sys-field-desc">
                        {gpuBackend === 'webgl2'
                          ? 'WebGL2 (Limited 2D)'
                          : `WebGPU · ${gpu.adapterDescription || 'Ready'}`}
                      </span>
                    </div>
                    <button
                      type="button"
                      class="btn"
                      id="btn-modal-change-backend"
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
            </div>
          )}

          {section === 'controls' && (
            <div class="sys-stack">
              <div class="sys-card">
                <div class="sys-row-head">
                  <div>
                    <h3 class="sys-heading">Controller & Keyboard Input</h3>
                    <p class="sys-meta">
                      {hid.gamepadConnected
                        ? `Connected: ${hid.gamepadName}`
                        : 'No gamepad detected (keyboard & touch active)'}
                    </p>
                  </div>
                  <span class="mono-val">{pressedButtons || 'No input'}</span>
                </div>

                <table class="controls-table">
                  <thead>
                    <tr>
                      <th scope="col">Switch Input</th>
                      <th scope="col">Keyboard</th>
                    </tr>
                  </thead>
                  <tbody>
                    {uniqueBindings.map((b) => (
                      <tr key={b.action}>
                        <td>{b.action}</td>
                        <td class="mono-val">{b.label}</td>
                      </tr>
                    ))}
                    {!lowEndMode && (
                      <>
                        <tr>
                          <td>Home Menu</td>
                          <td class="mono-val">Home / Gamepad Guide (btn 16)</td>
                        </tr>
                        <tr>
                          <td>Quick Settings</td>
                          <td class="mono-val">F9 / Shift+Home / Hold btn 16</td>
                        </tr>
                      </>
                    )}
                  </tbody>
                </table>
              </div>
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
