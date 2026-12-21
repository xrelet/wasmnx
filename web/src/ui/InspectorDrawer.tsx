import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import { DEFAULT_KEY_BINDINGS, formatPressedButtons } from '../input/hid_driver';
import {
  SYSTEM_APPLETS,
  type LoadedModuleInfo,
  type LogEntry,
  type SystemSettingsPatch,
  type TelemetrySnapshot,
} from '../runtime/emulator_host';
import {
  COMMON_TIMEZONES,
  SWITCH_LANGUAGES,
  SWITCH_REGIONS,
  type SwitchLanguageCode,
  type ThemeModeSetting,
} from '../runtime/system_settings';
import { isSystemSaveTitleId } from '../runtime/save_store';
import { getSystemTitleInfo } from '../runtime/system_titles';
import { formatByteSize } from './BootOverlay';
import { getTitleMonogram } from './ConsoleWorkspace';

export type InspectorTab = 'console' | 'storage' | 'settings' | 'gpu' | 'controls';
type LogFilter = 'ALL' | LogEntry['source'];

const TAB_LIST: readonly { id: InspectorTab; label: string }[] = [
  { id: 'console', label: 'Console' },
  { id: 'storage', label: 'Storage' },
  { id: 'settings', label: 'Settings' },
  { id: 'gpu', label: 'GPU' },
  { id: 'controls', label: 'Controls' },
];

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

const LOG_FILTERS: readonly { id: LogFilter; label: string }[] = [
  { id: 'ALL', label: 'All' },
  { id: 'SYS', label: 'SYS' },
  { id: 'SVC', label: 'SVC' },
  { id: 'GPU', label: 'GPU' },
  { id: 'AOT', label: 'AOT' },
  { id: 'HID', label: 'HID' },
  { id: 'DEV', label: 'DEV' },
];

export interface InspectorDrawerProps {
  activeTab: InspectorTab;
  onSelectTab: (tab: InspectorTab) => void;
  telemetry: TelemetrySnapshot;
  logs: readonly LogEntry[];
  modules: readonly LoadedModuleInfo[];
  onToggleDevMode: () => void;
  onToggleDevAutoSendNso: (enabled: boolean) => void;
  onSendDevNsos: () => void;
  onExportDiagnostics: () => string;
  onClearLogs: () => void;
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
  onDeleteSave: (titleId: string) => void;
  onOpenCompatGate: () => void;
  onUpdateSettings: (patch: SystemSettingsPatch) => void;
  onResetSettings: () => void;
}

export function InspectorDrawer({
  activeTab,
  onSelectTab,
  telemetry,
  logs,
  modules,
  onToggleDevMode,
  onToggleDevAutoSendNso,
  onSendDevNsos,
  onExportDiagnostics,
  onClearLogs,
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
  onDeleteSave,
  onOpenCompatGate,
  onUpdateSettings,
  onResetSettings,
}: InspectorDrawerProps) {
  const [logFilter, setLogFilter] = useState<LogFilter>('ALL');
  const [showSystemSaves, setShowSystemSaves] = useState<boolean>(false);
  const [copyStatus, setCopyStatus] = useState<'idle' | 'copied' | 'logged'>('idle');
  const [clockNowMs, setClockNowMs] = useState<number>(() => Date.now());
  const [nicknameDraft, setNicknameDraft] = useState<string>(
    () => telemetry.settings.stored.nickname,
  );
  const [customDateTimeDraft, setCustomDateTimeDraft] = useState<string>(() =>
    formatDateTimeLocalInput(Date.now() + telemetry.settings.resolved.rtcOffsetSeconds * 1000),
  );
  const logStreamRef = useRef<HTMLDivElement | null>(null);
  const tabButtonRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const copyTimerRef = useRef<number>(0);

  useEffect(() => {
    setNicknameDraft(telemetry.settings.stored.nickname);
  }, [telemetry.settings.stored.nickname]);

  useEffect(() => {
    if (activeTab !== 'settings') {
      return;
    }
    setClockNowMs(Date.now());
    const id = window.setInterval(() => {
      setClockNowMs(Date.now());
    }, 1000);
    return () => window.clearInterval(id);
  }, [activeTab]);

  const filteredLogs = useMemo(
    () => (logFilter === 'ALL' ? logs : logs.filter((entry) => entry.source === logFilter)),
    [logs, logFilter],
  );

  const uniqueBindings = useMemo(() => {
    const seen = new Set<string>();
    return DEFAULT_KEY_BINDINGS.filter((binding) => {
      if (seen.has(binding.action)) {
        return false;
      }
      seen.add(binding.action);
      return true;
    });
  }, []);

  useEffect(() => {
    if (activeTab === 'console' && logStreamRef.current) {
      logStreamRef.current.scrollTop = logStreamRef.current.scrollHeight;
    }
  }, [activeTab, filteredLogs]);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== 0) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const handleCopyDiagnostics = async (): Promise<void> => {
    const json = onExportDiagnostics();
    if (copyTimerRef.current !== 0) {
      window.clearTimeout(copyTimerRef.current);
    }
    try {
      await navigator.clipboard.writeText(json);
      setCopyStatus('copied');
    } catch {
      console.info('[WasmNX Diagnostics]\n', json);
      setCopyStatus('logged');
    }
    copyTimerRef.current = window.setTimeout(() => {
      setCopyStatus('idle');
      copyTimerRef.current = 0;
    }, 1500);
  };

  const handleTabKeyDown = (event: KeyboardEvent, idx: number): void => {
    if (
      event.key !== 'ArrowLeft' &&
      event.key !== 'ArrowRight' &&
      event.key !== 'Home' &&
      event.key !== 'End'
    ) {
      return;
    }
    event.preventDefault();
    let nextIdx = idx;
    if (event.key === 'ArrowRight') nextIdx = (idx + 1) % TAB_LIST.length;
    else if (event.key === 'ArrowLeft') nextIdx = (idx + TAB_LIST.length - 1) % TAB_LIST.length;
    else if (event.key === 'Home') nextIdx = 0;
    else if (event.key === 'End') nextIdx = TAB_LIST.length - 1;
    const nextTab = TAB_LIST[nextIdx];
    if (nextTab) {
      onSelectTab(nextTab.id);
      tabButtonRefs.current[nextIdx]?.focus();
    }
  };

  const { vault, library, saves, settings, gpu, gpuBackend, dev, hid, bootProgress, aotCachedCount } =
    telemetry;
  const timezoneOptions = useMemo(() => {
    const set = new Set<string>(COMMON_TIMEZONES);
    if (settings.browserDetected.timezone) {
      set.add(settings.browserDetected.timezone);
    }
    if (settings.stored.timezoneMode !== 'auto') {
      set.add(settings.stored.timezoneMode);
    }
    return Array.from(set);
  }, [settings.browserDetected.timezone, settings.stored.timezoneMode]);
  const browserLangLabel =
    SWITCH_LANGUAGES.find((l) => l.code === settings.browserDetected.language)?.label ??
    settings.browserDetected.language;
  const browserRegionLabel =
    SWITCH_REGIONS.find((r) => r.code === settings.browserDetected.regionCode)?.label ?? 'Americas';
  const browserThemeLabel = settings.browserDetected.colorSetId === 1 ? 'Dark' : 'Light';
  const liveConsoleEpochMs = clockNowMs + settings.resolved.rtcOffsetSeconds * 1000;
  const bootActive = bootProgress.active;
  const hasAnyKeys = vault.keysPersisted || vault.titleKeyCount > 0;
  const canLaunchApplets = vault.keysPersisted && vault.firmwarePersisted;
  const canRemount = library.hasSavedFolderHandle && !library.mountedFolderName;
  const isMounted = Boolean(library.mountedFolderName);

  const folderMeta = library.mountedFolderName
    ? library.mountedFolderName === 'Game Folder'
      ? 'Folder mounted'
      : `Folder: ${library.mountedFolderName}`
    : library.savedFolderName
      ? `Saved: ${library.savedFolderName}`
      : 'No folder selected';

  const appletsMeta = canLaunchApplets
    ? 'Ready'
    : !vault.keysPersisted && !vault.firmwarePersisted
      ? 'Needs Keys and Firmware'
      : !vault.keysPersisted
        ? 'Needs Keys'
        : 'Needs Firmware';

  const keysSummary = (() => {
    if (!vault.keysPersisted) {
      return 'Add prod.keys to decrypt NSP files.';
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

  const timingEntries = Object.entries(dev.phaseTimingsMs);
  const pressedButtons = formatPressedButtons(hid.buttons);
  const backendDisplayName = gpuBackend === 'webgl2' ? 'WebGL2 (Limited 2D)' : 'WebGPU';

  return (
    <aside class="inspector" id="inspector-drawer" aria-label="Runtime inspector">
      <div class="tab-bar" role="tablist" aria-label="Inspector panels">
        {TAB_LIST.map((tab, idx) => {
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              ref={(el) => {
                tabButtonRefs.current[idx] = el;
              }}
              type="button"
              role="tab"
              class={`tab ${isActive ? 'is-active' : ''}`.trim()}
              id={`tab-btn-${tab.id}`}
              aria-selected={isActive}
              aria-controls={`panel-${tab.id}`}
              tabIndex={isActive ? 0 : -1}
              onClick={() => onSelectTab(tab.id)}
              onKeyDown={(event) => handleTabKeyDown(event, idx)}
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      {activeTab === 'console' && (
        <section
          id="panel-console"
          class="tab-panel is-active"
          role="tabpanel"
          aria-labelledby="tab-btn-console"
        >
          <div class="panel-header">
            <div class="filter-group" role="group" aria-label="Log source filter">
              {LOG_FILTERS.map((filter) => (
                <button
                  key={filter.id}
                  type="button"
                  class={`filter-btn ${logFilter === filter.id ? 'is-active' : ''}`.trim()}
                  aria-pressed={logFilter === filter.id}
                  onClick={() => setLogFilter(filter.id)}
                >
                  {filter.label}
                </button>
              ))}
            </div>
            <div class="panel-actions">
              <button
                type="button"
                class="btn-inline"
                id="btn-dev-mode"
                aria-pressed={dev.enabled}
                onClick={onToggleDevMode}
              >
                {dev.enabled ? 'Dev Mode: On' : 'Dev Mode'}
              </button>
              <button
                type="button"
                class="btn-inline"
                id="btn-copy-diag"
                onClick={() => {
                  void handleCopyDiagnostics();
                }}
              >
                {copyStatus === 'copied'
                  ? 'Copied'
                  : copyStatus === 'logged'
                    ? 'Logged'
                    : 'Copy JSON'}
              </button>
              <button
                type="button"
                class="btn-inline"
                id="btn-clear-logs"
                onClick={onClearLogs}
              >
                Clear
              </button>
            </div>
          </div>

          {dev.enabled && (
            <div class="dev-telemetry-bar" id="dev-telemetry-bar">
              <dl class="dev-telemetry-grid">
                <div class="dev-stat">
                  <dt>SVCs</dt>
                  <dd>{dev.svcCount}</dd>
                </div>
                <div class="dev-stat">
                  <dt>NVN</dt>
                  <dd>{dev.interposeCount}</dd>
                </div>
                <div class="dev-stat">
                  <dt>Heap</dt>
                  <dd>{(dev.wasmHeapBytes / (1024 * 1024)).toFixed(0)} MiB</dd>
                </div>
                <div class="dev-stat">
                  <dt>VideoQ</dt>
                  <dd>{dev.videoPending}</dd>
                </div>
              </dl>
              <div class="dev-timings">
                {timingEntries.length > 0
                  ? `Timings: ${timingEntries.map(([k, v]) => `${k}=${v}ms`).join(' · ')}`
                  : 'Timings: waiting for boot'}
              </div>
              <div class="dev-capture-row">
                <button
                  type="button"
                  class="btn-inline"
                  id="btn-dev-send-nso"
                  disabled={dev.nsoUploadBusy}
                  onClick={onSendDevNsos}
                >
                  {dev.nsoUploadBusy
                    ? 'Sending .nso...'
                    : dev.capturedNsoCount > 0
                      ? `Send .nso (${dev.capturedNsoCount})`
                      : 'Send .nso'}
                </button>
                <label class="dev-capture-toggle" htmlFor="chk-dev-autosend-nso">
                  <input
                    type="checkbox"
                    id="chk-dev-autosend-nso"
                    checked={dev.autoSendNsoOnCrash}
                    onChange={(event) => {
                      onToggleDevAutoSendNso((event.currentTarget as HTMLInputElement).checked);
                    }}
                  />
                  <span>Auto-send .nso on crash (local dev)</span>
                </label>
              </div>
              {dev.lastNsoUpload && (
                <div class="dev-timings" id="dev-nso-upload-status">
                  {dev.lastNsoUpload}
                </div>
              )}
            </div>
          )}

          <div class="log-stream" id="log-stream" ref={logStreamRef} aria-live="polite">
            {filteredLogs.length === 0 ? (
              <div class="empty-state">
                {logFilter === 'ALL'
                  ? 'No runtime events yet. Open a game file or launch Home Menu.'
                  : `No ${logFilter} log entries recorded.`}
              </div>
            ) : (
              filteredLogs.map((entry) => (
                <div key={entry.id} class={`log-line level-${entry.level}`}>
                  <span class="log-time">{entry.timestamp}</span>
                  <span class="log-src">{entry.source}</span>
                  <span class="log-msg">{entry.message}</span>
                </div>
              ))
            )}
          </div>
        </section>
      )}

      {activeTab === 'storage' && (
        <section
          id="panel-storage"
          class="tab-panel is-active"
          role="tabpanel"
          aria-labelledby="tab-btn-storage"
        >
          <div class="storage-scroll">
            <div class="storage-section">
              <div class="section-head">
                <h3 class="section-title">Virtual Game Cards</h3>
                <span class="section-meta">{folderMeta}</span>
              </div>

              <div class="vault-card">
                <div class="vgc-toolbar">
                  <button
                    type="button"
                    class="btn-inline"
                    id="btn-storage-select-folder"
                    disabled={library.scanning}
                    onClick={onSelectFolder}
                  >
                    Select Folder
                  </button>
                  {canRemount && (
                    <button
                      type="button"
                      class="btn-inline"
                      id="btn-storage-remount-folder"
                      disabled={library.scanning}
                      onClick={onRemountFolder}
                    >
                      Remount Folder
                    </button>
                  )}
                  <button
                    type="button"
                    class="btn-inline"
                    id="btn-storage-rescan-folder"
                    disabled={!isMounted || library.scanning}
                    onClick={onRescanFolder}
                  >
                    Rescan
                  </button>
                  <button
                    type="button"
                    class="btn-inline"
                    id="btn-storage-clear-library"
                    disabled={
                      library.scanning ||
                      (library.titles.length === 0 &&
                        !library.hasSavedFolderHandle &&
                        !library.mountedFolderName)
                    }
                    onClick={onClearLibrary}
                  >
                    Clear
                  </button>
                </div>

                {library.scanning && library.scanDetail && (
                  <div class="vgc-scan-banner" role="status" aria-live="polite">
                    {library.scanDetail}
                  </div>
                )}

                <div class="vgc-list">
                  {library.titles.length === 0 ? (
                    <div class="empty-state">
                      {library.mountedFolderName
                        ? `No Switch NSP titles found in "${library.mountedFolderName}". Choose a folder containing Base NSP files.`
                        : 'No Virtual Game Cards cached yet. Select a Game Folder containing NSP files or load a game to populate your library.'}
                    </div>
                  ) : (
                    library.titles.map((record) => {
                      const metaParts = [record.titleId];
                      if (record.displayVersion) metaParts.push(record.displayVersion);
                      if (record.updateFileName) metaParts.push('+ Update');
                      return (
                        <article key={record.titleId} class="vgc-list-item">
                          <div class="vgc-thumb">
                            {record.iconBase64 ? (
                              <img
                                class="vgc-cover"
                                src={`data:image/jpeg;base64,${record.iconBase64}`}
                                alt=""
                                loading="lazy"
                              />
                            ) : (
                              <span class="vgc-thumb-letters">
                                {getTitleMonogram(record.name, record.titleId)}
                              </span>
                            )}
                          </div>
                          <div class="vgc-item-info">
                            <div class="vgc-item-title" title={record.name}>
                              {record.name}
                            </div>
                            <div class="vgc-item-meta">{metaParts.join(' · ')}</div>
                            <div class="vgc-item-badges">
                              <span
                                class={`vgc-pill ${
                                  record.status === 'inserted' ? 'is-inserted' : 'is-ejected'
                                }`}
                              >
                                {record.status === 'inserted' ? 'Inserted' : 'Not Inserted'}
                              </span>
                              {(record.cnmtBase64 || record.nacpBase64 || record.iconBase64) && (
                                <span class="vgc-item-tag">Cached</span>
                              )}
                            </div>
                          </div>
                          <button
                            type="button"
                            class="btn-inline vgc-item-launch"
                            disabled={record.status !== 'inserted' || bootActive}
                            aria-label={
                              record.status === 'inserted'
                                ? `Launch ${record.name}`
                                : `${record.name} is not inserted`
                            }
                            onClick={() => onBootVgcTitle(record.titleId)}
                          >
                            Launch
                          </button>
                        </article>
                      );
                    })
                  )}
                </div>
              </div>
            </div>

            <div class="storage-section">
              <div class="section-head">
                <h3 class="section-title">System Applets</h3>
                <span class="section-meta">{appletsMeta}</span>
              </div>
              <div class="applet-grid">
                {SYSTEM_APPLETS.map((applet) => (
                  <button
                    key={applet.id}
                    type="button"
                    class="applet-btn"
                    disabled={!canLaunchApplets || bootActive}
                    onClick={() => onBootApplet(applet.programId, applet.label)}
                  >
                    <span class="applet-btn-label">{applet.label}</span>
                    <span class="applet-btn-id">{applet.shortName}</span>
                  </button>
                ))}
              </div>
            </div>

            <div class="storage-section">
              <div class="section-head">
                <h3 class="section-title">Storage</h3>
              </div>

              <div class="vault-card">
                <div class="vault-card-head">
                  <span class="vault-card-title">Keys</span>
                  <div class="panel-actions">
                    <button
                      type="button"
                      class="btn-inline"
                      id="btn-storage-add-keys"
                      onClick={onAddKeys}
                    >
                      Add Keys
                    </button>
                    <button
                      type="button"
                      class="btn-inline"
                      id="btn-storage-forget-keys"
                      disabled={!hasAnyKeys}
                      onClick={onForgetKeys}
                    >
                      Forget
                    </button>
                  </div>
                </div>
                <div class="vault-card-summary">{keysSummary}</div>
                <div class="vault-card-meta">
                  {vault.titleKeyCount > 0
                    ? `${vault.titleKeysFileName ?? 'title.keys'}: ${vault.titleKeyCount} keys`
                    : 'Title keys read from NSP tickets'}
                </div>
                {vault.keysPersisted && vault.rootKeyNames.length > 0 && (
                  <ul class="root-key-list" aria-label="Root key names">
                    {vault.rootKeyNames.map((name) => (
                      <li key={name}>{name}</li>
                    ))}
                  </ul>
                )}
              </div>

              <div class="vault-card">
                <div class="vault-card-head">
                  <span class="vault-card-title">Firmware</span>
                  <div class="panel-actions">
                    <button
                      type="button"
                      class="btn-inline"
                      id="btn-storage-add-fw"
                      onClick={onAddFirmware}
                    >
                      Add Firmware
                    </button>
                    <button
                      type="button"
                      class="btn-inline"
                      id="btn-storage-forget-fw"
                      disabled={!vault.firmwarePersisted}
                      onClick={onForgetFirmware}
                    >
                      Remove
                    </button>
                  </div>
                </div>
                <div class="vault-card-summary">
                  {vault.firmwarePersisted && (vault.firmwareDisplayTitle || vault.firmwareFileName)
                    ? `${vault.firmwareDisplayTitle || vault.firmwareFileName} (${formatByteSize(vault.firmwareByteLength)})`
                    : 'Not loaded. Firmware 23.6.0 is recommended (other versions may not work).'}
                </div>
                <div class="vault-card-meta">
                  Recommended: Firmware 23.6.0 (other versions may not work)
                </div>
              </div>

              <div class="vault-card">
                <div class="vault-card-head">
                  <span class="vault-card-title">AOT Cache</span>
                  <button
                    type="button"
                    class="btn-inline"
                    id="btn-clear-cache"
                    disabled={aotCachedCount === 0}
                    onClick={onClearAotCache}
                  >
                    Clear Cache
                  </button>
                </div>
                <div class="vault-card-summary">
                  {aotCachedCount > 0
                    ? `${aotCachedCount} compiled module${aotCachedCount === 1 ? '' : 's'}`
                    : 'Empty'}
                </div>
              </div>

              <div class="vault-card">
                <div class="vault-card-head">
                  <span class="vault-card-title">Save Data</span>
                  <div class="vault-card-actions">
                    <button
                      type="button"
                      class="btn-inline"
                      onClick={() => onImportSaveZip()}
                    >
                      Import ZIP
                    </button>
                  </div>
                </div>
                {(() => {
                  const sysCount = saves.filter((e) => isSystemSaveTitleId(e.titleId)).length;
                  const visible = showSystemSaves
                    ? saves
                    : saves.filter((e) => !isSystemSaveTitleId(e.titleId));
                  return (
                    <>
                      {visible.length === 0 ? (
                        <div class="vault-card-summary">
                          {sysCount > 0 && !showSystemSaves
                            ? `No game saves (${sysCount} system hidden).`
                            : 'No saves yet.'}
                        </div>
                      ) : (
                        <div class="vgc-list">
                          {visible.map((entry) => {
                            const titleRec = library.titles.find(
                              (t) => t.titleId.toUpperCase() === entry.titleId.toUpperCase(),
                            );
                            const sysInfo = getSystemTitleInfo(entry.titleId);
                            const label = titleRec?.name || sysInfo?.name || entry.titleId;
                            const profile = entry.accountUid
                              ? settings.resolved.accounts.find((a) => a.uid === entry.accountUid)
                              : null;
                            return (
                              <div key={entry.storageKey} class="vgc-list-item">
                                <div class="vgc-item-info">
                                  <div class="vgc-item-title" title={label}>
                                    {profile ? `${label} (${profile.nickname})` : label}
                                  </div>
                                  <div class="vgc-item-meta">
                                    {entry.titleId} · {entry.fileCount} file
                                    {entry.fileCount === 1 ? '' : 's'} · {formatByteSize(entry.totalBytes)}
                                  </div>
                                </div>
                                <div class="sys-actions">
                                  <button
                                    type="button"
                                    class="btn-inline"
                                    onClick={() => onExportSave(entry.storageKey)}
                                  >
                                    Export
                                  </button>
                                  <button
                                    type="button"
                                    class="btn-inline"
                                    onClick={() => onDeleteSave(entry.storageKey)}
                                  >
                                    Delete
                                  </button>
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      )}
                      <label class="save-system-toggle is-compact" for="chk-drawer-show-system-saves">
                        <input
                          type="checkbox"
                          id="chk-drawer-show-system-saves"
                          checked={showSystemSaves}
                          onChange={(e) =>
                            setShowSystemSaves((e.currentTarget as HTMLInputElement).checked)
                          }
                        />
                        <span>
                          Show system saves{sysCount > 0 ? ` (${sysCount})` : ''}
                        </span>
                      </label>
                    </>
                  );
                })()}
              </div>
            </div>

            <div class="storage-section">
              <div class="section-head">
                <h3 class="section-title">Loaded Modules</h3>
              </div>
              <div class="module-list">
                {modules.length === 0 ? (
                  <div class="empty-state">
                    No NSO or NSP modules loaded yet. Use Open File or drop files on the viewport.
                  </div>
                ) : (
                  modules.map((mod) => (
                    <article key={`${mod.fileName}-${mod.buildIdHex}`} class="module-card">
                      <div class="module-card-head">
                        <span class="module-name">
                          {mod.fileName} ({mod.format})
                        </span>
                        <span class={`module-status status-${mod.status}`}>
                          {mod.compileMs !== null
                            ? `${mod.status.toUpperCase()} (${mod.compileMs} ms)`
                            : mod.status.toUpperCase()}
                        </span>
                      </div>
                      <div class="module-meta">
                        {mod.buildIdHex} · {formatByteSize(mod.sizeBytes)}
                      </div>
                      <div class="module-detail">{mod.detail}</div>
                    </article>
                  ))
                )}
              </div>
            </div>
          </div>
        </section>
      )}

      {activeTab === 'settings' && (
        <section
          id="panel-settings"
          class="tab-panel is-active"
          role="tabpanel"
          aria-labelledby="tab-btn-settings"
        >
          <div class="panel-header">
            <span class="panel-summary">Applied to running titles and Home Menu.</span>
            <div class="panel-actions">
              <button
                type="button"
                class="btn-inline"
                id="btn-settings-reset"
                onClick={onResetSettings}
              >
                Reset to Browser
              </button>
            </div>
          </div>

          <div class="settings-scroll">
            <div class="settings-group">
              <div class="settings-field">
                <label class="settings-label" htmlFor="setting-language">
                  System Language
                </label>
                <select
                  id="setting-language"
                  class="settings-select"
                  value={settings.stored.languageMode}
                  onChange={(e) => {
                    const val = (e.currentTarget as HTMLSelectElement).value;
                    onUpdateSettings({
                      languageMode: val === 'auto' ? 'auto' : (val as SwitchLanguageCode),
                    });
                  }}
                >
                  <option value="auto">{`Auto (Browser: ${browserLangLabel})`}</option>
                  {SWITCH_LANGUAGES.map((lang) => (
                    <option key={lang.code} value={lang.code}>
                      {lang.label}
                    </option>
                  ))}
                </select>
              </div>

              <div class="settings-field">
                <label class="settings-label" htmlFor="setting-theme">
                  Console Theme
                </label>
                <select
                  id="setting-theme"
                  class="settings-select"
                  value={settings.stored.themeMode}
                  onChange={(e) => {
                    const val = (e.currentTarget as HTMLSelectElement).value as ThemeModeSetting;
                    onUpdateSettings({ themeMode: val });
                  }}
                >
                  <option value="auto">{`Auto (Browser: ${browserThemeLabel})`}</option>
                  <option value="light">Light (Basic White)</option>
                  <option value="dark">Dark (Basic Black)</option>
                </select>
              </div>

              <div class="settings-field">
                <label class="settings-label" htmlFor="setting-nickname">
                  Console Nickname
                </label>
                <div class="settings-inline-row">
                  <input
                    id="setting-nickname"
                    class="settings-input"
                    type="text"
                    maxLength={32}
                    value={nicknameDraft}
                    onInput={(e) => setNicknameDraft((e.currentTarget as HTMLInputElement).value)}
                    onBlur={() => {
                      const clean = nicknameDraft.trim() || 'WasmNX';
                      setNicknameDraft(clean);
                      if (clean !== settings.stored.nickname) {
                        onUpdateSettings({ nickname: clean });
                      }
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        const clean = nicknameDraft.trim() || 'WasmNX';
                        setNicknameDraft(clean);
                        onUpdateSettings({ nickname: clean });
                      }
                    }}
                  />
                  <button
                    type="button"
                    class="btn-inline"
                    id="btn-setting-nickname-save"
                    onClick={() => {
                      const clean = nicknameDraft.trim() || 'WasmNX';
                      setNicknameDraft(clean);
                      onUpdateSettings({ nickname: clean });
                    }}
                  >
                    Save
                  </button>
                </div>
              </div>

              <div class="settings-field">
                <label class="settings-label" htmlFor="setting-region">
                  Region
                </label>
                <select
                  id="setting-region"
                  class="settings-select"
                  value={
                    settings.stored.regionMode === 'auto'
                      ? 'auto'
                      : String(settings.stored.regionMode)
                  }
                  onChange={(e) => {
                    const val = (e.currentTarget as HTMLSelectElement).value;
                    onUpdateSettings({
                      regionMode: val === 'auto' ? 'auto' : Number.parseInt(val, 10),
                    });
                  }}
                >
                  <option value="auto">{`Auto (Browser: ${browserRegionLabel})`}</option>
                  {SWITCH_REGIONS.map((reg) => (
                    <option key={reg.code} value={String(reg.code)}>
                      {reg.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div class="settings-group">
              <div class="settings-field">
                <label class="settings-label" htmlFor="setting-timezone">
                  Time Zone
                </label>
                <select
                  id="setting-timezone"
                  class="settings-select"
                  value={settings.stored.timezoneMode}
                  onChange={(e) => {
                    const val = (e.currentTarget as HTMLSelectElement).value;
                    onUpdateSettings({ timezoneMode: val });
                  }}
                >
                  <option value="auto">{`Auto (Browser: ${settings.browserDetected.timezone})`}</option>
                  {timezoneOptions.map((tz) => (
                    <option key={tz} value={tz}>
                      {tz}
                    </option>
                  ))}
                </select>
              </div>

              <div class="settings-field">
                <label class="settings-label" htmlFor="setting-rtc-mode">
                  Real-Time Clock (RTC)
                </label>
                <select
                  id="setting-rtc-mode"
                  class="settings-select"
                  value={settings.stored.rtcMode}
                  onChange={(e) => {
                    const val = (e.currentTarget as HTMLSelectElement).value;
                    if (val === 'auto') {
                      onUpdateSettings({ rtcMode: 'auto', rtcOffsetSeconds: 0 });
                    } else {
                      setCustomDateTimeDraft(formatDateTimeLocalInput(liveConsoleEpochMs));
                      onUpdateSettings({
                        rtcMode: 'custom',
                        rtcOffsetSeconds: settings.stored.rtcOffsetSeconds,
                      });
                    }
                  }}
                >
                  <option value="auto">Sync with Browser Clock</option>
                  <option value="custom">Custom Date and Time</option>
                </select>
                <div class="settings-clock-readout" id="setting-rtc-readout">
                  {formatConsoleClock(liveConsoleEpochMs, settings.resolved.utcOffsetSeconds)}
                </div>
              </div>

              {settings.stored.rtcMode === 'custom' && (
                <div class="settings-field">
                  <label class="settings-label" htmlFor="setting-rtc-datetime">
                    Set Console Date and Time
                  </label>
                  <div class="settings-inline-row">
                    <input
                      id="setting-rtc-datetime"
                      class="settings-input"
                      type="datetime-local"
                      value={customDateTimeDraft}
                      onInput={(e) =>
                        setCustomDateTimeDraft((e.currentTarget as HTMLInputElement).value)
                      }
                    />
                    <button
                      type="button"
                      class="btn-inline"
                      id="btn-setting-rtc-apply"
                      onClick={() => {
                        const parsedMs = Date.parse(customDateTimeDraft);
                        if (Number.isFinite(parsedMs)) {
                          const offsetSec = Math.round((parsedMs - Date.now()) / 1000);
                          onUpdateSettings({ rtcMode: 'custom', rtcOffsetSeconds: offsetSec });
                        }
                      }}
                    >
                      Apply
                    </button>
                  </div>
                  <div class="settings-quick-offsets">
                    {[
                      { label: '-1 day', delta: -86400 },
                      { label: '-1 hr', delta: -3600 },
                      { label: 'Now', delta: 0 },
                      { label: '+1 hr', delta: 3600 },
                      { label: '+1 day', delta: 86400 },
                    ].map((btn) => (
                      <button
                        key={btn.label}
                        type="button"
                        class="btn-inline"
                        onClick={() => {
                          const nextOff =
                            btn.delta === 0 ? 0 : settings.stored.rtcOffsetSeconds + btn.delta;
                          setCustomDateTimeDraft(
                            formatDateTimeLocalInput(Date.now() + nextOff * 1000),
                          );
                          onUpdateSettings({ rtcMode: 'custom', rtcOffsetSeconds: nextOff });
                        }}
                      >
                        {btn.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>

            <div class="settings-group">
              <label class="settings-toggle">
                <input
                  type="checkbox"
                  id="setting-skip-account"
                  checked={settings.stored.skipAccountSelection}
                  onChange={(e) =>
                    onUpdateSettings({
                      skipAccountSelection: (e.currentTarget as HTMLInputElement).checked,
                    })
                  }
                />
                <span>Skip Account Selection</span>
              </label>

              <label class="settings-toggle">
                <input
                  type="checkbox"
                  id="setting-battery-pct"
                  checked={settings.stored.batteryPercent}
                  onChange={(e) =>
                    onUpdateSettings({
                      batteryPercent: (e.currentTarget as HTMLInputElement).checked,
                    })
                  }
                />
                <span>Show Battery Percentage</span>
              </label>

              <label class="settings-toggle">
                <input
                  type="checkbox"
                  id="setting-wifi"
                  checked={settings.stored.wirelessLan}
                  onChange={(e) =>
                    onUpdateSettings({
                      wirelessLan: (e.currentTarget as HTMLInputElement).checked,
                    })
                  }
                />
                <span>Wi-Fi Enabled</span>
              </label>

              <label class="settings-toggle">
                <input
                  type="checkbox"
                  id="setting-bluetooth"
                  checked={settings.stored.bluetooth}
                  onChange={(e) =>
                    onUpdateSettings({
                      bluetooth: (e.currentTarget as HTMLInputElement).checked,
                    })
                  }
                />
                <span>Bluetooth Enabled</span>
              </label>

              <label class="settings-toggle">
                <input
                  type="checkbox"
                  id="setting-nfc"
                  checked={settings.stored.nfc}
                  onChange={(e) =>
                    onUpdateSettings({
                      nfc: (e.currentTarget as HTMLInputElement).checked,
                    })
                  }
                />
                <span>NFC Enabled</span>
              </label>
            </div>
          </div>
        </section>
      )}

      {activeTab === 'gpu' && (
        <section
          id="panel-gpu"
          class="tab-panel is-active"
          role="tabpanel"
          aria-labelledby="tab-btn-gpu"
        >
          <div class="panel-header">
            <span class="panel-summary">
              {gpuBackend === 'webgl2' ? 'NVN to WebGL2 Executor' : 'NVN to WebGPU Executor'}
            </span>
          </div>

          <div class="gpu-backend-bar">
            <div class="gpu-backend-info">
              <span class="gpu-backend-label">Active Backend</span>
              <span
                class={`gpu-backend-value ${
                  gpuBackend === 'webgl2' ? 'is-warn' : gpu.initialized ? 'is-ok' : ''
                }`.trim()}
              >
                {backendDisplayName}
              </span>
              {gpuBackend === 'webgl2' && (
                <p class="gpu-backend-note">
                  Limited to simpler 2D games. Switch to WebGPU for 3D and compute shaders.
                </p>
              )}
            </div>
            <button
              type="button"
              class="btn-inline"
              id="btn-gpu-switch-backend"
              onClick={onOpenCompatGate}
            >
              Switch Backend / Compatibility Check
            </button>
          </div>

          <dl class="kv-grid" id="gpu-stats-grid">
            <div class="kv-row">
              <dt>Backend</dt>
              <dd>{backendDisplayName}</dd>
            </div>
            <div class="kv-row">
              <dt>Adapter</dt>
              <dd>{gpu.adapterDescription}</dd>
            </div>
            <div class="kv-row">
              <dt>Surface Format</dt>
              <dd>{gpu.canvasFormat}</dd>
            </div>
            <div class="kv-row">
              <dt>Compression</dt>
              <dd>
                BC={gpu.supportsBc ? 'HW' : 'SW'}, ASTC={gpu.supportsAstc ? 'HW' : 'SW'}
              </dd>
            </div>
            <div class="kv-row">
              <dt>Frames Presented</dt>
              <dd>{gpu.frameCount}</dd>
            </div>
            <div class="kv-row">
              <dt>Last Stream Packets</dt>
              <dd>{gpu.packetsLastStream}</dd>
            </div>
            <div class="kv-row">
              <dt>Draws (Last Frame)</dt>
              <dd>{gpu.drawsLastFrame}</dd>
            </div>
            <div class="kv-row">
              <dt>Total Draws</dt>
              <dd>{gpu.totalDraws}</dd>
            </div>
            <div class="kv-row">
              <dt>Buffer Pools</dt>
              <dd>{gpu.bufferPools}</dd>
            </div>
            <div class="kv-row">
              <dt>Textures</dt>
              <dd>{gpu.textures}</dd>
            </div>
            <div class="kv-row">
              <dt>Samplers</dt>
              <dd>{gpu.samplers}</dd>
            </div>
            <div class="kv-row">
              <dt>Shader Modules</dt>
              <dd>{gpu.shaders}</dd>
            </div>
            <div class="kv-row">
              <dt>Render Pipelines</dt>
              <dd>{gpu.renderPipelines}</dd>
            </div>
            <div class="kv-row">
              <dt>Compute Pipelines</dt>
              <dd>{gpu.computePipelines}</dd>
            </div>
          </dl>
        </section>
      )}

      {activeTab === 'controls' && (
        <section
          id="panel-controls"
          class="tab-panel is-active"
          role="tabpanel"
          aria-labelledby="tab-btn-controls"
        >
          <div class="panel-header">
            <span class="panel-summary">
              {hid.gamepadConnected
                ? `Gamepad: ${hid.gamepadName}`
                : 'Gamepad: None detected'}
            </span>
          </div>
          <div class="hid-live">
            Active buttons: {pressedButtons.length > 0 ? pressedButtons.join(', ') : 'None'} | L=(
            {hid.stickLX}, {hid.stickLY})
          </div>
          <table class="controls-table">
            <thead>
              <tr>
                <th scope="col">Keyboard</th>
                <th scope="col">Switch Input</th>
              </tr>
            </thead>
            <tbody>
              {uniqueBindings.map((binding) => (
                <tr key={binding.action}>
                  <td>{binding.label}</td>
                  <td>{binding.action}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </aside>
  );
}
