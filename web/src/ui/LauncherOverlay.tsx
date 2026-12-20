import type {
  GpuBackendKind,
  GpuExecutorStats,
  LibrarySnapshot,
  SystemSettingsSnapshot,
  VgcTitleRecord,
} from '../runtime/emulator_host';
import { SWITCH_LANGUAGES } from '../runtime/system_settings';
import type { VaultSummary } from '../runtime/key_vault';
import { formatByteSize } from './BootOverlay';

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

export interface LauncherOverlayProps {
  vault: VaultSummary;
  library: LibrarySnapshot;
  settings: SystemSettingsSnapshot;
  aotCachedCount: number;
  gpuBackend: GpuBackendKind;
  gpu: GpuExecutorStats;
  diagnosticsOnly: boolean;
  bootActive: boolean;
  onOpenFiles: () => void;
  onLaunchHomeMenu: () => void;
  onSelectFolder: () => void;
  onRemountFolder: () => void;
  onRescanFolder: () => void;
  onViewAllTitles: () => void;
  onBootVgcTitle: (titleId: string) => void;
  onAddKeys: () => void;
  onForgetKeys: () => void;
  onAddFirmware: () => void;
  onForgetFirmware: () => void;
  onClearAotCache: () => void;
  onOpenCompatGate: () => void;
  onOpenSettings: () => void;
}

function buildKeysSummary(vault: VaultSummary): { text: string; ready: boolean } {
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
    return {
      text: `${vault.rootKeyCount} root keys${genText}${consoleText}${titleText}`,
      ready: true,
    };
  }
  if (vault.titleKeyCount > 0) {
    return {
      text: `${vault.titleKeyCount} title keys (add prod.keys)`,
      ready: false,
    };
  }
  return { text: 'Not loaded', ready: false };
}

function buildHomeHint(vault: VaultSummary): string | null {
  if (vault.keysPersisted && vault.firmwarePersisted) {
    return null;
  }
  if (!vault.keysPersisted && !vault.firmwarePersisted) {
    return 'Add prod.keys and a Firmware ZIP to enable Home Menu and System Applets.';
  }
  if (!vault.keysPersisted) {
    return 'Add prod.keys to enable Home Menu and System Applets.';
  }
  return 'Add a Switch Firmware ZIP archive to enable Home Menu and System Applets.';
}

export function LauncherOverlay({
  vault,
  library,
  settings,
  aotCachedCount,
  gpuBackend,
  gpu,
  diagnosticsOnly,
  bootActive,
  onOpenFiles,
  onLaunchHomeMenu,
  onSelectFolder,
  onRemountFolder,
  onRescanFolder,
  onViewAllTitles,
  onBootVgcTitle,
  onAddKeys,
  onForgetKeys,
  onAddFirmware,
  onForgetFirmware,
  onClearAotCache,
  onOpenCompatGate,
  onOpenSettings,
}: LauncherOverlayProps) {
  const canLaunchApplets = vault.keysPersisted && vault.firmwarePersisted;
  const homeHint = buildHomeHint(vault);
  const keysInfo = buildKeysSummary(vault);
  const hasAnyKeys = vault.keysPersisted || vault.titleKeyCount > 0;
  const activeLangLabel =
    SWITCH_LANGUAGES.find((l) => l.code === settings.resolved.language)?.label ??
    settings.resolved.language;
  const activeThemeLabel = settings.resolved.colorSetId === 1 ? 'Dark' : 'Light';
  const settingsSummary = `${activeLangLabel} · ${activeThemeLabel} · ${settings.resolved.timezone}`;

  const insertedCount = library.titles.filter((t) => t.status === 'inserted').length;
  const ejectedCount = library.titles.length - insertedCount;
  const canRemount = library.hasSavedFolderHandle && !library.mountedFolderName;
  const isMounted = Boolean(library.mountedFolderName);
  const showVgcShelf = library.titles.length > 0 || library.scanning || canRemount;

  const vgcMetaParts: string[] = [];
  if (library.mountedFolderName) {
    vgcMetaParts.push(library.mountedFolderName);
  } else if (library.savedFolderName) {
    vgcMetaParts.push(`${library.savedFolderName} (remount to insert)`);
  }
  if (library.titles.length > 0) {
    const counts = [`${insertedCount} inserted`];
    if (ejectedCount > 0) {
      counts.push(`${ejectedCount} not inserted`);
    }
    vgcMetaParts.push(counts.join(', '));
  }

  let backendStatusText: string;
  let backendStatusClass = 'vault-row-value is-muted';
  if (diagnosticsOnly && !gpu.initialized) {
    backendStatusText = 'Diagnostics only (no GPU initialized)';
  } else if (gpuBackend === 'webgl2') {
    backendStatusText = gpu.initialized ? 'WebGL2 (Limited 2D)' : 'WebGL2 (Limited 2D, not ready)';
    backendStatusClass = 'vault-row-value is-warn';
  } else {
    backendStatusText = gpu.initialized ? 'WebGPU' : 'WebGPU (not ready)';
    backendStatusClass = gpu.initialized ? 'vault-row-value is-ready' : 'vault-row-value is-muted';
  }

  return (
    <div class="viewport-overlay" id="empty-overlay">
      <div class="launcher-card">
        <div class="launcher-head">
          <h1 class="launcher-title">Drop a Switch game or launch Home Menu</h1>
          <p class="launcher-copy">
            Open an NSP, XCI, or NSO file, mount a Game Folder for Virtual Game Cards, or launch Home Menu.
          </p>
        </div>

        <div class="launcher-actions">
          <button
            type="button"
            class="btn btn-primary"
            id="btn-launcher-open"
            onClick={onOpenFiles}
          >
            Open File
          </button>
          <button
            type="button"
            class="btn btn-home"
            id="btn-launcher-home"
            disabled={!canLaunchApplets || bootActive}
            onClick={onLaunchHomeMenu}
          >
            Home Menu
          </button>
          <button
            type="button"
            class="btn"
            id="btn-launcher-folder"
            onClick={onSelectFolder}
          >
            Select Game Folder
          </button>
        </div>

        {homeHint && (
          <p class="launcher-hint" id="launcher-home-hint">
            {homeHint}
          </p>
        )}

        {showVgcShelf && (
          <section class="vgc-shelf" id="launcher-vgc-section" aria-label="Virtual Game Cards">
            <div class="vgc-shelf-head">
              <div class="vgc-shelf-title-group">
                <h2 class="vgc-shelf-title">Virtual Game Cards</h2>
                {vgcMetaParts.length > 0 && (
                  <span class="vgc-shelf-meta">{vgcMetaParts.join(' · ')}</span>
                )}
              </div>
              <div class="vgc-shelf-actions">
                {canRemount && (
                  <button
                    type="button"
                    class="btn-inline"
                    id="btn-launcher-remount"
                    disabled={library.scanning}
                    onClick={onRemountFolder}
                  >
                    Remount Folder
                  </button>
                )}
                {isMounted && (
                  <button
                    type="button"
                    class="btn-inline"
                    id="btn-launcher-rescan"
                    disabled={library.scanning}
                    onClick={onRescanFolder}
                  >
                    Rescan
                  </button>
                )}
                {library.titles.length > 8 && (
                  <button
                    type="button"
                    class="btn-inline"
                    id="btn-launcher-view-all"
                    onClick={onViewAllTitles}
                  >
                    View All ({library.titles.length})
                  </button>
                )}
              </div>
            </div>

            {library.scanning && library.scanDetail && (
              <div class="vgc-scan-banner" role="status" aria-live="polite">
                {library.scanDetail}
              </div>
            )}

            <div class="vgc-shelf-grid">
              {library.titles.slice(0, 8).map((record: VgcTitleRecord) => (
                <button
                  key={record.titleId}
                  type="button"
                  class="vgc-card"
                  data-status={record.status}
                  disabled={bootActive}
                  title={
                    record.status === 'inserted'
                      ? `Launch ${record.name}`
                      : `${record.name} is not inserted. Mount your Game Folder to launch.`
                  }
                  onClick={() => onBootVgcTitle(record.titleId)}
                >
                  <div class="vgc-art">
                    {record.iconBase64 ? (
                      <img
                        class="vgc-cover"
                        src={`data:image/jpeg;base64,${record.iconBase64}`}
                        alt=""
                        loading="lazy"
                      />
                    ) : (
                      <div class="vgc-monogram">
                        <span class="vgc-monogram-letters">
                          {getTitleMonogram(record.name, record.titleId)}
                        </span>
                        <span class="vgc-monogram-tid">{record.titleId.slice(-6)}</span>
                      </div>
                    )}
                  </div>
                  <div class="vgc-card-body">
                    <span class="vgc-name">{record.name}</span>
                    <div class="vgc-pill-row">
                      <span
                        class={`vgc-pill ${
                          record.status === 'inserted' ? 'is-inserted' : 'is-ejected'
                        }`}
                      >
                        {record.status === 'inserted' ? 'Inserted' : 'Not Inserted'}
                      </span>
                      {record.displayVersion && (
                        <span class="vgc-ver-tag">
                          {/^[0-9]/.test(record.displayVersion)
                            ? `v${record.displayVersion}`
                            : record.displayVersion}
                        </span>
                      )}
                      {record.updateFileName && (
                        <span class="vgc-update-tag">+ Update</span>
                      )}
                    </div>
                  </div>
                </button>
              ))}
            </div>
          </section>
        )}

        <div class="vault-strip" aria-label="Saved local assets and graphics backend">
          <div class="vault-row">
            <div class="vault-row-info">
              <span class="vault-row-label">Keys</span>
              <span class={`vault-row-value ${keysInfo.ready ? 'is-ready' : 'is-muted'}`}>
                {keysInfo.text}
              </span>
            </div>
            <div class="panel-actions">
              <button
                type="button"
                class="btn-inline"
                id="btn-launcher-keys-add"
                onClick={onAddKeys}
              >
                {vault.keysPersisted ? 'Add Keys' : 'Add prod.keys'}
              </button>
              {hasAnyKeys && (
                <button
                  type="button"
                  class="btn-inline"
                  id="btn-launcher-keys-action"
                  onClick={onForgetKeys}
                >
                  Forget
                </button>
              )}
            </div>
          </div>

          <div class="vault-row">
            <div class="vault-row-info">
              <span class="vault-row-label">Firmware</span>
              <span
                class={`vault-row-value ${
                  vault.firmwarePersisted ? 'is-ready' : 'is-muted'
                }`}
              >
                {vault.firmwarePersisted && (vault.firmwareDisplayTitle || vault.firmwareFileName)
                  ? `${vault.firmwareDisplayTitle || vault.firmwareFileName} (${formatByteSize(vault.firmwareByteLength)})`
                  : 'Optional'}
              </span>
            </div>
            <button
              type="button"
              class="btn-inline"
              id="btn-launcher-fw-action"
              onClick={vault.firmwarePersisted ? onForgetFirmware : onAddFirmware}
            >
              {vault.firmwarePersisted ? 'Remove' : 'Add Firmware'}
            </button>
          </div>

          <div class="vault-row">
            <div class="vault-row-info">
              <span class="vault-row-label">AOT Cache</span>
              <span class={`vault-row-value ${aotCachedCount > 0 ? 'is-ready' : 'is-muted'}`}>
                {aotCachedCount > 0
                  ? `${aotCachedCount} cached NSO${aotCachedCount === 1 ? '' : 's'}`
                  : 'Empty'}
              </span>
            </div>
            <button
              type="button"
              class="btn-inline"
              id="btn-launcher-clear-cache"
              disabled={aotCachedCount === 0}
              onClick={onClearAotCache}
            >
              Clear
            </button>
          </div>

          <div class="vault-row">
            <div class="vault-row-info">
              <span class="vault-row-label">Console Settings</span>
              <span class="vault-row-value is-ready" id="launcher-settings-status">
                {settingsSummary}
              </span>
            </div>
            <button
              type="button"
              class="btn-inline"
              id="btn-launcher-settings"
              onClick={onOpenSettings}
            >
              Edit
            </button>
          </div>

          <div class="vault-row">
            <div class="vault-row-info">
              <span class="vault-row-label">Graphics Backend</span>
              <span class={backendStatusClass} id="launcher-gpu-backend-status">
                {backendStatusText}
              </span>
            </div>
            <button
              type="button"
              class="btn-inline"
              id="btn-launcher-gpu-change"
              onClick={onOpenCompatGate}
            >
              Change
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
