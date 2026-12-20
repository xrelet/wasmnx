import { useEffect, useMemo, useState } from 'preact/hooks';
import type { PreparedSaveImport, TelemetrySnapshot } from '../runtime/emulator_host';
import {
  FS_SAVE_TYPE_DEVICE,
  FS_SAVE_TYPE_SYSTEM,
  parseTitleIdHex,
} from '../runtime/save_archive';
import { isSystemSaveTitleId, makeSaveStorageKey } from '../runtime/save_store';
import { getSystemTitleInfo } from '../runtime/system_titles';
import { formatByteSize } from './BootOverlay';
import { IconClose } from './Icons';

export interface SaveImportModalProps {
  prepared: PreparedSaveImport;
  telemetry: TelemetrySnapshot;
  busy: boolean;
  error: string | null;
  onConfirm: (targetTitleId: string, targetAccountUid: string | null) => void;
  onCancel: () => void;
}

const CUSTOM_TITLE_VALUE = '__custom__';

interface TitleOption {
  titleId: string;
  label: string;
}

export function SaveImportModal({
  prepared,
  telemetry,
  busy,
  error,
  onConfirm,
  onCancel,
}: SaveImportModalProps) {
  const { library, saves, settings } = telemetry;
  const { preview } = prepared;
  const accounts = settings.resolved.accounts;

  const titleOptions = useMemo<TitleOption[]>(() => {
    const map = new Map<string, string>();
    for (const title of library.titles) {
      const id = title.titleId.toUpperCase();
      map.set(id, `${title.name} (${id})`);
    }
    for (const save of saves) {
      const id = save.titleId.toUpperCase();
      if (!map.has(id)) {
        const sys = getSystemTitleInfo(id);
        map.set(id, sys ? `${sys.name} (${id})` : id);
      }
    }
    const ensureExtraTitle = (rawId: string | null, suffix: string): void => {
      if (!rawId) return;
      const id = rawId.toUpperCase();
      if (map.has(id)) return;
      const sys = getSystemTitleInfo(id);
      map.set(id, sys ? `${sys.name} (${id})` : `${id} (${suffix})`);
    };
    ensureExtraTitle(prepared.presetTitleId, 'Selected');
    ensureExtraTitle(preview.detectedTitleId, 'Detected');

    return Array.from(map.entries()).map(([titleId, label]) => ({ titleId, label }));
  }, [library.titles, saves, prepared.presetTitleId, preview.detectedTitleId]);

  const initialTitleSelection = useMemo(() => {
    const candidate = prepared.presetTitleId ?? preview.detectedTitleId ?? '';
    return candidate ? candidate.toUpperCase() : '';
  }, [prepared.presetTitleId, preview.detectedTitleId]);

  const profileOptions = useMemo(() => {
    const list = accounts.map((acc) => ({
      uid: acc.uid,
      label:
        acc.uid === settings.resolved.activeAccountUid
          ? `${acc.nickname} (Active)`
          : acc.nickname,
    }));
    if (
      prepared.presetAccountUid &&
      !list.some((item) => item.uid === prepared.presetAccountUid)
    ) {
      list.push({
        uid: prepared.presetAccountUid,
        label: `User ${prepared.presetAccountUid.slice(-6)}`,
      });
    }
    return list;
  }, [accounts, prepared.presetAccountUid, settings.resolved.activeAccountUid]);

  const initialAccountUid = useMemo(() => {
    if (prepared.presetAccountUid) {
      return prepared.presetAccountUid;
    }
    if (
      preview.detectedAccountUid &&
      accounts.some((a) => a.uid === preview.detectedAccountUid)
    ) {
      return preview.detectedAccountUid;
    }
    if (
      settings.resolved.activeAccountUid &&
      accounts.some((a) => a.uid === settings.resolved.activeAccountUid)
    ) {
      return settings.resolved.activeAccountUid;
    }
    return accounts[0]?.uid ?? '';
  }, [
    accounts,
    prepared.presetAccountUid,
    preview.detectedAccountUid,
    settings.resolved.activeAccountUid,
  ]);

  const [titleSelection, setTitleSelection] = useState<string>(initialTitleSelection);
  const [customTitleId, setCustomTitleId] = useState<string>('');
  const [selectedAccountUid, setSelectedAccountUid] = useState<string>(initialAccountUid);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') {
        event.preventDefault();
        event.stopImmediatePropagation();
        if (!busy) {
          onCancel();
        }
      }
    };
    window.addEventListener('keydown', onKeyDown, true);
    return () => window.removeEventListener('keydown', onKeyDown, true);
  }, [busy, onCancel]);

  const effectiveTitleId = useMemo(() => {
    if (titleSelection === CUSTOM_TITLE_VALUE) {
      return parseTitleIdHex(customTitleId);
    }
    return titleSelection ? parseTitleIdHex(titleSelection) : null;
  }, [titleSelection, customTitleId]);

  const isSharedTarget =
    (effectiveTitleId !== null && isSystemSaveTitleId(effectiveTitleId)) ||
    preview.saveDataType === FS_SAVE_TYPE_DEVICE ||
    preview.saveDataType === FS_SAVE_TYPE_SYSTEM;

  const effectiveAccountUid = isSharedTarget ? null : selectedAccountUid || null;

  const targetStorageKey = effectiveTitleId
    ? makeSaveStorageKey(effectiveTitleId, effectiveAccountUid)
    : null;

  const existingSave = useMemo(() => {
    if (!targetStorageKey) return null;
    return saves.find((s) => s.storageKey === targetStorageKey) ?? null;
  }, [saves, targetStorageKey]);

  const hasTitleMismatch = Boolean(
    preview.detectedTitleId &&
      effectiveTitleId &&
      preview.detectedTitleId !== effectiveTitleId,
  );

  const customTidInvalid =
    titleSelection === CUSTOM_TITLE_VALUE &&
    customTitleId.trim().length > 0 &&
    effectiveTitleId === null;

  const formatLabel = preview.isRawWxSave
    ? 'WXSAVE01'
    : preview.isJksv
      ? 'JKSV Backup'
      : 'Plain Save Archive';

  const detectedTitleName = useMemo(() => {
    if (!preview.detectedTitleId) return null;
    const libRec = library.titles.find(
      (t) => t.titleId.toUpperCase() === preview.detectedTitleId,
    );
    if (libRec) return libRec.name;
    const sys = getSystemTitleInfo(preview.detectedTitleId);
    return sys?.name ?? null;
  }, [library.titles, preview.detectedTitleId]);

  const detectedAccountMatch = useMemo(() => {
    if (!preview.detectedAccountUid) return null;
    return accounts.find((a) => a.uid === preview.detectedAccountUid) ?? null;
  }, [accounts, preview.detectedAccountUid]);

  const handleSubmit = (event: Event): void => {
    event.preventDefault();
    if (!effectiveTitleId || busy) return;
    onConfirm(effectiveTitleId, effectiveAccountUid);
  };

  return (
    <div
      class="sysmodal-backdrop"
      id="save-import-modal"
      role="dialog"
      aria-modal="true"
      aria-labelledby="save-import-modal-title"
    >
      <form class="saveimport-shell" onSubmit={handleSubmit}>
        <header class="sysmodal-header">
          <h2 class="sysmodal-title" id="save-import-modal-title">
            Import Save Data
          </h2>
          <button
            type="button"
            class="icon-btn"
            id="btn-save-import-close"
            aria-label="Close import dialog"
            title="Close (Esc)"
            disabled={busy}
            onClick={onCancel}
          >
            <IconClose size={18} />
          </button>
        </header>

        <div class="saveimport-body">
          <div class="saveimport-summary">
            <div class="saveimport-summary-head">
              <span class="saveimport-source" id="import-modal-source">
                {preview.sourceName || 'Selected save files'}
              </span>
              <span class="saveimport-format" id="import-modal-format">
                {formatLabel}
              </span>
            </div>
            <p class="saveimport-meta" id="import-modal-stats">
              {preview.fileCount} file{preview.fileCount === 1 ? '' : 's'} ·{' '}
              {formatByteSize(preview.totalBytes)}
            </p>
            {preview.detectedTitleId ? (
              <p class="sys-field-desc" id="import-modal-detected">
                Detected Title ID:{' '}
                <span class="mono-val">{preview.detectedTitleId}</span>
                {detectedTitleName ? ` (${detectedTitleName})` : ''}
                {detectedAccountMatch
                  ? ` · Profile: ${detectedAccountMatch.nickname}`
                  : ''}
              </p>
            ) : (
              <p class="sys-field-desc" id="import-modal-detected">
                No Title ID found in archive metadata. Choose the target game below.
              </p>
            )}
          </div>

          <div class="saveimport-field">
            <label class="sys-field-label" htmlFor="import-modal-title">
              Target Game
            </label>
            <select
              id="import-modal-title"
              class="setting-select saveimport-select"
              value={titleSelection}
              disabled={busy}
              onChange={(event) =>
                setTitleSelection((event.currentTarget as HTMLSelectElement).value)
              }
            >
              <option value="">Select a game...</option>
              {titleOptions.map((opt) => (
                <option key={opt.titleId} value={opt.titleId}>
                  {opt.label}
                </option>
              ))}
              <option value={CUSTOM_TITLE_VALUE}>Custom Title ID...</option>
            </select>
          </div>

          {titleSelection === CUSTOM_TITLE_VALUE && (
            <div class="saveimport-field">
              <label class="sys-field-label" htmlFor="import-modal-custom-tid">
                Custom 16-Hex Title ID
              </label>
              <input
                id="import-modal-custom-tid"
                type="text"
                class="setting-input mono-val saveimport-input"
                placeholder="0100A55003B5C000"
                maxLength={18}
                disabled={busy}
                value={customTitleId}
                onInput={(event) =>
                  setCustomTitleId((event.currentTarget as HTMLInputElement).value)
                }
              />
              {customTidInvalid && (
                <span class="sys-field-desc">
                  Enter a 16-character hexadecimal Switch Title ID.
                </span>
              )}
            </div>
          )}

          <div class="saveimport-field">
            <label class="sys-field-label" htmlFor="import-modal-user">
              Target User Profile
            </label>
            {isSharedTarget ? (
              <select
                id="import-modal-user"
                class="setting-select saveimport-select"
                disabled
                value=""
              >
                <option value="">System / Device (shared)</option>
              </select>
            ) : profileOptions.length === 0 ? (
              <select
                id="import-modal-user"
                class="setting-select saveimport-select"
                disabled={busy}
                value=""
              >
                <option value="">Shared (unscoped)</option>
              </select>
            ) : (
              <select
                id="import-modal-user"
                class="setting-select saveimport-select"
                disabled={busy}
                value={selectedAccountUid}
                onChange={(event) =>
                  setSelectedAccountUid((event.currentTarget as HTMLSelectElement).value)
                }
              >
                {profileOptions.map((opt) => (
                  <option key={opt.uid} value={opt.uid}>
                    {opt.label}
                  </option>
                ))}
              </select>
            )}
          </div>

          {existingSave && (
            <div
              class="save-notice is-warn"
              id="import-modal-overwrite-notice"
              role="status"
            >
              Replaces existing save data for this title and profile.
            </div>
          )}

          {hasTitleMismatch && (
            <div
              class="save-notice is-warn"
              id="import-modal-mismatch-notice"
              role="status"
            >
              Archive metadata targets {preview.detectedTitleId}, but this import will write to{' '}
              {effectiveTitleId}.
            </div>
          )}

          {error && (
            <div
              class="save-notice is-err"
              id="import-modal-error"
              role="alert"
            >
              {error}
            </div>
          )}
        </div>

        <footer class="saveimport-footer">
          <button
            type="button"
            class="btn"
            id="btn-cancel-save-import"
            disabled={busy}
            onClick={onCancel}
          >
            Cancel
          </button>
          <button
            type="submit"
            class="btn btn-primary"
            id="btn-confirm-save-import"
            disabled={!effectiveTitleId || busy}
          >
            {busy ? 'Importing...' : 'Import Save'}
          </button>
        </footer>
      </form>
    </div>
  );
}
