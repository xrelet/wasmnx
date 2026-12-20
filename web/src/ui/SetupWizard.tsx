import { useEffect, useRef, useState } from 'preact/hooks';
import type { SystemSettingsPatch, TelemetrySnapshot } from '../runtime/emulator_host';
import { encodeProfileAvatarJpeg } from '../runtime/avatar_encoder';
import {
  DEFAULT_ACCOUNT_BG_COLOR_ID,
  getAccountColorHex,
  type OperationModeSetting,
  type ThemeModeSetting,
} from '../runtime/system_settings';
import { formatByteSize } from './BootOverlay';
import { IconClose, IconFolder, IconKeys, IconSettings, IconUser } from './Icons';

export interface SetupWizardProps {
  telemetry: TelemetrySnapshot;
  onAddKeys: () => void;
  onAddFirmware: () => void;
  onSelectFolder: () => void;
  onUpdateSettings: (patch: SystemSettingsPatch) => void;
  onUpdateAccount: (
    uid: string,
    patch: { nickname?: string; bgColorId?: number; iconId?: number; avatarJpegBase64?: string },
  ) => void;
  onFinish: (launchStarter?: boolean) => void;
  onSkip: () => void;
}

const WIZARD_STEPS = [
  { id: 0, label: 'Keys' },
  { id: 1, label: 'Firmware' },
  { id: 2, label: 'Profile & Mode' },
  { id: 3, label: 'Games' },
] as const;

export function SetupWizard({
  telemetry,
  onAddKeys,
  onAddFirmware,
  onSelectFolder,
  onUpdateSettings,
  onUpdateAccount,
  onFinish,
  onSkip,
}: SetupWizardProps) {
  const { vault, settings, library } = telemetry;
  const [step, setStep] = useState<number>(() => {
    if (!vault.keysPersisted) return 0;
    if (!vault.firmwarePersisted) return 1;
    return 2;
  });

  const primaryAccount =
    settings.resolved.accounts.find((a) => a.uid === settings.resolved.activeAccountUid) ??
    settings.resolved.accounts[0];
  const [profileName, setProfileName] = useState<string>(
    () => primaryAccount?.nickname ?? settings.stored.nickname,
  );
  const [avatarError, setAvatarError] = useState<string | null>(null);
  const avatarInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onSkip();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [onSkip]);

  const commitProfileDraft = (): void => {
    const trimmed = profileName.trim();
    if (!trimmed) return;
    if (primaryAccount) {
      onUpdateAccount(primaryAccount.uid, { nickname: trimmed });
    }
    onUpdateSettings({ nickname: trimmed });
  };

  const handleWizardAvatarPicked = async (file: File | undefined): Promise<void> => {
    if (!file || !primaryAccount) return;
    setAvatarError(null);
    try {
      const encoded = await encodeProfileAvatarJpeg(file);
      onUpdateAccount(primaryAccount.uid, { avatarJpegBase64: encoded.base64 });
    } catch (err) {
      setAvatarError(err instanceof Error ? err.message : String(err));
    }
  };

  const canLaunchStarter =
    !settings.resolved.lowEndMode && vault.keysPersisted && vault.firmwarePersisted;

  return (
    <div
      class="sysmodal-backdrop"
      id="setup-wizard"
      role="dialog"
      aria-modal="true"
      aria-labelledby="setup-wizard-title"
    >
      <div class="wizard-shell">
        <header class="sysmodal-header">
          <div>
            <h2 class="sysmodal-title" id="setup-wizard-title">
              WasmNX First-Time Setup
            </h2>
            <p class="sys-meta">
              Step {step + 1} of {WIZARD_STEPS.length} · Configure keys, firmware, profile, and games
            </p>
          </div>
          <button
            type="button"
            class="icon-btn"
            id="btn-wizard-close"
            aria-label="Skip setup"
            title="Skip setup (Esc)"
            onClick={onSkip}
          >
            <IconClose size={18} />
          </button>
        </header>

        <ol class="wizard-stepper" aria-label="Setup steps">
          {WIZARD_STEPS.map((item) => {
            const done =
              (item.id === 0 && vault.keysPersisted) ||
              (item.id === 1 && vault.firmwarePersisted) ||
              (item.id === 3 && library.titles.length > 0) ||
              step > item.id;
            const active = step === item.id;
            return (
              <li key={item.id} class="wizard-step-item">
                <button
                  type="button"
                  class={`wizard-step-btn ${active ? 'is-active' : ''} ${done ? 'is-done' : ''}`.trim()}
                  aria-current={active ? 'step' : undefined}
                  onClick={() => {
                    if (step === 2) commitProfileDraft();
                    setStep(item.id);
                  }}
                >
                  <span class="wizard-step-num">{item.id + 1}</span>
                  <span>{item.label}</span>
                </button>
              </li>
            );
          })}
        </ol>

        <div class="wizard-body">
          {step === 0 && (
            <div class="sys-stack">
              <div class="wizard-intro">
                <IconKeys size={22} />
                <div>
                  <h3 class="sys-heading">Console Decryption Keys</h3>
                  <p class="sys-meta">
                    Add your Nintendo Switch prod.keys (and optional title.keys) to decrypt NSP/XCI games and system firmware. Keys stay in browser storage and are never uploaded.
                  </p>
                </div>
              </div>

              <div class="sys-card">
                <div class="sys-row-head">
                  <div>
                    <span class="sys-field-label">Status</span>
                    <p class="sys-meta" id="wizard-keys-status">
                      {vault.keysPersisted
                        ? `${vault.prodKeysFileName ?? 'prod.keys'} loaded (${vault.rootKeyCount} root keys${vault.titleKeyCount > 0 ? `, ${vault.titleKeyCount} title keys` : ''})`
                        : 'No keys loaded yet'}
                    </p>
                  </div>
                  <button
                    type="button"
                    class="btn btn-primary"
                    id="btn-wizard-add-keys"
                    onClick={onAddKeys}
                  >
                    {vault.keysPersisted ? 'Add / Merge Keys' : 'Add prod.keys'}
                  </button>
                </div>
              </div>
            </div>
          )}

          {step === 1 && (
            <div class="sys-stack">
              <div class="wizard-intro">
                <IconSettings size={22} />
                <div>
                  <h3 class="sys-heading">System Firmware</h3>
                  <p class="sys-meta">
                    Firmware provides Nintendo system fonts, Home Menu (qlaunch), Quick Settings, Initial Setup (starter), and system applets.
                  </p>
                </div>
              </div>

              <p class="sys-note is-emphasis">
                Firmware 23.6.0 is recommended; other versions may not work.
              </p>

              <div class="sys-card">
                <div class="sys-row-head">
                  <div>
                    <span class="sys-field-label">Installed Firmware</span>
                    <p class="sys-meta" id="wizard-fw-status">
                      {vault.firmwarePersisted && (vault.firmwareDisplayTitle || vault.firmwareFileName)
                        ? `${vault.firmwareDisplayTitle || vault.firmwareFileName} (${formatByteSize(vault.firmwareByteLength)})`
                        : 'Not loaded'}
                    </p>
                  </div>
                  <button
                    type="button"
                    class="btn btn-primary"
                    id="btn-wizard-add-fw"
                    onClick={onAddFirmware}
                  >
                    {vault.firmwarePersisted ? 'Replace Firmware ZIP' : 'Add Firmware ZIP'}
                  </button>
                </div>
              </div>
            </div>
          )}

          {step === 2 && (
            <div class="sys-stack">
              <div class="wizard-intro">
                <IconUser size={22} />
                <div>
                  <h3 class="sys-heading">User Profile & Device Mode</h3>
                  <p class="sys-meta">
                    Customize your default Switch profile, theme, dock state, and performance profile. You can add up to 8 accounts anytime in the Users tab.
                  </p>
                </div>
              </div>

              <div class="sys-card">
                <div class="sys-field-list">
                  <div class="sys-field-row">
                    <div class="wizard-profile-preview">
                      <span
                        class="user-avatar-circle"
                        style={{
                          backgroundColor: getAccountColorHex(
                            primaryAccount?.bgColorId ?? DEFAULT_ACCOUNT_BG_COLOR_ID,
                          ),
                        }}
                      >
                        {primaryAccount?.avatarJpegBase64 ? (
                          <img
                            class="user-avatar-img"
                            src={`data:image/jpeg;base64,${primaryAccount.avatarJpegBase64}`}
                            alt=""
                          />
                        ) : (
                          (profileName.trim().slice(0, 2) || 'WX').toUpperCase()
                        )}
                      </span>
                      <div class="sys-toggle-copy">
                        <label class="sys-field-label" htmlFor="wizard-profile-name">
                          Profile Nickname
                        </label>
                        <span class="sys-field-desc">Shown in Home Menu and games</span>
                      </div>
                    </div>
                    <input
                      id="wizard-profile-name"
                      type="text"
                      class="setting-input"
                      maxLength={32}
                      value={profileName}
                      onInput={(event) =>
                        setProfileName((event.currentTarget as HTMLInputElement).value)
                      }
                      onBlur={commitProfileDraft}
                    />
                  </div>

                  {primaryAccount && (
                    <div class="sys-field-row">
                      <div class="sys-toggle-copy">
                        <span class="sys-field-label">Profile Icon</span>
                        <span class="sys-field-desc">
                          Center-cropped to 256x256 JPEG (128 KiB max)
                        </span>
                      </div>
                      <div class="sys-actions">
                        <input
                          ref={avatarInputRef}
                          type="file"
                          accept="image/png,image/jpeg,image/webp,image/gif"
                          hidden
                          onChange={(event) => {
                            const input = event.currentTarget as HTMLInputElement;
                            void handleWizardAvatarPicked(input.files?.[0]);
                            input.value = '';
                          }}
                        />
                        <button
                          type="button"
                          class="btn"
                          onClick={() => avatarInputRef.current?.click()}
                        >
                          {primaryAccount.avatarJpegBase64 ? 'Change Icon' : 'Set Icon'}
                        </button>
                        {primaryAccount.avatarJpegBase64 && (
                          <button
                            type="button"
                            class="btn"
                            onClick={() =>
                              onUpdateAccount(primaryAccount.uid, { avatarJpegBase64: '' })
                            }
                          >
                            Reset
                          </button>
                        )}
                      </div>
                    </div>
                  )}
                  {avatarError && <p class="sys-note">{avatarError}</p>}

                  <div class="sys-field-row">
                    <span class="sys-field-label">Theme</span>
                    <div class="segmented" role="group" aria-label="Theme">
                      {(
                        [
                          { id: 'light', label: 'Basic White' },
                          { id: 'dark', label: 'Basic Black' },
                          { id: 'auto', label: 'Auto' },
                        ] as readonly { id: ThemeModeSetting; label: string }[]
                      ).map((opt) => (
                        <button
                          key={opt.id}
                          type="button"
                          class={`seg-btn ${settings.stored.themeMode === opt.id ? 'is-active' : ''}`.trim()}
                          aria-pressed={settings.stored.themeMode === opt.id}
                          onClick={() => onUpdateSettings({ themeMode: opt.id })}
                        >
                          {opt.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div class="sys-field-row">
                    <span class="sys-field-label">Console Mode</span>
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

                  <label class="sys-toggle-row" htmlFor="chk-wizard-lowend">
                    <div class="sys-toggle-copy">
                      <span class="sys-field-label">Low-End Device Mode</span>
                      <span class="sys-field-desc">
                        Skips Home Menu and Quick Settings and caps compile workers to reduce memory usage.
                      </span>
                    </div>
                    <input
                      type="checkbox"
                      id="chk-wizard-lowend"
                      checked={settings.stored.lowEndMode}
                      onChange={(event) =>
                        onUpdateSettings({
                          lowEndMode: (event.currentTarget as HTMLInputElement).checked,
                        })
                      }
                    />
                  </label>
                </div>
              </div>
            </div>
          )}

          {step === 3 && (
            <div class="sys-stack">
              <div class="wizard-intro">
                <IconFolder size={22} />
                <div>
                  <h3 class="sys-heading">Game Folder & Finish</h3>
                  <p class="sys-meta">
                    Point WasmNX to a folder of NSP/XCI dumps to populate cover art and Virtual Game Cards, or open individual files anytime.
                  </p>
                </div>
              </div>

              <div class="sys-card">
                <div class="sys-row-head">
                  <div>
                    <span class="sys-field-label">Game Library</span>
                    <p class="sys-meta">
                      {library.titles.length > 0
                        ? `${library.titles.length} title${library.titles.length === 1 ? '' : 's'} detected`
                        : 'No game folder selected yet (optional)'}
                    </p>
                  </div>
                  <button
                    type="button"
                    class="btn"
                    id="btn-wizard-select-folder"
                    disabled={library.scanning}
                    onClick={onSelectFolder}
                  >
                    Select Game Folder
                  </button>
                </div>
              </div>

              {canLaunchStarter && (
                <div class="sys-card">
                  <div class="sys-row-head">
                    <div>
                      <span class="sys-field-label">Nintendo Switch Initial Setup (starter)</span>
                      <p class="sys-meta">
                        Optionally run the real Horizon OS first-time setup menu via qlaunch instead of going straight to Library.
                      </p>
                    </div>
                    <button
                      type="button"
                      class="btn"
                      id="btn-wizard-launch-starter"
                      onClick={() => {
                        commitProfileDraft();
                        onFinish(true);
                      }}
                    >
                      Launch Switch Setup
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        <footer class="wizard-footer">
          <button type="button" class="btn" id="btn-wizard-skip" onClick={onSkip}>
            Skip
          </button>
          <div class="sys-actions">
            {step > 0 && (
              <button
                type="button"
                class="btn"
                id="btn-wizard-back"
                onClick={() => {
                  if (step === 2) commitProfileDraft();
                  setStep((prev) => Math.max(0, prev - 1));
                }}
              >
                Back
              </button>
            )}
            {step < WIZARD_STEPS.length - 1 ? (
              <button
                type="button"
                class="btn btn-primary"
                id="btn-wizard-next"
                onClick={() => {
                  if (step === 2) commitProfileDraft();
                  setStep((prev) => Math.min(WIZARD_STEPS.length - 1, prev + 1));
                }}
              >
                Next
              </button>
            ) : (
              <button
                type="button"
                class="btn btn-primary"
                id="btn-wizard-finish"
                onClick={() => {
                  commitProfileDraft();
                  onFinish(false);
                }}
              >
                Finish Setup
              </button>
            )}
          </div>
        </footer>
      </div>
    </div>
  );
}
