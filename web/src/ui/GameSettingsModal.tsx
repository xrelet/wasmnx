import { useEffect } from 'preact/hooks';
import { controllerSettings, pickGameControls } from '../input/controller_settings';
import { gameOverrides, type GameOperationMode, type GameRef } from '../runtime/game_overrides';
import type { TitleVersion } from '../runtime/title_library';
import { CombineFilesRow } from './CombineFilesRow';
import { GameVersionRow } from './GameVersionRow';
import { IconClose } from './Icons';
import { useGameOverrides } from './useGameOverrides';

const CPU_CHOICES = [
  { id: 'multi', label: 'Automatic', singleCore: undefined },
  { id: 'single', label: 'Single Core', singleCore: true },
] as const;

const MODE_CHOICES: ReadonlyArray<{ id: string; label: string; mode: GameOperationMode | undefined }> = [
  { id: 'system', label: 'System', mode: undefined },
  { id: 'docked', label: 'Docked', mode: 'docked' },
  { id: 'handheld', label: 'Handheld', mode: 'handheld' },
];

export interface GameSettingsModalProps {
  game: GameRef;
  /** Versions found in the Game Folder, newest first. Empty when the game is not inserted. */
  versions: readonly TitleVersion[];
  onCombineFiles: () => void;
  onEditControls: () => void;
  onClose: () => void;
}

export function GameSettingsModal({
  game,
  versions,
  onCombineFiles,
  onEditControls,
  onClose,
}: GameSettingsModalProps) {
  const { games, running } = useGameOverrides();
  const overrides = games[game.titleId] ?? {};
  const active = versions.find(({ version }) => version === overrides.version) ?? versions[0];
  const otherGameRunning = running !== null && running.titleId !== game.titleId;

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key !== 'Escape') return;
      event.preventDefault();
      event.stopPropagation();
      onClose();
    };
    window.addEventListener('keydown', onKeyDown, true);
    return () => window.removeEventListener('keydown', onKeyDown, true);
  }, [onClose]);

  return (
    <div
      class="sysmodal-backdrop"
      id="game-settings-modal"
      role="dialog"
      aria-modal="true"
      aria-labelledby="game-settings-title"
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div class="saveimport-shell">
        <header class="sysmodal-header">
          <h2 class="sysmodal-title" id="game-settings-title">
            {game.name}
          </h2>
          <button
            type="button"
            class="icon-btn"
            id="btn-game-settings-close"
            aria-label="Close game settings"
            title="Close (Esc)"
            onClick={onClose}
          >
            <IconClose size={18} />
          </button>
        </header>

        <div class="saveimport-body">
          <p class="sys-meta">These settings apply to this game only.</p>
          <div class="sys-field-list">
            {active && <GameVersionRow titleId={game.titleId} versions={versions} active={active} />}
            <div class="sys-field-row">
              <div class="sys-toggle-copy">
                <span class="sys-field-label">CPU Cores</span>
                <span class="sys-field-desc">
                  Try single core if a simple game stutters. Applies the next time the game starts.
                </span>
              </div>
              <div class="segmented" role="group" aria-label="CPU cores">
                {CPU_CHOICES.map(({ id, label, singleCore }) => (
                  <button
                    key={id}
                    type="button"
                    id={`game-cpu-${id}`}
                    class={`seg-btn ${overrides.singleCore === singleCore ? 'is-active' : ''}`.trim()}
                    aria-pressed={overrides.singleCore === singleCore}
                    onClick={() => gameOverrides.update(game.titleId, { singleCore })}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div class="sys-field-row">
              <div class="sys-toggle-copy">
                <span class="sys-field-label">Console Mode</span>
                <span class="sys-field-desc">System follows the mode set for the whole console.</span>
              </div>
              <div class="segmented" role="group" aria-label="Console mode for this game">
                {MODE_CHOICES.map(({ id, label, mode }) => (
                  <button
                    key={id}
                    type="button"
                    id={`game-mode-${id}`}
                    class={`seg-btn ${overrides.operationMode === mode ? 'is-active' : ''}`.trim()}
                    aria-pressed={overrides.operationMode === mode}
                    onClick={() => gameOverrides.update(game.titleId, { operationMode: mode })}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div class="sys-field-row">
              <div class="sys-toggle-copy">
                <span class="sys-field-label">Controls</span>
                <span class="sys-field-desc">
                  {overrides.controls
                    ? 'This game has its own input source and button mapping.'
                    : 'Uses the same controls as every other game.'}
                </span>
              </div>
              <button
                type="button"
                class="btn"
                id="btn-game-controls"
                disabled={otherGameRunning}
                title={otherGameRunning ? `Close ${running.name} first` : undefined}
                onClick={() => {
                  if (!overrides.controls) {
                    gameOverrides.update(game.titleId, {
                      controls: pickGameControls(controllerSettings.get()),
                    });
                  }
                  onEditControls();
                }}
              >
                {overrides.controls ? 'Edit Controls' : 'Customize Controls'}
              </button>
            </div>

            {active && (
              <CombineFilesRow titleId={game.titleId} version={active} onCombine={onCombineFiles} />
            )}
          </div>
        </div>

        <footer class="saveimport-footer">
          <button
            type="button"
            class="btn"
            id="btn-game-settings-reset"
            disabled={Object.keys(overrides).length === 0}
            onClick={() => gameOverrides.clear(game.titleId)}
          >
            Use System Settings
          </button>
          <button type="button" class="btn btn-primary" id="btn-game-settings-done" onClick={onClose}>
            Done
          </button>
        </footer>
      </div>
    </div>
  );
}
