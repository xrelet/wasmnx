import { useEffect, useState } from 'preact/hooks';
import type { TitleVersion } from '../runtime/title_library';
import { gameCombiner, type CombineState } from '../runtime/game_combiner';

export function useCombineState(): CombineState | null {
  const [state, setState] = useState(gameCombiner.state);
  useEffect(() => gameCombiner.subscribe(setState), []);
  return state;
}

function formatSize(bytes: number): string {
  const gigabytes = bytes / 1e9;
  return gigabytes >= 1 ? `${gigabytes.toFixed(1)} GB` : `${Math.max(1, Math.round(bytes / 1e6))} MB`;
}

function doneText({ fileName, inputBytes, outputBytes }: CombineState): string {
  const sizes = `Saved "${fileName}": ${formatSize(inputBytes)} is now ${formatSize(outputBytes)}.`;
  const saved = inputBytes - outputBytes;
  if (saved < inputBytes / 50) return `${sizes} This game was already about as small as it gets.`;
  return `${sizes} Start the game once to check the new file. Keep the original game file if you want to add later updates.`;
}

export interface CombineFilesRowProps {
  titleId: string;
  /** The version that would be saved. */
  version: TitleVersion;
  onCombine: () => void;
}

export function CombineFilesRow({ titleId, version, onCombine }: CombineFilesRowProps) {
  const state = useCombineState();
  const own = state?.titleId === titleId ? state : null;
  const running = state?.status === 'running';
  const hasUpdate = version.updateFileName !== null;

  useEffect(() => () => gameCombiner.dismiss(), []);

  if (version.isCombined && !own) return null;
  return (
    <div class="sys-field-row combine-row">
      <div class="sys-toggle-copy">
        <span class="sys-field-label">{hasUpdate ? 'Combine Game and Update' : 'Make File Smaller'}</span>
        <span class="sys-field-desc">
          {hasUpdate
            ? 'Saves the game with this update as one smaller file, for use in emulators. Your original files stay as they are.'
            : 'Saves a smaller copy of the game, for use in emulators. Your original file stays as it is.'}
        </span>
        {own?.status === 'running' && (
          <div
            class="progress-track"
            role="progressbar"
            aria-label="Saving the new file"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.floor(own.progress * 100)}
          >
            <div class="progress-fill" style={{ width: `${own.progress * 100}%` }} />
          </div>
        )}
        {own?.status === 'done' && (
          <span class="sys-field-desc combine-result" role="status">
            {doneText(own)}
          </span>
        )}
        {own?.status === 'failed' && (
          <span class="sys-field-desc combine-result is-error" role="alert">
            {own.error}
          </span>
        )}
      </div>
      {own?.status === 'running' ? (
        <button type="button" class="btn" id="btn-combine-cancel" onClick={() => gameCombiner.cancel()}>
          Cancel
        </button>
      ) : (
        <button
          type="button"
          class="btn"
          id="btn-combine-files"
          disabled={running}
          title={running ? `Still saving ${state.name}` : undefined}
          onClick={onCombine}
        >
          Save As…
        </button>
      )}
    </div>
  );
}
