import { gameOverrides } from '../runtime/game_overrides';
import type { TitleVersion } from '../runtime/title_library';

const NEWEST = 'newest';

function versionLabel(version: TitleVersion, all: readonly TitleVersion[]): string {
  const isAmbiguous = all.some((other) => other !== version && other.displayVersion === version.displayVersion);
  return isAmbiguous ? `${version.displayVersion} (v${version.version})` : version.displayVersion;
}

export interface GameVersionRowProps {
  titleId: string;
  /** Newest first, never empty. */
  versions: readonly TitleVersion[];
  active: TitleVersion;
}

export function GameVersionRow({ titleId, versions, active }: GameVersionRowProps) {
  const newest = versions[0]!;
  const chosen = gameOverrides.get(titleId).version;
  const isChosen = versions.some(({ version }) => version === chosen);
  const files = active.updateFileName ? `${active.fileName} + ${active.updateFileName}` : active.fileName;

  return (
    <div class="sys-field-row">
      <div class="sys-toggle-copy">
        <span class="sys-field-label">Game Version</span>
        <span class="sys-field-desc">
          {versions.length > 1
            ? 'Applies the next time the game starts. An older version may not open newer saves.'
            : 'To update the game, put its update file in your Game Folder and press Rescan.'}
        </span>
        <span class="sys-field-desc game-version-files">{files}</span>
      </div>
      {versions.length > 1 ? (
        <select
          id="game-version"
          class="setting-select"
          aria-label="Game version"
          value={isChosen ? String(chosen) : NEWEST}
          onChange={(event) => {
            const { value } = event.currentTarget as HTMLSelectElement;
            gameOverrides.update(titleId, { version: value === NEWEST ? undefined : Number(value) });
          }}
        >
          <option value={NEWEST}>Newest ({versionLabel(newest, versions)})</option>
          {versions.map((version) => (
            <option key={version.version} value={String(version.version)}>
              {versionLabel(version, versions)}
            </option>
          ))}
        </select>
      ) : (
        <span class="sys-meta">{active.displayVersion}</span>
      )}
    </div>
  );
}
