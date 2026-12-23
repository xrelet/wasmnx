// Settings that replace the system-wide ones for a single game. Only the differences are stored.

import {
  parseControllerSettings,
  pickGameControls,
  type GameControls,
} from '../input/controller_settings.ts';

export type GameOperationMode = 'docked' | 'handheld';

export interface GameOverrides {
  /** Runs every guest thread on one core. */
  readonly singleCore?: boolean;
  readonly operationMode?: GameOperationMode;
  readonly controls?: GameControls;
}

export interface GameRef {
  readonly titleId: string;
  readonly name: string;
}

export interface GameOverridesSnapshot {
  readonly games: Readonly<Record<string, GameOverrides>>;
  readonly running: GameRef | null;
  /** The game whose controls apply: the running one, or the one being set up from the library. */
  readonly selected: GameRef | null;
}

const STORAGE_KEY = 'wasmnx.games';
const TITLE_ID = /^[0-9A-F]{16}$/;
const NO_OVERRIDES: GameOverrides = {};

type OverrideStorage = Pick<Storage, 'getItem' | 'setItem'>;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function parseOverrides(raw: Record<string, unknown>): GameOverrides {
  const { singleCore, operationMode, controls } = raw;
  return {
    ...(singleCore === true ? { singleCore } : {}),
    ...(operationMode === 'docked' || operationMode === 'handheld' ? { operationMode } : {}),
    ...(isRecord(controls) ? { controls: pickGameControls(parseControllerSettings(controls)) } : {}),
  };
}

function withoutUnset(overrides: GameOverrides): GameOverrides {
  return Object.fromEntries(
    Object.entries(overrides).filter(([, value]) => value !== undefined && value !== false),
  );
}

export class GameOverrideStore {
  #storage: OverrideStorage | null;
  #edited: GameRef | null = null;
  #snapshot: GameOverridesSnapshot;
  #listeners = new Set<(snapshot: GameOverridesSnapshot) => void>();

  constructor(storage: OverrideStorage | null) {
    this.#storage = storage;
    this.#snapshot = { games: this.#load(), running: null, selected: null };
  }

  snapshot(): GameOverridesSnapshot {
    return this.#snapshot;
  }

  get(titleId: string): GameOverrides {
    return this.#snapshot.games[titleId.toUpperCase()] ?? NO_OVERRIDES;
  }

  /** Changes the given settings of a game. An undefined value goes back to the system setting. */
  update(titleId: string, patch: GameOverrides): void {
    const id = titleId.toUpperCase();
    if (!TITLE_ID.test(id)) return;
    const games = { ...this.#snapshot.games };
    const next = withoutUnset({ ...games[id], ...patch });
    if (Object.keys(next).length > 0) games[id] = next;
    else delete games[id];
    this.#commit({ games });
  }

  clear(titleId: string): void {
    const games = { ...this.#snapshot.games };
    delete games[titleId.toUpperCase()];
    this.#commit({ games });
  }

  setRunning(running: GameRef | null): void {
    if (running?.titleId === this.#snapshot.running?.titleId) return;
    this.#commit({ running });
  }

  setEdited(edited: GameRef | null): void {
    if (edited?.titleId === this.#edited?.titleId) return;
    this.#edited = edited;
    this.#commit({});
  }

  subscribe(listener: (snapshot: GameOverridesSnapshot) => void): () => void {
    this.#listeners.add(listener);
    return () => this.#listeners.delete(listener);
  }

  #load(): Record<string, GameOverrides> {
    const games: Record<string, GameOverrides> = {};
    try {
      const raw: unknown = JSON.parse(this.#storage?.getItem(STORAGE_KEY) ?? 'null');
      if (!isRecord(raw)) return games;
      for (const [id, value] of Object.entries(raw)) {
        if (!TITLE_ID.test(id) || !isRecord(value)) continue;
        const parsed = parseOverrides(value);
        if (Object.keys(parsed).length > 0) games[id] = parsed;
      }
    } catch {
      // Unreadable storage leaves every game on the system settings.
    }
    return games;
  }

  #commit(patch: Partial<Pick<GameOverridesSnapshot, 'games' | 'running'>>): void {
    const next = { ...this.#snapshot, ...patch };
    this.#snapshot = { ...next, selected: next.running ?? this.#edited };
    if (patch.games) {
      try {
        this.#storage?.setItem(STORAGE_KEY, JSON.stringify(patch.games));
      } catch {
        // Storage is optional.
      }
    }
    for (const listener of this.#listeners) listener(this.#snapshot);
  }
}

function browserStorage(): Storage | null {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

export const gameOverrides = new GameOverrideStore(browserStorage());
