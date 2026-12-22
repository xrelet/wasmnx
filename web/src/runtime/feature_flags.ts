import { normalizeRoomCode } from '../net/transport.ts';

// Features in development. Each one stays off until it is turned on in the Experimental section,
// which is hidden until it is enabled at the bottom of the About page.
export type FeatureFlag = 'localPlay';

export const FEATURE_FLAGS: readonly FeatureFlag[] = ['localPlay'];

export interface FeatureFlagsSnapshot {
  // The Experimental section is listed in the navigation.
  readonly unlocked: boolean;
  readonly enabled: Readonly<Record<FeatureFlag, boolean>>;
}

const STORAGE_KEY = 'wasmnx.experimental';

type FlagStorage = Pick<Storage, 'getItem' | 'setItem'>;

export class FeatureFlagStore {
  #storage: FlagStorage | null;
  #unlocked = false;
  #saved = new Set<FeatureFlag>();
  // On for this visit only, never written to storage.
  #session = new Set<FeatureFlag>();
  #snapshot: FeatureFlagsSnapshot;
  #listeners = new Set<(snapshot: FeatureFlagsSnapshot) => void>();

  constructor(storage: FlagStorage | null, search = '') {
    this.#storage = storage;
    this.#load();
    // Room invites are only created by someone who already uses local play.
    if (normalizeRoomCode(new URLSearchParams(search).get('room') ?? '')) {
      this.#session.add('localPlay');
    }
    this.#snapshot = this.#buildSnapshot();
  }

  snapshot(): FeatureFlagsSnapshot {
    return this.#snapshot;
  }

  isEnabled(flag: FeatureFlag): boolean {
    return this.#snapshot.enabled[flag];
  }

  setEnabled(flag: FeatureFlag, enabled: boolean): void {
    this.#session.delete(flag);
    if (enabled) this.#saved.add(flag);
    else this.#saved.delete(flag);
    this.#commit();
  }

  unlock(): void {
    this.#unlocked = true;
    this.#commit();
  }

  // Hides the section again and turns off everything in it.
  reset(): void {
    this.#unlocked = false;
    this.#saved.clear();
    this.#session.clear();
    this.#commit();
  }

  subscribe(listener: (snapshot: FeatureFlagsSnapshot) => void): () => void {
    this.#listeners.add(listener);
    return () => this.#listeners.delete(listener);
  }

  #buildSnapshot(): FeatureFlagsSnapshot {
    const enabled = {} as Record<FeatureFlag, boolean>;
    for (const flag of FEATURE_FLAGS) enabled[flag] = this.#saved.has(flag) || this.#session.has(flag);
    return { unlocked: this.#unlocked, enabled };
  }

  #load(): void {
    try {
      const saved = JSON.parse(this.#storage?.getItem(STORAGE_KEY) ?? 'null') as {
        unlocked?: unknown;
        flags?: unknown;
      } | null;
      this.#unlocked = saved?.unlocked === true;
      const flags = Array.isArray(saved?.flags) ? saved.flags : [];
      for (const flag of FEATURE_FLAGS) {
        if (flags.includes(flag)) this.#saved.add(flag);
      }
    } catch {
      // Unreadable storage leaves every feature off.
    }
  }

  #commit(): void {
    try {
      this.#storage?.setItem(
        STORAGE_KEY,
        JSON.stringify({ unlocked: this.#unlocked, flags: [...this.#saved] }),
      );
    } catch {
      // Storage is optional.
    }
    this.#snapshot = this.#buildSnapshot();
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

export const featureFlags = new FeatureFlagStore(browserStorage(), globalThis.location?.search ?? '');
