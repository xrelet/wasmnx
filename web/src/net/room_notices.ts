// Short notices about the current room, shown on top of the game with an optional click sound.

const STORAGE_KEY = 'wasmnx.roomNotices';
const VISIBLE_MS = 6000;
const MAX_VISIBLE = 4;

export interface RoomNotice {
  readonly id: number;
  readonly name: string;
  // Null when the notice is about the player coming online.
  readonly text: string | null;
}

export interface RoomNoticeSettings {
  readonly overlay: boolean;
  readonly sound: boolean;
}

export interface RoomNoticesSnapshot extends RoomNoticeSettings {
  readonly notices: readonly RoomNotice[];
}

type NoticeStorage = Pick<Storage, 'getItem' | 'setItem'>;

export class RoomNotices {
  #storage: NoticeStorage | null;
  #click: () => void;
  #snapshot: RoomNoticesSnapshot = { overlay: true, sound: true, notices: [] };
  #listeners = new Set<(snapshot: RoomNoticesSnapshot) => void>();
  #nextId = 1;

  constructor(storage: NoticeStorage | null, click: () => void) {
    this.#storage = storage;
    this.#click = click;
    try {
      const saved = JSON.parse(storage?.getItem(STORAGE_KEY) ?? 'null') as Partial<RoomNoticeSettings> | null;
      this.#snapshot = {
        overlay: saved?.overlay !== false,
        sound: saved?.sound !== false,
        notices: [],
      };
    } catch {
      // Unreadable storage leaves the defaults.
    }
  }

  snapshot(): RoomNoticesSnapshot {
    return this.#snapshot;
  }

  subscribe(listener: (snapshot: RoomNoticesSnapshot) => void): () => void {
    this.#listeners.add(listener);
    return () => this.#listeners.delete(listener);
  }

  configure(patch: Partial<RoomNoticeSettings>): void {
    const { overlay, sound, notices } = { ...this.#snapshot, ...patch };
    this.#commit({ overlay, sound, notices: overlay ? notices : [] });
    try {
      this.#storage?.setItem(STORAGE_KEY, JSON.stringify({ overlay, sound }));
    } catch {
      // Storage is optional.
    }
  }

  message(name: string, text: string): void {
    if (this.#snapshot.sound) this.#click();
    this.#show(name, text);
  }

  online(name: string): void {
    this.#show(name, null);
  }

  #show(name: string, text: string | null): void {
    if (!this.#snapshot.overlay) return;
    const id = this.#nextId++;
    const notices = [...this.#snapshot.notices, { id, name, text }].slice(-MAX_VISIBLE);
    this.#commit({ ...this.#snapshot, notices });
    setTimeout(() => {
      const left = this.#snapshot.notices.filter((notice) => notice.id !== id);
      if (left.length !== this.#snapshot.notices.length) this.#commit({ ...this.#snapshot, notices: left });
    }, VISIBLE_MS);
  }

  #commit(next: RoomNoticesSnapshot): void {
    this.#snapshot = next;
    for (const listener of this.#listeners) listener(next);
  }
}

let audio: AudioContext | null = null;

export function playClick(): void {
  audio ??= new AudioContext();
  // Without a user gesture the context stays suspended, and a late click would only confuse.
  if (audio.state === 'suspended') void audio.resume();
  const at = audio.currentTime;
  const tone = audio.createOscillator();
  const gain = audio.createGain();
  tone.frequency.setValueAtTime(1500, at);
  tone.frequency.exponentialRampToValueAtTime(700, at + 0.03);
  gain.gain.setValueAtTime(0.06, at);
  gain.gain.exponentialRampToValueAtTime(0.0001, at + 0.05);
  tone.connect(gain).connect(audio.destination);
  tone.start(at);
  tone.stop(at + 0.06);
}

function browserStorage(): Storage | null {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

export const roomNotices = new RoomNotices(browserStorage(), playClick);
