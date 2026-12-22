// Browser plumbing for play mode: element fullscreen with the WebKit prefix,
// landscape lock, pinch-zoom blocking and the screen wake lock.

interface WebkitDocument extends Document {
  webkitFullscreenElement?: Element | null;
  webkitFullscreenEnabled?: boolean;
  webkitExitFullscreen?: () => Promise<void> | void;
}

interface WebkitElement extends HTMLElement {
  webkitRequestFullscreen?: () => Promise<void> | void;
}

type LockableOrientation = ScreenOrientation & {
  lock?: (orientation: string) => Promise<void>;
  unlock?: () => void;
};

const GUEST_WIDTH = 1280;
const GUEST_HEIGHT = 720;

/** Maps a client point to guest touchscreen pixels inside an object-fit: contain canvas. */
export function clientToGuestPoint(
  rect: { left: number; top: number; width: number; height: number },
  clientX: number,
  clientY: number,
): { x: number; y: number; inside: boolean } {
  const scale = Math.min(rect.width / GUEST_WIDTH, rect.height / GUEST_HEIGHT);
  const contentW = GUEST_WIDTH * scale;
  const contentH = GUEST_HEIGHT * scale;
  const left = rect.left + (rect.width - contentW) / 2;
  const top = rect.top + (rect.height - contentH) / 2;
  const x = ((clientX - left) / contentW) * GUEST_WIDTH;
  const y = ((clientY - top) / contentH) * GUEST_HEIGHT;
  const inside = x >= 0 && x <= GUEST_WIDTH && y >= 0 && y <= GUEST_HEIGHT;
  return {
    x: Math.min(GUEST_WIDTH, Math.max(0, x)),
    y: Math.min(GUEST_HEIGHT, Math.max(0, y)),
    inside,
  };
}

export const FULLSCREEN_CHANGE_EVENTS = ['fullscreenchange', 'webkitfullscreenchange'] as const;

export function currentFullscreenElement(): Element | null {
  if (typeof document === 'undefined') {
    return null;
  }
  const doc = document as WebkitDocument;
  return doc.fullscreenElement ?? doc.webkitFullscreenElement ?? null;
}

export function elementFullscreenAvailable(): boolean {
  if (typeof document === 'undefined') {
    return false;
  }
  const doc = document as WebkitDocument;
  return Boolean(doc.fullscreenEnabled || doc.webkitFullscreenEnabled);
}

/** Resolves true when the request was accepted (WebKit may finish asynchronously). */
export async function requestElementFullscreen(el: HTMLElement): Promise<boolean> {
  const target = el as WebkitElement;
  const doc = document as WebkitDocument;
  try {
    if (doc.fullscreenEnabled && typeof target.requestFullscreen === 'function') {
      await target.requestFullscreen({ navigationUI: 'hide' });
      return true;
    }
    if (doc.webkitFullscreenEnabled && typeof target.webkitRequestFullscreen === 'function') {
      await target.webkitRequestFullscreen();
      return true;
    }
  } catch {
    return false;
  }
  return false;
}

export async function exitElementFullscreen(): Promise<void> {
  const doc = document as WebkitDocument;
  try {
    if (doc.fullscreenElement && typeof doc.exitFullscreen === 'function') {
      await doc.exitFullscreen();
    } else if (doc.webkitFullscreenElement && typeof doc.webkitExitFullscreen === 'function') {
      await doc.webkitExitFullscreen();
    }
  } catch {
    // Already left fullscreen.
  }
}

export async function lockLandscape(): Promise<boolean> {
  const orientation = (typeof screen !== 'undefined' ? screen.orientation : undefined) as
    | LockableOrientation
    | undefined;
  if (!orientation || typeof orientation.lock !== 'function') {
    return false;
  }
  try {
    await orientation.lock('landscape');
    return true;
  } catch {
    // Only allowed in fullscreen on most phones; desktops always refuse.
    return false;
  }
}

export function unlockOrientation(): void {
  const orientation = (typeof screen !== 'undefined' ? screen.orientation : undefined) as
    | LockableOrientation
    | undefined;
  try {
    orientation?.unlock?.();
  } catch {
    // Nothing was locked.
  }
}

export function prefersTouchControls(): boolean {
  if (typeof window === 'undefined') {
    return false;
  }
  const coarse = typeof window.matchMedia === 'function' && window.matchMedia('(pointer: coarse)').matches;
  return coarse || (typeof navigator !== 'undefined' && navigator.maxTouchPoints > 0);
}

let savedViewportContent: string | null = null;

/** Blocks page zoom while playing so pinches and double taps reach the game. */
export function setPageZoomBlocked(blocked: boolean): void {
  const meta = document.querySelector<HTMLMetaElement>('meta[name="viewport"]');
  if (!meta) {
    return;
  }
  if (blocked) {
    if (savedViewportContent === null) {
      savedViewportContent = meta.content;
      meta.content = `${meta.content}, maximum-scale=1, user-scalable=no`;
    }
  } else if (savedViewportContent !== null) {
    meta.content = savedViewportContent;
    savedViewportContent = null;
  }
}

/** Holds a screen wake lock while wanted, re-acquiring it when the tab returns. */
export class ScreenWakeLock {
  #sentinel: WakeLockSentinel | null = null;
  #wanted = false;
  #pending = false;

  setActive(active: boolean): void {
    if (active === this.#wanted) {
      return;
    }
    this.#wanted = active;
    if (active) {
      document.addEventListener('visibilitychange', this.#onVisibility);
      void this.#acquire();
    } else {
      document.removeEventListener('visibilitychange', this.#onVisibility);
      void this.#release();
    }
  }

  get held(): boolean {
    return this.#sentinel !== null && !this.#sentinel.released;
  }

  #onVisibility = (): void => {
    if (this.#wanted && document.visibilityState === 'visible') {
      void this.#acquire();
    }
  };

  async #acquire(): Promise<void> {
    if (this.held || this.#pending || document.visibilityState !== 'visible') {
      return;
    }
    if (typeof navigator === 'undefined' || !('wakeLock' in navigator)) {
      return;
    }
    this.#pending = true;
    try {
      const sentinel = await navigator.wakeLock.request('screen');
      if (this.#wanted) {
        this.#sentinel = sentinel;
      } else {
        await sentinel.release();
      }
    } catch {
      // Refused, for example by a battery saver. The game still runs.
    } finally {
      this.#pending = false;
    }
  }

  async #release(): Promise<void> {
    const sentinel = this.#sentinel;
    this.#sentinel = null;
    if (sentinel && !sentinel.released) {
      try {
        await sentinel.release();
      } catch {
        // Already released by the browser.
      }
    }
  }
}
