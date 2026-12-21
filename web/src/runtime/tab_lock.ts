export type TabLockState = 'acquiring' | 'active' | 'conflict' | 'taken-over';

interface TabLockMessage {
  type: 'ping' | 'pong' | 'request-takeover' | 'released';
  senderId: string;
}

const LOCK_NAME = 'wasmnx-emulator-instance-v1';
const CHANNEL_NAME = 'wasmnx-emulator-instance-v1';
const DEFAULT_RECHECK_INTERVAL_MS = 1200;

type TabLockListener = (state: TabLockState) => void;

export class TabInstanceLock {
  #tabId: string;
  #state: TabLockState = 'acquiring';
  #channel: BroadcastChannel | null = null;
  #releaseLockResolve: (() => void) | null = null;
  #onYieldControl: (() => void) | null = null;
  #listeners = new Set<TabLockListener>();
  #disposed = false;
  #retryTimer = 0;
  #recheckTimer = 0;
  #recheckDelayTimer = 0;
  #recheckIntervalMs: number;
  #takeoverPending = false;
  #acquireInFlight: Promise<boolean> | null = null;

  constructor(onYieldControl?: () => void, recheckIntervalMs = DEFAULT_RECHECK_INTERVAL_MS) {
    this.#tabId = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
    this.#onYieldControl = onYieldControl ?? null;
    this.#recheckIntervalMs = Math.max(50, recheckIntervalMs);
  }

  getState(): TabLockState {
    return this.#state;
  }

  subscribe(listener: TabLockListener): () => void {
    this.#listeners.add(listener);
    return () => {
      this.#listeners.delete(listener);
    };
  }

  start(): void {
    if (this.#disposed) return;
    if (typeof BroadcastChannel !== 'undefined') {
      try {
        this.#channel = new BroadcastChannel(CHANNEL_NAME);
        this.#channel.onmessage = (event: MessageEvent<TabLockMessage>) => {
          this.#handleMessage(event.data);
        };
      } catch {
        this.#channel = null;
      }
    }
    if (typeof window !== 'undefined') {
      window.addEventListener('beforeunload', this.#handleBeforeUnload);
      window.addEventListener('focus', this.#handleFocusOrVisible);
    }
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this.#handleFocusOrVisible);
    }
    void this.tryAcquire();
  }

  async tryAcquire(): Promise<boolean> {
    if (this.#disposed) return false;
    if (this.#state === 'active' && this.#releaseLockResolve) {
      return true;
    }
    if (this.#acquireInFlight) {
      return this.#acquireInFlight;
    }

    const attempt = this.#runAcquire().finally(() => {
      if (this.#acquireInFlight === attempt) {
        this.#acquireInFlight = null;
      }
    });
    this.#acquireInFlight = attempt;
    return attempt;
  }

  async #runAcquire(): Promise<boolean> {
    if (this.#disposed) return false;
    const locks = typeof navigator !== 'undefined' ? navigator.locks : undefined;
    if (locks && typeof locks.request === 'function') {
      return new Promise<boolean>((resolve) => {
        void locks
          .request(LOCK_NAME, { ifAvailable: true }, (lock) => {
            if (!lock) {
              if (this.#state !== 'taken-over') {
                this.#setState('conflict');
              }
              this.#ensureRecheckTimer();
              resolve(false);
              return;
            }
            if (this.#disposed) {
              resolve(false);
              return;
            }
            this.#stopRecheckTimer();
            this.#takeoverPending = false;
            this.#setState('active');
            resolve(true);
            return new Promise<void>((releaseResolve) => {
              this.#releaseLockResolve = releaseResolve;
            });
          })
          .catch(() => {
            this.#stopRecheckTimer();
            this.#takeoverPending = false;
            this.#setState('active');
            resolve(true);
          });
      });
    }

    // Fallback when navigator.locks is unavailable: probe via BroadcastChannel ping/pong.
    if (!this.#channel) {
      this.#stopRecheckTimer();
      this.#setState('active');
      return true;
    }
    return new Promise<boolean>((resolve) => {
      let conflictDetected = false;
      const origHandler = this.#channel!.onmessage;
      const onPong = (event: MessageEvent<TabLockMessage>) => {
        if (event.data?.senderId !== this.#tabId && event.data?.type === 'pong') {
          conflictDetected = true;
        }
        origHandler?.call(this.#channel!, event);
      };
      this.#channel!.onmessage = onPong;
      this.#post({ type: 'ping', senderId: this.#tabId });
      window.setTimeout(() => {
        if (this.#channel) {
          this.#channel.onmessage = origHandler;
        }
        if (this.#disposed) {
          resolve(false);
          return;
        }
        if (conflictDetected) {
          if (this.#state !== 'taken-over') {
            this.#setState('conflict');
          }
          this.#ensureRecheckTimer();
          resolve(false);
        } else {
          this.#stopRecheckTimer();
          this.#takeoverPending = false;
          this.#setState('active');
          resolve(true);
        }
      }, 150);
    });
  }

  requestTakeover(): void {
    if (this.#disposed) return;
    this.#takeoverPending = true;
    this.#post({ type: 'request-takeover', senderId: this.#tabId });
    if (this.#retryTimer) {
      window.clearTimeout(this.#retryTimer);
    }
    this.#retryTimer = window.setTimeout(() => {
      this.#retryTimer = 0;
      this.#takeoverPending = false;
      void this.tryAcquire();
    }, 180);
  }

  dispose(): void {
    if (this.#disposed) return;
    this.#disposed = true;
    if (this.#retryTimer) {
      window.clearTimeout(this.#retryTimer);
      this.#retryTimer = 0;
    }
    this.#stopRecheckTimer();
    if (typeof window !== 'undefined') {
      window.removeEventListener('beforeunload', this.#handleBeforeUnload);
      window.removeEventListener('focus', this.#handleFocusOrVisible);
    }
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.#handleFocusOrVisible);
    }
    this.#releaseLock(false);
    if (this.#channel) {
      this.#channel.close();
      this.#channel = null;
    }
    this.#listeners.clear();
  }

  #ensureRecheckTimer(initialDelayMs = 0): void {
    if (this.#disposed || this.#recheckTimer !== 0 || this.#recheckDelayTimer !== 0) return;
    if (typeof window === 'undefined' || typeof window.setInterval !== 'function') return;
    const startInterval = () => {
      this.#recheckDelayTimer = 0;
      if (this.#disposed || this.#recheckTimer !== 0 || this.#state === 'active') return;
      this.#recheckTimer = window.setInterval(() => {
        if (this.#disposed) {
          this.#stopRecheckTimer();
          return;
        }
        if (this.#state === 'conflict' || this.#state === 'taken-over') {
          void this.tryAcquire();
        } else if (this.#state === 'active') {
          this.#stopRecheckTimer();
        }
      }, this.#recheckIntervalMs);
    };
    if (initialDelayMs > 0 && typeof window.setTimeout === 'function') {
      this.#recheckDelayTimer = window.setTimeout(startInterval, initialDelayMs);
    } else {
      startInterval();
    }
  }

  #stopRecheckTimer(): void {
    if (this.#recheckDelayTimer !== 0) {
      window.clearTimeout(this.#recheckDelayTimer);
      this.#recheckDelayTimer = 0;
    }
    if (this.#recheckTimer !== 0) {
      window.clearInterval(this.#recheckTimer);
      this.#recheckTimer = 0;
    }
  }

  #handleFocusOrVisible = (): void => {
    if (this.#disposed) return;
    if (typeof document !== 'undefined' && document.hidden) return;
    if (this.#state === 'conflict' || this.#state === 'taken-over') {
      void this.tryAcquire();
    }
  };

  #handleBeforeUnload = (): void => {
    this.#releaseLock(false);
  };

  #handleMessage(msg: TabLockMessage | undefined): void {
    if (!msg || msg.senderId === this.#tabId || this.#disposed) return;
    if (msg.type === 'ping') {
      if (this.#state === 'active') {
        this.#post({ type: 'pong', senderId: this.#tabId });
      }
    } else if (msg.type === 'request-takeover') {
      if (this.#state === 'active') {
        try {
          this.#onYieldControl?.();
        } catch {
          // Ignore errors during guest teardown on takeover.
        }
        this.#releaseLock(true);
      }
    } else if (msg.type === 'released') {
      if (this.#takeoverPending || this.#state === 'conflict' || this.#state === 'taken-over') {
        if (this.#retryTimer) {
          window.clearTimeout(this.#retryTimer);
        }
        this.#takeoverPending = false;
        // Yield briefly so the departing tab's navigator.locks release promise settles first.
        this.#retryTimer = window.setTimeout(() => {
          this.#retryTimer = 0;
          void this.tryAcquire();
        }, 20);
      }
    }
  }

  #releaseLock(takenOver: boolean): void {
    const wasActive = this.#state === 'active' || this.#releaseLockResolve !== null;
    const rel = this.#releaseLockResolve;
    this.#releaseLockResolve = null;
    if (rel) {
      rel();
    }
    if (takenOver) {
      this.#setState('taken-over');
      this.#ensureRecheckTimer(Math.max(300, this.#recheckIntervalMs));
    }
    if (wasActive) {
      this.#post({ type: 'released', senderId: this.#tabId });
    }
  }

  #post(msg: TabLockMessage): void {
    try {
      this.#channel?.postMessage(msg);
    } catch {
      // Ignore closed channel errors.
    }
  }

  #setState(next: TabLockState): void {
    if (this.#state === next) return;
    this.#state = next;
    for (const listener of this.#listeners) {
      listener(next);
    }
  }
}
