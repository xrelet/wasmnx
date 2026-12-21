export type TabLockState = 'acquiring' | 'active' | 'conflict' | 'taken-over';

interface TabLockMessage {
  type: 'ping' | 'pong' | 'request-takeover' | 'released';
  senderId: string;
}

const LOCK_NAME = 'wasmnx-emulator-instance-v1';
const CHANNEL_NAME = 'wasmnx-emulator-instance-v1';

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

  constructor(onYieldControl?: () => void) {
    this.#tabId = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
    this.#onYieldControl = onYieldControl ?? null;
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
    }
    void this.tryAcquire();
  }

  async tryAcquire(): Promise<boolean> {
    if (this.#disposed) return false;
    if (this.#state === 'active' && this.#releaseLockResolve) {
      return true;
    }

    const locks = typeof navigator !== 'undefined' ? navigator.locks : undefined;
    if (locks && typeof locks.request === 'function') {
      return new Promise<boolean>((resolve) => {
        void locks
          .request(LOCK_NAME, { ifAvailable: true }, (lock) => {
            if (!lock) {
              if (this.#state !== 'taken-over') {
                this.#setState('conflict');
              }
              resolve(false);
              return;
            }
            if (this.#disposed) {
              resolve(false);
              return;
            }
            this.#setState('active');
            resolve(true);
            return new Promise<void>((releaseResolve) => {
              this.#releaseLockResolve = releaseResolve;
            });
          })
          .catch(() => {
            this.#setState('active');
            resolve(true);
          });
      });
    }

    // Fallback when navigator.locks is unavailable: probe via BroadcastChannel ping/pong.
    if (!this.#channel) {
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
          resolve(false);
        } else {
          this.#setState('active');
          resolve(true);
        }
      }, 150);
    });
  }

  requestTakeover(): void {
    if (this.#disposed) return;
    this.#post({ type: 'request-takeover', senderId: this.#tabId });
    if (this.#retryTimer) {
      window.clearTimeout(this.#retryTimer);
    }
    this.#retryTimer = window.setTimeout(() => {
      this.#retryTimer = 0;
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
    if (typeof window !== 'undefined') {
      window.removeEventListener('beforeunload', this.#handleBeforeUnload);
    }
    this.#releaseLock(false);
    if (this.#channel) {
      this.#channel.close();
      this.#channel = null;
    }
    this.#listeners.clear();
  }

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
      if (this.#state === 'conflict') {
        void this.tryAcquire();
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
