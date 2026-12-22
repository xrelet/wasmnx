import type { LdnPeer } from './transport.ts';

// HTTP polling client for /ldn/signal (dev middleware or the Pages Function). Each poll
// refreshes this peer's presence, posts queued messages and collects the inbox, so a pair of
// peers needs one offer and one answer to connect.

export interface SignalEnvelope {
  from: string;
  kind: string;
  data: string;
}

export interface SignalSnapshot {
  self: LdnPeer;
  peers: LdnPeer[];
}

export interface SignalingHandlers {
  onSnapshot(snapshot: SignalSnapshot): void;
  onMessage(envelope: SignalEnvelope): void;
  onError(error: SignalingError): void;
}

export class SignalingError extends Error {
  readonly status: number;
  readonly code: string;
  constructor(status: number, code: string, message?: string) {
    super(message ?? code);
    this.status = status;
    this.code = code;
  }
}

export interface SignalingClientLike {
  start(handlers: SignalingHandlers): void;
  send(to: string, kind: string, data: string): void;
  setFastPolling(fast: boolean): void;
  stop(): void;
}

type FetchFn = (input: string, init: RequestInit) => Promise<Response>;

export interface HttpSignalingOptions {
  endpoint?: string;
  fetchFn?: FetchFn;
  fastIntervalMs?: number;
  slowIntervalMs?: number;
}

interface SignalResponseBody {
  you?: { id: string; ip: number };
  peers?: { id: string; ip: number }[];
  inbox?: SignalEnvelope[];
  error?: string;
}

export class HttpSignalingClient implements SignalingClientLike {
  #room: string;
  #peerId: string;
  #endpoint: string;
  #fetch: FetchFn;
  #fastMs: number;
  #slowMs: number;
  #fast = true;
  #outbox: { to: string; kind: string; data: string }[] = [];
  #handlers: SignalingHandlers | null = null;
  #timer: ReturnType<typeof setTimeout> | null = null;
  #inFlight = false;
  #pollAgain = false;
  #stopped = false;
  #failures = 0;

  constructor(room: string, peerId: string, options: HttpSignalingOptions = {}) {
    this.#room = room;
    this.#peerId = peerId;
    this.#endpoint = options.endpoint ?? '/ldn/signal';
    this.#fetch = options.fetchFn ?? ((input, init) => fetch(input, init));
    this.#fastMs = options.fastIntervalMs ?? 1000;
    this.#slowMs = options.slowIntervalMs ?? 3000;
  }

  start(handlers: SignalingHandlers): void {
    this.#handlers = handlers;
    this.#stopped = false;
    void this.#poll();
  }

  send(to: string, kind: string, data: string): void {
    this.#outbox.push({ to, kind, data });
    this.#kick();
  }

  setFastPolling(fast: boolean): void {
    if (this.#fast === fast) return;
    this.#fast = fast;
    if (fast) this.#kick();
  }

  stop(): void {
    if (this.#stopped) return;
    this.#stopped = true;
    if (this.#timer !== null) clearTimeout(this.#timer);
    this.#timer = null;
    void this.#fetch(this.#endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ room: this.#room, peer: this.#peerId, leave: true }),
      keepalive: true,
    }).catch(() => undefined);
  }

  #kick(): void {
    if (this.#stopped) return;
    if (this.#inFlight) {
      this.#pollAgain = true;
      return;
    }
    if (this.#timer !== null) clearTimeout(this.#timer);
    this.#timer = setTimeout(() => void this.#poll(), 0);
  }

  #schedule(): void {
    if (this.#stopped) return;
    const base = this.#fast ? this.#fastMs : this.#slowMs;
    const delay = this.#pollAgain ? 0 : Math.min(15000, base * 2 ** Math.min(this.#failures, 3));
    this.#pollAgain = false;
    this.#timer = setTimeout(() => void this.#poll(), delay);
  }

  async #poll(): Promise<void> {
    if (this.#stopped || this.#inFlight) return;
    this.#timer = null;
    this.#inFlight = true;
    const out = this.#outbox.splice(0, 16);
    try {
      const res = await this.#fetch(this.#endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ room: this.#room, peer: this.#peerId, out }),
      });
      let body: SignalResponseBody = {};
      try {
        body = (await res.json()) as SignalResponseBody;
      } catch {
        body = {};
      }
      if (!res.ok) {
        this.#outbox.unshift(...out);
        throw new SignalingError(res.status, body.error ?? 'signal-failed');
      }
      this.#failures = 0;
      if (this.#stopped) return;
      const you = body.you;
      if (you) {
        const self = { id: you.id, ip: you.ip >>> 0 };
        const peers = (body.peers ?? [])
          .filter((p) => p.id !== this.#peerId)
          .map((p) => ({ id: p.id, ip: p.ip >>> 0 }));
        this.#handlers?.onSnapshot({ self, peers });
      }
      for (const envelope of body.inbox ?? []) this.#handlers?.onMessage(envelope);
    } catch (err) {
      this.#failures += 1;
      const error =
        err instanceof SignalingError ? err : new SignalingError(0, 'network', String(err));
      this.#handlers?.onError(error);
      if (error.status === 409 || error.status === 400) {
        this.#stopped = true;
      }
    } finally {
      this.#inFlight = false;
      this.#schedule();
    }
  }
}
