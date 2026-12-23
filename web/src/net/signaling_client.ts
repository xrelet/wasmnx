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
  wake(): void;
  stop(): void;
}

type FetchFn = (input: string, init: RequestInit) => Promise<Response>;

export interface HttpSignalingOptions {
  endpoint?: string;
  fetchFn?: FetchFn;
  fastIntervalMs?: number;
  slowIntervalMs?: number;
  // A request cut off by a network change can hang for minutes; give up and send it again.
  timeoutMs?: number;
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
  #timeoutMs: number;
  #fast = true;
  #outbox: { to: string; kind: string; data: string }[] = [];
  #handlers: SignalingHandlers | null = null;
  #timer: ReturnType<typeof setTimeout> | null = null;
  #inFlight = false;
  #abort: AbortController | null = null;
  #ip = 0;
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
    this.#timeoutMs = options.timeoutMs ?? 8000;
  }

  start(handlers: SignalingHandlers): void {
    this.#handlers = handlers;
    this.#stopped = false;
    void this.#poll();
  }

  send(to: string, kind: string, data: string): void {
    // A newer description replaces one that could not be sent yet.
    if (kind !== 'ice') this.#outbox = this.#outbox.filter((m) => m.to !== to || m.kind !== kind);
    this.#outbox.push({ to, kind, data });
    this.#kick();
  }

  setFastPolling(fast: boolean): void {
    if (this.#fast === fast) return;
    this.#fast = fast;
    if (fast) this.#kick();
  }

  // The network changed or the page came back: drop a request that may be stuck and ask right away.
  wake(): void {
    if (this.#stopped) return;
    this.#failures = 0;
    this.#kick();
    this.#abort?.abort();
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
    const abort = new AbortController();
    this.#abort = abort;
    const timeout = setTimeout(() => abort.abort(), this.#timeoutMs);
    try {
      const res = await this.#fetch(this.#endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        // Asks for the same address again in case the server no longer knows this player.
        body: JSON.stringify({ room: this.#room, peer: this.#peerId, ip: this.#ip || undefined, out }),
        signal: abort.signal,
      });
      let body: SignalResponseBody = {};
      try {
        body = (await res.json()) as SignalResponseBody;
      } catch {
        body = {};
      }
      if (!res.ok) throw new SignalingError(res.status, body.error ?? 'signal-failed');
      this.#failures = 0;
      if (this.#stopped) return;
      const you = body.you;
      if (you) {
        const self = { id: you.id, ip: you.ip >>> 0 };
        this.#ip = self.ip;
        const peers = (body.peers ?? [])
          .filter((p) => p.id !== this.#peerId)
          .map((p) => ({ id: p.id, ip: p.ip >>> 0 }));
        this.#handlers?.onSnapshot({ self, peers });
      }
      for (const envelope of body.inbox ?? []) this.#handlers?.onMessage(envelope);
    } catch (err) {
      if (this.#stopped) return;
      this.#failures += 1;
      // Receivers ignore a description they have already seen, so sending twice is safe.
      this.#outbox.unshift(...out);
      const error =
        err instanceof SignalingError ? err : new SignalingError(0, 'network', String(err));
      this.#handlers?.onError(error);
      const fullAtJoin = error.status === 409 && this.#ip === 0;
      if (fullAtJoin || error.status === 400) {
        this.#stopped = true;
      }
    } finally {
      clearTimeout(timeout);
      this.#abort = null;
      this.#inFlight = false;
      this.#schedule();
    }
  }
}
