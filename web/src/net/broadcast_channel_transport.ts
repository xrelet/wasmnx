import type { LdnPeer, LdnTransport, LdnTransportHandlers } from './transport.ts';

// Same-profile transport: every tab in the room shares one BroadcastChannel. Peers announce
// themselves with hello messages and are dropped when their heartbeats stop.

interface ChannelLike {
  onmessage: ((event: { data: unknown }) => void) | null;
  postMessage(message: unknown): void;
  close(): void;
}

type ChannelFactory = (name: string) => ChannelLike;

type BcMessage =
  | { t: 'hello'; id: string; ip: number; reply: boolean }
  | { t: 'bye'; id: string }
  | { t: 'frame'; from: string; to: string; data: Uint8Array }
  | { t: 'text'; from: string; to: string; text: string };

export interface BroadcastChannelTransportOptions {
  channelFactory?: ChannelFactory;
  heartbeatMs?: number;
  peerTimeoutMs?: number;
  now?: () => number;
}

export class BroadcastChannelTransport implements LdnTransport {
  readonly kind = 'broadcast-channel' as const;
  #room: string;
  #self: LdnPeer;
  #factory: ChannelFactory;
  #heartbeatMs: number;
  #peerTimeoutMs: number;
  #now: () => number;
  #channel: ChannelLike | null = null;
  #handlers: LdnTransportHandlers | null = null;
  #peers = new Map<string, { ip: number; lastSeen: number }>();
  #timer: ReturnType<typeof setInterval> | null = null;

  constructor(room: string, self: LdnPeer, options: BroadcastChannelTransportOptions = {}) {
    this.#room = room;
    this.#self = self;
    this.#factory =
      options.channelFactory ?? ((name) => new BroadcastChannel(name) as unknown as ChannelLike);
    this.#heartbeatMs = options.heartbeatMs ?? 1000;
    this.#peerTimeoutMs = options.peerTimeoutMs ?? 5000;
    this.#now = options.now ?? (() => Date.now());
  }

  async start(handlers: LdnTransportHandlers): Promise<void> {
    this.#handlers = handlers;
    this.#channel = this.#factory(`wasmnx-ldn:${this.#room}`);
    this.#channel.onmessage = (event) => this.#onMessage(event.data as BcMessage);
    this.#post({ t: 'hello', id: this.#self.id, ip: this.#self.ip, reply: false });
    this.#timer = setInterval(() => this.tick(), this.#heartbeatMs);
    handlers.onStatus?.({ state: 'ready' });
  }

  // Heartbeat and expiry; runs on the interval, exposed for tests.
  tick(): void {
    if (!this.#channel) return;
    this.#post({ t: 'hello', id: this.#self.id, ip: this.#self.ip, reply: true });
    const cutoff = this.#now() - this.#peerTimeoutMs;
    for (const [id, peer] of this.#peers) {
      if (peer.lastSeen < cutoff) {
        this.#peers.delete(id);
        this.#handlers?.onPeerDown(id);
      }
    }
  }

  send(peerId: string, frame: Uint8Array, _reliable: boolean): boolean {
    if (!this.#channel || !this.#peers.has(peerId)) return false;
    this.#post({ t: 'frame', from: this.#self.id, to: peerId, data: frame.slice() });
    return true;
  }

  sendText(peerId: string, text: string): boolean {
    if (!this.#channel || !this.#peers.has(peerId)) return false;
    this.#post({ t: 'text', from: this.#self.id, to: peerId, text });
    return true;
  }

  close(): void {
    if (!this.#channel) return;
    this.#post({ t: 'bye', id: this.#self.id });
    if (this.#timer !== null) clearInterval(this.#timer);
    this.#timer = null;
    this.#channel.onmessage = null;
    this.#channel.close();
    this.#channel = null;
    for (const id of this.#peers.keys()) this.#handlers?.onPeerDown(id);
    this.#peers.clear();
    this.#handlers?.onStatus?.({ state: 'closed' });
  }

  #post(message: BcMessage): void {
    this.#channel?.postMessage(message);
  }

  #onMessage(message: BcMessage): void {
    if (!message || typeof message !== 'object') return;
    switch (message.t) {
      case 'hello': {
        if (message.id === this.#self.id) return;
        const known = this.#peers.get(message.id);
        this.#peers.set(message.id, { ip: message.ip >>> 0, lastSeen: this.#now() });
        if (!known) {
          this.#handlers?.onPeerUp({ id: message.id, ip: message.ip >>> 0 });
          if (!message.reply) {
            this.#post({ t: 'hello', id: this.#self.id, ip: this.#self.ip, reply: true });
          }
        }
        return;
      }
      case 'bye':
        if (this.#peers.delete(message.id)) this.#handlers?.onPeerDown(message.id);
        return;
      case 'frame': {
        if (message.to !== this.#self.id) return;
        const peer = this.#peers.get(message.from);
        if (!peer) return;
        peer.lastSeen = this.#now();
        this.#handlers?.onFrame(message.from, message.data);
        return;
      }
      case 'text':
        if (message.to === this.#self.id && this.#peers.has(message.from)) {
          this.#handlers?.onText?.(message.from, message.text);
        }
        return;
      default:
        return;
    }
  }
}
