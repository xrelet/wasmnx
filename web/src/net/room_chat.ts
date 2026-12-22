import type { LdnPeer } from './transport.ts';

// Names, current game and text chat for one room, sent directly between the players.

export const CHAT_MAX_TEXT = 500;
const MAX_NAME = 32;
const MAX_GAME = 64;
const HISTORY_LIMIT = 200;
// A peer may send this many messages at once, refilled at one per second.
const BURST = 10;

export interface RoomProfile {
  name: string;
  game: string | null;
  // Title ID of the current game as 16 hex digits.
  titleId: string | null;
}

export interface RoomChatMessage {
  id: number;
  peerId: string | null;
  name: string;
  text: string;
  at: number;
}

export interface RoomChatSnapshot {
  profiles: ReadonlyMap<string, RoomProfile>;
  messages: readonly RoomChatMessage[];
}

interface Allowance {
  tokens: number;
  at: number;
}

// Control characters and direction overrides could disguise a name or garble the log.
function clean(value: unknown, limit: number): string {
  if (typeof value !== 'string') return '';
  return value
    .slice(0, limit * 4)
    .replace(/[\p{Cc}\p{Bidi_Control}]+/gu, ' ')
    .trim()
    .slice(0, limit);
}

function cleanProfile(value: { name?: unknown; game?: unknown; titleId?: unknown }): RoomProfile {
  const titleId = typeof value.titleId === 'string' ? value.titleId.toUpperCase() : '';
  return {
    name: clean(value.name, MAX_NAME),
    game: clean(value.game, MAX_GAME) || null,
    titleId: /^[0-9A-F]{16}$/.test(titleId) ? titleId : null,
  };
}

export class RoomChat {
  #send: (peerId: string, text: string) => boolean;
  #now: () => number;
  #self: RoomProfile = { name: '', game: null, titleId: null };
  #peers = new Set<string>();
  #profiles = new Map<string, RoomProfile>();
  #allowance = new Map<string, Allowance>();
  #messages: RoomChatMessage[] = [];
  #nextId = 1;
  #listeners = new Set<(snapshot: RoomChatSnapshot) => void>();

  constructor(send: (peerId: string, text: string) => boolean, now: () => number = Date.now) {
    this.#send = send;
    this.#now = now;
  }

  snapshot(): RoomChatSnapshot {
    return { profiles: new Map(this.#profiles), messages: this.#messages };
  }

  subscribe(listener: (snapshot: RoomChatSnapshot) => void): () => void {
    this.#listeners.add(listener);
    listener(this.snapshot());
    return () => this.#listeners.delete(listener);
  }

  setProfile(profile: RoomProfile): void {
    const next = cleanProfile(profile);
    const { name, game, titleId } = this.#self;
    if (next.name === name && next.game === game && next.titleId === titleId) return;
    this.#self = next;
    for (const id of this.#peers) this.#sendProfile(id);
  }

  say(raw: string): boolean {
    const text = clean(raw, CHAT_MAX_TEXT);
    if (!text) return false;
    const payload = JSON.stringify({ t: 'msg', text });
    for (const id of this.#peers) this.#send(id, payload);
    this.#append(null, this.#self.name, text);
    return true;
  }

  peerUp(peer: LdnPeer): void {
    this.#peers.add(peer.id);
    // The peer may have sent its profile before this side knew about it, so ask for it again.
    this.#sendProfile(peer.id, true);
  }

  peerDown(peerId: string): void {
    this.#peers.delete(peerId);
    this.#allowance.delete(peerId);
    if (this.#profiles.delete(peerId)) this.#emit();
  }

  receive(peerId: string, payload: string): void {
    if (!this.#peers.has(peerId) || payload.length > CHAT_MAX_TEXT * 8 || !this.#allow(peerId)) return;
    let message: { t?: unknown; name?: unknown; game?: unknown; titleId?: unknown; ask?: unknown; text?: unknown } | null;
    try {
      message = JSON.parse(payload) as typeof message;
    } catch {
      return;
    }
    if (message?.t === 'profile') {
      if (message.ask === true) this.#sendProfile(peerId);
      this.#profiles.set(peerId, cleanProfile(message));
      this.#emit();
    } else if (message?.t === 'msg') {
      const text = clean(message.text, CHAT_MAX_TEXT);
      if (text) this.#append(peerId, this.#profiles.get(peerId)?.name ?? '', text);
    }
  }

  #allow(peerId: string): boolean {
    const now = this.#now();
    const entry = this.#allowance.get(peerId) ?? { tokens: BURST, at: now };
    entry.tokens = Math.min(BURST, entry.tokens + (now - entry.at) / 1000);
    entry.at = now;
    this.#allowance.set(peerId, entry);
    if (entry.tokens < 1) return false;
    entry.tokens -= 1;
    return true;
  }

  #sendProfile(peerId: string, ask = false): void {
    this.#send(peerId, JSON.stringify({ t: 'profile', ...this.#self, ...(ask && { ask }) }));
  }

  #append(peerId: string | null, name: string, text: string): void {
    const message = { id: this.#nextId, peerId, name, text, at: this.#now() };
    this.#nextId += 1;
    this.#messages = [...this.#messages, message].slice(-HISTORY_LIMIT);
    this.#emit();
  }

  #emit(): void {
    if (this.#listeners.size === 0) return;
    const snapshot = this.snapshot();
    for (const listener of this.#listeners) listener(snapshot);
  }
}
