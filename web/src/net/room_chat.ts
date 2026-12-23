import {
  cleanImageKey,
  imageKey,
  MAX_PART_PAYLOAD,
  PeerImages,
  redrawImage,
  type RoomImageKind,
} from './room_images.ts';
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
  // Base64 JPEG pictures. A peer's arrive some time after the rest.
  avatar: string | null;
  icon: string | null;
}

interface PeerState {
  images: PeerImages;
  keys: Record<RoomImageKind, string | null>;
}

const EMPTY_PROFILE: RoomProfile = { name: '', game: null, titleId: null, avatar: null, icon: null };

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

function cleanProfile(value: { name?: unknown; game?: unknown; titleId?: unknown }): Omit<RoomProfile, RoomImageKind> {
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
  #redraw: (image: string) => Promise<string | null>;
  #self = EMPTY_PROFILE;
  #selfKeys: PeerState['keys'] = { avatar: null, icon: null };
  #peers = new Map<string, PeerState>();
  #profiles: ReadonlyMap<string, RoomProfile> = new Map();
  #allowance = new Map<string, Allowance>();
  #messages: RoomChatMessage[] = [];
  #nextId = 1;
  #listeners = new Set<(snapshot: RoomChatSnapshot) => void>();

  /** Icons of titles that this browser knows itself are not asked for. */
  knowsTitle: (titleId: string) => boolean = () => false;

  constructor(
    send: (peerId: string, text: string) => boolean,
    now: () => number = Date.now,
    redraw: (image: string) => Promise<string | null> = redrawImage,
  ) {
    this.#send = send;
    this.#now = now;
    this.#redraw = redraw;
  }

  snapshot(): RoomChatSnapshot {
    return { profiles: this.#profiles, messages: this.#messages };
  }

  subscribe(listener: (snapshot: RoomChatSnapshot) => void): () => void {
    this.#listeners.add(listener);
    listener(this.snapshot());
    return () => this.#listeners.delete(listener);
  }

  setProfile(profile: RoomProfile): void {
    const next = { ...cleanProfile(profile), avatar: profile.avatar, icon: profile.icon };
    const fields = Object.keys(next) as (keyof RoomProfile)[];
    if (fields.every((field) => next[field] === this.#self[field])) return;
    this.#self = next;
    this.#selfKeys = { avatar: imageKey(next.avatar), icon: imageKey(next.icon) };
    for (const id of this.#peers.keys()) this.#sendProfile(id);
  }

  say(raw: string): boolean {
    const text = clean(raw, CHAT_MAX_TEXT);
    if (!text) return false;
    const payload = JSON.stringify({ t: 'msg', text });
    for (const id of this.#peers.keys()) this.#send(id, payload);
    this.#append(null, this.#self.name, text);
    return true;
  }

  peerUp(peer: LdnPeer): void {
    this.#peers.set(peer.id, { images: new PeerImages(), keys: { avatar: null, icon: null } });
    // The peer may have sent its profile before this side knew about it, so ask for it again.
    this.#sendProfile(peer.id, true);
  }

  peerDown(peerId: string): void {
    this.#peers.delete(peerId);
    this.#allowance.delete(peerId);
    if (this.#profiles.has(peerId)) this.#setProfileOf(peerId, null);
  }

  receive(peerId: string, payload: string): void {
    const peer = this.#peers.get(peerId);
    if (!peer || payload.length > MAX_PART_PAYLOAD) return;
    // Parts only count when they were asked for, so they need no allowance.
    const isPart = payload.startsWith('{"t":"part"');
    if (!isPart && (payload.length > CHAT_MAX_TEXT * 8 || !this.#allow(peerId))) return;
    let message: Record<string, unknown> | null;
    try {
      message = JSON.parse(payload) as typeof message;
    } catch {
      return;
    }
    switch (message?.t) {
      case 'profile':
        if (message.ask === true) this.#sendProfile(peerId);
        this.#receiveProfile(peerId, peer, message);
        return;
      case 'msg': {
        const text = clean(message.text, CHAT_MAX_TEXT);
        if (text) this.#append(peerId, this.#profiles.get(peerId)?.name ?? '', text);
        return;
      }
      case 'get':
        this.#sendImage(peerId, peer, message.kind, message.key);
        return;
      case 'part':
        void this.#receivePart(peerId, peer, message);
        return;
      default:
        return;
    }
  }

  #receiveProfile(peerId: string, peer: PeerState, message: Record<string, unknown>): void {
    const next: RoomProfile = { ...cleanProfile(message), avatar: null, icon: null };
    const previous = this.#profiles.get(peerId);
    const requests: string[] = [];
    for (const kind of ['avatar', 'icon'] as const) {
      const known = kind === 'icon' && (!next.titleId || this.knowsTitle(next.titleId));
      const key = known ? null : cleanImageKey(message[kind]);
      if (key === peer.keys[kind]) {
        next[kind] = previous?.[kind] ?? null;
        continue;
      }
      peer.keys[kind] = key;
      if (key) requests.push(peer.images.request(kind, key));
      else peer.images.cancel(kind);
    }
    this.#setProfileOf(peerId, next);
    for (const request of requests) this.#send(peerId, request);
  }

  #sendImage(peerId: string, peer: PeerState, kind: unknown, key: unknown): void {
    if (kind !== 'avatar' && kind !== 'icon') return;
    const image = this.#self[kind];
    if (!image || this.#selfKeys[kind] !== key) return;
    for (const part of peer.images.parts(kind, key as string, image)) this.#send(peerId, part);
  }

  async #receivePart(peerId: string, peer: PeerState, message: Record<string, unknown>): Promise<void> {
    const done = peer.images.receive(message);
    if (!done) return;
    const image = await this.#redraw(done.image);
    const profile = this.#profiles.get(peerId);
    if (!image || !profile || this.#peers.get(peerId) !== peer || peer.keys[done.kind] !== done.key) return;
    this.#setProfileOf(peerId, { ...profile, [done.kind]: image });
  }

  #setProfileOf(peerId: string, profile: RoomProfile | null): void {
    const next = new Map(this.#profiles);
    if (profile) next.set(peerId, profile);
    else next.delete(peerId);
    this.#profiles = next;
    this.#emit();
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
    this.#send(peerId, JSON.stringify({ t: 'profile', ...this.#self, ...this.#selfKeys, ...(ask && { ask }) }));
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
