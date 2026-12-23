import { BroadcastChannelTransport } from './broadcast_channel_transport.ts';
import { LdnBridge, type LdnBridgeSnapshot, type LdnEmuSource } from './ldn_bridge.ts';
import { pickVirtualIp } from './ldn_frame.ts';
import { HttpSignalingClient, SignalingError } from './signaling_client.ts';
import type { RoomChat } from './room_chat.ts';
import { randomPeerId, type LdnTransport } from './transport.ts';
import { DEFAULT_ICE_SERVERS, WebRtcTransport } from './webrtc_transport.ts';

export type LdnTransportKind = 'webrtc' | 'broadcast-channel';

export interface LdnSessionOptions {
  room: string;
  kind: LdnTransportKind;
  source: LdnEmuSource;
  // Address of the room server; null or missing uses the one built into this site.
  server?: string | null;
}

async function fetchIceServers(endpoint: string): Promise<RTCIceServer[] | null> {
  try {
    const res = await fetch(endpoint, {
      headers: { Accept: 'application/json' },
      signal: AbortSignal.timeout(4000),
    });
    if (!res.ok) return null;
    const body = (await res.json()) as { iceServers?: RTCIceServer[] };
    return Array.isArray(body.iceServers) && body.iceServers.length > 0 ? body.iceServers : null;
  } catch {
    return null;
  }
}

// Half the lifetime of the relay credentials in the list (TURN_TTL_SECONDS in ldn_signal_core.mjs).
const ICE_SERVERS_MAX_AGE_MS = 6 * 3600 * 1000;

function iceServerSource(endpoint: string): () => Promise<RTCIceServer[]> {
  let servers: RTCIceServer[] | null = null;
  let fetchedAt = 0;
  let pending: ReturnType<typeof fetchIceServers> | null = null;
  return async () => {
    if (servers && Date.now() - fetchedAt < ICE_SERVERS_MAX_AGE_MS) return servers;
    // Several players can connect at once, one request is enough for all of them.
    pending ??= fetchIceServers(endpoint).finally(() => {
      pending = null;
    });
    const fresh = await pending;
    if (fresh) {
      servers = fresh;
      fetchedAt = Date.now();
    }
    return servers ?? DEFAULT_ICE_SERVERS;
  };
}

// Calls back when the device may have changed networks or the page was asleep.
function watchNetwork(recover: (networkChanged: boolean) => void): () => void {
  const connection = (navigator as Navigator & { connection?: EventTarget }).connection;
  const changed = () => recover(true);
  const shown = () => {
    if (document.visibilityState === 'visible') recover(false);
  };
  window.addEventListener('online', changed);
  connection?.addEventListener?.('change', changed);
  document.addEventListener('visibilitychange', shown);
  return () => {
    window.removeEventListener('online', changed);
    connection?.removeEventListener?.('change', changed);
    document.removeEventListener('visibilitychange', shown);
  };
}

export function describeLdnError(err: unknown): string {
  if (err instanceof SignalingError) {
    switch (err.code) {
      case 'rooms-unavailable':
        return 'Online rooms are not set up on this server.';
      case 'room-full':
        return 'That room already has 8 players.';
      case 'origin':
        return 'That room server does not accept players from this site.';
      case 'bad-request':
        return 'That room code is not valid.';
      default:
        return 'Could not reach the room server.';
    }
  }
  return err instanceof Error ? err.message : String(err);
}

// One joined room: transport plus the bridge into the running title.
export class LdnSession {
  readonly room: string;
  readonly kind: LdnTransportKind;
  readonly server: string | null;
  #bridge: LdnBridge;
  #unwatch: () => void;

  constructor(room: string, kind: LdnTransportKind, server: string | null, bridge: LdnBridge) {
    this.room = room;
    this.kind = kind;
    this.server = server;
    this.#bridge = bridge;
    this.#unwatch = watchNetwork((networkChanged) => bridge.recover(networkChanged));
  }

  static async join(options: LdnSessionOptions): Promise<LdnSession> {
    const peerId = randomPeerId();
    const server = options.server ?? null;
    let transport: LdnTransport;
    let self = { id: peerId, ip: 0 };
    if (options.kind === 'broadcast-channel') {
      self = { id: peerId, ip: pickVirtualIp(peerId, new Set()) };
      transport = new BroadcastChannelTransport(options.room, self);
    } else {
      const iceServers = iceServerSource(`${server ?? ''}/ldn/ice`);
      const signaling = new HttpSignalingClient(options.room, peerId, {
        endpoint: `${server ?? ''}/ldn/signal`,
      });
      transport = new WebRtcTransport(signaling, peerId, { iceServers });
    }
    const bridge = new LdnBridge(options.source, transport, self);
    try {
      await bridge.start();
    } catch (err) {
      bridge.stop();
      throw err;
    }
    return new LdnSession(options.room, options.kind, server, bridge);
  }

  get chat(): RoomChat {
    return this.#bridge.chat;
  }

  snapshot(): LdnBridgeSnapshot {
    return this.#bridge.snapshot();
  }

  subscribe(listener: (snapshot: LdnBridgeSnapshot) => void): () => void {
    return this.#bridge.subscribe(listener);
  }

  leave(): void {
    this.#unwatch();
    this.#bridge.stop();
  }
}
