import {
  BROADCAST_IP,
  LDN_NETMASK,
  isBroadcastFrame,
  isReliableFrameType,
  readFrameHeader,
} from './ldn_frame.ts';
import { RoomChat } from './room_chat.ts';
import type { LdnPeer, LdnTransport, LdnTransportStatus, LdnWaitingPeer } from './transport.ts';

// Exports of an emulator instance (src/emulator/wasm_entry.cpp) that move LDN frames.
export interface LdnNetExports {
  wasmMemory: { buffer: ArrayBufferLike };
  _wasmnx_emu_net_configure(localIp: number, netmask: number, online: number): void;
  _wasmnx_emu_net_pop_outbound(): number;
  _wasmnx_emu_net_out_ptr(): bigint | number;
  _wasmnx_emu_net_in_ptr(): bigint | number;
  _wasmnx_emu_net_push_inbound(size: number): void;
  _wasmnx_emu_net_peer_lost(ip: number): void;
  _wasmnx_emu_net_ldn_state?(): number;
}

export interface LdnEmuSource {
  // The running application's exports, or null between titles.
  getLdnNetExports(): LdnNetExports | null;
}

export interface LdnBridgeStats {
  framesOut: number;
  framesIn: number;
  bytesOut: number;
  bytesIn: number;
  dropped: number;
}

export interface LdnBridgeSnapshot {
  self: LdnPeer;
  peers: LdnPeer[];
  // Room members whose connection is being set up or repaired.
  waiting: LdnWaitingPeer[];
  attached: boolean;
  ldnState: number;
  transport: LdnTransportStatus;
  stats: LdnBridgeStats;
}

export interface LdnBridgeOptions {
  pumpIntervalMs?: number;
  maxFramesPerPump?: number;
}

export const LDN_STATE_NAMES = [
  'None',
  'Initialized',
  'AccessPointOpened',
  'AccessPointCreated',
  'StationOpened',
  'StationConnected',
  'Error',
] as const;

// Pumps frames between one emulator instance and a room transport. Outbound frames are routed
// by destination IP (broadcast goes to every peer); inbound frames are copied into the
// instance's input buffer as they arrive.
export class LdnBridge {
  #source: LdnEmuSource;
  #transport: LdnTransport;
  #self: LdnPeer;
  #pumpIntervalMs: number;
  #maxFramesPerPump: number;
  #peers = new Map<string, LdnPeer>();
  #peerByIp = new Map<number, string>();
  #waiting: LdnWaitingPeer[] = [];
  #attached: LdnNetExports | null = null;
  #timer: ReturnType<typeof setInterval> | null = null;
  #listeners = new Set<(snapshot: LdnBridgeSnapshot) => void>();
  #transportStatus: LdnTransportStatus = { state: 'connecting' };
  #stats: LdnBridgeStats = { framesOut: 0, framesIn: 0, bytesOut: 0, bytesIn: 0, dropped: 0 };
  #lastLdnState = 0;
  #stopped = false;
  readonly chat: RoomChat;

  constructor(source: LdnEmuSource, transport: LdnTransport, self: LdnPeer, options: LdnBridgeOptions = {}) {
    this.#source = source;
    this.#transport = transport;
    this.#self = self;
    this.chat = new RoomChat((peerId, text) => transport.sendText(peerId, text));
    this.#pumpIntervalMs = options.pumpIntervalMs ?? 4;
    this.#maxFramesPerPump = options.maxFramesPerPump ?? 512;
  }

  get self(): LdnPeer {
    return this.#self;
  }

  async start(): Promise<void> {
    await this.#transport.start({
      onPeerUp: (peer) => {
        this.#peers.set(peer.id, peer);
        if (peer.ip) this.#peerByIp.set(peer.ip, peer.id);
        this.chat.peerUp(peer);
        this.#emit();
      },
      onPeerDown: (peerId) => {
        const peer = this.#peers.get(peerId);
        this.#peers.delete(peerId);
        if (peer && this.#peerByIp.get(peer.ip) === peerId) this.#peerByIp.delete(peer.ip);
        if (peer && peer.ip) this.#attached?._wasmnx_emu_net_peer_lost(peer.ip);
        this.chat.peerDown(peerId);
        this.#emit();
      },
      onFrame: (peerId, frame) => this.#deliver(peerId, frame),
      onText: (peerId, text) => this.chat.receive(peerId, text),
      onWaiting: (peers) => {
        this.#waiting = peers;
        this.#emit();
      },
      onStatus: (status) => {
        this.#transportStatus = status;
        this.#emit();
      },
    });
    if (this.#stopped) return;
    const assigned = this.#transport.self;
    if (assigned) this.#self = assigned;
    this.#timer = setInterval(() => this.pump(), this.#pumpIntervalMs);
    this.pump();
  }

  stop(): void {
    if (this.#stopped) return;
    this.#stopped = true;
    if (this.#timer !== null) clearInterval(this.#timer);
    this.#timer = null;
    try {
      this.#attached?._wasmnx_emu_net_configure(this.#self.ip, LDN_NETMASK, 0);
    } catch {
      // instance already torn down
    }
    this.#attached = null;
    this.#transport.close();
    this.#peers.clear();
    this.#peerByIp.clear();
    this.#waiting = [];
    this.#emit();
  }

  recover(networkChanged: boolean): void {
    this.#transport.recover?.(networkChanged);
  }

  subscribe(listener: (snapshot: LdnBridgeSnapshot) => void): () => void {
    this.#listeners.add(listener);
    listener(this.snapshot());
    return () => this.#listeners.delete(listener);
  }

  snapshot(): LdnBridgeSnapshot {
    return {
      self: this.#self,
      peers: [...this.#peers.values()],
      waiting: this.#waiting,
      attached: this.#attached !== null,
      ldnState: this.#lastLdnState,
      transport: this.#transportStatus,
      stats: { ...this.#stats },
    };
  }

  pump(): void {
    if (this.#stopped) return;
    const exports = this.#attach();
    if (!exports) return;
    const ldnState = exports._wasmnx_emu_net_ldn_state?.() ?? 0;
    if (ldnState !== this.#lastLdnState) {
      this.#lastLdnState = ldnState;
      this.#emit();
    }
    for (let i = 0; i < this.#maxFramesPerPump; i += 1) {
      const size = exports._wasmnx_emu_net_pop_outbound();
      if (size <= 0) break;
      const ptr = Number(exports._wasmnx_emu_net_out_ptr());
      const frame = new Uint8Array(exports.wasmMemory.buffer, ptr, size).slice();
      this.#route(frame);
    }
  }

  #attach(): LdnNetExports | null {
    let exports: LdnNetExports | null = null;
    try {
      exports = this.#source.getLdnNetExports();
    } catch {
      exports = null;
    }
    if (exports !== this.#attached) {
      this.#attached = exports;
      exports?._wasmnx_emu_net_configure(this.#self.ip, LDN_NETMASK, 1);
      this.#lastLdnState = 0;
      this.#emit();
    }
    return exports;
  }

  #route(frame: Uint8Array): void {
    const header = readFrameHeader(frame);
    if (!header) return;
    const reliable = isReliableFrameType(header.type);
    if (isBroadcastFrame(header) || header.dstIp === BROADCAST_IP) {
      for (const peerId of this.#peers.keys()) this.#sendTo(peerId, frame, reliable);
      return;
    }
    const peerId = this.#peerByIp.get(header.dstIp);
    if (peerId) {
      this.#sendTo(peerId, frame, reliable);
    } else {
      this.#stats.dropped += 1;
    }
  }

  #sendTo(peerId: string, frame: Uint8Array, reliable: boolean): void {
    if (this.#transport.send(peerId, frame, reliable)) {
      this.#stats.framesOut += 1;
      this.#stats.bytesOut += frame.byteLength;
    } else {
      this.#stats.dropped += 1;
    }
  }

  #deliver(peerId: string, frame: Uint8Array): void {
    const exports = this.#attached ?? this.#attach();
    const header = readFrameHeader(frame);
    if (!exports || !header) {
      this.#stats.dropped += 1;
      return;
    }
    // Learn addresses from traffic too, so routing works even if the transport had no IP.
    const peer = this.#peers.get(peerId);
    if (peer && peer.ip !== header.srcIp && header.srcIp !== 0) {
      if (this.#peerByIp.get(peer.ip) === peerId) this.#peerByIp.delete(peer.ip);
      peer.ip = header.srcIp;
      this.#peerByIp.set(peer.ip, peerId);
    }
    const ptr = Number(exports._wasmnx_emu_net_in_ptr());
    new Uint8Array(exports.wasmMemory.buffer, ptr, frame.byteLength).set(frame);
    exports._wasmnx_emu_net_push_inbound(frame.byteLength);
    this.#stats.framesIn += 1;
    this.#stats.bytesIn += frame.byteLength;
  }

  #emit(): void {
    if (this.#listeners.size === 0) return;
    const snap = this.snapshot();
    for (const listener of this.#listeners) listener(snap);
  }
}
