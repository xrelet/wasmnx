import type { SignalEnvelope, SignalSnapshot, SignalingClientLike, SignalingError } from './signaling_client.ts';
import type { LdnPeer, LdnTransport, LdnTransportHandlers } from './transport.ts';

// Full mesh of RTCPeerConnections, one per room member. The peer with the smaller id offers;
// ICE runs non-trickle (gathering finishes before the SDP is posted), so each pair needs one
// offer and one answer through the signaling server. Three pre-negotiated data channels:
// "ldn-ctl" (reliable, ordered) for LDN control frames and "ldn-udp" (unordered, no
// retransmits) for game datagrams, "chat" (reliable, text) for room chat.

export const DEFAULT_ICE_SERVERS: RTCIceServer[] = [
  { urls: ['stun:stun.cloudflare.com:3478', 'stun:stun.l.google.com:19302'] },
];

const CTL_CHANNEL_ID = 0;
const UDP_CHANNEL_ID = 1;
const CHAT_CHANNEL_ID = 2;
const MAX_UNRELIABLE_BUFFERED = 256 * 1024;

export interface WebRtcTransportOptions {
  iceServers?: RTCIceServer[];
  gatherTimeoutMs?: number;
  disconnectGraceMs?: number;
  connectTimeoutMs?: number;
  retryDelayMs?: number;
  peerConnectionFactory?: (config: RTCConfiguration) => RTCPeerConnection;
}

interface Link {
  peer: LdnPeer;
  pc: RTCPeerConnection;
  ctl: RTCDataChannel;
  udp: RTCDataChannel;
  chat: RTCDataChannel;
  role: 'offerer' | 'answerer';
  generation: number;
  up: boolean;
  closed: boolean;
  graceTimer: ReturnType<typeof setTimeout> | null;
  connectTimer: ReturnType<typeof setTimeout> | null;
}

interface SessionDescriptionMessage {
  type: RTCSdpType;
  sdp: string;
  gen: number;
}

function waitForIceGathering(pc: RTCPeerConnection, timeoutMs: number): Promise<void> {
  if (pc.iceGatheringState === 'complete') return Promise.resolve();
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      pc.removeEventListener('icegatheringstatechange', onState);
      pc.removeEventListener('icecandidate', onCandidate);
      resolve();
    };
    const onState = () => {
      if (pc.iceGatheringState === 'complete') finish();
    };
    const onCandidate = (event: RTCPeerConnectionIceEvent) => {
      if (!event.candidate) finish();
    };
    const timer = setTimeout(finish, timeoutMs);
    pc.addEventListener('icegatheringstatechange', onState);
    pc.addEventListener('icecandidate', onCandidate);
  });
}

export class WebRtcTransport implements LdnTransport {
  readonly kind = 'webrtc' as const;
  #signaling: SignalingClientLike;
  #selfId: string;
  #self: LdnPeer | null = null;
  #iceServers: RTCIceServer[];
  #gatherTimeoutMs: number;
  #disconnectGraceMs: number;
  #connectTimeoutMs: number;
  #retryDelayMs: number;
  #createPc: (config: RTCConfiguration) => RTCPeerConnection;
  #handlers: LdnTransportHandlers | null = null;
  #links = new Map<string, Link>();
  #members = new Map<string, LdnPeer>();
  #retryAt = new Map<string, number>();
  #generation = 0;
  #closed = false;
  #readyResolve: ((self: LdnPeer) => void) | null = null;
  #readyReject: ((error: Error) => void) | null = null;

  constructor(signaling: SignalingClientLike, selfId: string, options: WebRtcTransportOptions = {}) {
    this.#signaling = signaling;
    this.#selfId = selfId;
    this.#iceServers = options.iceServers ?? DEFAULT_ICE_SERVERS;
    this.#gatherTimeoutMs = options.gatherTimeoutMs ?? 2500;
    this.#disconnectGraceMs = options.disconnectGraceMs ?? 6000;
    this.#connectTimeoutMs = options.connectTimeoutMs ?? 20000;
    this.#retryDelayMs = options.retryDelayMs ?? 3000;
    this.#createPc = options.peerConnectionFactory ?? ((config) => new RTCPeerConnection(config));
  }

  // Address assigned by the signaling server; known once start() resolves.
  get self(): LdnPeer | null {
    return this.#self;
  }

  start(handlers: LdnTransportHandlers): Promise<void> {
    this.#handlers = handlers;
    handlers.onStatus?.({ state: 'connecting' });
    const ready = new Promise<LdnPeer>((resolve, reject) => {
      this.#readyResolve = resolve;
      this.#readyReject = reject;
    });
    this.#signaling.start({
      onSnapshot: (snapshot) => this.#onSnapshot(snapshot),
      onMessage: (envelope) => void this.#onSignal(envelope),
      onError: (error) => this.#onSignalError(error),
    });
    return ready.then(() => undefined);
  }

  send(peerId: string, frame: Uint8Array, reliable: boolean): boolean {
    const link = this.#links.get(peerId);
    if (!link || !link.up) return false;
    const channel = reliable || link.udp.readyState !== 'open' ? link.ctl : link.udp;
    if (channel.readyState !== 'open') return false;
    if (!reliable && channel.bufferedAmount > MAX_UNRELIABLE_BUFFERED) return false;
    try {
      channel.send(frame as Uint8Array<ArrayBuffer>);
      return true;
    } catch {
      return false;
    }
  }

  sendText(peerId: string, text: string): boolean {
    const link = this.#links.get(peerId);
    if (!link || link.closed) return false;
    if (link.chat.readyState !== 'open') {
      // The channels open one after another; hold what is said until this one is ready.
      if (link.chat.readyState !== 'connecting') return false;
      link.chat.addEventListener('open', () => link.chat.send(text), { once: true });
      return true;
    }
    try {
      link.chat.send(text);
      return true;
    } catch {
      return false;
    }
  }

  close(): void {
    if (this.#closed) return;
    this.#closed = true;
    this.#signaling.stop();
    for (const id of [...this.#links.keys()]) this.#dropLink(id, false);
    this.#handlers?.onStatus?.({ state: 'closed' });
  }

  #onSignalError(error: SignalingError): void {
    if (!this.#self && this.#readyReject) {
      this.#readyReject(error);
      this.#readyReject = null;
      this.#readyResolve = null;
    }
    this.#handlers?.onStatus?.({ state: 'error', message: error.code });
  }

  #onSnapshot(snapshot: SignalSnapshot): void {
    if (this.#closed) return;
    if (!this.#self) {
      this.#self = snapshot.self;
      this.#readyResolve?.(snapshot.self);
      this.#readyResolve = null;
      this.#readyReject = null;
      this.#handlers?.onStatus?.({ state: 'ready' });
    }
    this.#members = new Map(snapshot.peers.map((p) => [p.id, p]));
    for (const id of [...this.#links.keys()]) {
      if (!this.#members.has(id)) this.#dropLink(id, true);
    }
    const now = Date.now();
    for (const peer of snapshot.peers) {
      if (this.#links.has(peer.id) || this.#selfId >= peer.id) continue;
      if ((this.#retryAt.get(peer.id) ?? 0) > now) continue;
      void this.#connect(peer);
    }
    this.#updatePolling();
  }

  #updatePolling(): void {
    let pending = false;
    for (const peer of this.#members.values()) {
      const link = this.#links.get(peer.id);
      if (!link || !link.up) pending = true;
    }
    this.#signaling.setFastPolling(pending);
  }

  #newLink(peer: LdnPeer, role: Link['role']): Link {
    const pc = this.#createPc({ iceServers: this.#iceServers });
    const ctl = pc.createDataChannel('ldn-ctl', { negotiated: true, id: CTL_CHANNEL_ID, ordered: true });
    const udp = pc.createDataChannel('ldn-udp', {
      negotiated: true,
      id: UDP_CHANNEL_ID,
      ordered: false,
      maxRetransmits: 0,
    });
    const chat = pc.createDataChannel('chat', { negotiated: true, id: CHAT_CHANNEL_ID, ordered: true });
    ctl.binaryType = 'arraybuffer';
    udp.binaryType = 'arraybuffer';
    this.#generation += 1;
    const link: Link = {
      peer,
      pc,
      ctl,
      udp,
      chat,
      role,
      generation: this.#generation,
      up: false,
      closed: false,
      graceTimer: null,
      connectTimer: null,
    };
    // A lost offer or answer leaves the pair half negotiated; start over after a while.
    link.connectTimer = setTimeout(() => {
      link.connectTimer = null;
      if (!link.closed && !link.up) this.#dropLink(peer.id, true);
    }, this.#connectTimeoutMs);
    const onData = (event: MessageEvent) => {
      if (link.closed || !(event.data instanceof ArrayBuffer)) return;
      this.#handlers?.onFrame(peer.id, new Uint8Array(event.data));
    };
    ctl.onmessage = onData;
    udp.onmessage = onData;
    chat.onmessage = (event: MessageEvent) => {
      if (link.closed || typeof event.data !== 'string') return;
      this.#handlers?.onText?.(peer.id, event.data);
    };
    ctl.onopen = () => {
      if (link.closed || link.up) return;
      link.up = true;
      if (link.connectTimer !== null) clearTimeout(link.connectTimer);
      link.connectTimer = null;
      this.#retryAt.delete(peer.id);
      this.#handlers?.onPeerUp(link.peer);
      this.#updatePolling();
    };
    ctl.onclose = () => {
      if (!link.closed) this.#dropLink(peer.id, true);
    };
    pc.onconnectionstatechange = () => {
      if (link.closed) return;
      const state = pc.connectionState;
      if (state === 'failed' || state === 'closed') {
        this.#dropLink(peer.id, true);
      } else if (state === 'disconnected') {
        if (link.graceTimer === null) {
          link.graceTimer = setTimeout(() => {
            link.graceTimer = null;
            if (!link.closed && pc.connectionState !== 'connected') this.#dropLink(peer.id, true);
          }, this.#disconnectGraceMs);
        }
      } else if (state === 'connected' && link.graceTimer !== null) {
        clearTimeout(link.graceTimer);
        link.graceTimer = null;
      }
    };
    const previous = this.#links.get(peer.id);
    if (previous) this.#dropLink(peer.id, false);
    this.#links.set(peer.id, link);
    return link;
  }

  #dropLink(peerId: string, scheduleRetry: boolean): void {
    const link = this.#links.get(peerId);
    if (!link) return;
    this.#links.delete(peerId);
    link.closed = true;
    if (link.graceTimer !== null) clearTimeout(link.graceTimer);
    if (link.connectTimer !== null) clearTimeout(link.connectTimer);
    try {
      link.pc.close();
    } catch {
      // already closed
    }
    if (scheduleRetry) this.#retryAt.set(peerId, Date.now() + this.#retryDelayMs);
    if (link.up) this.#handlers?.onPeerDown(peerId);
    if (!this.#closed) this.#updatePolling();
  }

  async #connect(peer: LdnPeer): Promise<void> {
    const link = this.#newLink(peer, 'offerer');
    try {
      const offer = await link.pc.createOffer();
      await link.pc.setLocalDescription(offer);
      await waitForIceGathering(link.pc, this.#gatherTimeoutMs);
      if (link.closed) return;
      this.#sendDescription(peer.id, 'offer', link);
    } catch {
      this.#dropLink(peer.id, true);
    }
  }

  #sendDescription(to: string, kind: 'offer' | 'answer', link: Link, gen = link.generation): void {
    const desc = link.pc.localDescription;
    if (!desc) return;
    const message: SessionDescriptionMessage = { type: desc.type, sdp: desc.sdp, gen };
    this.#signaling.send(to, kind, JSON.stringify(message));
  }

  async #onSignal(envelope: SignalEnvelope): Promise<void> {
    if (this.#closed) return;
    if (envelope.kind === 'bye') {
      this.#dropLink(envelope.from, false);
      return;
    }
    let message: SessionDescriptionMessage;
    try {
      message = JSON.parse(envelope.data) as SessionDescriptionMessage;
    } catch {
      return;
    }
    if (envelope.kind === 'offer') {
      const peer = this.#members.get(envelope.from) ?? { id: envelope.from, ip: 0 };
      const link = this.#newLink(peer, 'answerer');
      try {
        await link.pc.setRemoteDescription({ type: 'offer', sdp: message.sdp });
        const answer = await link.pc.createAnswer();
        await link.pc.setLocalDescription(answer);
        await waitForIceGathering(link.pc, this.#gatherTimeoutMs);
        if (link.closed) return;
        this.#sendDescription(envelope.from, 'answer', link, message.gen);
      } catch {
        this.#dropLink(envelope.from, true);
      }
      return;
    }
    if (envelope.kind === 'answer') {
      const link = this.#links.get(envelope.from);
      if (!link || link.role !== 'offerer' || link.generation !== message.gen) return;
      if (link.pc.signalingState !== 'have-local-offer') return;
      try {
        await link.pc.setRemoteDescription({ type: 'answer', sdp: message.sdp });
      } catch {
        this.#dropLink(envelope.from, true);
      }
    }
  }
}
