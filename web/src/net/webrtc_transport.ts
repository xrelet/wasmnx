import type { SignalEnvelope, SignalSnapshot, SignalingClientLike, SignalingError } from './signaling_client.ts';
import type { LdnLinkState, LdnPeer, LdnTransport, LdnTransportHandlers } from './transport.ts';

// Full mesh of RTCPeerConnections, one per room member. The peer with the smaller id offers. A
// description waits briefly for ICE candidates so most pairs need one offer and one answer; slower
// candidates follow in "ice" messages. Three pre-negotiated data channels: "ldn-ctl" (reliable,
// ordered) for LDN control frames, "ldn-udp" (unordered, no retransmits) for game datagrams and
// "chat" (reliable, text) for room chat.
//
// When a connection breaks, the offerer restarts ICE on it, so the channels and the game session
// survive a change of network. The answerer asks for that with "want". Only when this does not work
// within reconnectTimeoutMs is the peer reported lost and connected from scratch.

export const DEFAULT_ICE_SERVERS: RTCIceServer[] = [
  { urls: ['stun:stun.cloudflare.com:3478', 'stun:stun.l.google.com:19302'] },
];

const CTL_CHANNEL_ID = 0;
const UDP_CHANNEL_ID = 1;
const CHAT_CHANNEL_ID = 2;
const MAX_UNRELIABLE_BUFFERED = 256 * 1024;
const CANDIDATE_BATCH_MS = 100;

export interface WebRtcTransportOptions {
  // Asked again for every new connection and ICE restart, since relay credentials expire.
  iceServers?: () => Promise<RTCIceServer[]>;
  gatherTimeoutMs?: number;
  disconnectGraceMs?: number;
  restartIntervalMs?: number;
  reconnectTimeoutMs?: number;
  connectTimeoutMs?: number;
  retryDelayMs?: number;
  peerConnectionFactory?: (config: RTCConfiguration) => RTCPeerConnection;
}

type Timer = ReturnType<typeof setTimeout>;

interface Link {
  peer: LdnPeer;
  pc: RTCPeerConnection;
  ctl: RTCDataChannel;
  udp: RTCDataChannel;
  chat: RTCDataChannel;
  role: 'offerer' | 'answerer';
  // Chosen by the offerer: which connection, and which offer on it, a message belongs to.
  generation: number;
  seq: number;
  up: boolean;
  closed: boolean;
  described: boolean;
  restarting: boolean;
  candidates: RTCIceCandidateInit[];
  candidateTimer: Timer | null;
  repairTimer: Timer | null;
  deadlineTimer: Timer | null;
  // Signaling messages are applied one at a time, in order.
  queue: Promise<void>;
}

interface LinkMessage {
  gen: number;
  seq: number;
}

interface DescriptionMessage extends LinkMessage {
  type: RTCSdpType;
  sdp: string;
  restart?: boolean;
}

interface CandidatesMessage extends LinkMessage {
  candidates: RTCIceCandidateInit[];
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

function isConnected(link: Link): boolean {
  return link.pc.connectionState === 'connected';
}

export class WebRtcTransport implements LdnTransport {
  readonly kind = 'webrtc' as const;
  #signaling: SignalingClientLike;
  #selfId: string;
  #self: LdnPeer | null = null;
  #iceServers: () => Promise<RTCIceServer[]>;
  #gatherTimeoutMs: number;
  #disconnectGraceMs: number;
  #restartIntervalMs: number;
  #reconnectTimeoutMs: number;
  #connectTimeoutMs: number;
  #retryDelayMs: number;
  #createPc: (config: RTCConfiguration) => RTCPeerConnection;
  #handlers: LdnTransportHandlers | null = null;
  #links = new Map<string, Link>();
  #connecting = new Set<string>();
  #members = new Map<string, LdnPeer>();
  #retryAt = new Map<string, number>();
  #blocked = new Set<string>();
  #waitingKey = '';
  #generation = 0;
  #signalingFailed = false;
  #closed = false;
  #readyResolve: ((self: LdnPeer) => void) | null = null;
  #readyReject: ((error: Error) => void) | null = null;

  constructor(signaling: SignalingClientLike, selfId: string, options: WebRtcTransportOptions = {}) {
    this.#signaling = signaling;
    this.#selfId = selfId;
    this.#iceServers = options.iceServers ?? (async () => DEFAULT_ICE_SERVERS);
    this.#gatherTimeoutMs = options.gatherTimeoutMs ?? 1000;
    this.#disconnectGraceMs = options.disconnectGraceMs ?? 1000;
    this.#restartIntervalMs = options.restartIntervalMs ?? 6000;
    this.#reconnectTimeoutMs = options.reconnectTimeoutMs ?? 30000;
    this.#connectTimeoutMs = options.connectTimeoutMs ?? 20000;
    this.#retryDelayMs = options.retryDelayMs ?? 2000;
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
      onMessage: (envelope) => this.#onSignal(envelope),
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

  recover(networkChanged: boolean): void {
    if (this.#closed) return;
    this.#retryAt.clear();
    this.#signaling.wake();
    for (const link of [...this.#links.values()]) {
      if (link.up && (networkChanged || !isConnected(link))) this.#repair(link);
    }
  }

  close(): void {
    if (this.#closed) return;
    this.#closed = true;
    this.#signaling.stop();
    for (const link of [...this.#links.values()]) this.#dropLink(link, false);
    this.#handlers?.onStatus?.({ state: 'closed' });
  }

  #onSignalError(error: SignalingError): void {
    if (!this.#self && this.#readyReject) {
      this.#readyReject(error);
      this.#readyReject = null;
      this.#readyResolve = null;
    }
    this.#signalingFailed = true;
    this.#handlers?.onStatus?.({ state: 'error', message: error.code });
  }

  #onSnapshot(snapshot: SignalSnapshot): void {
    if (this.#closed) return;
    if (!this.#self) {
      this.#self = snapshot.self;
      this.#readyResolve?.(snapshot.self);
      this.#readyResolve = null;
      this.#readyReject = null;
      this.#signalingFailed = true;
    }
    if (this.#signalingFailed) {
      this.#signalingFailed = false;
      this.#handlers?.onStatus?.({ state: 'ready' });
    }
    this.#members = new Map(snapshot.peers.map((p) => [p.id, p]));
    for (const link of [...this.#links.values()]) {
      // A working connection outlives a room server that restarted or lost track of the peer.
      if (!this.#members.has(link.peer.id) && !link.up) this.#dropLink(link, false);
    }
    for (const id of this.#blocked) if (!this.#members.has(id)) this.#blocked.delete(id);
    const now = Date.now();
    for (const peer of snapshot.peers) {
      if (this.#links.has(peer.id) || this.#connecting.has(peer.id) || this.#selfId >= peer.id) continue;
      if ((this.#retryAt.get(peer.id) ?? 0) > now) continue;
      void this.#connect(peer);
    }
    this.#update();
  }

  #linkState(peerId: string): LdnLinkState | null {
    const link = this.#links.get(peerId);
    if (link?.up) return link.deadlineTimer === null || isConnected(link) ? null : 'reconnecting';
    return this.#blocked.has(peerId) ? 'blocked' : 'connecting';
  }

  // Reports members without a working connection, and polls quickly while there are any.
  #update(): void {
    if (this.#closed) return;
    const peers = new Map(this.#members);
    for (const link of this.#links.values()) peers.set(link.peer.id, link.peer);
    const waiting = [...peers.values()].flatMap((peer) => {
      const state = this.#linkState(peer.id);
      return state ? [{ ...peer, state }] : [];
    });
    this.#signaling.setFastPolling(waiting.length > 0);
    const key = JSON.stringify(waiting);
    if (key === this.#waitingKey) return;
    this.#waitingKey = key;
    this.#handlers?.onWaiting?.(waiting);
  }

  #newLink(peer: LdnPeer, role: Link['role'], generation: number, iceServers: RTCIceServer[]): Link {
    const previous = this.#links.get(peer.id);
    if (previous) this.#dropLink(previous, false);
    const pc = this.#createPc({ iceServers });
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
    const link: Link = {
      peer,
      pc,
      ctl,
      udp,
      chat,
      role,
      generation,
      seq: 0,
      up: false,
      closed: false,
      described: false,
      restarting: false,
      candidates: [],
      candidateTimer: null,
      repairTimer: null,
      deadlineTimer: null,
      queue: Promise.resolve(),
    };
    // A lost offer or answer leaves the pair half negotiated; start over after a while.
    link.deadlineTimer = setTimeout(() => this.#giveUp(link), this.#connectTimeoutMs);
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
      this.#blocked.delete(peer.id);
      this.#retryAt.delete(peer.id);
      this.#settle(link);
      this.#handlers?.onPeerUp(link.peer);
      this.#update();
    };
    ctl.onclose = () => {
      if (!link.closed) this.#dropLink(link, true);
    };
    pc.onicecandidate = (event) => {
      if (event.candidate && link.described) this.#queueCandidate(link, event.candidate.toJSON());
    };
    pc.onconnectionstatechange = () => this.#onConnectionState(link);
    this.#links.set(peer.id, link);
    this.#update();
    return link;
  }

  #onConnectionState(link: Link): void {
    if (link.closed) return;
    switch (link.pc.connectionState) {
      case 'connected':
        if (link.up) this.#settle(link);
        return;
      case 'closed':
        this.#dropLink(link, true);
        return;
      case 'failed':
        if (link.up) this.#repair(link);
        else this.#giveUp(link);
        return;
      case 'disconnected':
        // Often a short dropout that heals on its own.
        if (link.up && link.repairTimer === null) {
          link.repairTimer = setTimeout(() => this.#repair(link), this.#disconnectGraceMs);
        }
        return;
      default:
    }
  }

  #settle(link: Link): void {
    if (link.repairTimer !== null) clearTimeout(link.repairTimer);
    if (link.deadlineTimer !== null) clearTimeout(link.deadlineTimer);
    link.repairTimer = null;
    link.deadlineTimer = null;
    this.#update();
  }

  // Restarts ICE until the connection works again or the deadline passes.
  #repair(link: Link): void {
    if (link.closed || !link.up) return;
    if (link.repairTimer !== null) clearTimeout(link.repairTimer);
    link.repairTimer = setTimeout(() => {
      link.repairTimer = null;
      if (isConnected(link)) this.#settle(link);
      else this.#repair(link);
    }, this.#restartIntervalMs);
    if (link.deadlineTimer === null) {
      link.deadlineTimer = setTimeout(() => {
        link.deadlineTimer = null;
        if (isConnected(link)) this.#settle(link);
        else this.#dropLink(link, true);
      }, this.#reconnectTimeoutMs);
    }
    this.#update();
    if (link.role === 'offerer') void this.#offer(link, true);
    else this.#signaling.send(link.peer.id, 'want', JSON.stringify({ gen: link.generation, seq: link.seq }));
  }

  #giveUp(link: Link): void {
    if (link.closed) return;
    this.#blocked.add(link.peer.id);
    this.#dropLink(link, true);
  }

  #dropLink(link: Link, scheduleRetry: boolean): void {
    if (link.closed) return;
    link.closed = true;
    const { peer } = link;
    if (this.#links.get(peer.id) === link) this.#links.delete(peer.id);
    for (const timer of [link.repairTimer, link.deadlineTimer, link.candidateTimer]) {
      if (timer !== null) clearTimeout(timer);
    }
    try {
      link.pc.close();
    } catch {
      // already closed
    }
    if (scheduleRetry) this.#retryAt.set(peer.id, Date.now() + this.#retryDelayMs);
    if (link.up) this.#handlers?.onPeerDown(peer.id);
    this.#update();
  }

  async #connect(peer: LdnPeer): Promise<void> {
    this.#connecting.add(peer.id);
    const iceServers = await this.#iceServers();
    this.#connecting.delete(peer.id);
    if (this.#closed || this.#links.has(peer.id) || !this.#members.has(peer.id)) return;
    this.#generation += 1;
    await this.#offer(this.#newLink(peer, 'offerer', this.#generation, iceServers), false);
  }

  async #offer(link: Link, restart: boolean): Promise<void> {
    if (link.restarting) return;
    link.restarting = true;
    try {
      if (restart) {
        link.pc.setConfiguration({ iceServers: await this.#iceServers() });
        if (link.closed) return;
      }
      link.seq += 1;
      link.described = false;
      const offer = await link.pc.createOffer({ iceRestart: restart });
      await link.pc.setLocalDescription(offer);
      await waitForIceGathering(link.pc, this.#gatherTimeoutMs);
      this.#sendDescription(link, 'offer', restart);
    } catch {
      if (!link.up) this.#dropLink(link, true);
    } finally {
      link.restarting = false;
    }
  }

  #sendDescription(link: Link, kind: 'offer' | 'answer', restart?: boolean): void {
    const desc = link.pc.localDescription;
    if (link.closed || !desc) return;
    link.described = true;
    const message: DescriptionMessage = { type: desc.type, sdp: desc.sdp, gen: link.generation, seq: link.seq, restart };
    this.#signaling.send(link.peer.id, kind, JSON.stringify(message));
  }

  #queueCandidate(link: Link, candidate: RTCIceCandidateInit): void {
    link.candidates.push(candidate);
    if (link.candidateTimer !== null) return;
    link.candidateTimer = setTimeout(() => {
      link.candidateTimer = null;
      const message: CandidatesMessage = { gen: link.generation, seq: link.seq, candidates: link.candidates };
      link.candidates = [];
      this.#signaling.send(link.peer.id, 'ice', JSON.stringify(message));
    }, CANDIDATE_BATCH_MS);
  }

  #onSignal({ from, kind, data }: SignalEnvelope): void {
    if (this.#closed) return;
    const link = this.#links.get(from);
    if (kind === 'bye') {
      this.#members.delete(from);
      this.#blocked.delete(from);
      if (link) this.#dropLink(link, false);
      return;
    }
    let message: LinkMessage;
    try {
      message = JSON.parse(data) as LinkMessage;
    } catch {
      return;
    }
    const current = link && link.generation === message.gen ? link : null;
    switch (kind) {
      case 'offer':
        void this.#onOffer(from, current, message as DescriptionMessage);
        return;
      case 'answer':
        if (current?.role === 'offerer') this.#onAnswer(current, message as DescriptionMessage);
        return;
      case 'ice':
        if (current) this.#onCandidates(current, message as CandidatesMessage);
        return;
      case 'want':
        this.#onWant(from, link, current);
        return;
      default:
    }
  }

  async #onOffer(from: string, current: Link | null, message: DescriptionMessage): Promise<void> {
    if (current?.role === 'answerer') {
      this.#answer(current, message);
      return;
    }
    if (message.restart) {
      // The connection it repairs is gone here, so ask for a new one.
      this.#signaling.send(from, 'want', JSON.stringify({ gen: 0, seq: 0 }));
      return;
    }
    const peer = this.#members.get(from) ?? { id: from, ip: 0 };
    const link = this.#newLink(peer, 'answerer', message.gen, DEFAULT_ICE_SERVERS);
    // Fetched after the link exists, so candidates that arrive meanwhile wait in its queue.
    link.queue = this.#iceServers().then((iceServers) => {
      if (!link.closed) link.pc.setConfiguration({ iceServers });
    });
    this.#answer(link, message);
  }

  #answer(link: Link, message: DescriptionMessage): void {
    this.#enqueue(link, async () => {
      if (message.seq <= link.seq) return;
      link.seq = message.seq;
      link.described = false;
      if (message.restart) link.pc.setConfiguration({ iceServers: await this.#iceServers() });
      await link.pc.setRemoteDescription({ type: 'offer', sdp: message.sdp });
      await link.pc.setLocalDescription(await link.pc.createAnswer());
      await waitForIceGathering(link.pc, this.#gatherTimeoutMs);
      this.#sendDescription(link, 'answer');
    });
  }

  #onAnswer(link: Link, message: DescriptionMessage): void {
    this.#enqueue(link, async () => {
      if (message.seq !== link.seq || link.pc.signalingState !== 'have-local-offer') return;
      await link.pc.setRemoteDescription({ type: 'answer', sdp: message.sdp });
    });
  }

  #onCandidates(link: Link, message: CandidatesMessage): void {
    this.#enqueue(link, async () => {
      if (message.seq !== link.seq || !Array.isArray(message.candidates)) return;
      for (const candidate of message.candidates) {
        await link.pc.addIceCandidate(candidate).catch(() => undefined);
      }
    });
  }

  #onWant(from: string, link: Link | undefined, current: Link | null): void {
    if (current?.role === 'offerer') {
      this.#repair(current);
      return;
    }
    if (link?.role !== 'offerer') return;
    this.#dropLink(link, false);
    this.#retryAt.delete(from);
    const peer = this.#members.get(from);
    if (peer) void this.#connect(peer);
  }

  #enqueue(link: Link, step: () => Promise<void>): void {
    link.queue = link.queue
      .then(() => (link.closed ? undefined : step()))
      .catch(() => {
        if (!link.up) this.#dropLink(link, true);
      });
  }
}
