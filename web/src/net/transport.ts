// A room transport moves LDN frames between peers. Implementations: BroadcastChannel (same
// browser profile) and WebRTC data channels (anywhere, signaled through /ldn/signal).

export interface LdnPeer {
  id: string;
  ip: number;
}

export type LdnTransportState = 'connecting' | 'ready' | 'error' | 'closed';

export interface LdnTransportStatus {
  state: LdnTransportState;
  message?: string;
}

// A room member without a working connection. "blocked" means a full attempt has failed already.
export type LdnLinkState = 'connecting' | 'reconnecting' | 'blocked';

export interface LdnWaitingPeer extends LdnPeer {
  state: LdnLinkState;
}

export interface LdnTransportHandlers {
  onPeerUp(peer: LdnPeer): void;
  onPeerDown(peerId: string): void;
  onFrame(peerId: string, frame: Uint8Array): void;
  onText?(peerId: string, text: string): void;
  onStatus?(status: LdnTransportStatus): void;
  onWaiting?(peers: LdnWaitingPeer[]): void;
}

export interface LdnTransport {
  readonly kind: 'broadcast-channel' | 'webrtc';
  // Local identity, when the transport assigns it (the WebRTC room server hands out addresses).
  readonly self?: LdnPeer | null;
  start(handlers: LdnTransportHandlers): Promise<void>;
  // Returns false when the frame could not be queued (peer unknown or channel closed).
  send(peerId: string, frame: Uint8Array, reliable: boolean): boolean;
  // Room chat, kept apart from game frames.
  sendText(peerId: string, text: string): boolean;
  // The device may have changed networks (or just woke up): repair connections now.
  recover?(networkChanged: boolean): void;
  close(): void;
}

export function randomPeerId(): string {
  const bytes = new Uint8Array(12);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

const ROOM_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';

export function randomRoomCode(length = 6): string {
  const bytes = new Uint8Array(length);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, (b) => ROOM_ALPHABET[b % ROOM_ALPHABET.length]).join('');
}

export function normalizeRoomCode(raw: string): string | null {
  const code = raw.trim().toUpperCase().replace(/[^A-Z0-9_-]/g, '');
  return code.length >= 4 && code.length <= 32 ? code : null;
}
