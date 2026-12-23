// Wire format shared with src/runtime/ldn/virtual_network.hpp.
//
// Every frame starts with a 20 byte little endian header:
//   u32 magic 'WNXL', u8 version, u8 type, u16 flags, u32 src_ip, u32 dst_ip, u32 payload_len
// IPs are host-order u32 on the virtual subnet 10.114.0.0/16.

export const FRAME_MAGIC = 0x4c584e57;
export const FRAME_VERSION = 1;
export const FRAME_HEADER_SIZE = 20;
export const FRAME_MAX_PAYLOAD = 0xffff;
export const FRAME_FLAG_BROADCAST = 1;
export const BROADCAST_IP = 0xffffffff;

export const LDN_SUBNET = 0x0a720000;
export const LDN_NETMASK = 0xffff0000;

export const FrameType = {
  ScanRequest: 1,
  ScanResponse: 2,
  Connect: 3,
  SyncNetwork: 4,
  Disconnect: 5,
  DestroyNetwork: 6,
  Reject: 7,
  StreamOpen: 8,
  StreamAccept: 9,
  StreamData: 10,
  StreamAck: 11,
  StreamClose: 12,
  StreamReset: 13,
  UdpData: 16,
} as const;

export interface FrameHeader {
  type: number;
  flags: number;
  srcIp: number;
  dstIp: number;
  payloadLength: number;
}

export function readFrameHeader(frame: Uint8Array): FrameHeader | null {
  if (frame.byteLength < FRAME_HEADER_SIZE) return null;
  const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength);
  if (view.getUint32(0, true) !== FRAME_MAGIC || view.getUint8(4) !== FRAME_VERSION) return null;
  const payloadLength = view.getUint32(16, true);
  if (payloadLength > FRAME_MAX_PAYLOAD || FRAME_HEADER_SIZE + payloadLength > frame.byteLength) return null;
  return {
    type: view.getUint8(5),
    flags: view.getUint16(6, true),
    srcIp: view.getUint32(8, true),
    dstIp: view.getUint32(12, true),
    payloadLength,
  };
}

export function encodeFrame(
  type: number,
  srcIp: number,
  dstIp: number,
  payload: Uint8Array = new Uint8Array(0),
): Uint8Array {
  if (payload.byteLength > FRAME_MAX_PAYLOAD) throw new RangeError('LDN frame payload too large');
  const frame = new Uint8Array(FRAME_HEADER_SIZE + payload.byteLength);
  const view = new DataView(frame.buffer);
  view.setUint32(0, FRAME_MAGIC, true);
  view.setUint8(4, FRAME_VERSION);
  view.setUint8(5, type);
  view.setUint16(6, dstIp === BROADCAST_IP ? FRAME_FLAG_BROADCAST : 0, true);
  view.setUint32(8, srcIp >>> 0, true);
  view.setUint32(12, dstIp >>> 0, true);
  view.setUint32(16, payload.byteLength, true);
  frame.set(payload, FRAME_HEADER_SIZE);
  return frame;
}

export function isBroadcastFrame(header: FrameHeader): boolean {
  return (header.flags & FRAME_FLAG_BROADCAST) !== 0 || header.dstIp === BROADCAST_IP;
}

// LDN control traffic and TCP streams must arrive in order; game datagrams tolerate loss like real UDP.
export function isReliableFrameType(type: number): boolean {
  return type < FrameType.UdpData;
}

export function ipToString(ip: number): string {
  return [ip >>> 24, (ip >>> 16) & 0xff, (ip >>> 8) & 0xff, ip & 0xff].join('.');
}

export function ipFromString(text: string): number | null {
  const parts = text.trim().split('.');
  if (parts.length !== 4) return null;
  let ip = 0;
  for (const part of parts) {
    if (!/^\d{1,3}$/.test(part)) return null;
    const n = Number(part);
    if (n > 255) return null;
    ip = ip * 256 + n;
  }
  return ip >>> 0;
}

export function isLdnSubnetIp(ip: number): boolean {
  return ((ip & LDN_NETMASK) >>> 0) === LDN_SUBNET;
}

function fnv1a(text: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i += 1) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

// Stable address for a peer id: 10.114.a.b with b in 1..254. Salt re-rolls on a collision.
export function virtualIpForPeer(peerId: string, salt = 0): number {
  const h = fnv1a(salt === 0 ? peerId : `${peerId}#${salt}`);
  const a = (h >>> 8) & 0xff;
  const b = 1 + ((h & 0xff) % 254);
  return (LDN_SUBNET | (a << 8) | b) >>> 0;
}

export function pickVirtualIp(peerId: string, taken: ReadonlySet<number>): number {
  for (let salt = 0; salt < 64; salt += 1) {
    const ip = virtualIpForPeer(peerId, salt);
    if (!taken.has(ip)) return ip;
  }
  throw new Error('No free LDN address');
}
