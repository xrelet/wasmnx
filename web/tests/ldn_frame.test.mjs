import assert from 'node:assert/strict';
import test from 'node:test';

import {
  BROADCAST_IP,
  FRAME_HEADER_SIZE,
  FrameType,
  encodeFrame,
  ipFromString,
  ipToString,
  isBroadcastFrame,
  isLdnSubnetIp,
  isReliableFrameType,
  pickVirtualIp,
  readFrameHeader,
  virtualIpForPeer,
} from '../src/net/ldn_frame.ts';
import { normalizeRoomCode, randomPeerId, randomRoomCode } from '../src/net/transport.ts';

test('LDN frames round-trip the native header layout', () => {
  const payload = new Uint8Array([0x39, 0x30, 0x39, 0x30, 1, 2, 3]);
  const frame = encodeFrame(FrameType.UdpData, 0x0a720001, 0x0a720002, payload);
  assert.equal(frame.byteLength, FRAME_HEADER_SIZE + payload.byteLength);
  // magic "WNXL" little endian, version 1, type 16
  assert.deepEqual([...frame.subarray(0, 6)], [0x57, 0x4e, 0x58, 0x4c, 1, 16]);
  const header = readFrameHeader(frame);
  assert.deepEqual(header, {
    type: FrameType.UdpData,
    flags: 0,
    srcIp: 0x0a720001,
    dstIp: 0x0a720002,
    payloadLength: payload.byteLength,
  });
  assert.equal(isBroadcastFrame(header), false);
  assert.equal(isReliableFrameType(header.type), false);

  const scan = readFrameHeader(encodeFrame(FrameType.ScanRequest, 0x0a720003, BROADCAST_IP));
  assert.equal(scan.flags, 1);
  assert.equal(isBroadcastFrame(scan), true);
  assert.equal(isReliableFrameType(scan.type), true);
});

test('readFrameHeader rejects truncated or foreign data', () => {
  const frame = encodeFrame(FrameType.Connect, 1, 2, new Uint8Array(64));
  assert.equal(readFrameHeader(frame.subarray(0, 40)), null);
  const bad = frame.slice();
  bad[0] = 0;
  assert.equal(readFrameHeader(bad), null);
  assert.equal(readFrameHeader(new Uint8Array(4)), null);
  assert.throws(() => encodeFrame(FrameType.UdpData, 1, 2, new Uint8Array(0x10000)));
});

test('virtual addresses stay on 10.114.0.0/16 and avoid collisions', () => {
  assert.equal(ipToString(0x0a720001), '10.114.0.1');
  assert.equal(ipFromString('10.114.3.200'), 0x0a7203c8);
  assert.equal(ipFromString('10.114.300.1'), null);
  const taken = new Set();
  for (let i = 0; i < 200; i += 1) {
    const ip = pickVirtualIp(randomPeerId(), taken);
    assert.equal(isLdnSubnetIp(ip), true);
    const host = ip & 0xff;
    assert.ok(host >= 1 && host <= 254);
    assert.equal(taken.has(ip), false);
    taken.add(ip);
  }
  const id = 'abcdef0123456789';
  assert.equal(virtualIpForPeer(id), virtualIpForPeer(id));
  assert.notEqual(pickVirtualIp(id, new Set([virtualIpForPeer(id)])), virtualIpForPeer(id));
});

test('room codes normalize to the signaling alphabet', () => {
  assert.equal(normalizeRoomCode(' ab-12x '), 'AB-12X');
  assert.equal(normalizeRoomCode('abc'), null);
  assert.match(randomRoomCode(), /^[A-Z2-9]{6}$/);
  assert.match(randomPeerId(), /^[0-9a-f]{24}$/);
});
