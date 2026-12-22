import assert from 'node:assert/strict';
import test from 'node:test';

import { BroadcastChannelTransport } from '../src/net/broadcast_channel_transport.ts';
import { LdnBridge } from '../src/net/ldn_bridge.ts';
import { BROADCAST_IP, FrameType, LDN_NETMASK, encodeFrame, readFrameHeader } from '../src/net/ldn_frame.ts';

function createChannelHub() {
  const channels = [];
  return (name) => {
    const ch = {
      name,
      onmessage: null,
      closed: false,
      postMessage(data) {
        if (ch.closed) return;
        for (const other of channels) {
          if (other !== ch && !other.closed && other.name === name && other.onmessage) {
            other.onmessage({ data: structuredClone(data) });
          }
        }
      },
      close() {
        ch.closed = true;
      },
    };
    channels.push(ch);
    return ch;
  };
}

// Stand-in for the wasm exports in src/emulator/wasm_entry.cpp.
function createFakeEmu() {
  const memory = { buffer: new ArrayBuffer(0x30000) };
  const OUT = 0x100;
  const IN = 0x18000;
  const emu = {
    wasmMemory: memory,
    outbound: [],
    inbound: [],
    lost: [],
    configured: [],
    _wasmnx_emu_net_configure(ip, mask, online) {
      emu.configured.push([ip, mask, online]);
    },
    _wasmnx_emu_net_pop_outbound() {
      const frame = emu.outbound.shift();
      if (!frame) return 0;
      new Uint8Array(memory.buffer, OUT, frame.length).set(frame);
      return frame.length;
    },
    _wasmnx_emu_net_out_ptr: () => BigInt(OUT),
    _wasmnx_emu_net_in_ptr: () => BigInt(IN),
    _wasmnx_emu_net_push_inbound(size) {
      emu.inbound.push(new Uint8Array(memory.buffer, IN, size).slice());
    },
    _wasmnx_emu_net_peer_lost(ip) {
      emu.lost.push(ip);
    },
    _wasmnx_emu_net_ldn_state: () => 3,
  };
  return emu;
}

async function makeNode(factory, id, ip) {
  const emu = createFakeEmu();
  const self = { id, ip };
  const transport = new BroadcastChannelTransport('ROOM42', self, { channelFactory: factory, heartbeatMs: 60_000 });
  const bridge = new LdnBridge({ getLdnNetExports: () => emu }, transport, self, { pumpIntervalMs: 60_000 });
  await bridge.start();
  return { emu, bridge, transport, self };
}

test('LdnBridge routes broadcast and unicast frames between room members', async () => {
  const factory = createChannelHub();
  const a = await makeNode(factory, 'peer-aaaaaaaa', 0x0a720001);
  const b = await makeNode(factory, 'peer-bbbbbbbb', 0x0a720002);
  const c = await makeNode(factory, 'peer-cccccccc', 0x0a720003);
  try {
    assert.deepEqual(a.emu.configured[0], [0x0a720001, LDN_NETMASK, 1]);
    assert.equal(a.bridge.snapshot().peers.length, 2);
    assert.equal(c.bridge.snapshot().peers.length, 2);
    assert.equal(a.bridge.snapshot().ldnState, 3);

    // ScanRequest is broadcast to every member
    a.emu.outbound.push(encodeFrame(FrameType.ScanRequest, a.self.ip, BROADCAST_IP));
    a.bridge.pump();
    assert.equal(b.emu.inbound.length, 1);
    assert.equal(c.emu.inbound.length, 1);
    assert.equal(readFrameHeader(b.emu.inbound[0]).type, FrameType.ScanRequest);

    // a datagram for 10.114.0.1 only reaches that member
    const data = new Uint8Array([0x1b, 0x58, 0x1b, 0x58, 7, 7, 7]);
    b.emu.outbound.push(encodeFrame(FrameType.UdpData, b.self.ip, a.self.ip, data));
    b.bridge.pump();
    assert.equal(a.emu.inbound.length, 1);
    assert.equal(c.emu.inbound.length, 1);
    assert.deepEqual([...a.emu.inbound[0].subarray(20)], [...data]);

    // unknown destination is dropped, not flooded
    b.emu.outbound.push(encodeFrame(FrameType.UdpData, b.self.ip, 0x0a7200ff, data));
    b.bridge.pump();
    assert.equal(b.bridge.snapshot().stats.dropped, 1);
    assert.equal(a.emu.inbound.length + c.emu.inbound.length, 2);

    // a member leaving is reported to the others' emulators as peer loss
    c.bridge.stop();
    assert.deepEqual(c.emu.configured.at(-1), [0x0a720003, LDN_NETMASK, 0]);
    assert.deepEqual(a.emu.lost, [0x0a720003]);
    assert.deepEqual(b.emu.lost, [0x0a720003]);
    assert.equal(a.bridge.snapshot().peers.length, 1);
  } finally {
    a.bridge.stop();
    b.bridge.stop();
    c.bridge.stop();
  }
});

test('LdnBridge reattaches when the running title changes and expires silent peers', async () => {
  const factory = createChannelHub();
  let now = 0;
  let current = createFakeEmu();
  const self = { id: 'peer-dddddddd', ip: 0x0a720004 };
  const transport = new BroadcastChannelTransport('ROOM42', self, {
    channelFactory: factory,
    heartbeatMs: 60_000,
    peerTimeoutMs: 100,
    now: () => now,
  });
  const bridge = new LdnBridge({ getLdnNetExports: () => current }, transport, self, { pumpIntervalMs: 60_000 });
  await bridge.start();
  const other = await makeNode(factory, 'peer-eeeeeeee', 0x0a720005);
  try {
    assert.equal(bridge.snapshot().peers.length, 1);
    const first = current;
    current = createFakeEmu();
    bridge.pump();
    assert.deepEqual(current.configured, [[0x0a720004, LDN_NETMASK, 1]]);
    assert.equal(first.configured.length, 1);

    // the other member stops sending heartbeats
    now = 500;
    transport.tick();
    assert.equal(bridge.snapshot().peers.length, 0);
    assert.deepEqual(current.lost, [0x0a720005]);
  } finally {
    bridge.stop();
    other.bridge.stop();
  }
});
