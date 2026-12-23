import assert from 'node:assert/strict';
import test from 'node:test';

import { HttpSignalingClient } from '../src/net/signaling_client.ts';
import { WebRtcTransport } from '../src/net/webrtc_transport.ts';
import { MemoryRoomStore, handleSignal } from '../ldn_signal_core.mjs';

const A = 'peer-aaaaaaaa';
const B = 'peer-bbbbbbbb';
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function until(check, what) {
  const deadline = Date.now() + 3000;
  while (!check()) {
    assert.ok(Date.now() < deadline, `timed out waiting for ${what}`);
    await sleep(2);
  }
}

class FakeChannel extends EventTarget {
  readyState = 'connecting';
  bufferedAmount = 0;
  sent = [];
  send(data) {
    this.sent.push(data);
  }
}

// Two of these connect once each has applied the other's latest description and the network lets them.
class FakePc extends EventTarget {
  static all = [];
  static direct = true;
  channels = [];
  connectionState = 'new';
  iceGatheringState = 'complete';
  signalingState = 'stable';
  localDescription = null;
  remote = null;
  offers = 0;

  constructor(config) {
    super();
    this.config = config;
    this.id = FakePc.all.push(this);
  }
  createDataChannel() {
    const channel = new FakeChannel();
    this.channels.push(channel);
    return channel;
  }
  setConfiguration(config) {
    this.config = config;
  }
  async createOffer() {
    this.offers += 1;
    return { type: 'offer', sdp: `${this.id}:${this.offers}` };
  }
  async createAnswer() {
    return { type: 'answer', sdp: `${this.id}:${this.remote}` };
  }
  async setLocalDescription(description) {
    this.localDescription = description;
    this.signalingState = description.type === 'offer' ? 'have-local-offer' : 'stable';
  }
  async setRemoteDescription({ type, sdp }) {
    this.remote = sdp;
    this.signalingState = type === 'offer' ? 'have-remote-offer' : 'stable';
    if (type !== 'answer' || !FakePc.direct) return;
    const other = FakePc.all[Number(sdp.split(':')[0]) - 1];
    if (other.connectionState === 'closed') return;
    for (const pc of [this, other]) pc.become('connected');
  }
  async addIceCandidate() {}
  become(state) {
    this.connectionState = state;
    if (state === 'connected') {
      for (const channel of this.channels) {
        if (channel.readyState === 'open') continue;
        channel.readyState = 'open';
        channel.onopen?.();
      }
    }
    this.onconnectionstatechange?.();
  }
  close() {
    this.connectionState = 'closed';
  }
}

function setup(t, options = {}) {
  FakePc.all = [];
  FakePc.direct = true;
  const room = { store: new MemoryRoomStore(), online: true };
  const make = (id) => {
    const fetchFn = async (_url, init) => {
      if (!room.online) throw new TypeError('offline');
      const { status, body } = await handleSignal(room.store, JSON.parse(init.body));
      return new Response(JSON.stringify(body), { status });
    };
    const signaling = new HttpSignalingClient('LOBBY', id, { fetchFn, fastIntervalMs: 3, slowIntervalMs: 3 });
    const transport = new WebRtcTransport(signaling, id, {
      iceServers: async () => [{ urls: 'stun:test' }],
      disconnectGraceMs: 5,
      restartIntervalMs: 30,
      reconnectTimeoutMs: 400,
      connectTimeoutMs: 60,
      retryDelayMs: 5,
      peerConnectionFactory: (config) => new FakePc(config),
      ...options,
    });
    const node = { transport, events: [], waiting: [], status: null };
    const started = transport.start({
      onPeerUp: (peer) => node.events.push(`up ${peer.id}`),
      onPeerDown: (peerId) => node.events.push(`down ${peerId}`),
      onFrame: () => {},
      onStatus: ({ state }) => (node.status = state),
      onWaiting: (peers) => (node.waiting = peers.map(({ state }) => state)),
    });
    t.after(() => transport.close());
    return started.then(() => node);
  };
  return Promise.all([make(A), make(B)]).then(([a, b]) => ({ a, b, room }));
}

const connected = ({ a, b }) => a.events.length > 0 && b.events.length > 0;

test('a dropped connection is repaired without losing the peer', async (t) => {
  const pair = await setup(t);
  await until(() => connected(pair), 'the first connection');
  const [offerer, answerer] = FakePc.all;
  for (const pc of [offerer, answerer]) pc.become('disconnected');
  await until(() => offerer.connectionState === 'connected' && offerer.offers > 1, 'the repair');
  assert.equal(FakePc.all.length, 2, 'the same connection is reused');
  assert.deepEqual([pair.a.events, pair.b.events], [[`up ${B}`], [`up ${A}`]]);
  await until(() => pair.a.waiting.length === 0 && pair.b.waiting.length === 0, 'both sides to settle');
});

test('the answering side can ask for a repair after changing networks', async (t) => {
  const pair = await setup(t);
  await until(() => connected(pair), 'the first connection');
  pair.b.transport.recover(true);
  await until(() => FakePc.all[0].offers > 1, 'a new offer');
  assert.deepEqual(pair.a.events, [`up ${B}`]);
});

test('offers survive a room server outage', async (t) => {
  const pair = await setup(t);
  await until(() => connected(pair), 'the first connection');
  pair.room.online = false;
  for (const pc of FakePc.all) pc.become('failed');
  await until(() => pair.a.waiting.includes('reconnecting') && pair.a.status === 'error', 'the outage');
  pair.room.online = true;
  for (const { transport } of [pair.a, pair.b]) transport.recover(true);
  await until(() => FakePc.all.every((pc) => pc.connectionState === 'connected'), 'the repair');
  await until(() => pair.a.status === 'ready', 'the room server status');
  assert.deepEqual(pair.a.events, [`up ${B}`]);
});

test('a room server restart keeps working connections and addresses', async (t) => {
  const pair = await setup(t);
  await until(() => connected(pair), 'the first connection');
  pair.room.store = new MemoryRoomStore();
  await sleep(40);
  const { state } = await pair.room.store.get('LOBBY');
  assert.deepEqual([state.peers[A].ip, state.peers[B].ip], [pair.a.transport.self.ip, pair.b.transport.self.ip]);
  assert.deepEqual([pair.a.events, pair.b.events], [[`up ${B}`], [`up ${A}`]]);
});

test('peers that cannot reach each other are reported and tried again', async (t) => {
  const starting = setup(t);
  FakePc.direct = false;
  const pair = await starting;
  await until(() => pair.a.waiting.includes('blocked') && pair.b.waiting.includes('blocked'), 'the report');
  FakePc.direct = true;
  await until(() => connected(pair), 'a later attempt');
  await until(() => pair.a.waiting.length === 0, 'the report to clear');
});

test('a connection that cannot be repaired is replaced', async (t) => {
  const pair = await setup(t);
  await until(() => connected(pair), 'the first connection');
  FakePc.direct = false;
  for (const pc of FakePc.all) pc.become('failed');
  await until(() => pair.a.events.includes(`down ${B}`), 'the peer to be dropped');
  FakePc.direct = true;
  await until(() => pair.a.events.length === 3 && pair.b.events.length === 3, 'a new connection');
});

test('a stuck room request is given up and sent again', async () => {
  const seen = [];
  const fetchFn = (_url, init) => {
    seen.push(JSON.parse(init.body));
    if (seen.length > 1) return Promise.resolve(new Response(JSON.stringify({ you: { id: A, ip: 5 } })));
    return new Promise((_, reject) => init.signal.addEventListener('abort', () => reject(init.signal.reason)));
  };
  const client = new HttpSignalingClient('LOBBY', A, { fetchFn, fastIntervalMs: 5, timeoutMs: 20 });
  let ready = false;
  client.send(B, 'offer', 'one');
  client.send(B, 'offer', 'two');
  client.start({ onSnapshot: () => (ready = true), onMessage: () => {}, onError: () => {} });
  await until(() => ready, 'the second request');
  client.stop();
  assert.deepEqual(seen[1].out, [{ to: B, kind: 'offer', data: 'two' }]);
});
