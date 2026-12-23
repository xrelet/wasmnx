import assert from 'node:assert/strict';
import test from 'node:test';

import {
  DEFAULT_ICE_SERVERS,
  MemoryRoomStore,
  PEER_TTL_MS,
  ROOM_PEER_LIMIT,
  applySignal,
  handleSignal,
  signalDurableRoom,
  resolveIceServers,
} from '../ldn_signal_core.mjs';
import { HttpSignalingClient } from '../src/net/signaling_client.ts';

const A = 'peer-aaaaaaaa';
const B = 'peer-bbbbbbbb';

test('peers get sequential addresses and exchange offers through mailboxes', async () => {
  const store = new MemoryRoomStore();
  const t0 = 1_000_000;
  let r = await handleSignal(store, { room: 'kart42', peer: A }, t0);
  assert.equal(r.status, 200);
  assert.deepEqual(r.body.you, { id: A, ip: 0x0a720001 });
  r = await handleSignal(store, { room: 'KART42', peer: B }, t0 + 10);
  assert.deepEqual(r.body.you, { id: B, ip: 0x0a720002 });
  assert.deepEqual(
    r.body.peers.map((p) => p.id),
    [A, B],
  );

  r = await handleSignal(store, { room: 'KART42', peer: A, out: [{ to: B, kind: 'offer', data: 'sdp-a' }] }, t0 + 20);
  assert.deepEqual(r.body.inbox, []);
  r = await handleSignal(store, { room: 'KART42', peer: B }, t0 + 30);
  assert.deepEqual(r.body.inbox, [{ from: A, kind: 'offer', data: 'sdp-a' }]);
  r = await handleSignal(store, { room: 'KART42', peer: B }, t0 + 40);
  assert.deepEqual(r.body.inbox, []);

  // leaving tells the others and an empty room is removed
  r = await handleSignal(store, { room: 'KART42', peer: B, leave: true }, t0 + 50);
  r = await handleSignal(store, { room: 'KART42', peer: A }, t0 + 60);
  assert.deepEqual(r.body.inbox, [{ from: B, kind: 'bye', data: '' }]);
  assert.deepEqual(r.body.peers, [{ id: A, ip: 0x0a720001 }]);
  await handleSignal(store, { room: 'KART42', peer: A, leave: true }, t0 + 70);
  assert.equal(store.size, 0);
});

test('rooms cap at eight players, expire silent peers and validate input', async () => {
  const store = new MemoryRoomStore();
  const t0 = 5_000_000;
  for (let i = 0; i < ROOM_PEER_LIMIT; i += 1) {
    const r = await handleSignal(store, { room: 'FULL', peer: `peer-${String(i).padStart(8, '0')}` }, t0);
    assert.equal(r.status, 200);
  }
  let r = await handleSignal(store, { room: 'FULL', peer: 'peer-latecomer' }, t0 + 1);
  assert.equal(r.status, 409);
  assert.equal(r.body.error, 'room-full');
  // everyone but peer 0 goes quiet; after the TTL the room has space and addresses are reused
  r = await handleSignal(store, { room: 'FULL', peer: 'peer-00000000' }, t0 + PEER_TTL_MS);
  r = await handleSignal(store, { room: 'FULL', peer: 'peer-latecomer' }, t0 + PEER_TTL_MS + 5);
  assert.equal(r.status, 200);
  assert.equal(r.body.you.ip, 0x0a720002);
  assert.equal(r.body.peers.length, 2);

  for (const bad of [
    { room: 'x', peer: A },
    { room: 'ROOM', peer: 'short' },
    { room: 'ROOM', peer: A, out: [{ to: B, kind: 'Offer!', data: '' }] },
    { room: 'ROOM', peer: A, out: 'nope' },
    null,
  ]) {
    const res = await handleSignal(store, bad, t0);
    assert.equal(res.status, 400);
  }
});

test('concurrent writers retry instead of losing messages', async () => {
  const inner = new MemoryRoomStore();
  let raced = false;
  const store = {
    get: (room) => inner.get(room),
    remove: (room, v) => inner.remove(room, v),
    async put(room, state, version) {
      if (!raced) {
        raced = true;
        // another poll lands between our read and write
        const other = applySignal((await inner.get(room)).state, { room, peer: B, out: [], leave: false }, 1);
        await inner.put(room, other.state, version);
      }
      return inner.put(room, state, version);
    },
  };
  const r = await handleSignal(store, { room: 'RACE', peer: A }, 2);
  assert.equal(r.status, 200);
  assert.equal(r.body.peers.length, 2);
});

test('ICE servers fall back to STUN and add TURN credentials when configured', async () => {
  assert.deepEqual(await resolveIceServers({}), DEFAULT_ICE_SERVERS);
  const calls = [];
  const fakeFetch = async (url, init) => {
    calls.push({ url, init });
    return new Response(
      JSON.stringify({ iceServers: [{ urls: ['turn:turn.example:3478'], username: 'u', credential: 'c' }] }),
      { status: 200 },
    );
  };
  const servers = await resolveIceServers({ TURN_KEY_ID: 'key', TURN_KEY_API_TOKEN: 'secret' }, fakeFetch);
  assert.equal(servers.length, DEFAULT_ICE_SERVERS.length + 1);
  assert.match(calls[0].url, /turn\/keys\/key\/credentials/);
  assert.equal(calls[0].init.headers.Authorization, 'Bearer secret');
  const failing = async () => new Response('', { status: 500 });
  assert.deepEqual(await resolveIceServers({ TURN_KEY_ID: 'k', TURN_KEY_API_TOKEN: 't' }, failing), DEFAULT_ICE_SERVERS);
});

test('HttpSignalingClient polls, delivers messages and leaves', async () => {
  const store = new MemoryRoomStore();
  const fetchFn = async (_url, init) => {
    const result = await handleSignal(store, JSON.parse(init.body));
    return new Response(JSON.stringify(result.body), { status: result.status });
  };
  const options = { fetchFn, fastIntervalMs: 5, slowIntervalMs: 5 };
  const a = new HttpSignalingClient('LOBBY', A, options);
  const b = new HttpSignalingClient('LOBBY', B, options);
  const got = [];
  let aSnap = null;
  let bSnap = null;
  const noop = () => {};
  a.start({ onSnapshot: (s) => (aSnap = s), onMessage: noop, onError: noop });
  b.start({ onSnapshot: (s) => (bSnap = s), onMessage: (m) => got.push(m), onError: noop });
  const deadline = Date.now() + 2000;
  while ((!aSnap || aSnap.peers.length === 0 || !bSnap) && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 5));
  }
  assert.equal(aSnap.self.ip, 0x0a720001);
  assert.deepEqual(aSnap.peers, [{ id: B, ip: 0x0a720002 }]);
  a.send(B, 'offer', 'hello');
  while (got.length === 0 && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 5));
  }
  assert.deepEqual(got, [{ from: A, kind: 'offer', data: 'hello' }]);
  a.stop();
  b.stop();
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(store.size, 0);
});

test('durable rooms are kept apart and share one object per room', async () => {
  const rooms = new Map();
  const namespace = {
    idFromName: (name) => name,
    get(id) {
      if (!rooms.has(id)) rooms.set(id, new MemoryRoomStore());
      return { signal: (body) => handleSignal(rooms.get(id), body) };
    },
  };
  await signalDurableRoom(namespace, { room: 'kart42', peer: 'peer-aaaaaaaa' });
  const same = await signalDurableRoom(namespace, { room: 'KART42', peer: 'peer-bbbbbbbb' });
  const other = await signalDurableRoom(namespace, { room: 'SPLAT1', peer: 'peer-cccccccc' });
  assert.equal(same.body.peers.length, 2);
  assert.equal(other.body.peers.length, 1);
  assert.deepEqual([...rooms.keys()], ['KART42', 'SPLAT1']);
  assert.equal((await signalDurableRoom(namespace, { room: '!' })).status, 400);
});
