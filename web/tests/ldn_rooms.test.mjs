import assert from 'node:assert/strict';
import test from 'node:test';

import { LdnServerStore, normalizeServerUrl } from '../src/net/ldn_servers.ts';
import { CHAT_MAX_TEXT, RoomChat } from '../src/net/room_chat.ts';
import { jpegSize, PeerImages } from '../src/net/room_images.ts';
import { RoomNotices } from '../src/net/room_notices.ts';

function memoryStorage(initial = {}) {
  const data = new Map(Object.entries(initial));
  return {
    getItem: (key) => data.get(key) ?? null,
    setItem: (key, value) => void data.set(key, value),
  };
}

test('room server addresses are normalized and must be secure', () => {
  assert.equal(normalizeServerUrl(' ldn.example.com/ '), 'https://ldn.example.com');
  assert.equal(normalizeServerUrl('https://example.com/rooms/?x=1#y'), 'https://example.com/rooms');
  assert.equal(normalizeServerUrl('http://localhost:8787'), 'http://localhost:8787');
  assert.equal(normalizeServerUrl('http://ldn.example.com'), null);
  assert.equal(normalizeServerUrl('javascript:alert(1)'), null);
  assert.equal(normalizeServerUrl('https://user:pw@example.com'), null);
  assert.equal(normalizeServerUrl(''), null);
});

test('room servers can be added, selected and removed, and survive a reload', () => {
  const storage = memoryStorage();
  const store = new LdnServerStore(storage);
  assert.deepEqual(store.snapshot(), { servers: [], active: null });
  assert.equal(store.add('one.example'), 'https://one.example');
  store.add('https://two.example/');
  store.add('two.example');
  assert.equal(store.add('http://three.example'), null);
  store.select('https://one.example');
  store.select('https://unknown.example');
  const expected = { servers: ['https://one.example', 'https://two.example'], active: 'https://one.example' };
  assert.deepEqual(store.snapshot(), expected);
  assert.deepEqual(new LdnServerStore(storage).snapshot(), expected);
  store.remove('https://one.example');
  assert.deepEqual(store.snapshot(), { servers: ['https://two.example'], active: null });
  const broken = new LdnServerStore(memoryStorage({ 'wasmnx.ldnServers': '{"servers":[1,"ftp://x"],"active":"ftp://x"}' }));
  assert.deepEqual(broken.snapshot(), { servers: [], active: null });
});

function pair() {
  let time = 0;
  const chats = {};
  const make = (self, other) =>
    new RoomChat((to, text) => {
      if (to !== other) return false;
      chats[other].receive(self, text);
      return true;
    }, () => time);
  chats.a = make('a', 'b');
  chats.b = make('b', 'a');
  chats.a.setProfile({ name: 'Ann', game: null, titleId: null, avatar: null, icon: null });
  chats.b.setProfile({ name: 'Bo', game: 'Kart', titleId: '0100152000022000', avatar: null, icon: null });
  chats.a.peerUp({ id: 'b', ip: 2 });
  chats.b.peerUp({ id: 'a', ip: 1 });
  chats.a.setProfile({ name: 'Ann', game: 'Kart', titleId: null, avatar: null, icon: null });
  return { ...chats, advance: (ms) => (time += ms) };
}

test('players see names, games and messages', () => {
  const { a, b } = pair();
  assert.deepEqual(a.snapshot().profiles.get('b'), { name: 'Bo', game: 'Kart', titleId: '0100152000022000', avatar: null, icon: null });
  assert.deepEqual(b.snapshot().profiles.get('a'), { name: 'Ann', game: 'Kart', titleId: null, avatar: null, icon: null });
  assert.equal(a.say('  hello\n there '), true);
  assert.equal(a.say('   '), false);
  assert.deepEqual(
    b.snapshot().messages.map(({ peerId, name, text }) => ({ peerId, name, text })),
    [{ peerId: 'a', name: 'Ann', text: 'hello  there' }],
  );
  assert.equal(a.snapshot().messages[0].peerId, null);
  b.peerDown('a');
  assert.equal(b.snapshot().profiles.size, 0);
});

const image = (seed, size) => btoa(seed.repeat(size)).slice(0, Math.floor(size / 4) * 4);
const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

test('pictures arrive in parts, once, and only when the title is unknown here', async () => {
  const chats = {};
  const sent = { a: [], b: [] };
  const make = (self, other) =>
    new RoomChat((to, text) => {
      sent[self].push(JSON.parse(text).t);
      chats[other].receive(self, text);
      return true;
    }, () => 0, async (data) => `redrawn:${data}`);
  chats.a = make('a', 'b');
  chats.b = make('b', 'a');
  const profile = { name: 'Ann', game: 'Kart', titleId: '0100152000022000', avatar: image('x', 40_000), icon: image('y', 20_000) };
  chats.b.knowsTitle = () => true;
  chats.a.setProfile(profile);
  chats.a.peerUp({ id: 'b', ip: 2 });
  chats.b.peerUp({ id: 'a', ip: 1 });
  await settle();
  const seen = () => chats.b.snapshot().profiles.get('a');
  assert.equal(seen().avatar, `redrawn:${profile.avatar}`);
  assert.equal(seen().icon, null);
  assert.equal(sent.a.filter((t) => t === 'part').length, 3);

  chats.a.setProfile({ ...profile, name: 'Anna' });
  assert.deepEqual([seen().name, seen().avatar], ['Anna', `redrawn:${profile.avatar}`]);
  assert.equal(sent.b.filter((t) => t === 'get').length, 1, 'an unchanged picture is not sent again');

  chats.b.knowsTitle = () => false;
  chats.a.setProfile({ ...profile, avatar: null });
  await settle();
  assert.deepEqual([seen().avatar, seen().icon], [null, `redrawn:${profile.icon}`]);
});

test('unrequested, oversized or misordered picture parts are dropped', () => {
  const images = new PeerImages();
  const part = { kind: 'avatar', key: 'k', at: 0, of: 2, data: 'abcd' };
  assert.equal(images.receive(part), null);
  images.request('avatar', 'k');
  assert.equal(images.receive(part), null);
  assert.equal(images.receive({ ...part, at: 1 }).image, 'abcdabcd');
  images.request('avatar', 'k');
  images.receive({ ...part, of: 5000 });
  assert.equal(images.receive({ ...part, of: 1 }), null, 'a bad part ends the transfer');
  for (let i = 0; i < 3; i += 1) assert.equal(images.parts('icon', 'k', 'abcd').length, 1);
  assert.equal(images.parts('icon', 'k', 'abcd').length, 0);
});

test('picture dimensions are read before decoding', () => {
  const frame = [0xff, 0xc0, 0, 17, 8, 1, 0, 2, 0, 3, 0, 0, 0];
  assert.deepEqual(jpegSize(new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0, 4, 0, 0, ...frame])), [512, 256]);
  assert.equal(jpegSize(new Uint8Array([0x89, 0x50, ...frame])), null);
  assert.equal(jpegSize(new Uint8Array([0xff, 0xd8])), null);
});

test('a profile sent before the other side is ready is asked for again', () => {
  const chats = {};
  const make = (self, other) =>
    new RoomChat((to, text) => {
      chats[other].receive(self, text);
      return to === other;
    });
  chats.a = make('a', 'b');
  chats.b = make('b', 'a');
  chats.a.setProfile({ name: 'Ann', game: null, titleId: null, avatar: null, icon: null });
  chats.a.peerUp({ id: 'b', ip: 2 });
  assert.equal(chats.b.snapshot().profiles.size, 0);
  chats.b.peerUp({ id: 'a', ip: 1 });
  assert.equal(chats.b.snapshot().profiles.get('a').name, 'Ann');
});

test('chat input from peers is bounded', () => {
  const { a, b, advance } = pair();
  b.receive('stranger', '{"t":"msg","text":"hi"}');
  b.receive('a', 'not json');
  b.receive('a', 'null');
  assert.equal(b.snapshot().messages.length, 0);
  advance(60_000);
  for (let i = 0; i < 50; i += 1) b.receive('a', JSON.stringify({ t: 'msg', text: `m${i}` }));
  assert.equal(b.snapshot().messages.length, 10);
  advance(60_000);
  a.say('x'.repeat(CHAT_MAX_TEXT * 2));
  assert.equal(b.snapshot().messages.at(-1).text.length, CHAT_MAX_TEXT);
});

test('room notices show for a few seconds, click once per message, and remember their settings', (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const storage = memoryStorage();
  let clicks = 0;
  const notices = new RoomNotices(storage, () => (clicks += 1));
  notices.online('Luigi');
  notices.message('Luigi', 'hello');
  assert.deepEqual(
    notices.snapshot().notices.map(({ name, text }) => [name, text]),
    [['Luigi', null], ['Luigi', 'hello']],
  );
  assert.equal(clicks, 1);
  t.mock.timers.tick(6000);
  assert.deepEqual(notices.snapshot().notices, []);
  notices.configure({ overlay: false });
  notices.message('Luigi', 'hidden');
  assert.deepEqual(notices.snapshot().notices, []);
  assert.equal(clicks, 2);
  notices.configure({ sound: false });
  notices.message('Luigi', 'silent');
  assert.equal(clicks, 2);
  const { overlay, sound } = new RoomNotices(storage, () => {}).snapshot();
  assert.deepEqual({ overlay, sound }, { overlay: false, sound: false });
});
