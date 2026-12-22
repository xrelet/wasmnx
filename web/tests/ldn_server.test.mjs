import assert from 'node:assert/strict';
import test from 'node:test';

import { createLdnServer } from '../../ldn-server/server.mjs';
import { MemoryRoomStore, PEER_TTL_MS, handleSignal } from '../ldn_signal_core.mjs';

const SITE = 'https://play.example';

async function withServer(env, run) {
  const server = createLdnServer(env);
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  try {
    await run(`http://127.0.0.1:${server.address().port}`);
  } finally {
    server.closeAllConnections();
    await new Promise((resolve) => server.close(resolve));
  }
}

const signal = (base, body, headers = {}) =>
  fetch(`${base}/ldn/signal`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Origin: SITE, ...headers },
    body: typeof body === 'string' ? body : JSON.stringify(body),
  });

test('the standalone server introduces two peers across origins', async () => {
  await withServer({}, async (base) => {
    const preflight = await fetch(`${base}/ldn/signal`, {
      method: 'OPTIONS',
      headers: { Origin: SITE, 'Access-Control-Request-Method': 'POST' },
    });
    assert.equal(preflight.status, 204);
    assert.equal(preflight.headers.get('access-control-allow-origin'), '*');
    assert.match(preflight.headers.get('access-control-allow-headers'), /Content-Type/);

    const a = await signal(base, { room: 'KART42', peer: 'peer-aaaaaaaa' });
    assert.equal(a.headers.get('access-control-allow-origin'), '*');
    assert.equal(a.headers.get('cross-origin-resource-policy'), 'cross-origin');
    const out = [{ to: 'peer-aaaaaaaa', kind: 'offer', data: 'sdp' }];
    await signal(base, { room: 'KART42', peer: 'peer-bbbbbbbb', out });
    const reply = await (await signal(base, { room: 'KART42', peer: 'peer-aaaaaaaa' })).json();
    assert.equal(reply.peers.length, 2);
    assert.deepEqual(reply.inbox, [{ from: 'peer-bbbbbbbb', kind: 'offer', data: 'sdp' }]);

    const ice = await (await fetch(`${base}/ldn/ice`)).json();
    assert.ok(ice.iceServers.length > 0);
    assert.equal((await fetch(`${base}/other`)).status, 404);
    assert.equal((await fetch(`${base}/ldn/signal`)).status, 405);
    assert.equal((await signal(base, '{')).status, 400);
    assert.equal((await signal(base, 'x'.repeat(300 * 1024))).status, 413);
  });
});

test('ALLOWED_ORIGINS limits which sites can use the server', async () => {
  await withServer({ ALLOWED_ORIGINS: `https://a.example, ${SITE}` }, async (base) => {
    const body = { room: 'KART42', peer: 'peer-aaaaaaaa' };
    const ok = await signal(base, body);
    assert.equal(ok.status, 200);
    assert.equal(ok.headers.get('access-control-allow-origin'), SITE);
    const refused = await signal(base, body, { Origin: 'https://other.example' });
    assert.equal(refused.status, 403);
    assert.equal(refused.headers.get('access-control-allow-origin'), null);
  });
});

test('rooms whose players all vanished are swept', async () => {
  const store = new MemoryRoomStore();
  await handleSignal(store, { room: 'GONE', peer: 'peer-aaaaaaaa' }, 1000);
  await handleSignal(store, { room: 'BUSY', peer: 'peer-bbbbbbbb' }, 1000 + PEER_TTL_MS);
  store.sweep(1001 + PEER_TTL_MS);
  assert.equal(store.size, 1);
  assert.ok((await store.get('BUSY')).state);
});
