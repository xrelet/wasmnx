import { MAX_BODY_BYTES, signalDurableRoom } from '../../web/ldn_signal_core.mjs';

// Room signaling for local wireless play. Needs the Durable Object of ldn-server bound as LDN_ROOM
// (see wrangler.toml); without it the endpoint answers 503 and the client reports rooms as
// unavailable.
function json(status, body) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' },
  });
}

export async function onRequestPost({ request, env }) {
  if (!env.LDN_ROOM) return json(503, { error: 'rooms-unavailable' });
  const length = Number(request.headers.get('Content-Length') ?? '0');
  if (length > MAX_BODY_BYTES) return json(413, { error: 'too-large' });
  let body;
  try {
    const text = await request.text();
    if (text.length > MAX_BODY_BYTES) return json(413, { error: 'too-large' });
    body = JSON.parse(text);
  } catch {
    return json(400, { error: 'bad-request' });
  }
  const result = await signalDurableRoom(env.LDN_ROOM, body);
  return json(result.status, result.body);
}
