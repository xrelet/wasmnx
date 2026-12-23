import { handleSignalRequest, signalDurableRoom } from '../../web/ldn_signal_core.mjs';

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
  const { status, body } = await handleSignalRequest(request, (message) => signalDurableRoom(env.LDN_ROOM, message));
  return json(status, body);
}
