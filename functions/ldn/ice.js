import { resolveIceServers } from '../../web/ldn_signal_core.mjs';

export async function onRequestGet({ env }) {
  const iceServers = await resolveIceServers(env);
  return new Response(JSON.stringify({ iceServers }), {
    headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' },
  });
}
