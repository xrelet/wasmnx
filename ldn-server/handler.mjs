import { handleSignalRequest, resolveIceServers } from '../web/ldn_signal_core.mjs';

// Room server routes shared by the Cloudflare Worker and the Node server. `signal(body)` runs one
// signaling request and resolves to {status, body}.
//
// ALLOWED_ORIGINS is a comma separated list of sites that may use the server; empty allows any.
export function createLdnHandler({ signal, env = {}, fetchFn }) {
  const allowed = String(env.ALLOWED_ORIGINS ?? '')
    .split(',')
    .map((origin) => origin.trim())
    .filter(Boolean);

  const corsHeaders = (origin) => {
    const headers = { 'Cross-Origin-Resource-Policy': 'cross-origin', Vary: 'Origin' };
    if (allowed.length === 0) headers['Access-Control-Allow-Origin'] = '*';
    else if (origin && allowed.includes(origin)) headers['Access-Control-Allow-Origin'] = origin;
    return headers;
  };

  return async function handle(request) {
    const origin = request.headers.get('Origin');
    const cors = corsHeaders(origin);
    const json = (status, body) =>
      new Response(JSON.stringify(body), {
        status,
        headers: { ...cors, 'Content-Type': 'application/json', 'Cache-Control': 'no-store' },
      });

    if (origin && !cors['Access-Control-Allow-Origin']) return json(403, { error: 'origin' });
    if (request.method === 'OPTIONS') {
      return new Response(null, {
        status: 204,
        headers: {
          ...cors,
          'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
          'Access-Control-Allow-Headers': 'Content-Type, Accept',
          'Access-Control-Max-Age': '86400',
        },
      });
    }

    const { pathname } = new URL(request.url);
    if (pathname === '/') return json(200, { service: 'wasmnx-ldn' });
    if (pathname === '/ldn/ice') {
      if (request.method !== 'GET') return json(405, { error: 'method' });
      return json(200, { iceServers: await resolveIceServers(env, fetchFn) });
    }
    if (pathname === '/ldn/signal') {
      if (request.method !== 'POST') return json(405, { error: 'method' });
      const { status, body } = await handleSignalRequest(request, signal);
      return json(status, body);
    }
    return json(404, { error: 'not-found' });
  };
}
