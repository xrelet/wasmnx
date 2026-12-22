import { DEFAULT_ICE_SERVERS, MAX_BODY_BYTES, MemoryRoomStore, handleSignal } from './ldn_signal_core.mjs';

// Dev server endpoints for local wireless rooms; production uses functions/ldn on Pages.
export function createDevLdnSignalPlugin() {
  const store = new MemoryRoomStore();
  const sendJson = (res, status, body) => {
    res.statusCode = status;
    res.setHeader('Content-Type', 'application/json');
    res.setHeader('Cache-Control', 'no-store');
    res.end(JSON.stringify(body));
  };
  return {
    name: 'wasmnx-dev-ldn-signal',
    configureServer(server) {
      server.middlewares.use('/ldn/ice', (req, res) => {
        if (req.method !== 'GET') return sendJson(res, 405, { error: 'method' });
        sendJson(res, 200, { iceServers: DEFAULT_ICE_SERVERS });
      });
      server.middlewares.use('/ldn/signal', (req, res) => {
        if (req.method !== 'POST') return sendJson(res, 405, { error: 'method' });
        const chunks = [];
        let total = 0;
        let overflow = false;
        req.on('data', (chunk) => {
          total += chunk.length;
          if (total > MAX_BODY_BYTES) {
            overflow = true;
            req.destroy();
            return;
          }
          chunks.push(chunk);
        });
        req.on('end', async () => {
          if (overflow) return sendJson(res, 413, { error: 'too-large' });
          let body = null;
          try {
            body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
          } catch {
            return sendJson(res, 400, { error: 'bad-request' });
          }
          const result = await handleSignal(store, body);
          sendJson(res, result.status, result.body);
        });
      });
    },
  };
}
