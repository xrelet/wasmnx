import { createServer } from 'node:http';
import { pathToFileURL } from 'node:url';
import { MAX_BODY_BYTES, MemoryRoomStore, handleSignal } from '../web/ldn_signal_core.mjs';
import { createLdnHandler } from './handler.mjs';

const SWEEP_INTERVAL_MS = 60_000;

async function readBody(req) {
  const chunks = [];
  let total = 0;
  for await (const chunk of req) {
    total += chunk.length;
    if (total > MAX_BODY_BYTES) return null;
    chunks.push(chunk);
  }
  return Buffer.concat(chunks);
}

// Standalone room server. Rooms live in memory.
export function createLdnServer(env = process.env) {
  const store = new MemoryRoomStore();
  const handle = createLdnHandler({ signal: (body) => handleSignal(store, body), env });
  const server = createServer(async (req, res) => {
    try {
      const hasBody = req.method !== 'GET' && req.method !== 'HEAD';
      const body = hasBody ? await readBody(req) : undefined;
      if (body === null) {
        res.writeHead(413, { Connection: 'close' }).end();
        return;
      }
      const response = await handle(
        new Request(new URL(req.url ?? '/', 'http://localhost'), {
          method: req.method,
          headers: Object.entries(req.headers).flatMap(([name, value]) =>
            value === undefined ? [] : [[name, String(value)]],
          ),
          body,
        }),
      );
      res.writeHead(response.status, Object.fromEntries(response.headers));
      res.end(Buffer.from(await response.arrayBuffer()));
    } catch {
      if (!res.headersSent) res.writeHead(400);
      res.end();
    }
  });
  const sweep = setInterval(() => store.sweep(), SWEEP_INTERVAL_MS);
  sweep.unref();
  server.on('close', () => clearInterval(sweep));
  return server;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const port = Number(process.env.PORT ?? 8787);
  const host = process.env.HOST ?? '127.0.0.1';
  const server = createLdnServer();
  server.listen(port, host, () => console.log(`WasmNX room server on http://${host}:${port}`));
  for (const signal of ['SIGINT', 'SIGTERM']) {
    process.on(signal, () => {
      server.close();
      server.closeAllConnections();
    });
  }
}
