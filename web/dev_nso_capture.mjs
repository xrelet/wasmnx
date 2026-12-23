import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const THIS_DIR = path.dirname(fileURLToPath(import.meta.url));
const DEV_CAPTURE_ROOT = path.resolve(
  process.env.WASMNX_DEV_CAPTURE_DIR || path.join(THIS_DIR, '../dev_captures'),
);
const MAX_BYTES = 512 * 1024 * 1024;

function sendJson(res, status, body) {
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json');
  res.end(JSON.stringify(body));
}

function sanitizeSegment(raw, fallback) {
  const cleaned = String(raw || '')
    .replace(/[^A-Za-z0-9._-]+/g, '_')
    .replace(/^\.+/, '')
    .slice(0, 96);
  return cleaned.length > 0 ? cleaned : fallback;
}

export function createDevNsoCapturePlugin() {
  return {
    name: 'wasmnx-dev-nso-capture',
    configureServer(server) {
      server.middlewares.use('/__dev/capture-nso', (req, res) => {
        if (req.method !== 'POST') {
          sendJson(res, 405, { ok: false, error: 'Method not allowed' });
          return;
        }
        const session = sanitizeSegment(req.headers['x-wasmnx-session'], 'session');
        const filename = sanitizeSegment(req.headers['x-wasmnx-filename'], 'module.nso');
        // A dump grows while the game runs, everything else is one file per request.
        const append = req.headers['x-wasmnx-append'] === '1';
        const targetDir = path.resolve(DEV_CAPTURE_ROOT, session);
        if (!targetDir.startsWith(DEV_CAPTURE_ROOT + path.sep)) {
          sendJson(res, 400, { ok: false, error: 'Invalid session path' });
          return;
        }

        const chunks = [];
        let total = 0;
        let overflowed = false;

        req.on('data', (chunk) => {
          total += chunk.length;
          if (total > MAX_BYTES) {
            overflowed = true;
            req.destroy();
            return;
          }
          chunks.push(chunk);
        });
        req.on('end', () => {
          if (overflowed) {
            sendJson(res, 413, { ok: false, error: 'Payload exceeds 512 MiB limit' });
            return;
          }
          try {
            fs.mkdirSync(targetDir, { recursive: true });
            const outPath = path.join(targetDir, filename);
            fs.writeFileSync(outPath, Buffer.concat(chunks), { flag: append ? 'a' : 'w' });
            sendJson(res, 200, {
              ok: true,
              session,
              filename,
              savedPath: `dev_captures/${session}/${filename}`,
              bytes: total,
            });
          } catch (err) {
            sendJson(res, 500, { ok: false, error: err instanceof Error ? err.message : String(err) });
          }
        });
      });
    },
  };
}
