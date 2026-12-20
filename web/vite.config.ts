import { defineConfig, type Plugin } from 'vite';
import { loadOrCreateDevHttpsOptions } from './dev_https.mjs';

function crossOriginIsolationPlugin(): Plugin {
  const applyHeaders = (
    res: { setHeader(name: string, value: string): void },
  ): void => {
    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
    res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
    res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
  };

  return {
    name: 'wasmnx-cross-origin-isolation',
    configureServer(server) {
      server.middlewares.use((_req, res, next) => {
        applyHeaders(res);
        next();
      });
    },
    configurePreviewServer(server) {
      server.middlewares.use((_req, res, next) => {
        applyHeaders(res);
        next();
      });
    },
  };
}

const httpsOptions = loadOrCreateDevHttpsOptions();

export default defineConfig({
  plugins: [crossOriginIsolationPlugin()],
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    ...(httpsOptions ? { https: httpsOptions } : {}),
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
  preview: {
    host: '127.0.0.1',
    port: 4173,
    strictPort: true,
    ...(httpsOptions ? { https: httpsOptions } : {}),
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
  worker: {
    format: 'es',
  },
  build: {
    target: 'es2023',
    sourcemap: true,
    outDir: 'dist',
    emptyOutDir: true,
  },
});
