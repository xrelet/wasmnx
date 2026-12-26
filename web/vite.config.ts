import { defineConfig, loadEnv, type Plugin } from 'vite';
import { readPackageVersion, resolveBuildInfo } from './build_info.mjs';
import { loadOrCreateDevHttpsOptions } from './dev_https.mjs';
import { createDevLdnSignalPlugin } from './dev_ldn_signal.mjs';
import { createDevNsoCapturePlugin } from './dev_nso_capture.mjs';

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

function siteUrlMetaPlugin(rawUrl: string): Plugin {
  const origin = (rawUrl.trim() || 'https://wasmnx.pages.dev').replace(/\/+$/, '');
  return {
    name: 'wasmnx-site-url-meta',
    transformIndexHtml(html) {
      return html.replaceAll('__WASMNX_SITE_URL__', origin);
    },
  };
}

export default defineConfig(({ command, mode }) => {
  const isServe = command === 'serve';
  const httpsOptions = isServe ? loadOrCreateDevHttpsOptions() : null;
  const env = loadEnv(mode, '.', '');
  const siteUrl = env.WASMNX_SITE_URL || 'https://wasmnx.pages.dev';
  const buildInfo = resolveBuildInfo(isServe, env);

  return {
    define: {
      __WASMNX_VERSION__: JSON.stringify(readPackageVersion()),
      __WASMNX_BUILD_LABEL__: JSON.stringify(buildInfo.label),
      __WASMNX_BUILD_TITLE__: JSON.stringify(buildInfo.title),
    },
    plugins: [
      siteUrlMetaPlugin(siteUrl),
      crossOriginIsolationPlugin(),
      ...(isServe ? [createDevNsoCapturePlugin(), createDevLdnSignalPlugin()] : []),
    ],
    esbuild: {
      jsx: 'automatic',
      jsxImportSource: 'preact',
    },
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
  };
});
