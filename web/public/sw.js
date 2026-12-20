// WasmNX Service Worker (COOP/COEP-safe offline shell cache)
const CACHE_NAME = 'wasmnx-shell-v1';

const PRECACHE_URLS = [
  '/',
  '/manifest.webmanifest',
  '/icons/icon.svg',
  '/icons/icon-192.png',
  '/icons/icon-512.png',
  '/audio/pcm_worklet.js',
];

function withIsolationHeaders(response) {
  if (!response || response.type === 'opaque' || response.status === 0) {
    return response;
  }
  const headers = new Headers(response.headers);
  if (!headers.has('Cross-Origin-Opener-Policy')) {
    headers.set('Cross-Origin-Opener-Policy', 'same-origin');
  }
  if (!headers.has('Cross-Origin-Embedder-Policy')) {
    headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
  }
  if (!headers.has('Cross-Origin-Resource-Policy')) {
    headers.set('Cross-Origin-Resource-Policy', 'same-origin');
  }
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

function shouldSkipPath(pathname) {
  return (
    pathname.startsWith('/@') ||
    pathname.startsWith('/__dev') ||
    pathname.startsWith('/node_modules') ||
    pathname.startsWith('/src/')
  );
}

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) =>
        Promise.all(
          PRECACHE_URLS.map((url) =>
            fetch(url, { cache: 'no-cache' })
              .then((res) => (res.ok ? cache.put(url, withIsolationHeaders(res)) : undefined))
              .catch(() => undefined),
          ),
        ),
      )
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))),
      )
      .then(() => self.clients.claim()),
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (shouldSkipPath(url.pathname)) return;

  // Network-first so fresh deploys and WASM builds apply immediately,
  // with COOP/COEP-isolated cache fallback for offline PWA launches.
  event.respondWith(
    fetch(req)
      .then((networkRes) => {
        if (networkRes && networkRes.ok && networkRes.status === 200) {
          const isShellAsset =
            req.mode === 'navigate' ||
            url.pathname === '/' ||
            url.pathname.startsWith('/assets/') ||
            url.pathname.startsWith('/wasm/') ||
            url.pathname.startsWith('/audio/') ||
            url.pathname.startsWith('/icons/') ||
            url.pathname === '/manifest.webmanifest';
          if (isShellAsset) {
            const copy = networkRes.clone();
            caches.open(CACHE_NAME).then((cache) => {
              void cache.put(req, withIsolationHeaders(copy));
            });
          }
        }
        return networkRes;
      })
      .catch(async () => {
        const cached = await caches.match(req);
        if (cached) {
          return withIsolationHeaders(cached);
        }
        if (req.mode === 'navigate') {
          const fallback = await caches.match('/');
          if (fallback) {
            return withIsolationHeaders(fallback);
          }
        }
        return Response.error();
      }),
  );
});
