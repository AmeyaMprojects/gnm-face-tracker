// Adds cross-origin isolation headers (COOP/COEP) on hosts like GitHub Pages
// that can't set them. Isolation enables SharedArrayBuffer, which the
// multi-threaded LiteRT runtime needs.
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
  if (new URL(req.url).origin !== self.location.origin) return;
  event.respondWith((async () => {
    const res = await fetch(req);
    if (res.status === 0) return res;
    const headers = new Headers(res.headers);
    headers.set('Cross-Origin-Opener-Policy', 'same-origin');
    headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
    headers.set('Cross-Origin-Resource-Policy', 'same-origin');
    return new Response(res.body, {
      status: res.status, statusText: res.statusText, headers,
    });
  })());
});
