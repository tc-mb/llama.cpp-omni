// Cross-origin isolation for static hosts that cannot set response headers.
//
// WebGPU and wllama's pthread pool both need `crossOriginIsolated`. A host like
// GitHub Pages has no way to send COOP/COEP, so this worker adds them to
// same-origin navigations and the page reloads itself once (bounded by `coi` in
// the query string). `npm start` sets the real headers, so it never gets here.

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', event => event.waitUntil(self.clients.claim()));

self.addEventListener('fetch', event => {
  if (event.request.mode !== 'navigate') return;

  const url = new URL(event.request.url);
  if (url.origin !== self.location.origin) return;

  event.respondWith(fetch(event.request).then(response => {
    const headers = new Headers(response.headers);
    headers.set('Cross-Origin-Opener-Policy', 'same-origin');
    headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
    return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
  }));
});
