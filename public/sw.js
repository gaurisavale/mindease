// MindEase service worker: after the first visit the app, MindEase-GPT and the classifier are kept on the
// device, so the chat keeps working in airplane mode. Pages: network first, cached copy when offline.
// Everything else (scripts, model files): cached copy first, refreshed in the background.
const CACHE = 'mindease-v14';
self.addEventListener('install', (e) => { self.skipWaiting(); e.waitUntil(caches.open(CACHE).then((c) => c.add('./').catch(() => {}))); });
self.addEventListener('activate', (e) => e.waitUntil((async () => {
  for (const k of await caches.keys()) if (k !== CACHE) await caches.delete(k);
  await self.clients.claim();
})()));
self.addEventListener('fetch', (e) => {
  const req = e.request;
  const url = new URL(req.url);
  if (req.method !== 'GET' || url.origin !== location.origin || url.pathname.includes('/api/')) return;
  if (req.cache === 'reload' || req.cache === 'no-store') return; // explicit cache bypass (e.g. bench cold start)
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const fresh = fetch(req).then((r) => { if (r.ok) cache.put(req, r.clone()); return r; });
    if (req.mode === 'navigate') return fresh.catch(async () => (await cache.match(req, { ignoreSearch: true })) || cache.match('./'));
    const hit = await cache.match(req);
    if (hit) { e.waitUntil(fresh.catch(() => {})); return hit; }
    return fresh;
  })());
});
