// Офлайн-кэш приложения + заголовки для работы на нескольких ядрах
const CACHE = 'mini-ai-v4';
const SHELL = ['./', 'index.html', 'app.js', 'stt-worker.js', 'img-worker.js', 'manifest.webmanifest', 'icon.png'];
self.addEventListener('install', e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)).then(() => self.skipWaiting())));
self.addEventListener('activate', e => e.waitUntil(
  Promise.all(['mini-ai-v1', 'mini-ai-v2', 'mini-ai-v3'].map(k => caches.delete(k))).then(() => self.clients.claim())));
self.addEventListener('fetch', e => {
  const req = e.request, url = new URL(req.url);
  const own = url.origin === location.origin, cdn = url.hostname === 'cdn.jsdelivr.net';
  // модели с huggingface.co кэшируют сами библиотеки
  if (req.method !== 'GET' || (!own && !cdn)) return;
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    let res;
    if (cdn) {
      res = await cache.match(req);
      if (!res) { res = await fetch(req); if (res.ok) await cache.put(req, res.clone()); }
      return res;
    }
    try { res = await fetch(req.url, { cache: 'no-cache' }); if (res.ok) await cache.put(req, res.clone()); }
    catch { res = await cache.match(req, { ignoreSearch: true }); if (!res) return Response.error(); }
    const headers = new Headers(res.headers);
    headers.set('Cross-Origin-Opener-Policy', 'same-origin');
    headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
    return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
  })());
});
