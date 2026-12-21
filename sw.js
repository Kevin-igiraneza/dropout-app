/**
 * Service worker: saves the app and the model on the phone the first time,
 * so the app opens instantly and works with no internet afterwards.
 */
const CACHE_NAME = "dropout-app-v3";
const APP_FILES = ["./", "./index.html", "./model-1.json", "./model-2.json", "./manifest.webmanifest", "./icon-192.png", "./icon-512.png"];

// Install: download every app file into the cache
self.addEventListener("install", event => {
  event.waitUntil(caches.open(CACHE_NAME).then(cache => cache.addAll(APP_FILES)));
  self.skipWaiting();
});

// Activate: delete caches from older versions of the app
self.addEventListener("activate", event => {
  event.waitUntil(caches.keys().then(names =>
    Promise.all(names.filter(n => n !== CACHE_NAME).map(n => caches.delete(n)))));
  self.clients.claim();
});

// Fetch: answer from the cache first, fall back to the network (e.g. Google Fonts)
self.addEventListener("fetch", event => {
  event.respondWith(caches.match(event.request).then(cached => cached || fetch(event.request).then(response => {
    if (event.request.url.startsWith("https://fonts.")) {
      const copy = response.clone();
      caches.open(CACHE_NAME).then(cache => cache.put(event.request, copy));
    }
    return response;
  })));
});
