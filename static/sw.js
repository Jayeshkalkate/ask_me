// static/sw.js - Service Worker for offline support
const CACHE_NAME = 'ask-me-v8'; // v8 refreshes the aubergine theme assets.
// Changing the cache name forces installed clients to fetch updated CSS.
// Earlier v3 also accidentally precached a redirected response for "/"
// (a login-gated route -> 302 -> login page), which Chrome refuses to replay
// for navigation requests. The active cache no longer includes that route.
const STATIC_ASSETS = [
  // NOTE: '/' is intentionally NOT precached. It's a @login_required route
  // that 302-redirects to /account/login/ when logged out, and a fetch()
  // that follows that redirect produces a Response with `redirected: true`
  // — which a service worker is not allowed to hand back for a navigation
  // request. Precaching any auth-gated or otherwise-redirecting route will
  // reproduce this bug. Only precache things that always return a plain 200.
  '/offline.html',
  '/static/img/ASK_ME_Logo.png',

  // Core app / offline-storage scripts
  '/static/css/askme-ui.css',
  '/static/js/csrf.js',
  '/static/js/db.js',
  '/static/js/pwa.js',
  '/static/js/field-lookup.js',

  // Offline queueing (no on-device OCR anymore — see offline-processor.js
  // header comment. Real text extraction happens server-side via Gemini
  // once the file syncs back online.)
  '/static/js/offline-processor.js',

  'https://cdn.tailwindcss.com',
  'https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css',
  'https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600;6..72,700&family=Public+Sans:wght@400;500;600;700&display=swap'
];

// Install event - cache static assets
self.addEventListener('install', event => {
  event.waitUntil(
    caches.open(CACHE_NAME)
      .then(cache => {
        console.log('Caching static assets...');
        // Cache assets individually so one missing/renamed file (e.g. if
        // vendor files haven't been added yet) doesn't fail the whole install.
        // redirect: 'manual' means we store an opaqueredirect (unusable but
        // harmless) instead of silently following a redirect and caching
        // someone else's page under this URL - belt-and-braces alongside
        // simply not listing redirect-prone routes above.
        return Promise.all(
          STATIC_ASSETS.map(url =>
            fetch(url, { redirect: 'manual' })
              .then(response => cache.put(url, response))
              .catch(err => {
                console.warn('Skipping uncacheable asset:', url, err);
              })
          )
        );
      })
      .then(() => self.skipWaiting())
  );
});

// Activate event - clean old caches
self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys().then(cacheNames => {
      return Promise.all(
        cacheNames
          .filter(name => name !== CACHE_NAME)
          .map(name => caches.delete(name))
      );
    }).then(() => self.clients.claim())
  );
});

// Fetch event
self.addEventListener('fetch', event => {
  // Skip non-GET requests
  if (event.request.method !== 'GET') {
    event.respondWith(fetch(event.request));
    return;
  }

  // Skip API calls - they need network (document processing itself now
  // happens client-side via offline-processor.js, so this only affects
  // sync/backup/admin calls, not core OCR functionality)
  if (event.request.url.includes('/api/') ||
      event.request.url.includes('/account/') ||
      event.request.url.includes('/admin/')) {
    event.respondWith(fetch(event.request).catch(() => {
      return new Response(JSON.stringify({
        error: 'Network connection required for this operation',
        offline: true
      }), {
        headers: { 'Content-Type': 'application/json' }
      });
    }));
    return;
  }

  // Full-page navigations (typing the URL, following a link, opening the
  // PWA): ALWAYS go to the network first. These routes are login-gated and
  // change per-user/per-session, so they must never be answered from a
  // stale cache - and a service worker must never respond to a navigation
  // with a redirected Response (see CACHE_NAME comment above). Only fall
  // back to the offline page when the network genuinely fails.
  if (event.request.mode === 'navigate') {
    event.respondWith(
      fetch(event.request).catch(() => caches.match('/offline.html'))
    );
    return;
  }

  // For static assets - cache first, but never serve a redirected response
  // (defensive check in case a redirect-prone URL ever ends up cached).
  event.respondWith(
    caches.match(event.request)
      .then(cachedResponse => {
        if (cachedResponse && !cachedResponse.redirected) {
          return cachedResponse;
        }
        return fetch(event.request)
          .then(response => {
            // Cache successful, non-redirected responses only.
            if (response && response.status === 200 && !response.redirected) {
              const clone = response.clone();
              caches.open(CACHE_NAME).then(cache => {
                cache.put(event.request, clone);
              });
            }
            return response;
          })
          .catch(() => {
            // Offline fallback
            const acceptHeader = event.request.headers.get('accept') || '';
            if (acceptHeader.includes('text/html')) {
              return caches.match('/offline.html');
            }
            return new Response('Offline - Please check your connection', {
              status: 503,
              statusText: 'Service Unavailable'
            });
          });
      })
  );
});

// Background Sync — fires automatically when connectivity returns, if the
// browser supports SyncManager (registered from pwa.js). Tells all open
// clients to run offlineProcessor.syncPendingDocuments().
self.addEventListener('sync', event => {
  if (event.tag === 'sync-documents') {
    event.waitUntil(
      self.clients.matchAll().then(clients => {
        clients.forEach(client => {
          client.postMessage({ type: 'RUN_DOCUMENT_SYNC' });
        });
      })
    );
  }
});

// Handle messages from the page (e.g. offline-processor.js could notify
// the SW that a document was queued, purely informational)
self.addEventListener('message', event => {
  if (event.data && event.data.type === 'PROCESS_DOCUMENT') {
    const { id } = event.data;
    if (event.ports && event.ports[0]) {
      event.ports[0].postMessage({
        type: 'PROCESSING_QUEUED',
        id: id,
        message: 'Document queued for processing when online'
      });
    }
  }
});
