// static/js/pwa.js - PWA registration and offline support
//
// Load order required in your base template, BEFORE this file:
//   <script src="/static/js/csrf.js"></script>
//   <script src="/static/js/db.js"></script>
//   <script src="/static/js/offline-processor.js"></script>
//   <script src="/static/js/pwa.js"></script>
//
// NOTE: db.js/offline-processor.js attach to `window.offlineStorage` /
// `window.offlineProcessor` as plain globals (not ES modules), so this file
// reads them directly instead of using `import()` — the previous version's
// `await import('./db.js')` calls never worked in a plain <script> setup.

class PWAHandler {
  constructor() {
    this.swRegistration = null;
    this.isOnline = navigator.onLine;
    this.isInstalled = false;
    this.deferredPrompt = null;

    this.init();
  }

  async init() {
    // Check if already installed
    this.isInstalled = window.matchMedia('(display-mode: standalone)').matches;

    // Register service worker
    await this.registerServiceWorker();

    // Setup online/offline listeners
    this.setupNetworkListeners();

    // Setup install prompt
    this.setupInstallPrompt();

    // Check for updates
    this.checkForUpdates();

    // Setup sync for pending operations
    this.setupBackgroundSync();

    // If we're online at startup, opportunistically sync anything left
    // over from a previous offline session, then refresh the full local
    // document cache from the server.
    if (this.isOnline) {
      this.syncPendingOperations().then(() => this.pullServerDocuments());
    }

    console.log('[PWA] Initialized successfully');
    console.log('[PWA] Installed:', this.isInstalled);
    console.log('[PWA] Online:', this.isOnline);
  }

  async registerServiceWorker() {
    try {
      if ('serviceWorker' in navigator) {
        this.swRegistration = await navigator.serviceWorker.register('/sw.js', {
          scope: '/'
        });
        console.log('[PWA] Service Worker registered');

        // Listen for messages from service worker
        navigator.serviceWorker.addEventListener('message', this.handleSWMessage.bind(this));
      }
    } catch (error) {
      console.error('[PWA] Service Worker registration failed:', error);
    }
  }

  setupNetworkListeners() {
    window.addEventListener('online', () => {
      this.isOnline = true;
      console.log('[PWA] Back online');
      this.syncPendingOperations().then(() => this.pullServerDocuments());
      this.showNotification('Back online', 'Your documents will sync automatically');
    });

    window.addEventListener('offline', () => {
      this.isOnline = false;
      console.log('[PWA] Offline mode');
      this.showNotification('Offline mode', 'New uploads are saved on this device and sent for extraction when you reconnect. Previously synced documents remain available for local lookup.');
    });
  }

  setupInstallPrompt() {
    window.addEventListener('beforeinstallprompt', (event) => {
      event.preventDefault();
      this.deferredPrompt = event;

      // Show install button
      this.showInstallButton();
    });

    window.addEventListener('appinstalled', () => {
      this.isInstalled = true;
      console.log('[PWA] App installed');
      this.hideInstallButton();
    });
  }

  showInstallButton() {
    const installBtn = document.getElementById('installAppBtn');
    if (installBtn) {
      installBtn.style.display = 'flex';
      installBtn.addEventListener('click', async () => {
        if (this.deferredPrompt) {
          this.deferredPrompt.prompt();
          const result = await this.deferredPrompt.userChoice;
          if (result.outcome === 'accepted') {
            console.log('[PWA] User accepted install prompt');
          }
          this.deferredPrompt = null;
          installBtn.style.display = 'none';
        }
      });
    }
  }

  hideInstallButton() {
    const installBtn = document.getElementById('installAppBtn');
    if (installBtn) {
      installBtn.style.display = 'none';
    }
  }

  handleSWMessage(event) {
    console.log('[PWA] Message from SW:', event.data);
    if (event.data.type === 'PROCESSING_QUEUED') {
      this.showNotification('Document queued', `Document ${event.data.id} will process when online`);
    }
    // Background Sync API fired in the service worker — run the actual
    // sync here in the page, where fetch + FormData + IndexedDB are available.
    if (event.data.type === 'RUN_DOCUMENT_SYNC') {
      this.syncPendingOperations();
    }
  }

  /**
   * Push any offline-processed documents (queued by offline-processor.js
   * as 'sync_document' pending ops) up to the Django backend.
   */
  async syncPendingOperations() {
    if (!this.isOnline) return;

    if (!window.offlineProcessor) {
      console.warn('[PWA] offlineProcessor not loaded — skipping sync');
      return;
    }

    try {
      const uploadUrl = '/api/offline/upload/'; // matches core/urls.py offline_upload
      const result = await window.offlineProcessor.syncPendingDocuments(uploadUrl);

      if (result.synced > 0 || result.failed > 0) {
        console.log(`[PWA] Synced ${result.synced} document(s), ${result.failed} failed`);
        if (result.synced > 0) {
          this.showNotification('Sync complete', `${result.synced} document(s) synced to your account`);
        }
      }

      // Also drain any other (non-document) pending ops, e.g. delete/update
      // operations queued while offline.
      await this.syncOtherPendingOps();
    } catch (error) {
      console.error('[PWA] Sync failed:', error);
    }
  }

  async syncOtherPendingOps() {
    if (!window.offlineStorage) return;

    const pending = await window.offlineStorage.getPendingOperations();
    const others = pending.filter(op => op.type !== 'sync_document');
    if (others.length === 0) return;

    for (const op of others) {
      try {
        if (op.type === 'UPDATE_DOCUMENT' && op.data && op.data.localId !== undefined) {
          const localDoc = await window.offlineStorage.getDocument(op.data.localId);
          if (localDoc && localDoc.sync_conflict) continue;
        }
        await this.processOperation(op);
        await window.offlineStorage.clearPendingOperation(op.id);
      } catch (error) {
        console.error('[PWA] Sync failed for operation:', op.id, error);
        if (error && error.status === 409 && op.type === 'UPDATE_DOCUMENT' && op.data.localId) {
          const localDoc = await window.offlineStorage.getDocument(op.data.localId);
          if (localDoc) {
            await window.offlineStorage.updateDocument(op.data.localId, {
              sync_conflict: true,
              server_version: error.payload || null,
            });
          }
          this.showNotification('Document needs review', 'It changed on another device. Open the document and resolve the conflict.');
        }
        await window.offlineStorage.incrementPendingOperationRetry(op.id);
      }
    }
  }

  /**
   * Pull every one of the current user's documents (with their latest
   * extracted_data / user_edited_data) down from the server and cache
   * them in IndexedDB, keyed by their real server id (see
   * db.js::upsertDocuments). Without this, the offline chatbot could only
   * ever answer questions about documents that happened to already be
   * cached locally - anything uploaded through the regular "Upload
   * Document" page, or edited on another device/browser, was invisible
   * to it. Runs after syncPendingOperations() so any local edits/uploads
   * reach the server first and come back merged into this pull.
   */
  async pullServerDocuments() {
    if (!this.isOnline || !window.offlineStorage) return;

    try {
      const response = await fetch('/api/offline/documents/', {
        method: 'GET',
        headers: { 'X-Requested-With': 'XMLHttpRequest' },
        credentials: 'same-origin',
      });
      if (!response.ok) {
        console.warn('[PWA] Document pull-sync failed with status', response.status);
        return;
      }
      const payload = await response.json();
      const documents = Array.isArray(payload.documents) ? payload.documents : [];
      const count = await window.offlineStorage.upsertDocuments(documents);
      console.log(`[PWA] Pulled ${count} document(s) from server for offline use`);
    } catch (error) {
      console.error('[PWA] Document pull-sync failed:', error);
    }
  }

  async processOperation(op) {
    switch (op.type) {
      case 'DELETE_DOCUMENT':
        await this.deleteDocument(op.data);
        break;
      case 'UPDATE_DOCUMENT':
        await this.updateDocument(op.data);
        break;
      default:
        console.warn('[PWA] Unknown operation type:', op.type);
    }
  }

  getCsrfToken() {
    if (window.getCsrfToken) return window.getCsrfToken(); // provided by csrf.js
    const input = document.querySelector('[name=csrfmiddlewaretoken]');
    return input ? input.value : '';
  }

  async deleteDocument(data) {
    const response = await fetch('/api/offline/documents/', {
      method: 'DELETE',
      credentials: 'same-origin',
      headers: {
        'Content-Type': 'application/json',
        'X-CSRFToken': this.getCsrfToken()
      },
      body: JSON.stringify({ id: data.id })
    });
    if (!response.ok) throw new Error('Delete failed');
    const payload = await response.json();
    if (window.offlineStorage && data.localId !== undefined) {
      await window.offlineStorage.deleteDocument(data.localId);
    }
    return payload;
  }

  async updateDocument(data) {
    const response = await fetch('/api/offline/documents/', {
      method: 'PUT',
      credentials: 'same-origin',
      headers: {
        'Content-Type': 'application/json',
        'X-CSRFToken': this.getCsrfToken()
      },
      body: JSON.stringify({
        id: data.id,
        data: data.data,
        expected_revision: data.expected_revision
      })
    });
    const payload = await response.json().catch(() => ({}));
    if (response.status === 409) {
      const error = new Error(payload.message || 'Document changed on another device.');
      error.status = 409;
      error.payload = payload;
      throw error;
    }
    if (!response.ok) throw new Error(payload.error || 'Update failed');

    if (window.offlineStorage && data.localId !== undefined) {
      await window.offlineStorage.updateDocument(data.localId, {
        revision: payload.revision,
        updated_at: payload.updated_at,
        user_edited_data: payload.user_edited_data,
        synced: true,
        sync_conflict: false,
        server_version: null,
      }, false);
    }
    return payload;
  }

  setupBackgroundSync() {
    if ('serviceWorker' in navigator && 'SyncManager' in window) {
      navigator.serviceWorker.ready.then(reg => {
        reg.sync.register('sync-documents')
          .then(() => console.log('[PWA] Background sync registered'))
          .catch(err => console.error('[PWA] Background sync registration failed:', err));
      });
    }
  }

  checkForUpdates() {
    // Check for updates periodically
    setInterval(async () => {
      if (this.swRegistration) {
        try {
          await this.swRegistration.update();
          console.log('[PWA] Checked for updates');
        } catch (error) {
          console.error('[PWA] Update check failed:', error);
        }
      }
    }, 3600000); // Check every hour
  }

  showNotification(title, body) {
    if ('Notification' in window && Notification.permission === 'granted') {
      new Notification(title, {
        body,
        icon: '/static/img/ASK_ME_Logo.png',
        badge: '/static/img/ASK_ME_Logo.png'
      });
    }
  }

  // Public methods
  async requestNotificationPermission() {
    if ('Notification' in window) {
      const permission = await Notification.requestPermission();
      return permission === 'granted';
    }
    return false;
  }

  async getOfflineDocuments() {
    return window.offlineStorage.getAllDocuments();
  }

  async saveOfflineDocument(docData) {
    return window.offlineStorage.saveDocument(docData);
  }

  async deleteOfflineDocument(id) {
    return window.offlineStorage.deleteDocument(id);
  }

  /** Save an upload locally while offline; server extraction starts after reconnect. */
  async processFileOffline(file, options) {
    if (!window.offlineProcessor) {
      throw new Error('offlineProcessor not loaded');
    }
    return window.offlineProcessor.processFile(file, options);
  }
}

// Initialize PWA
document.addEventListener('DOMContentLoaded', () => {
  const pwa = new PWAHandler();
  window.pwa = pwa;

  // Add install button to page if exists
  const installBtn = document.getElementById('installAppBtn');
  if (installBtn) {
    installBtn.style.display = 'none';
  }
});
