// static/js/db.js - IndexedDB for offline document storage
const DB_NAME = 'ask_me_db';
const DB_VERSION = 3;

class OfflineStorage {
    constructor() {
        this.db = null;
        this.isInitialized = false;
        this._initPromise = null;
        this.activeUserId = (window.ASKME_USER_ID !== undefined && window.ASKME_USER_ID !== null)
            ? String(window.ASKME_USER_ID) : '';
        this._scopeReady = false;
        this._scopePromise = null;
    }

    async _ensureAccountScope() {
        const db = await this.init();
        if (!this.activeUserId) {
            throw new Error('Sign in to use private document storage on this device.');
        }
        if (this._scopeReady) return db;
        if (this._scopePromise) return this._scopePromise;

        this._scopePromise = new Promise((resolve, reject) => {
            const transaction = db.transaction(['documents', 'sessions', 'pending_ops'], 'readwrite');
            const documents = transaction.objectStore('documents');
            const sessions = transaction.objectStore('sessions');
            const pending = transaction.objectStore('pending_ops');
            const request = sessions.get(1);
            request.onsuccess = () => {
                const prior = request.result && request.result.user_id !== undefined
                    ? String(request.result.user_id) : '';
                if (prior !== this.activeUserId) {
                    // Never expose data from a previous account or claim
                    // unscoped legacy records as belonging to the new user.
                    documents.clear();
                    pending.clear();
                }
                sessions.put({ id: 1, user_id: this.activeUserId, logged_in_at: new Date().toISOString() });
            };
            request.onerror = () => reject(request.error);
            transaction.oncomplete = () => {
                this._scopeReady = true;
                this._scopePromise = null;
                resolve(db);
            };
            transaction.onerror = () => {
                this._scopePromise = null;
                reject(transaction.error);
            };
            transaction.onabort = () => {
                this._scopePromise = null;
                reject(transaction.error || new Error('Could not initialise account-local storage.'));
            };
        });
        return this._scopePromise;
    }

    async init() {
        if (this._initPromise) {
            return this._initPromise;
        }

        this._initPromise = new Promise((resolve, reject) => {
            const request = indexedDB.open(DB_NAME, DB_VERSION);

            request.onerror = () => {
                console.error('IndexedDB error:', request.error);
                this._initPromise = null;
                reject(request.error);
            };

            request.onsuccess = () => {
                this.db = request.result;
                this.isInitialized = true;
                resolve(this.db);
            };

            request.onupgradeneeded = (event) => {
                const db = event.target.result;

                // Documents store
                if (!db.objectStoreNames.contains('documents')) {
                    const docStore = db.createObjectStore('documents', { 
                        keyPath: 'id', 
                        autoIncrement: true 
                    });
                    docStore.createIndex('user_id', 'user_id', { unique: false });
                    docStore.createIndex('created_at', 'created_at', { unique: false });
                    docStore.createIndex('doc_type', 'doc_type', { unique: false });
                    docStore.createIndex('processed', 'processed', { unique: false });
                }

                // User sessions store
                if (!db.objectStoreNames.contains('sessions')) {
                    const sessionStore = db.createObjectStore('sessions', { 
                        keyPath: 'id', 
                        autoIncrement: true 
                    });
                    sessionStore.createIndex('user_id', 'user_id', { unique: true });
                }

                // Pending operations
                if (!db.objectStoreNames.contains('pending_ops')) {
                    const opStore = db.createObjectStore('pending_ops', { 
                        keyPath: 'id', 
                        autoIncrement: true 
                    });
                    opStore.createIndex('type', 'type', { unique: false });
                    opStore.createIndex('created_at', 'created_at', { unique: false });
                }
                
                // Version 2: Add sync status index
                //
                // BUG FIX: `db.objectStore(...)` is not a real IDBDatabase
                // method (only IDBTransaction has it), so this used to throw
                // a TypeError on every single init — including the very
                // first time a user ever opened the app, since
                // event.oldVersion (0) < 2 is always true. That exception
                // inside onupgradeneeded aborts the versionchange
                // transaction, which is exactly the
                // "Version change transaction was aborted in upgradeneeded
                // event handler" error users were seeing in the upload
                // dialog. Because init() never completed, EVERY offline
                // feature was silently broken: queued offline uploads,
                // offline chat answers, and local caching all failed.
                //
                // Fix: an object store can only be reached through a
                // transaction, never through the IDBDatabase directly. By
                // this point 'documents' definitely exists (either it was
                // just created above, or it already existed from version
                // 1), so grab it via the versionchange transaction that's
                // already open for this upgrade.
                if (event.oldVersion < 2) {
                    const store = event.target.transaction.objectStore('documents');
                    if (!store.indexNames.contains('synced')) {
                        store.createIndex('synced', 'synced', { unique: false });
                    }
                }

                // Version 3: legacy browser caches were not reliably scoped to
                // an authenticated account. Clear them once rather than risk
                // showing one person's identity records to another account.
                if (event.oldVersion < 3) {
                    event.target.transaction.objectStore('documents').clear();
                    event.target.transaction.objectStore('pending_ops').clear();
                    event.target.transaction.objectStore('sessions').clear();
                }
            };
        });

        return this._initPromise;
    }

    // Document operations
    async saveDocument(docData) {
        const db = await this._ensureAccountScope();
        return new Promise((resolve, reject) => {
            const transaction = db.transaction(['documents'], 'readwrite');
            const store = transaction.objectStore('documents');
            
            const localId = docData.id !== undefined && docData.id !== null
                ? docData.id
                : -Math.floor(Date.now() * 1000 + Math.random() * 1000);
            const doc = {
                ...docData,
                id: localId,
                user_id: this.activeUserId,
                created_at: docData.created_at || new Date().toISOString(),
                processed: docData.processed || false,
                synced: false
            };
            
            const request = store.add(doc);

            request.onsuccess = () => resolve(request.result);
            request.onerror = () => reject(request.error);
        });
    }

    async getDocument(id) {
        const db = await this._ensureAccountScope();
        return new Promise((resolve, reject) => {
            const transaction = db.transaction(['documents'], 'readonly');
            const store = transaction.objectStore('documents');
            const request = store.get(id);

            request.onsuccess = () => {
                const doc = request.result;
                resolve(doc && String(doc.user_id) === this.activeUserId ? doc : null);
            };
            request.onerror = () => reject(request.error);
        });
    }

    async getAllDocuments(options = {}) {
        const db = await this._ensureAccountScope();
        return new Promise((resolve, reject) => {
            const transaction = db.transaction(['documents'], 'readonly');
            const store = transaction.objectStore('documents');
            const request = store.getAll();

            request.onsuccess = () => {
                let docs = (request.result || []).filter(doc => String(doc.user_id) === this.activeUserId);
                
                // Apply filters
                if (options.doc_type && options.doc_type !== 'all') {
                    docs = docs.filter(d => d.doc_type === options.doc_type);
                }
                if (options.status) {
                    if (options.status === 'processed') {
                        docs = docs.filter(d => d.processed === true);
                    } else if (options.status === 'pending') {
                        docs = docs.filter(d => d.processed === false);
                    } else if (options.status === 'failed') {
                        docs = docs.filter(d => d.error_message);
                    }
                }
                if (options.search) {
                    const searchLower = options.search.toLowerCase();
                    docs = docs.filter(d => 
                        (d.file_name || '').toLowerCase().includes(searchLower) ||
                        (d.extracted_text || '').toLowerCase().includes(searchLower) ||
                        (d.doc_type || '').toLowerCase().includes(searchLower)
                    );
                }
                
                // Sort by created_at descending
                docs.sort((a, b) => new Date(b.created_at) - new Date(a.created_at));
                resolve(docs);
            };
            request.onerror = () => reject(request.error);
        });
    }

    async updateDocument(id, data, markUnsynced = true) {
        const db = await this._ensureAccountScope();
        return new Promise((resolve, reject) => {
            const transaction = db.transaction(['documents'], 'readwrite');
            const store = transaction.objectStore('documents');
            
            const request = store.get(id);
            request.onsuccess = () => {
                const doc = request.result;
                if (!doc || String(doc.user_id) !== this.activeUserId) {
                    reject(new Error('Document not found for the active account'));
                    return;
                }
                
                const updated = { 
                    ...doc, 
                    ...data, 
                    updated_at: new Date().toISOString(),
                    synced: markUnsynced ? false : (data.synced !== undefined ? data.synced : doc.synced)
                };
                const putRequest = store.put(updated);
                putRequest.onsuccess = () => resolve(updated);
                putRequest.onerror = () => reject(putRequest.error);
            };
            request.onerror = () => reject(request.error);
        });
    }

    async deleteDocument(id) {
        const db = await this._ensureAccountScope();
        return new Promise((resolve, reject) => {
            const transaction = db.transaction(['documents'], 'readwrite');
            const store = transaction.objectStore('documents');
            const getRequest = store.get(id);
            getRequest.onsuccess = () => {
                const doc = getRequest.result;
                if (doc && String(doc.user_id) === this.activeUserId) store.delete(id);
                resolve();
            };
            getRequest.onerror = () => reject(getRequest.error);
        });
    }

    async clearAllDocuments() {
        const db = await this._ensureAccountScope();
        return new Promise((resolve, reject) => {
            const transaction = db.transaction(['documents'], 'readwrite');
            const store = transaction.objectStore('documents');
            const request = store.index('user_id').openCursor(IDBKeyRange.only(this.activeUserId));
            request.onsuccess = () => {
                const cursor = request.result;
                if (cursor) {
                    cursor.delete();
                    cursor.continue();
                }
            };
            transaction.oncomplete = () => resolve();
            transaction.onerror = () => reject(transaction.error);
        });
    }

    async clearCurrentUserData() {
        const db = await this._ensureAccountScope();
        return new Promise((resolve, reject) => {
            const transaction = db.transaction(['documents', 'pending_ops', 'sessions'], 'readwrite');
            const docs = transaction.objectStore('documents');
            const ops = transaction.objectStore('pending_ops');
            const sessions = transaction.objectStore('sessions');
            const docCursor = docs.index('user_id').openCursor(IDBKeyRange.only(this.activeUserId));
            docCursor.onsuccess = () => {
                const cursor = docCursor.result;
                if (cursor) { cursor.delete(); cursor.continue(); }
            };
            const opCursor = ops.openCursor();
            opCursor.onsuccess = () => {
                const cursor = opCursor.result;
                if (cursor) {
                    if (String(cursor.value.user_id) === this.activeUserId) cursor.delete();
                    cursor.continue();
                }
            };
            sessions.delete(1);
            transaction.oncomplete = () => { this._scopeReady = false; resolve(); };
            transaction.onerror = () => reject(transaction.error);
        });
    }

    // Session management
    async saveSession(userData) {
        const db = await this._ensureAccountScope();
        return new Promise((resolve, reject) => {
            const transaction = db.transaction(['sessions'], 'readwrite');
            const store = transaction.objectStore('sessions');
            
            const request = store.put({
                id: 1,
                user_id: userData.id,
                username: userData.username,
                email: userData.email,
                full_name: userData.full_name || userData.get_full_name,
                profile: userData.profile || {},
                logged_in_at: new Date().toISOString()
            });

            request.onsuccess = () => resolve(request.result);
            request.onerror = () => reject(request.error);
        });
    }

    async getSession() {
        const db = await this._ensureAccountScope();
        return new Promise((resolve, reject) => {
            const transaction = db.transaction(['sessions'], 'readonly');
            const store = transaction.objectStore('sessions');
            const request = store.get(1);

            request.onsuccess = () => resolve(request.result);
            request.onerror = () => reject(request.error);
        });
    }

    async clearSession() {
        const db = await this._ensureAccountScope();
        return new Promise((resolve, reject) => {
            const transaction = db.transaction(['sessions'], 'readwrite');
            const store = transaction.objectStore('sessions');
            const request = store.clear();

            request.onsuccess = () => resolve();
            request.onerror = () => reject(request.error);
        });
    }

    // Pending operations
    async addPendingOperation(type, data) {
        const db = await this._ensureAccountScope();
        return new Promise((resolve, reject) => {
            const transaction = db.transaction(['pending_ops'], 'readwrite');
            const store = transaction.objectStore('pending_ops');
            const allRequest = store.getAll();
            allRequest.onsuccess = () => {
                const operationKey = (type === 'UPDATE_DOCUMENT')
                    ? `${type}:${data.id}`
                    : (type === 'sync_document' ? `${type}:${data.localId}` : null);
                const existing = operationKey && (allRequest.result || []).find(op =>
                    String(op.user_id) === this.activeUserId && op.operation_key === operationKey
                );
                if (existing) {
                    existing.data = data;
                    existing.created_at = new Date().toISOString();
                    existing.retry_count = 0;
                    store.put(existing);
                    resolve(existing.id);
                    return;
                }
                const request = store.add({
                    type,
                    user_id: this.activeUserId,
                    operation_key: operationKey,
                    data,
                    created_at: new Date().toISOString(),
                    retry_count: 0
                });
                request.onsuccess = () => resolve(request.result);
                request.onerror = () => reject(request.error);
            };
            allRequest.onerror = () => reject(allRequest.error);
            transaction.onerror = () => reject(transaction.error);
        });
    }

    async getPendingOperations() {
        const db = await this._ensureAccountScope();
        return new Promise((resolve, reject) => {
            const transaction = db.transaction(['pending_ops'], 'readonly');
            const store = transaction.objectStore('pending_ops');
            const request = store.getAll();

            request.onsuccess = () => resolve((request.result || []).filter(op => String(op.user_id) === this.activeUserId));
            request.onerror = () => reject(request.error);
        });
    }

    async clearPendingOperation(id) {
        const db = await this._ensureAccountScope();
        return new Promise((resolve, reject) => {
            const transaction = db.transaction(['pending_ops'], 'readwrite');
            const store = transaction.objectStore('pending_ops');
            const request = store.delete(id);

            request.onsuccess = () => resolve();
            request.onerror = () => reject(request.error);
        });
    }

    // Increments retry_count on a pending_ops entry (NOT a document — fixes
    // the old pwa.js bug that called updateDocument() with a pending-op id).
    async incrementPendingOperationRetry(id) {
        const db = await this._ensureAccountScope();
        return new Promise((resolve, reject) => {
            const transaction = db.transaction(['pending_ops'], 'readwrite');
            const store = transaction.objectStore('pending_ops');
            const getRequest = store.get(id);

            getRequest.onsuccess = () => {
                const op = getRequest.result;
                if (!op) {
                    resolve(null);
                    return;
                }
                op.retry_count = (op.retry_count || 0) + 1;
                const putRequest = store.put(op);
                putRequest.onsuccess = () => resolve(op);
                putRequest.onerror = () => reject(putRequest.error);
            };
            getRequest.onerror = () => reject(getRequest.error);
        });
    }

    // Upserts one document keyed by its real server id (not an
    // auto-incremented local one), so pulling the same document down
    // twice updates the existing record instead of duplicating it. Since
    // the 'documents' store's keyPath is 'id' with autoIncrement only
    // filling in an id when one is absent, passing an explicit `id` here
    // makes store.put() behave as a true upsert-by-server-id.
    async upsertDocument(docData) {
        const db = await this._ensureAccountScope();
        return new Promise((resolve, reject) => {
            const transaction = db.transaction(['documents'], 'readwrite');
            const store = transaction.objectStore('documents');
            const doc = {
                ...docData,
                user_id: this.activeUserId,
                created_at: docData.created_at || new Date().toISOString(),
                processed: docData.processed || false,
                synced: true,
            };
            const request = store.put(doc);
            request.onsuccess = () => resolve(request.result);
            request.onerror = () => reject(request.error);
        });
    }

    // Bulk version of upsertDocument - used by the full pull-sync from
    // the server (see static/js/pwa.js::pullServerDocuments) so every one
    // of the user's documents, and their latest field edits, are
    // available to the offline chatbot without needing a network
    // connection at question-answering time.
    async upsertDocuments(docsArray) {
        const db = await this._ensureAccountScope();
        return new Promise((resolve, reject) => {
            const transaction = db.transaction(['documents'], 'readwrite');
            const store = transaction.objectStore('documents');
            let count = 0;
            transaction.oncomplete = () => resolve(count);
            transaction.onerror = () => reject(transaction.error);
            for (const docData of (docsArray || [])) {
                if (!docData || docData.id === undefined || docData.id === null) continue;
                const getRequest = store.get(docData.id);
                getRequest.onsuccess = () => {
                    const existing = getRequest.result;
                    if (existing && String(existing.user_id) === this.activeUserId && existing.synced === false) {
                        // Never overwrite an unsynced local edit/upload with a
                        // stale pull. Save the server snapshot for explicit review.
                        const next = { ...existing };
                        if (!existing.file_blob && Number(docData.revision || 1) !== Number(existing.revision || 1)) {
                            next.sync_conflict = true;
                            next.server_version = docData;
                        }
                        store.put(next);
                        return;
                    }
                    store.put({
                        ...docData,
                        user_id: this.activeUserId,
                        created_at: docData.created_at || new Date().toISOString(),
                        processed: docData.processed || false,
                        synced: true,
                    });
                    count += 1;
                };
            }
        });
    }
}

// Create singleton instance
const offlineStorage = new OfflineStorage();

// Export for use
if (typeof module !== 'undefined' && module.exports) {
    module.exports = offlineStorage;
} else {
    window.offlineStorage = offlineStorage;
}
