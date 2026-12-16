# ASK_ME — Four-phase implementation notes

This release hardens the existing Django/PWA project and improves its core document workflows. It keeps the current stack and the existing “stamp-pad ink” visual identity.

## Phase 1 — Data safety and correctness

- Browser documents and queued operations are scoped to the authenticated Django user. Switching account scope clears the old account's local cache rather than reassigning it.
- Logout and self-service account deletion use POST and clear the current account's local documents and pending operations after warning about unsynchronised work.
- The original extraction is preserved in `extracted_data` / `ai_extracted_json`; user corrections live separately in `user_edited_data`. The edit form also saves through the revision-aware model method instead of clearing the extraction.
- Document edits and resets use an optimistic revision number. A stale update receives HTTP 409 rather than silently overwriting newer data.
- Production startup requires a valid `DOCUMENT_ENCRYPTION_KEY`. Invalid encryption keys fail rather than silently reverting to plaintext writes.
- External AI processing is disabled in production until `AI_PROVIDER_APPROVED_FOR_PERSONAL_DATA=True` is deliberately configured.
- Dynamic editor field values are inserted as text/input values rather than interpolated into HTML.

## Phase 2 — Reliable document workflows

- Upload paths validate file size, extension, supported MIME/content signatures, image decodability and image dimensions on the server.
- Document types are checked against the server-side allow-list.
- Offline uploads carry a stable `offline_id` so retried requests do not create duplicate database records.
- Offline updates include the expected server revision. Conflicts are retained for explicit user review.
- Deletion is owner-scoped and available through the authenticated offline document API.
- Public share pages mask recognized Aadhaar, PAN, passport, licence, voter, bank and contact identifier fields by default, and warn that other personal information may remain visible.
- JSON exports include original extraction, corrections, current fields, confidence metadata and document revision.
- Document preview and export use Django's storage API instead of assuming every storage backend has a local filesystem path.
- Celery checks the production AI approval gate before sending queued documents to the external provider. External embedding generation is also gated.

## Phase 3 — Product UX

- Primary navigation is simplified and a mobile bottom navigation is provided without a manual device-mode switch.
- The document detail page has a desktop source-preview/field-review layout, with a stacked mobile layout.
- The authenticated source preview is owner-scoped and can show stored PDF/image files with basic zoom/rotate controls.
- Sensitive identifier fields are visually masked until explicitly revealed. This is a presentation aid, not an access-control boundary.
- Users can download structured JSON as well as the existing PDF/ZIP exports.
- Document library deletion now calls the server when online and queues remote deletion when offline.

## Phase 4 — Visual and interaction polish

- The existing indigo/marigold/paper colour identity and Newsreader/Public Sans typography are retained.
- Mobile navigation and primary controls use touch-friendly sizing.
- Visible keyboard-focus styles and reduced-motion handling are retained.
- Status messages distinguish queued, local, syncing, synced and conflict states more clearly.

## Important product limitations and privacy notes

1. **This is not full offline OCR.** Offline uploads are stored in IndexedDB and queued; the current active extractor is the configured Gemini API in a server-side Celery worker. Extraction starts only after connectivity returns and the production provider gate is enabled.
2. **IndexedDB is not a secure vault.** Account scoping prevents accidental cross-account display in the app, but it does not protect data from a person with access to the same browser profile or from malicious same-origin JavaScript. Do not use shared/untrusted browser profiles for sensitive records. This release does not add encryption-at-rest for IndexedDB blobs.
3. **Source-file storage is separate from encrypted model fields.** Extracted text/JSON fields use the configured field encryption, but original uploaded files must also be protected by a suitably private storage provider, access controls, backups and retention policy.
4. **AI-provider approval is an operator decision.** Keep `AI_PROVIDER_APPROVED_FOR_PERSONAL_DATA=False` until the exact provider product/tier, contractual terms, retention, intended use, consent notice and applicable law have been reviewed. This project does not certify legal compliance.
5. **Development mode is permissive.** `DEBUG=True` bypasses the production AI approval gate so developers can test. Use synthetic documents in development, not real Aadhaar or other sensitive records, unless your processing arrangement has been reviewed and configured appropriately.
6. **The preview does not yet provide field-coordinate highlighting.** The current extractor returns structured field data, not dependable per-field bounding boxes. Coordinate-level click-to-highlight requires a future layout/OCR provider integration.

## Setup and deployment

1. Create a local `.env` from `.env.example` and set a unique `SECRET_KEY` plus the required local services.
2. Install `requirements.txt` and run `python manage.py migrate`.
3. For production (`DEBUG=False`), generate a Fernet key and store it in your deployment secret manager:

   ```bash
   python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
   ```

4. Set the same stable `DOCUMENT_ENCRYPTION_KEY` for the web process, Celery worker and Celery Beat. Back it up securely. Losing it makes encrypted values unreadable.
5. Keep `AI_PROVIDER_APPROVED_FOR_PERSONAL_DATA=False` until the AI provider review is complete. Then set it deliberately only in the production environment that has passed that review.
6. Configure private persistent file storage, PostgreSQL, Redis, HTTPS, allowed hosts, CSRF trusted origins and email. The Render Blueprint now defines web, Celery worker and Beat services; its worker plans incur charges. Do not commit `.env` or production secrets.
7. Deploy the migration before relying on the new revision and offline-upload constraint.

## Verification

Run in an environment with the project's dependencies installed:

```bash
python manage.py check
python manage.py makemigrations --check --dry-run
python manage.py test
```

The added regression tests cover upload content checks, provider gating, idempotent offline upload, original-extraction preservation, optimistic revision conflicts, owner-scoped deletion and JSON export. Static syntax checks should also be run for JavaScript assets. The release archive does not include a production `.env`, database, uploaded documents, logs or secret keys.
