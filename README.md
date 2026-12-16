# ASK_ME — Smart Document Intelligence Assistant

ASK_ME is a Django-based document intelligence platform. Upload an ID card,
certificate, marksheet, or other document; the configured Google Gemini API
extracts structured, searchable fields. Review and correct those fields, keep
the original extraction, and ask questions about information in your library.

It's an installable PWA with offline caching and upload queuing. A file queued
while offline is sent to the server for extraction after connectivity returns;
there is no active on-device OCR/AI extraction pipeline. Previously cached,
synchronised documents can be searched locally on that device.

**Live demo:** https://ask-me-smart-document-assistant.onrender.com

## Features

- 📄 **26 predefined document types** — Aadhaar, PAN, Voter ID, Passport,
  Driving License, Vehicle RC, birth/marriage/death certificates, caste &
  income certificates, marksheets, GST certificates, invoices, and a generic
  "Other Document" catch-all — each with its own predefined field schema.
- 🤖 **AI extraction via the configured Google Gemini API** — reads images
  and PDFs directly, no separate OCR step. For known document types it
  returns your exact predefined fields (schema-constrained JSON); for
  unrecognized documents it falls back to plain transcription plus a
  regex-based best-effort field guesser.
- 💬 **Chat interface for your documents** — a deterministic exact-field
  resolver answers direct questions ("my Aadhaar number") locally with the
  stored value first. Fuzzy content search provides a local fallback; optional
  provider-generated answers are only enabled after the operator's approval.
- 📱 **Offline-capable PWA** — installable, with a service worker, account-
  scoped IndexedDB cache, and a background operation queue. Offline uploads
  wait for internet before server-side extraction; cached documents remain
  available for local lookup.
- ✏️ **Visual and JSON editors** for correcting extracted data, with edits
  tracked separately from the original AI extraction.
- 🔗 **Expiring share links** for handing a single document to someone else
  without giving them account access.
- 🔒 **Production fail-closed encryption** for extracted database fields;
  production startup requires a valid encryption key. Authenticated document
  previews and account-scoped local caches are included.
- 🌓 **Dark/light mode**, responsive desktop/mobile navigation, field-aware
  identifier masking, and a lightweight admin panel for user management.

## Tech stack

| Layer | Choice |
|---|---|
| Backend | Django 5.1 |
| Database | PostgreSQL in production (Render/Neon), SQLite for local dev |
| Document AI | Configurable Google Gemini API model via direct REST calls |
| Fuzzy search | rapidfuzz |
| File storage | Cloudinary (persists uploads across deploys — Render's free plan has no persistent disk) |
| Background processing | Celery worker + Redis broker/backend; Celery Beat for daily expiry reminders |
| Frontend | Django templates, Tailwind CSS, vanilla JS |
| Offline / PWA | Service worker + IndexedDB (`static/js/db.js`, `offline-processor.js`, `pwa.js`) |
| Static files | WhiteNoise |
| Deployment | Render.com (`render.yaml`), Docker + Docker Compose, GitHub Actions CI |

> **Note on OCR:** current upload processing sends the source file to the
> configured Gemini API from a Celery worker. The legacy Tesseract/OpenCV
> helpers in `core/ocr_utils.py` are not wired into the current upload path.
> Offline upload queuing is not offline OCR. Re-enabling local OCR requires
> integration work, system packages and a tested deployment image.

## How extraction works

1. You upload a file and (optionally) pick its document type.
2. If the type has a predefined field schema (`core/models.py ->
   DOCUMENT_FIELD_TEMPLATES`), Gemini is asked to return **exactly those
   keys** as JSON, with an explicit instruction to leave a field blank
   rather than invent a value.
3. If that structured call fails for any reason (rate limit, transient
   outage, blocked prompt), it falls back to a plain transcription-only
   prompt — you still get the raw text and full-text search still works,
   but structured fields are intentionally left empty rather than guessed,
   and the document is flagged for reprocessing once the AI service
   recovers.
4. Only for genuinely unrecognized ("Other Document") uploads does a
   regex-based heuristic (`core/ai_utils.py`) attempt to guess fields like
   Name, DOB, or address from the raw text.

## Installation

### Prerequisites

- Python 3.10+ (Render deploys on 3.13.2 — see `runtime.txt`)
- PostgreSQL (optional locally — SQLite is used automatically if
  `DATABASE_URL` isn't set); use PostgreSQL with the `vector` extension for
  indexed pgvector retrieval
- Redis (required for Celery background tasks)
- A Google AI Studio API key and a provider/service arrangement approved for
  the intended document data and user audience (see the privacy gate below)
- A free [Cloudinary](https://cloudinary.com) account (for persistent file
  storage — optional locally, required in production)

### Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/ask_me.git
   cd ask_me/chatbot/ask_me
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Copy the example environment file and fill it in:
   ```bash
   cp .env.example .env
   ```
   At minimum, set `SECRET_KEY` and `GEMINI_API_KEY`. See
   [Environment variables](#environment-variables) below for the full list.

5. Run migrations and create a superuser:
   ```bash
   python manage.py migrate
   python manage.py createsuperuser
   ```

6. Collect static files (needed once, or whenever static assets change):
   ```bash
   python manage.py collectstatic --noinput
   ```

7. Start Redis in another terminal, then start a Celery worker and Beat:
   ```bash
   celery -A ask_me worker --loglevel=INFO
   celery -A ask_me beat --loglevel=INFO
   ```
8. Run the dev server:
   ```bash
   python manage.py runserver
   ```
   Visit `http://127.0.0.1:8000`.

For a complete local stack (PostgreSQL + Redis + web + worker + Beat), use:
`docker compose up --build` after copying `.env.example` to `.env`.

## Environment variables

All read via `.env` (loaded with `python-dotenv`) or real environment
variables in production. Copy `.env.example` to `.env` for local development.
Production (`DEBUG=False`) fails to start unless a valid Fernet
`DOCUMENT_ENCRYPTION_KEY` is supplied. The operator must separately approve
the AI provider for personal-document processing; approval defaults to false.

| Variable | Required | Purpose |
|---|---|---|
| `SECRET_KEY` | Production | Django secret key. Render can auto-generate this. |
| `DEBUG` | No | `True`/`False`. Defaults to `False`. |
| `ALLOWED_HOSTS` | Production | Comma-separated hostnames. |
| `CSRF_TRUSTED_ORIGINS` | Production | Comma-separated origins, each including `https://`. |
| `TIME_ZONE` | No | Defaults to `Asia/Kolkata`. |
| `DATABASE_URL` | No (SQLite fallback) | Postgres connection string. |
| `REDIS_URL` | **Yes for async processing** | Celery broker/backend URL. Use `redis://` locally or a TLS `rediss://` URL for a managed Redis provider. |
| `GEMINI_EMBEDDING_MODEL` | No | Defaults to `gemini-embedding-2`; used with the same Gemini API key for semantic search. |
| `GEMINI_EMBEDDING_VERSION` | No | Version tag for model plus chunk/prompt format; bump it when those change, then run `python manage.py reindex_embeddings`. |
| `REDACT_BEFORE_AI` | No | Defaults to `True`; masks common identifiers before chat and embedding calls. It does not redact original uploaded images before first extraction. |
| `GEMINI_API_KEY` | For AI features | Powers document extraction, embeddings and optional AI chat. Obtain it from [Google AI Studio](https://aistudio.google.com/apikey); pricing and terms depend on the service/tier you choose. |
| `AI_PROVIDER_APPROVED_FOR_PERSONAL_DATA` | Production decision | Defaults to `False`. Set to `True` only after reviewing the exact provider product, tier, contractual terms, retention and intended use. When false, production uploads, extraction, external embeddings and AI-generated answers are disabled; local exact/fuzzy lookup remains available. |
| `CLOUDINARY_URL` | Production | Persistent file storage. Without this, uploaded files are written to local disk and **will be lost** on the next deploy/restart on Render's free tier. Get it from your Cloudinary dashboard → API Environment variable. |
| `DOCUMENT_ENCRYPTION_KEY` | **Required in production** | Encrypts extracted database fields. Generate with `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`. Keep the same stable key on web, worker and Beat processes. Losing it makes encrypted rows unreadable. Never commit it. |
| `BREVO_API_KEY` / `DEFAULT_FROM_EMAIL` | Optional | Transactional email through the Brevo HTTPS API, used for password resets and expiry notices. |

## Celery, Redis, RAG and privacy

Uploads are queued with `core.tasks.process_document_task`; the web request only
saves the file and returns. The worker updates persistent status/progress fields.
Celery Beat runs the idempotent passport/driving-licence expiry reminder task at
08:30 Asia/Kolkata. See [docs/CELERY_DEPLOYMENT.md](docs/CELERY_DEPLOYMENT.md)
for local Docker and Render worker/Beat setup.

Gemini embeddings have an encrypted JSON copy. When PostgreSQL permits
`CREATE EXTENSION vector`, migration `0004` also adds a 768-dimensional native
pgvector column and HNSW cosine index (the numeric vector column is not field-
encrypted); otherwise semantic retrieval falls back to a portable per-user
cosine scan. Embeddings are generated from redacted field text by default. Chat answers include source links labelled with
document, field and page.

The redaction switch is enabled by default before chat and embedding calls, but
it cannot automatically redact the original image/PDF before the initial model
extraction call. Upload screens request explicit acknowledgement. Provider
approval is fail-closed in production: the operator must set
`AI_PROVIDER_APPROVED_FOR_PERSONAL_DATA=True` only after reviewing the actual
provider arrangement. When disabled, queued extraction jobs stop before the
external request; chat retains local exact-field and fuzzy lookup fallbacks.
The local IndexedDB cache is not an encrypted vault. It is partitioned by the
signed-in account and cleared on logout, but users should not cache sensitive
records on shared or untrusted browser profiles.

Run a labelled extraction benchmark with:
`python manage.py evaluate_extraction path/to/labels.jsonl --output report.json`
See `evaluation/README.md`; never report an accuracy percentage from the
placeholder dataset. Account deletion is available from the Privacy Policy page.

## Deployment (Render)

`render.yaml` is already set up for Render's free tier, native Python
buildpack (no Dockerfile):

```yaml
buildCommand: pip install -r requirements.txt && python manage.py collectstatic --noinput
startCommand: python manage.py migrate --noinput && gunicorn ask_me.wsgi:application --bind 0.0.0.0:$PORT --workers 2 --threads 2 --timeout 120
```

`SECRET_KEY`, `DEBUG`, `ALLOWED_HOSTS`, and `TIME_ZONE` are set directly in
`render.yaml`. Set `DATABASE_URL`, `GEMINI_API_KEY`, `CLOUDINARY_URL`,
`DOCUMENT_ENCRYPTION_KEY`, `REDIS_URL`, `CSRF_TRUSTED_ORIGINS`, and optional
email-provider credentials in the Render dashboard. Because `DEBUG=False`,
set a valid `DOCUMENT_ENCRYPTION_KEY` before the first build/collectstatic
command; use the same key on the web, worker and Beat services. Keep
`AI_PROVIDER_APPROVED_FOR_PERSONAL_DATA=False` until the AI provider review is
complete. The default false value leaves AI upload/extraction disabled. The Blueprint now declares a background worker and a separate Beat process
using Render's smallest listed worker plan. These services incur compute charges;
review the plan and estimated spend before deploying. A web service without a
worker leaves documents queued, and without Beat scheduled expiry reminders do
not run. See `docs/CELERY_DEPLOYMENT.md` for the required shared environment
variables and operations guidance.

**Don't skip `CLOUDINARY_URL` in production.** Render's free plan wipes local
disk on every deploy and restart; without Cloudinary configured, every
uploaded document is silently lost the next time the service redeploys or
spins down.

## Project structure

```
chatbot/ask_me/
├── account/            # Custom auth: login/register/password reset, admin user list
├── ask_me/             # Project settings, root URLconf
├── core/               # Main app
│   ├── models.py       #   Document model + DOCUMENT_FIELD_TEMPLATES (the 26 schemas)
│   ├── ai_extract.py   #   Gemini-based structured/generic extraction
│   ├── ai_chat.py      #   Gemini-based chat answer generation (grounded in your docs)
│   ├── ai_utils.py     #   Regex-based fallback field detection (unknown doc types only)
│   ├── field_lookup.py #   Deterministic "exact field value" resolver for chat
│   ├── ocr_utils.py    #   Legacy Tesseract/OpenCV pipeline (disabled by default)
│   ├── crypto_fields.py#   Optional at-rest encryption for extracted data
│   ├── views.py        #   Upload, status, export, privacy and chat API
│   ├── views_offline.py#   Offline sync and asynchronous upload API
│   ├── tasks.py        #   Celery extraction, indexing and expiry reminders
│   ├── embeddings.py   #   Chunking, Gemini embeddings and pgvector retrieval
│   ├── confidence.py   #   Per-field evidence scoring and review flags
│   ├── privacy.py      #   Sensitive identifier redaction before model calls
│   └── evaluation.py   #   Labelled extraction metric calculations
├── static/js/
│   ├── db.js            #   IndexedDB wrapper
│   ├── offline-processor.js  # Queues/syncs documents saved while offline
│   ├── field-lookup.js  #   JS mirror of field_lookup.py, for offline chat answers
│   └── pwa.js           #   Service worker registration + background sync
├── templates/           # Server-rendered HTML (Tailwind)
├── render.yaml          # Render deployment config
└── requirements.txt
```

## Known limitations

- **Celery needs separate infrastructure.** The web process queues tasks but
  cannot execute them by itself. Set `REDIS_URL`, run at least one Celery
  worker, and run one Beat process for expiry reminders. See
  `docs/CELERY_DEPLOYMENT.md`. Documents remain queued if the worker is offline.
- **Field evidence scores are heuristic review signals**, based on source-text
  overlap and missing values. They are not calibrated model probabilities and
  must not be interpreted as a guaranteed correctness likelihood.
- **pgvector is optional.** If the database cannot enable the `vector` extension,
  semantic search uses encrypted JSON embeddings and a user-scoped cosine scan.
- **Extraction accuracy is not prefilled.** It must be measured using a manually
  labelled dataset per document type with `evaluate_extraction`; the template
  dataset is not a benchmark and must not be reported as an accuracy score.
- **Initial image extraction uses the configured Gemini API.** Original files
  are sent to the provider after consent; the app does not automatically redact
  uploaded images. Data-use and retention terms depend on the specific service
  and tier. The production approval switch defaults to false.
- **Local OCR is not active.** Offline uploads queue locally, then are uploaded
  for server-side extraction when connectivity returns. An API outage leaves
  uploads queued or failed for retry; it does not trigger offline OCR.

## Re-enabling local OCR (optional)

If you want an on-device or server-local OCR fallback, the repository contains
legacy Tesseract/OpenCV helpers in `core/ocr_utils.py`, but this is not a
production-ready offline extraction flow and is not called by the current
upload path. Treat it as a separate engineering project. To integrate and test it you'd need to:

1. Add `pytesseract`, `pdf2image`, and `openbharatocr` back to
   `requirements.txt`.
2. Install the underlying system binaries (`tesseract-ocr`, `poppler-utils`)
   — Render's native Python buildpack can't install non-Python system
   packages, so this requires switching to a Dockerfile-based deploy.
3. Wire `process_document_file_enhanced()` back in as a fallback in
   `core/tasks.py` / `core/views_offline.py` when `extract_document_ai()`
   returns an error.

## Email on Render's free tier (Brevo, not SMTP)

Render's free web services block outbound traffic to SMTP ports
(25/465/587) — see [Render's changelog](https://render.com/changelog/free-web-services-will-no-longer-allow-outbound-traffic-to-smtp-ports).
That's what used to cause `OSError: [Errno 101] Network is unreachable`
whenever the contact form (or password reset) tried to connect to
`smtp.gmail.com:587`. `EMAIL_BACKEND` now points at
`core.email_backends.BrevoEmailBackend`, which sends over Brevo's HTTPS
API (port 443, never blocked) instead of SMTP — see that file's
docstring for the 2-minute free setup. Set `BREVO_API_KEY` and
`DEFAULT_FROM_EMAIL` (see `.env.example`); until those are set, emails
are simply skipped with a logged warning rather than crashing the page.

## Regenerating PWA icons

`create_icons.py` builds every icon size the manifest needs
(`static/img/icons/icon-*.png`) by resizing `static/img/ASK_ME_Logo.png`.
Run `python create_icons.py` after replacing the logo file to refresh
every size in both `static/` and `staticfiles/`. (An earlier version of
this script drew a plain "AM" placeholder instead of using the real
logo — that's why the home-screen icon used to show "AM".)

## Four-phase implementation and deployment checklist

See [`docs/FOUR_PHASE_IMPLEMENTATION.md`](docs/FOUR_PHASE_IMPLEMENTATION.md) for the implemented data-safety, workflow, UX and visual-polish changes, the remaining product limitations, required production configuration and manual verification checklist.

## Security notes

- `.gitignore` already excludes `.env` and `db.sqlite3`, but both were
  previously committed to this repo's history. If this repository (or its
  history) is public, **rotate `GEMINI_API_KEY` and `SECRET_KEY`**, then
  remove both files from git history (`git rm --cached .env db.sqlite3` at
  minimum going forward; use `git filter-repo` or BFG to scrub history).
- `DOCUMENT_ENCRYPTION_KEY` is mandatory in production and encrypts the
  extracted database fields. It does not encrypt original source files in
  storage or IndexedDB blobs in the browser; use private storage, account
  controls and an appropriate device policy as well.
- Production uploads and external AI calls are disabled until
  `AI_PROVIDER_APPROVED_FOR_PERSONAL_DATA=True`. Do not enable this switch
  until the exact provider product/tier, terms, retention, consent and intended
  use have been reviewed. Development mode is permissive; use synthetic data.
- IndexedDB account scoping is not equivalent to encryption or a secure vault.
  Avoid shared/untrusted browser profiles for sensitive documents.

## License

NA

The local Compose PostgreSQL service uses `pgvector/pgvector:pg16-bookworm` so the vector extension is available for local RAG testing. Hosted databases must expose the `vector` extension to use native pgvector retrieval.

### Optional local OCR on Windows

The Python package `pytesseract` is installed from `requirements.txt`, but it is
only a wrapper: the Tesseract OCR executable must also be installed separately.
Install the Windows Tesseract build, then either add its install directory to
PATH or set this in `.env` (adjust the path if you chose a different folder):

```env
PYTESSERACT_CMD=C:/Program Files/Tesseract-OCR/tesseract.exe
```

Restart the terminal after changing PATH, activate the project virtual
environment, and run `python -m pip install -r requirements.txt`. Verify the
executable with `tesseract --version`. For the Marathi language pack, ensure
`mar.traineddata` is installed in Tesseract's `tessdata` folder. The Dockerfile
installs English and Marathi Tesseract data plus Poppler for PDF conversion.

This OCR warning is separate from Django's model index system check. The
`DocumentChunk` index is named `core_chunk_doc_idx` (under Django's 30-character
limit); migration `0005_rename_documentchunk_index` safely renames the index
created by migration 0004.
