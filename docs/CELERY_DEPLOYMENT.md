# Running Celery and Redis

Ask Me document uploads are persisted in Django and queued through Celery. The
web process does not extract documents in a Python thread. A Redis-compatible
broker, at least one worker, and one Beat scheduler are required for background
processing and scheduled expiry reminders.

## Local Docker Compose

1. Copy `.env.example` to `.env`. Set `SECRET_KEY`, `GEMINI_API_KEY`, and (for
   encrypted extracted fields) a stable `DOCUMENT_ENCRYPTION_KEY`.
2. Run `docker compose up --build`. Compose starts PostgreSQL, Redis, Django, a
   Celery worker and Celery Beat.
3. Open `http://localhost:8000`. The first web start runs migrations and
   collectstatic.

## Render deployment

Set `REDIS_URL` on the web service, the worker and Beat process. A Redis URL
   usually uses `rediss://` for TLS on managed providers. Keep the same database,
   Gemini, encryption and storage environment variables on all three processes.

Create two additional Render services from the same repository and branch:

- Background Worker command: `celery -A ask_me worker --loglevel=INFO --concurrency=2`
- Background Beat command: `celery -A ask_me beat --loglevel=INFO`

Use the same build command as the web service (`pip install -r requirements.txt`).
Render Background Workers/paid compute may incur charges; do not create them
unless you accept the plan cost. The web process alone cannot consume the Celery
queue. Without a running worker, uploads remain queued. Without Beat, expiry
email reminders do not run automatically.

## pgvector

The local Docker Compose database uses the upstream `pgvector/pgvector:pg16-bookworm`
image so the vector extension is available locally. Hosted Postgres providers must
also support the `vector` extension or Ask Me will use the encrypted JSON fallback.

Migration `0004_processing_rag_privacy` attempts to enable the PostgreSQL
`vector` extension, add a `vector(768)` column and create an HNSW cosine index.
If the database role cannot create extensions, Ask Me keeps encrypted JSON
embeddings and falls back to per-user cosine search. If pgvector is available,
search uses the database index.

The embedding endpoint uses the same `GEMINI_API_KEY` as extraction and chat.
The embedding model defaults to `gemini-embedding-2` with 768 dimensions.
`GEMINI_EMBEDDING_VERSION` separately tags the model plus chunk/prompt format;
retrieval filters on this tag so incompatible vectors are not mixed.

## Extraction evaluation

Create a labelled JSONL file and run `python manage.py evaluate_extraction
path/to/labels.jsonl --output report.json`. See `evaluation/README.md`. No
accuracy result is meaningful until labels are manually checked against each
original document. Do not publish a benchmark that contains personal data.


## Rebuilding embeddings after a model/prompt change

The indexer uses Gemini Embedding 2 (768 dimensions by default) and stores the
model name with each chunk. It masks sensitive fields before sending chunk or
query text to the embedding API when `REDACT_BEFORE_AI=True`. After changing
the embedding model, chunking or text prefix strategy, bump
`GEMINI_EMBEDDING_VERSION` and run this deliberately because
it calls Gemini and can consume API quota:

```bash
python manage.py reindex_embeddings
# Optional: limit the operation to one account or a small batch
python manage.py reindex_embeddings --user-id 123 --limit 10
```

The command builds the replacement index before swapping it in. If Gemini
returns an error or no usable vector, the previous index is retained.


## Privacy boundary and consent

Uploads require explicit consent because the original image/PDF is sent to
Gemini for initial extraction. The app cannot reliably redact all identifiers
from an image before its first OCR/model pass; users should mask the source
image/PDF themselves before upload when that is required. The redaction toggle
is enabled by default for Q&A and semantic embedding requests, and masks common
identifiers plus sensitive field labels before those later requests. Exact-field
lookup stays local. Native pgvector vectors are numeric vectors in PostgreSQL;
source chunk text and portable JSON embeddings use the app's encrypted model
fields. Account deletion cascades database records and attempts to delete stored
files, but third-party provider retention is governed by that provider's terms.
