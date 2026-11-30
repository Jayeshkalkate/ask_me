"""Document chunking, Gemini embeddings and optional PostgreSQL/pgvector RAG.

When PostgreSQL has the `vector` extension, nearest-neighbour retrieval uses
pgvector cosine distance. SQLite/dev environments and installations without
the extension keep encrypted JSON embeddings and use a small in-process
cosine fallback. Source text is encrypted in DocumentChunk.chunk_text.
"""
import json
import logging
import math
import re
from typing import Iterable

import requests
from django.conf import settings
from django.db import connection, transaction

from .models import Document, DocumentChunk

logger = logging.getLogger(__name__)
EMBEDDING_DIMENSIONS = 768


def split_text(text: str, max_chars: int = 850, overlap: int = 120) -> list[str]:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = text.rfind(". ", start + max_chars // 2, end)
            if boundary > start:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def generate_embedding(text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float] | None:
    """Create a 768d embedding using Gemini's current REST schema.

    Gemini Embedding 2 does not accept the legacy ``taskType`` property. For
    asymmetric retrieval it expects task instructions in the text itself:
    document chunks use ``title: ... | text: ...`` and queries use
    ``task: question answering | query: ...``. The legacy 001 model keeps its
    documented taskType request shape for projects that explicitly configure it.
    """
    api_key = getattr(settings, "GEMINI_API_KEY", "")
    if not api_key or not str(text or "").strip():
        return None

    model = getattr(settings, "GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent"
    input_text = str(text)[:12000]
    payload = {
        "model": f"models/{model}",
        "content": {"parts": [{"text": input_text}]},
        "output_dimensionality": EMBEDDING_DIMENSIONS,
    }
    if model == "gemini-embedding-2":
        if task_type == "RETRIEVAL_QUERY":
            payload["content"]["parts"][0]["text"] = f"task: question answering | query: {input_text}"
        else:
            payload["content"]["parts"][0]["text"] = f"title: none | text: {input_text}"
    else:
        # Gemini Embedding 1 uses the legacy taskType request parameter.
        payload["taskType"] = task_type

    try:
        response = requests.post(url, headers={"x-goog-api-key": api_key}, json=payload, timeout=30)
        response.raise_for_status()
        body = response.json()
        # Gemini Embedding 2 returns `embeddings: [{values: [...] }]` while
        # the older text-only endpoint returned `embedding: {values: [...]}`.
        embedding_rows = body.get("embeddings") or []
        if embedding_rows:
            values = embedding_rows[0].get("values", [])
        else:
            values = body.get("embedding", {}).get("values", [])
        if len(values) != EMBEDDING_DIMENSIONS:
            logger.warning("Embedding model returned %s dimensions; expected %s", len(values), EMBEDDING_DIMENSIONS)
            return None
        return [float(value) for value in values]
    except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
        logger.warning("Embedding generation failed: %s", exc)
        return None


def build_document_chunks(document: Document) -> list[dict]:
    """Create page/field-aware chunks for useful, citable retrieval."""
    result = []
    display_data = document.display_data or {}
    for page_key, page in display_data.items():
        if not isinstance(page, dict):
            continue
        for field, value in page.items():
            if str(field).startswith("_") or value in (None, "", [], {}):
                continue
            content = f"{field}: {value}"
            result.append({"page_key": str(page_key), "field_name": str(field), "chunk_text": content[:4000]})
    if not result and document.extracted_text:
        for index, text in enumerate(split_text(document.extracted_text)):
            result.append({"page_key": f"text_{index + 1}", "field_name": "Document text", "chunk_text": text})
    return result


def pgvector_available() -> bool:
    if connection.vendor != "postgresql":
        return False
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
            return bool(cursor.fetchone()[0])
    except Exception:
        logger.exception("Unable to check pgvector extension")
        return False


def ensure_pgvector_column() -> bool:
    """Best-effort runtime setup for databases where extension is pre-enabled."""
    if connection.vendor != "postgresql":
        return False
    try:
        with connection.cursor() as cursor:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cursor.execute(f"ALTER TABLE {DocumentChunk._meta.db_table} ADD COLUMN IF NOT EXISTS embedding vector({EMBEDDING_DIMENSIONS})")
            cursor.execute(f"CREATE INDEX IF NOT EXISTS core_chunk_embedding_hnsw ON {DocumentChunk._meta.db_table} USING hnsw (embedding vector_cosine_ops)")
        return True
    except Exception as exc:
        logger.warning("pgvector not ready; semantic search will use JSON fallback: %s", exc)
        return False


def index_document(document_id: int) -> int:
    """Build a complete new index before swapping out the previous one.

    This avoids destroying a user's last usable semantic index when Gemini is
    temporarily unavailable, rate-limited, or returns an incompatible vector.
    """
    document = Document.objects.select_related("user").get(pk=document_id)
    chunks = build_document_chunks(document)
    if not chunks:
        DocumentChunk.objects.filter(document=document).delete()
        return 0

    use_pgvector = ensure_pgvector_column()
    embedding_model = getattr(settings, "GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
    prepared = []
    for index, item in enumerate(chunks):
        # Sensitive identifiers are masked before the text reaches Google's
        # embedding API. The original text remains encrypted in our database
        # for local exact-field lookup and source citations.
        embedding_text = item["chunk_text"]
        if getattr(settings, "REDACT_BEFORE_AI", True):
            from .privacy import redact_sensitive_text, redact_field_value
            raw_value = embedding_text.split(":", 1)[-1].strip()
            safe_value = redact_field_value(item["field_name"], raw_value)
            embedding_text = f"{item['field_name']}: {safe_value}"
            embedding_text = redact_sensitive_text(embedding_text)
        embedding = generate_embedding(embedding_text, "RETRIEVAL_DOCUMENT")
        if not embedding or len(embedding) != EMBEDDING_DIMENSIONS:
            logger.warning(
                "Keeping existing semantic index for document %s: embedding %s/%s failed",
                document.pk, index + 1, len(chunks),
            )
            return 0
        prepared.append({**item, "index": index, "embedding": embedding})

    # Swap all chunks in one transaction so readers never see an empty or
    # half-written index after a transient API failure.
    with transaction.atomic():
        DocumentChunk.objects.filter(document=document).delete()
        created_chunks = []
        for item in prepared:
            created_chunks.append(DocumentChunk.objects.create(
                document=document,
                chunk_index=item["index"],
                page_key=item["page_key"],
                field_name=item["field_name"],
                chunk_text=item["chunk_text"],
                embedding_json=item["embedding"],
                embedding_model=getattr(settings, "GEMINI_EMBEDDING_VERSION", f"{embedding_model}:ask-me-rag-v2"),
            ))
        if use_pgvector:
            # Do not swallow a database error inside the transaction: a failed
            # native-vector write rolls back the whole replacement, preserving
            # the previous usable index. JSON-only fallback is selected earlier
            # when the extension/column cannot be provisioned.
            with connection.cursor() as cursor:
                for chunk, item in zip(created_chunks, prepared):
                    vector_literal = "[" + ",".join(f"{v:.8f}" for v in item["embedding"]) + "]"
                    cursor.execute(
                        f"UPDATE {DocumentChunk._meta.db_table} SET embedding = %s::vector WHERE id = %s",
                        [vector_literal, chunk.pk],
                    )
    return len(prepared)


def _cosine_similarity(left: Iterable[float], right: Iterable[float]) -> float:
    left, right = list(left), list(right)
    if not left or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


def semantic_search(user, query: str, limit: int = 6, redact_sensitive: bool | None = None) -> list[dict]:
    safe_query = query
    if redact_sensitive is None:
        redact_sensitive = getattr(settings, "REDACT_BEFORE_AI", True)
    if redact_sensitive:
        from .privacy import redact_sensitive_text
        safe_query = redact_sensitive_text(query)
    query_embedding = generate_embedding(safe_query, "RETRIEVAL_QUERY")
    if not query_embedding:
        return []
    # DDL belongs in migrations/indexing, never in the user-facing chat path.
    # Querying a vector column should not attempt ALTER TABLE for every message.
    if pgvector_available():
        try:
            vector_literal = "[" + ",".join(f"{v:.8f}" for v in query_embedding) + "]"
            sql = f"""
                SELECT c.id, 1 - (c.embedding <=> %s::vector) AS similarity
                FROM {DocumentChunk._meta.db_table} c
                INNER JOIN {Document._meta.db_table} d ON d.id = c.document_id
                WHERE d.user_id = %s AND d.processed = TRUE AND c.embedding IS NOT NULL AND c.embedding_model = %s
                ORDER BY c.embedding <=> %s::vector LIMIT %s
            """
            with connection.cursor() as cursor:
                cursor.execute(sql, [vector_literal, user.pk, getattr(settings, "GEMINI_EMBEDDING_VERSION", f"{getattr(settings, 'GEMINI_EMBEDDING_MODEL', 'gemini-embedding-2')}:ask-me-rag-v2"), vector_literal, limit])
                rows = cursor.fetchall()
            ranked = [(chunk_id, float(score)) for chunk_id, score in rows]
            chunks = {chunk.pk: chunk for chunk in DocumentChunk.objects.filter(id__in=[r[0] for r in ranked]).select_related("document")}
            return [{"chunk": chunks[cid], "score": score} for cid, score in ranked if cid in chunks]
        except Exception:
            logger.exception("pgvector semantic search failed; using JSON fallback")
    candidates = DocumentChunk.objects.filter(
        document__user=user, document__processed=True,
        embedding_model=getattr(settings, "GEMINI_EMBEDDING_VERSION", f"{getattr(settings, 'GEMINI_EMBEDDING_MODEL', 'gemini-embedding-2')}:ask-me-rag-v2"),
    ).select_related("document")
    scored = [(chunk, _cosine_similarity(query_embedding, chunk.embedding_json or [])) for chunk in candidates]
    scored.sort(key=lambda item: item[1], reverse=True)
    return [{"chunk": chunk, "score": score} for chunk, score in scored[:limit] if score > 0]


def evaluate_retrieval(eval_rows: list[dict], search_fn=semantic_search) -> dict:
    """Small retrieval evaluation helper; eval rows need user, query, expected_document_id."""
    total = len(eval_rows)
    hits = 0
    reciprocal_ranks = []
    for row in eval_rows:
        results = search_fn(row["user"], row["query"], limit=10)
        ids = [result["chunk"].document_id for result in results]
        expected = row["expected_document_id"]
        if expected in ids:
            hits += 1
            reciprocal_ranks.append(1 / (ids.index(expected) + 1))
        else:
            reciprocal_ranks.append(0)
    return {"queries": total, "hit_rate_at_10": (hits / total) if total else None, "mrr": (sum(reciprocal_ranks) / total) if total else None}
