"""Tests for semantic retrieval, chunk ownership, and RAG source metadata."""
from unittest.mock import Mock, patch

from django.contrib.auth.models import User
from django.test import TestCase

from .embeddings import build_document_chunks, semantic_search
from .models import Document, DocumentChunk


class SemanticRetrievalTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="semantic-user", password="StrongPass123!")
        self.document = Document.objects.create(
            user=self.user,
            doc_type="passport",
            processed=True,
            extracted_data={"page_1": {"Passport Number": "A1234567", "Nationality": "Indian"}},
        )

    def test_chunking_keeps_field_and_page_labels(self):
        chunks = build_document_chunks(self.document)
        self.assertTrue(any(row["field_name"] == "Passport Number" for row in chunks))
        self.assertTrue(all(row["page_key"] == "page_1" for row in chunks))

    @patch("core.embeddings.generate_embedding", return_value=[1.0, 0.0, 0.0])
    def test_json_fallback_semantic_search_is_user_scoped(self, _embedding):
        DocumentChunk.objects.create(
            document=self.document,
            chunk_index=0,
            page_key="page_1",
            field_name="Nationality",
            chunk_text="Nationality: Indian",
            embedding_json=[1.0, 0.0, 0.0],
            embedding_model="gemini-embedding-2:ask-me-rag-v2",
        )
        other = User.objects.create_user(username="other-semantic", password="StrongPass123!")
        results = semantic_search(self.user, "What nationality is recorded?", limit=5)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["chunk"].document.user_id, self.user.pk)
        self.assertGreater(results[0]["score"], 0.99)
        self.assertEqual(semantic_search(other, "nationality", limit=5), [])

    @patch("core.embeddings.ensure_pgvector_column", return_value=False)
    @patch("core.embeddings.generate_embedding", return_value=[0.1, 0.2, 0.3])
    def test_sensitive_fields_are_redacted_before_embedding_api(self, embed_mock, _pgvector):
        self.document.extracted_data = {"page_1": {"Aadhaar Number": "1234 5678 9012", "Full Name": "Example Person"}}
        self.document.save()
        from .embeddings import index_document
        index_document(self.document.pk)
        sent_texts = [call.args[0] for call in embed_mock.call_args_list]
        self.assertTrue(sent_texts)
        self.assertTrue(all("1234 5678 9012" not in text for text in sent_texts))
        self.assertTrue(any("XXXX-XXXX-9012" in text or "[REDACTED]" in text for text in sent_texts))

    @patch("core.embeddings.generate_embedding", return_value=None)
    def test_query_text_is_redacted_before_embedding_request(self, embed_mock):
        from django.test import override_settings
        with override_settings(REDACT_BEFORE_AI=True):
            semantic_search(self.user, "Find Aadhaar 1234 5678 9012")
        sent_query = embed_mock.call_args.args[0]
        self.assertNotIn("1234 5678 9012", sent_query)
        self.assertIn("XXXX-XXXX-9012", sent_query)

    @patch("core.embeddings.ensure_pgvector_column", return_value=False)
    @patch("core.embeddings.generate_embedding", return_value=None)
    def test_failed_reindex_preserves_previous_chunks(self, _embed, _pgvector):
        from .embeddings import index_document
        existing = DocumentChunk.objects.create(
            document=self.document, chunk_index=0, page_key="page_1",
            field_name="Nationality", chunk_text="Nationality: Indian",
            embedding_json=[1.0, 0.0, 0.0], embedding_model="gemini-embedding-2:ask-me-rag-v2",
        )
        count = index_document(self.document.pk)
        self.assertEqual(count, 0)
        self.assertTrue(DocumentChunk.objects.filter(pk=existing.pk).exists())

    @patch("core.embeddings.ensure_pgvector_column", return_value=False)
    @patch("core.embeddings.generate_embedding", return_value=[0.2] * 768)
    def test_successful_reindex_replaces_previous_chunks(self, _embed, _pgvector):
        from .embeddings import index_document
        old = DocumentChunk.objects.create(
            document=self.document, chunk_index=0, page_key="old",
            field_name="Old field", chunk_text="Old field: old",
            embedding_json=[1.0, 0.0, 0.0], embedding_model="old-model",
        )
        count = index_document(self.document.pk)
        self.assertEqual(count, 2)
        self.assertFalse(DocumentChunk.objects.filter(pk=old.pk).exists())
        self.assertEqual(DocumentChunk.objects.filter(document=self.document, embedding_model="gemini-embedding-2:ask-me-rag-v2").count(), 2)


class GeminiEmbeddingRequestTests(TestCase):
    @patch("core.embeddings.requests.post")
    def test_embedding_2_uses_task_prefix_and_plural_response(self, post):
        from django.test import override_settings
        from .embeddings import generate_embedding
        response = Mock()
        response.json.return_value = {"embeddings": [{"values": [0.25] * 768}]}
        post.return_value = response
        with override_settings(GEMINI_API_KEY="test-key", GEMINI_EMBEDDING_MODEL="gemini-embedding-2"):
            result = generate_embedding("Passport Number: [REDACTED]", "RETRIEVAL_DOCUMENT")
        self.assertEqual(len(result), 768)
        payload = post.call_args.kwargs["json"]
        self.assertNotIn("taskType", payload)
        self.assertTrue(payload["content"]["parts"][0]["text"].startswith("title: none | text:"))
        self.assertEqual(payload["output_dimensionality"], 768)

    @patch("core.embeddings.requests.post")
    def test_embedding_2_query_uses_question_answering_prefix(self, post):
        from django.test import override_settings
        from .embeddings import generate_embedding
        response = Mock()
        response.json.return_value = {"embeddings": [{"values": [0.1] * 768}]}
        post.return_value = response
        with override_settings(GEMINI_API_KEY="test-key", GEMINI_EMBEDDING_MODEL="gemini-embedding-2"):
            result = generate_embedding("When does my passport expire?", "RETRIEVAL_QUERY")
        self.assertEqual(len(result), 768)
        payload = post.call_args.kwargs["json"]
        self.assertTrue(payload["content"]["parts"][0]["text"].startswith("task: question answering | query:"))

    @patch("core.embeddings.requests.post")
    def test_legacy_embedding_model_keeps_task_type(self, post):
        from django.test import override_settings
        from .embeddings import generate_embedding
        response = Mock()
        response.json.return_value = {"embedding": {"values": [0.2] * 768}}
        post.return_value = response
        with override_settings(GEMINI_API_KEY="test-key", GEMINI_EMBEDDING_MODEL="gemini-embedding-001"):
            result = generate_embedding("Passport Number", "RETRIEVAL_DOCUMENT")
        self.assertEqual(len(result), 768)
        self.assertEqual(post.call_args.kwargs["json"]["taskType"], "RETRIEVAL_DOCUMENT")
