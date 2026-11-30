"""Rebuild source-aware embeddings for processed documents.

Run after changing the Gemini embedding model or embedding text prefixes.
This command makes external Gemini requests and may consume API quota.
"""
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from core.embeddings import index_document
from core.models import Document


class Command(BaseCommand):
    help = "Rebuild semantic embeddings for processed documents using the configured Gemini model."

    def add_arguments(self, parser):
        parser.add_argument("--user-id", type=int, help="Only reindex documents belonging to this user ID")
        parser.add_argument("--limit", type=int, help="Reindex at most this many documents")

    def handle(self, *args, **options):
        if not getattr(settings, "GEMINI_API_KEY", ""):
            raise CommandError("GEMINI_API_KEY is required to rebuild semantic embeddings.")
        queryset = Document.objects.filter(processed=True).order_by("pk")
        if options.get("user_id"):
            queryset = queryset.filter(user_id=options["user_id"])
        if options.get("limit"):
            if options["limit"] < 1:
                raise CommandError("--limit must be greater than zero.")
            queryset = queryset[:options["limit"]]

        documents = list(queryset.only("pk", "doc_type"))
        self.stdout.write(f"Reindexing {len(documents)} processed document(s) with {settings.GEMINI_EMBEDDING_MODEL} ({settings.GEMINI_EMBEDDING_VERSION}).")
        indexed_documents = 0
        indexed_chunks = 0
        failed_documents = []
        for document in documents:
            try:
                count = index_document(document.pk)
                if count:
                    indexed_documents += 1
                    indexed_chunks += count
                else:
                    failed_documents.append(document.pk)
            except Exception as exc:
                failed_documents.append(document.pk)
                self.stderr.write(self.style.WARNING(f"Document {document.pk}: {exc}"))
        self.stdout.write(self.style.SUCCESS(
            f"Indexed {indexed_chunks} chunk(s) across {indexed_documents} document(s)."
        ))
        if failed_documents:
            self.stderr.write(self.style.WARNING(
                f"No index replacement for {len(failed_documents)} document(s): {failed_documents[:30]}"
            ))
