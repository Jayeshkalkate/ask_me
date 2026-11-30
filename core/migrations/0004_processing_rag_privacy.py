from django.db import migrations, models
import django.db.models.deletion
import core.crypto_fields


def normalize_processing_state(apps, schema_editor):
    Document = apps.get_model("core", "Document")
    Document.objects.filter(processed=True).update(processing_status="completed", processing_progress=100, processing_message="Processing complete")
    Document.objects.filter(processed=False, error_message__isnull=False).update(processing_status="failed", processing_message="Processing failed")


def enable_pgvector(apps, schema_editor):
    """Add a native vector column when PostgreSQL permits the extension.

    SQLite and restricted Postgres accounts keep encrypted JSON embeddings;
    they can still use semantic retrieval through the portable fallback.
    """
    connection = schema_editor.connection
    if connection.vendor != "postgresql":
        return
    table = apps.get_model("core", "DocumentChunk")._meta.db_table
    try:
        with connection.cursor() as cursor:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cursor.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS embedding vector(768)")
            cursor.execute(f"CREATE INDEX IF NOT EXISTS core_chunk_embedding_hnsw ON {table} USING hnsw (embedding vector_cosine_ops)")
    except Exception:
        # Do not block a deployment on a managed Postgres provider where the
        # database role cannot install extensions. The RAG service falls back
        # to encrypted JSON embeddings and will report pgvector unavailable.
        return


def disable_pgvector(apps, schema_editor):
    connection = schema_editor.connection
    if connection.vendor == "postgresql":
        table = apps.get_model("core", "DocumentChunk")._meta.db_table
        try:
            with connection.cursor() as cursor:
                cursor.execute("DROP INDEX IF EXISTS core_chunk_embedding_hnsw")
                cursor.execute(f"ALTER TABLE {table} DROP COLUMN IF EXISTS embedding")
        except Exception:
            pass


class Migration(migrations.Migration):
    atomic = False
    dependencies = [("core", "0003_encrypt_sensitive_fields")]
    operations = [
        migrations.AddField("document", "processing_status", models.CharField(choices=[("queued", "Queued"), ("processing", "Processing"), ("completed", "Completed"), ("failed", "Failed")], db_index=True, default="queued", max_length=16)),
        migrations.AddField("document", "processing_progress", models.PositiveSmallIntegerField(default=0)),
        migrations.AddField("document", "processing_message", models.CharField(blank=True, default="Waiting for a worker", max_length=240)),
        migrations.AddField("document", "celery_task_id", models.CharField(blank=True, default="", max_length=255)),
        migrations.AddField("document", "field_confidence", core.crypto_fields.EncryptedJSONField(blank=True, default=dict)),
        migrations.AddField("document", "needs_review", models.BooleanField(db_index=True, default=False)),
        migrations.AddField("document", "review_reasons", core.crypto_fields.EncryptedJSONField(blank=True, default=list)),
        migrations.CreateModel(
            name="DocumentChunk",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("chunk_index", models.PositiveIntegerField()),
                ("page_key", models.CharField(blank=True, default="", max_length=80)),
                ("field_name", models.CharField(blank=True, default="", max_length=160)),
                ("chunk_text", core.crypto_fields.EncryptedTextField(blank=True, default="")),
                ("embedding_json", core.crypto_fields.EncryptedJSONField(blank=True, default=list)),
                ("embedding_model", models.CharField(blank=True, default="", max_length=100)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("document", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="semantic_chunks", to="core.document")),
            ],
            options={"ordering": ["document_id", "chunk_index"]},
        ),
        migrations.AddConstraint(model_name="documentchunk", constraint=models.UniqueConstraint(fields=("document", "chunk_index"), name="unique_document_chunk_index")),
        migrations.AddIndex(model_name="documentchunk", index=models.Index(fields=["document", "chunk_index"], name="core_docume_document_4e3f51_idx")),
        migrations.CreateModel(
            name="ExpiryReminderLog",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("field_name", models.CharField(max_length=160)),
                ("expiry_date", models.DateField()),
                ("days_before", models.PositiveSmallIntegerField()),
                ("sent_at", models.DateTimeField(auto_now_add=True)),
                ("document", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="expiry_reminders", to="core.document")),
            ],
        ),
        migrations.AddConstraint(model_name="expiryreminderlog", constraint=models.UniqueConstraint(fields=("document", "field_name", "expiry_date", "days_before"), name="unique_document_expiry_reminder")),
        migrations.RunPython(normalize_processing_state, migrations.RunPython.noop),
        migrations.RunPython(enable_pgvector, disable_pgvector),
    ]
