from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [("core", "0004_processing_rag_privacy")]

    operations = [
        migrations.RenameIndex(
            model_name="documentchunk",
            old_name="core_docume_document_4e3f51_idx",
            new_name="core_chunk_doc_idx",
        ),
    ]
