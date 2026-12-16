from django.db import migrations, models
from django.db.models import Q
import django.utils.timezone


class Migration(migrations.Migration):
    dependencies = [("core", "0005_rename_documentchunk_index")]

    operations = [
        migrations.AddField(
            model_name="document",
            name="revision",
            field=models.PositiveIntegerField(default=1),
        ),
        migrations.AddField(
            model_name="document",
            name="updated_at",
            field=models.DateTimeField(auto_now=True, db_index=True, default=django.utils.timezone.now),
            preserve_default=False,
        ),
        migrations.AddConstraint(
            model_name="document",
            constraint=models.UniqueConstraint(
                fields=("user", "offline_id"),
                condition=Q(offline_id__isnull=False) & ~Q(offline_id=""),
                name="unique_user_offline_document_id",
            ),
        ),
    ]
