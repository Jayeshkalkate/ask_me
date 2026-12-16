from django.apps import AppConfig

class CoreConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "core"

    def ready(self):
        # Extraction and AI assistance use the configured provider API.
        # Production provider approval and encryption are enforced in settings/views.
        pass