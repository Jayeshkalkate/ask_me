"""Run the same idempotent expiry reminder task used by Celery Beat."""
from django.core.management.base import BaseCommand
from core.tasks import send_expiry_reminders


class Command(BaseCommand):
    help = "Send idempotent 30/7/1-day passport and driving-licence reminders."

    def add_arguments(self, parser):
        parser.add_argument("--dry-run", action="store_true", help="Do not send; explain the scheduled thresholds.")

    def handle(self, *args, **options):
        if options["dry_run"]:
            self.stdout.write("Dry run: Celery Beat checks passport and driving-licence expiry fields daily and sends at 30, 7 and 1 day(s) before expiry. No email sent.")
            return
        result = send_expiry_reminders.run()
        self.stdout.write(self.style.SUCCESS(
            f"Checked {result['checked_fields']} expiry field(s); sent {result['sent']} reminder(s)."
        ))
