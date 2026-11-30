"""Evaluate extraction against a labelled JSONL set without modifying documents.

Each line: {"document_id": 123, "doc_type": "passport",
            "expected_fields": {"Passport Number": "..."}}
"""
import json
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from core.evaluation import evaluate_extraction_records
from core.models import Document


class Command(BaseCommand):
    help = "Evaluate extracted fields against a labelled JSONL dataset."

    def add_arguments(self, parser):
        parser.add_argument("dataset", help="Path to a labelled .jsonl file")
        parser.add_argument("--output", help="Optional output path for the JSON report")

    def handle(self, *args, **options):
        dataset = Path(options["dataset"])
        if not dataset.is_file():
            raise CommandError(f"Dataset not found: {dataset}")
        rows = []
        for line_number, line in enumerate(dataset.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CommandError(f"Invalid JSON on line {line_number}: {exc}")
            if not item.get("document_id") or not isinstance(item.get("expected_fields"), dict):
                raise CommandError(f"Line {line_number} needs document_id and expected_fields")
            try:
                doc = Document.objects.get(pk=item["document_id"])
            except Document.DoesNotExist:
                self.stderr.write(self.style.WARNING(f"Skipping missing document {item['document_id']} on line {line_number}"))
                continue
            if item.get("doc_type") and item["doc_type"] != doc.doc_type:
                self.stderr.write(self.style.WARNING(f"Document {doc.pk}: dataset type differs from stored type"))
            actual = {}
            for page in (doc.extracted_data or {}).values():
                if isinstance(page, dict):
                    actual.update({key: value for key, value in page.items() if not str(key).startswith("_")})
            rows.append({"doc_type": doc.doc_type, "expected_fields": item["expected_fields"], "actual_fields": actual})

        report = evaluate_extraction_records(rows)
        rendered = json.dumps(report, indent=2, ensure_ascii=False)
        if options.get("output"):
            Path(options["output"]).write_text(rendered + "\n", encoding="utf-8")
        self.stdout.write(rendered)
        if not rows:
            self.stderr.write(self.style.WARNING("No labelled documents were evaluated; no accuracy claim can be made."))
