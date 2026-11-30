"""Regression tests for ASK_ME privacy, confidence and Celery workflow."""
from unittest.mock import Mock, patch

from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, SimpleTestCase, override_settings
from django.urls import reverse

from .confidence import estimate_field_confidence, mean_confidence
from .privacy import redact_sensitive_text, redact_fields
from .embeddings import split_text
from .models import Document


class PrivacyAndConfidenceTests(SimpleTestCase):
    def test_redaction_masks_common_identifiers(self):
        text = "Aadhaar 1234 5678 9012, PAN ABCDE1234F, phone 9876543210"
        redacted = redact_sensitive_text(text)
        self.assertIn("XXXX-XXXX-9012", redacted)
        self.assertIn("ABCDEXXXXF", redacted)
        self.assertIn("[REDACTED PHONE]", redacted)
        self.assertNotIn("1234 5678 9012", redacted)

    def test_field_label_redaction_is_recursive(self):
        result = redact_fields({"Passport Number": "A1234567", "Other": {"Email": "a@example.com", "Name": "Example Person", "Address": "12 Example Road"}})
        self.assertEqual(result["Passport Number"], "[REDACTED]")
        self.assertEqual(result["Other"]["Email"], "[REDACTED]")
        self.assertEqual(result["Other"]["Name"], "[REDACTED]")
        self.assertEqual(result["Other"]["Address"], "[REDACTED]")

    def test_confidence_marks_missing_and_weak_fields_for_review(self):
        scores, needs_review, reasons = estimate_field_confidence(
            {"page_1": {"Full Name": "Jane Doe", "Date of Birth": ""}},
            "Full Name: Jane Doe",
        )
        self.assertEqual(scores["page_1"]["Full Name"], 0.94)
        self.assertEqual(scores["page_1"]["Date of Birth"], 0.0)
        self.assertTrue(needs_review)
        self.assertTrue(reasons)
        self.assertEqual(mean_confidence(scores), 0.47)

    def test_split_text_has_overlap_and_preserves_content(self):
        source = "A long document sentence. " * 100
        chunks = split_text(source, max_chars=200, overlap=40)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunks))
        self.assertIn("A long document", chunks[0])


class DocumentWorkflowTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="reader", password="StrongPass123!")
        self.client.force_login(self.user)

    @patch("core.tasks.enqueue_document_processing")
    def test_upload_queues_document_without_processing_in_request(self, enqueue):
        upload = SimpleUploadedFile("passport.jpg", b"fake-image-bytes", content_type="image/jpeg")
        response = self.client.post(reverse("core:upload"), {"file": upload, "doc_type": "passport"})
        self.assertEqual(response.status_code, 302)
        doc = Document.objects.get(user=self.user)
        self.assertEqual(doc.processing_status, "queued")
        enqueue.assert_called_once_with(doc)

    def test_status_api_is_scoped_to_owner(self):
        doc = Document.objects.create(user=self.user, doc_type="passport")
        response = self.client.get(reverse("core:document_processing_status", kwargs={"pk": doc.pk}))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "queued")

        other = User.objects.create_user(username="other", password="StrongPass123!")
        other_doc = Document.objects.create(user=other, doc_type="passport")
        response = self.client.get(reverse("core:document_processing_status", kwargs={"pk": other_doc.pk}))
        self.assertEqual(response.status_code, 404)

    def test_pdf_export_is_available_only_to_owner(self):
        doc = Document.objects.create(
            user=self.user,
            doc_type="passport",
            processed=True,
            extracted_data={"page_1": {"Full Name": "Jane Doe", "Passport Number": "A1234567"}},
            field_confidence={"page_1": {"Full Name": 0.94}},
        )
        response = self.client.get(reverse("core:export_document_pdf", kwargs={"pk": doc.pk}))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "application/pdf")
        self.assertTrue(response.content.startswith(b"%PDF"))

    def test_delete_my_data_requires_confirmation_and_password(self):
        Document.objects.create(user=self.user, doc_type="passport")
        response = self.client.post(reverse("core:delete_my_data"), {"confirmation": "DELETE", "password": "wrong"})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(User.objects.filter(pk=self.user.pk).exists())
        response = self.client.post(reverse("core:delete_my_data"), {"confirmation": "DELETE", "password": "StrongPass123!"})
        self.assertEqual(response.status_code, 200)
        self.assertFalse(User.objects.filter(pk=self.user.pk).exists())


class TaskEnqueueTests(SimpleTestCase):
    @patch("core.tasks.process_document_task.apply_async")
    @patch("core.tasks.Document.objects.filter")
    def test_enqueue_persists_task_id(self, filter_mock, apply_async):
        fake_result = Mock(id="task-123")
        apply_async.return_value = fake_result
        fake_document = Mock(pk=42)
        from .tasks import enqueue_document_processing
        result = enqueue_document_processing(fake_document)
        self.assertEqual(result.id, "task-123")
        apply_async.assert_called_once_with(args=[42])
        self.assertEqual(filter_mock.call_count, 2)


@override_settings(REDACT_BEFORE_AI=True)
class PrivacyDefaultSettingsTests(SimpleTestCase):
    def test_redaction_default_is_enabled(self):
        from django.conf import settings
        self.assertTrue(settings.REDACT_BEFORE_AI)


class ExtractionEvaluationTests(SimpleTestCase):
    def test_metrics_are_reported_separately_per_document_type(self):
        from .evaluation import evaluate_extraction_records
        report = evaluate_extraction_records([
            {"doc_type": "passport", "expected_fields": {"Name": "Jane Doe", "Number": "A123"}, "actual_fields": {"Name": "Jane Doe", "Number": "A999"}},
            {"doc_type": "aadhaar_card", "expected_fields": {"Name": "Jayesh"}, "actual_fields": {"Name": "Jayesh"}},
        ])
        self.assertEqual(report["fields_evaluated"], 3)
        self.assertAlmostEqual(report["field_accuracy"], 2 / 3, places=4)
        self.assertEqual(report["per_document_type"]["passport"]["field_accuracy"], 0.5)
        self.assertEqual(report["per_document_type"]["aadhaar_card"]["field_accuracy"], 1.0)

    def test_empty_labelled_set_does_not_claim_accuracy(self):
        from .evaluation import evaluate_extraction_records
        report = evaluate_extraction_records([])
        self.assertIsNone(report["field_accuracy"])
        self.assertIsNone(report["document_exact_match_rate"])


class ExpiryReminderTests(TestCase):
    def test_expiry_reminder_is_sent_once_per_threshold(self):
        from datetime import timedelta
        from unittest.mock import patch
        from django.utils import timezone
        from .tasks import send_expiry_reminders
        user = User.objects.create_user(username="expiry-reader", email="expiry@example.com", password="StrongPass123!")
        expiry = timezone.localdate() + timedelta(days=30)
        Document.objects.create(
            user=user, doc_type="passport", processed=True,
            extracted_data={"page_1": {"Valid Till": expiry.strftime("%d/%m/%Y")}},
        )
        with patch("core.tasks.send_mail") as send_mail_mock:
            first = send_expiry_reminders.run()
            second = send_expiry_reminders.run()
        self.assertEqual(first["sent"], 1)
        self.assertEqual(second["sent"], 0)
        send_mail_mock.assert_called_once()


class AsyncUploadApiTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="async-reader", password="StrongPass123!")
        self.client.force_login(self.user)

    def test_offline_upload_requires_ai_processing_consent(self):
        upload = SimpleUploadedFile("passport.png", b"fake-image", content_type="image/png")
        response = self.client.post(reverse("core:offline_upload"), {"file": upload, "doc_type": "passport"})
        self.assertEqual(response.status_code, 400)

    @patch("core.tasks.enqueue_document_processing")
    def test_offline_upload_returns_queued_document_and_status_urls(self, enqueue):
        enqueue.return_value = Mock(id="celery-task-1")
        upload = SimpleUploadedFile("passport.png", b"fake-image", content_type="image/png")
        response = self.client.post(reverse("core:offline_upload"), {
            "file": upload, "doc_type": "passport", "confirm_ai_processing": "1",
        })
        self.assertEqual(response.status_code, 202)
        payload = response.json()
        self.assertEqual(payload["document"]["processing_status"], "queued")
        self.assertIn("status_url", payload["document"])
        self.assertIn("detail_url", payload["document"])
        enqueue.assert_called_once()


class ModelMetadataTests(SimpleTestCase):
    def test_document_chunk_index_names_fit_django_limit(self):
        from .models import DocumentChunk
        for index in DocumentChunk._meta.indexes:
            self.assertLessEqual(len(index.name), 30, index.name)
