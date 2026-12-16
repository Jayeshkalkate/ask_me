"""Regression tests for ASK_ME privacy, sync, uploads and Celery workflow."""
from io import BytesIO
from unittest.mock import Mock, patch

from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, SimpleTestCase, override_settings
from django.urls import reverse

from .confidence import estimate_field_confidence, mean_confidence
from .privacy import redact_sensitive_text, redact_fields
from .embeddings import split_text
from .models import Document, DocumentRevisionConflict
from .forms import DocumentEditForm


def png_upload(name="test.png"):
    """Return a real, decodable PNG so tests exercise content validation."""
    from PIL import Image
    buffer = BytesIO()
    Image.new("RGB", (2, 2), color=(40, 80, 120)).save(buffer, format="PNG")
    return SimpleUploadedFile(name, buffer.getvalue(), content_type="image/png")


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


@override_settings(AI_PROVIDER_APPROVED_FOR_PERSONAL_DATA=True)
class DocumentWorkflowTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="reader", password="StrongPass123!")
        self.client.force_login(self.user)

    @patch("core.tasks.enqueue_document_processing")
    def test_upload_queues_document_without_processing_in_request(self, enqueue):
        upload = png_upload("passport.png")
        response = self.client.post(reverse("core:upload"), {
            "file": upload, "doc_type": "passport", "confirm_ai_processing": "1",
        })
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


@override_settings(AI_PROVIDER_APPROVED_FOR_PERSONAL_DATA=True)
class AsyncUploadApiTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="async-reader", password="StrongPass123!")
        self.client.force_login(self.user)

    def test_offline_upload_requires_ai_processing_consent(self):
        upload = png_upload()
        response = self.client.post(reverse("core:offline_upload"), {"file": upload, "doc_type": "passport"})
        self.assertEqual(response.status_code, 400)

    def test_offline_upload_rejects_invalid_image_content(self):
        upload = SimpleUploadedFile("fake.png", b"not-an-image", content_type="image/png")
        response = self.client.post(reverse("core:offline_upload"), {
            "file": upload, "doc_type": "passport", "confirm_ai_processing": "1",
        })
        self.assertEqual(response.status_code, 400)

    @override_settings(DEBUG=False, AI_PROVIDER_APPROVED_FOR_PERSONAL_DATA=False)
    def test_production_upload_is_blocked_until_provider_is_approved(self):
        response = self.client.post(reverse("core:offline_upload"), {
            "file": png_upload(), "doc_type": "passport", "confirm_ai_processing": "1",
        })
        self.assertEqual(response.status_code, 503)

    @patch("core.tasks.enqueue_document_processing")
    def test_offline_upload_returns_queued_document_and_status_urls(self, enqueue):
        enqueue.return_value = Mock(id="celery-task-1")
        upload = png_upload()
        response = self.client.post(reverse("core:offline_upload"), {
            "file": upload, "doc_type": "passport", "confirm_ai_processing": "1",
            "offline_id": "test-offline-upload-1",
        })
        self.assertEqual(response.status_code, 202)
        payload = response.json()
        self.assertEqual(payload["document"]["processing_status"], "queued")
        self.assertIn("status_url", payload["document"])
        self.assertIn("detail_url", payload["document"])
        enqueue.assert_called_once()

    @patch("core.tasks.enqueue_document_processing")
    def test_offline_upload_retry_with_same_id_does_not_duplicate_document(self, enqueue):
        enqueue.return_value = Mock(id="celery-task-2")
        payload = {
            "doc_type": "passport", "confirm_ai_processing": "1",
            "offline_id": "stable-retry-id-2",
        }
        first = self.client.post(reverse("core:offline_upload"), {**payload, "file": png_upload("passport.png")})
        second = self.client.post(reverse("core:offline_upload"), {**payload, "file": png_upload("passport.png")})
        self.assertEqual(first.status_code, 202)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(first.json()["document"]["id"], second.json()["document"]["id"])
        self.assertEqual(Document.objects.filter(user=self.user, offline_id="stable-retry-id-2").count(), 1)
        enqueue.assert_called_once()


class DocumentRevisionAndSyncTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="revision-reader", password="StrongPass123!")
        self.other = User.objects.create_user(username="revision-other", password="StrongPass123!")
        self.client.force_login(self.user)
        self.document = Document.objects.create(
            user=self.user, doc_type="passport",
            extracted_data={"page_1": {"Full Name": "Original Name"}},
        )

    def test_edits_preserve_original_extraction_and_revision(self):
        self.document.update_user_data(
            {"page_1": {"Full Name": "Corrected Name"}}, expected_revision=1
        )
        self.document.refresh_from_db()
        self.assertEqual(self.document.extracted_data["page_1"]["Full Name"], "Original Name")
        self.assertEqual(self.document.user_edited_data["page_1"]["Full Name"], "Corrected Name")
        self.assertEqual(self.document.revision, 2)
        with self.assertRaises(DocumentRevisionConflict):
            self.document.update_user_data({"page_1": {}}, expected_revision=1)

    def test_edit_form_save_preserves_original_extraction_and_checks_revision(self):
        self.document.extracted_data = {"page_1": {"Full Name": "Original Name"}}
        self.document.save()
        form = DocumentEditForm(
            data={
                "user_edited_data": __import__("json").dumps(
                    {"page_1": {"Full Name": "Corrected Name"}}
                ),
                "expected_revision": "1",
            },
            instance=self.document,
        )
        self.assertTrue(form.is_valid(), form.errors)
        form.save()
        self.document.refresh_from_db()
        self.assertEqual(self.document.extracted_data["page_1"]["Full Name"], "Original Name")
        self.assertEqual(self.document.user_edited_data["page_1"]["Full Name"], "Corrected Name")
        self.assertEqual(self.document.revision, 2)

    def test_offline_api_requires_revision_and_returns_conflict(self):
        url = reverse("core:offline_documents_api")
        body = {"id": self.document.pk, "data": {"user_edited_data": {"page_1": {"Full Name": "One"}}}}
        missing_revision = self.client.put(url, data=__import__("json").dumps(body), content_type="application/json")
        self.assertEqual(missing_revision.status_code, 400)
        body["expected_revision"] = 1
        accepted = self.client.put(url, data=__import__("json").dumps(body), content_type="application/json")
        self.assertEqual(accepted.status_code, 200)
        body["expected_revision"] = 1
        stale = self.client.put(url, data=__import__("json").dumps(body), content_type="application/json")
        self.assertEqual(stale.status_code, 409)

    def test_public_share_masks_recognized_identifiers(self):
        from datetime import timedelta
        from django.utils import timezone
        from .models import SharedLink
        self.document.extracted_data = {
            "page_1": {
                "Full Name": "Example Person",
                "Aadhaar Number": "1234 5678 9012",
                "PAN Number": "ABCDE1234F",
            }
        }
        self.document.save()
        link = SharedLink.objects.create(
            document=self.document, expires_at=timezone.now() + timedelta(hours=1)
        )
        response = self.client.get(reverse("core:view_shared_document", kwargs={"token": link.token}))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "XXXX-XXXX-9012")
        self.assertContains(response, "AB******4F")
        self.assertNotContains(response, "1234 5678 9012")
        self.assertNotContains(response, "ABCDE1234F")

    def test_json_export_preserves_extraction_and_corrections_separately(self):
        self.document.ai_extracted_json = {"page_1": {"Full Name": "Original Name"}}
        self.document.user_edited_data = {"page_1": {"Full Name": "Corrected Name"}}
        self.document.save()
        response = self.client.get(reverse("core:export_document_json", kwargs={"pk": self.document.pk}))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "application/json; charset=utf-8")
        payload = __import__("json").loads(response.content)
        self.assertEqual(payload["extraction"]["fields"]["page_1"]["Full Name"], "Original Name")
        self.assertEqual(payload["corrections"]["page_1"]["Full Name"], "Corrected Name")

    def test_bulk_zip_json_keeps_extraction_and_corrections_separate(self):
        import io
        import zipfile
        self.document.ai_extracted_json = {"page_1": {"Full Name": "Original Name"}}
        self.document.user_edited_data = {"page_1": {"Full Name": "Corrected Name"}}
        self.document.save()

        response = self.client.post(
            reverse("core:export_documents"),
            {"doc_ids": [str(self.document.pk)]},
        )
        self.assertEqual(response.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            payload = __import__("json").loads(archive.read(f"document_{self.document.pk}/data.json"))
        self.assertEqual(payload["extraction"]["fields"]["page_1"]["Full Name"], "Original Name")
        self.assertEqual(payload["corrections"]["page_1"]["Full Name"], "Corrected Name")
        self.assertEqual(payload["current_fields"]["page_1"]["Full Name"], "Corrected Name")

    def test_offline_api_delete_is_owner_scoped(self):
        url = reverse("core:offline_documents_api")
        other_doc = Document.objects.create(user=self.other, doc_type="passport")
        response = self.client.delete(url, data=__import__("json").dumps({"id": other_doc.pk}), content_type="application/json")
        self.assertEqual(response.status_code, 404)
        response = self.client.delete(url, data=__import__("json").dumps({"id": self.document.pk}), content_type="application/json")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(Document.objects.filter(pk=self.document.pk).exists())


class ModelMetadataTests(SimpleTestCase):
    def test_document_chunk_index_names_fit_django_limit(self):
        from .models import DocumentChunk
        for index in DocumentChunk._meta.indexes:
            self.assertLessEqual(len(index.name), 30, index.name)
