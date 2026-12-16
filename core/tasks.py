"""Celery tasks for document extraction, semantic indexing and expiry notices."""
import logging
import os
import tempfile
from datetime import timedelta
from shutil import copyfileobj

from celery import shared_task
from dateutil import parser as date_parser
from dateutil.parser import ParserError
from django.conf import settings
from django.core.mail import send_mail
from django.db import IntegrityError
from django.utils import timezone

from .confidence import estimate_field_confidence, mean_confidence
from .models import Document, DocumentChunk, DOCUMENT_FIELD_TEMPLATES, ExpiryReminderLog
from .ai_utils import detect_document_type
from .ai_extract import extract_document_ai
from .utils import build_document_text_and_fields

logger = logging.getLogger(__name__)


def enqueue_document_processing(document: Document):
    """Queue extraction and persist the Celery task id/status for the UI."""
    # Set the durable state before publishing to avoid a fast worker completing
    # before a later status update accidentally overwrites it back to queued.
    Document.objects.filter(pk=document.pk).update(
        processing_status="queued", processing_progress=2,
        processing_message="Waiting for a document worker", processed=False,
        error_message=None,
    )
    result = process_document_task.apply_async(args=[document.pk])
    Document.objects.filter(pk=document.pk).update(celery_task_id=result.id)
    return result


@shared_task(bind=True, name="core.tasks.process_document_task")
def process_document_task(self, document_id: int):
    """Extract a user's document in a worker process, not a web thread."""
    document = None
    try:
        document = Document.objects.get(pk=document_id)
        if not settings.DEBUG and not settings.AI_PROVIDER_APPROVED_FOR_PERSONAL_DATA:
            document.processing_status = "failed"
            document.processing_progress = 100
            document.processing_message = "AI processing is disabled by the administrator"
            document.error_message = (
                "The configured AI provider has not been approved for personal-document processing. "
                "Contact the administrator before retrying."
            )
            document.processed = False
            document.processed_at = timezone.now()
            document.save(update_fields=[
                "processing_status", "processing_progress", "processing_message",
                "error_message", "processed", "processed_at",
            ])
            return {"document_id": document.pk, "status": "provider_not_approved"}
        document.processing_status = "processing"
        document.processing_progress = 8
        document.processing_message = "Preparing document"
        document.processed = False
        document.error_message = None
        document.save()

        if not document.file:
            raise FileNotFoundError("The uploaded file is no longer available.")

        suffix = document.file_extension or ".bin"
        with tempfile.TemporaryDirectory(prefix="askme-ocr-") as temp_dir:
            local_path = os.path.join(temp_dir, f"document{suffix}")
            # FieldFile.path is not available for remote stores such as Cloudinary.
            # Use the storage API so local and cloud storage both work.
            with document.file.open("rb") as source, open(local_path, "wb") as target:
                copyfileobj(source, target)

            document.processing_progress = 18
            document.processing_message = "Reading document and detecting its type"
            document.save(update_fields=["processing_progress", "processing_message"])

            requested_type = document.doc_type if document.doc_type and document.doc_type != "other_document" else None
            ocr_result = extract_document_ai(local_path, doc_type=requested_type, auto_detect=True)
            if not ocr_result or "error" in ocr_result:
                raise RuntimeError((ocr_result or {}).get("error", "Document extraction returned no result"))

            document.processing_progress = 62
            document.processing_message = "Extracting document fields"
            document.save(update_fields=["processing_progress", "processing_message"])
            ocr_text, final_data = build_document_text_and_fields(ocr_result, doc_type=requested_type or "other_document")

            detected_type = detect_document_type(ocr_text) if ocr_text else None
            if requested_type is None and detected_type:
                # Re-run with the detected schema so the field set is structured,
                # not merely assigned a guessed label after generic extraction.
                detected_result = extract_document_ai(local_path, doc_type=detected_type, auto_detect=True)
                if detected_result and "error" not in detected_result:
                    detected_text, detected_data = build_document_text_and_fields(detected_result, doc_type=detected_type)
                    if (detected_data.get("page_1") or {}):
                        ocr_result, ocr_text, final_data = detected_result, detected_text or ocr_text, detected_data
                document.doc_type = detected_type

        confidence, needs_review, review_reasons = estimate_field_confidence(final_data, ocr_text)
        page_1_fields = (final_data or {}).get("page_1") or {}
        has_schema = document.doc_type in DOCUMENT_FIELD_TEMPLATES
        if has_schema and not page_1_fields:
            needs_review = True
            review_reasons.append("Structured extraction did not return any fields.")

        document.extracted_data = final_data or {}
        document.ai_extracted_json = final_data or {}
        document.field_confidence = confidence
        document.needs_review = needs_review
        document.review_reasons = list(dict.fromkeys(review_reasons))
        document.quality_score = mean_confidence(confidence)
        document.processed = True
        document.processing_status = "completed"
        document.processing_progress = 100
        document.processing_message = "Extraction complete" if not needs_review else "Extraction complete — please review highlighted fields"
        document.error_message = None if page_1_fields or not has_schema else "No structured fields were returned; raw text is available for review."
        document.processed_at = timezone.now()
        document.save()

        # Embedding generation is a separate task, so slow API calls don't delay
        # the user-facing extraction completion state.
        try:
            index_document_task.delay(document.pk)
        except Exception:
            logger.exception("Could not queue embedding indexing for document %s", document.pk)
        logger.info("Document %s processed successfully", document.pk)
        return {"document_id": document.pk, "needs_review": needs_review}

    except Document.DoesNotExist:
        logger.warning("Document %s disappeared before processing", document_id)
        return {"document_id": document_id, "status": "missing"}
    except Exception as exc:
        logger.exception("Document processing failed for %s", document_id)
        if document:
            document.processed = False
            document.processing_status = "failed"
            document.processing_progress = 100
            document.processing_message = "Processing failed"
            document.error_message = str(exc)[:500]
            document.processed_at = timezone.now()
            document.save()
        raise


@shared_task(name="core.tasks.index_document_task")
def index_document_task(document_id: int):
    """Create source-aware embeddings for semantic document Q&A."""
    if not settings.DEBUG and not settings.AI_PROVIDER_APPROVED_FOR_PERSONAL_DATA:
        logger.info("Skipping external embedding generation; provider approval is disabled")
        return {"document_id": document_id, "chunks": 0, "status": "provider_not_approved"}
    from .embeddings import index_document
    try:
        count = index_document(document_id)
        logger.info("Indexed %s chunks for document %s", count, document_id)
        return {"document_id": document_id, "chunks": count}
    except Document.DoesNotExist:
        return {"document_id": document_id, "chunks": 0, "status": "missing"}
    except Exception:
        logger.exception("Semantic indexing failed for document %s", document_id)
        return {"document_id": document_id, "status": "failed"}


def _parse_expiry(value):
    try:
        return date_parser.parse(str(value), dayfirst=True, fuzzy=True).date()
    except (ParserError, ValueError, TypeError, OverflowError):
        return None


@shared_task(name="core.tasks.send_expiry_reminders")
def send_expiry_reminders():
    """Send idempotent 30/7/1-day email reminders for passports and licences."""
    today = timezone.localdate()
    sent = 0
    checked = 0
    target_types = {"passport", "driving_license"}
    expiry_hints = ("expiry", "expiration", "valid until", "valid till", "validity", "expires on")
    for document in Document.objects.filter(processed=True, doc_type__in=target_types).select_related("user"):
        for page in (document.display_data or {}).values():
            if not isinstance(page, dict):
                continue
            for field_name, field_value in page.items():
                if str(field_name).startswith("_") or not field_value or not any(h in str(field_name).lower() for h in expiry_hints):
                    continue
                checked += 1
                expiry_date = _parse_expiry(field_value)
                if not expiry_date:
                    continue
                days_left = (expiry_date - today).days
                if days_left not in (30, 7, 1) or not document.user.email:
                    continue
                try:
                    log, created = ExpiryReminderLog.objects.get_or_create(
                        document=document,
                        field_name=str(field_name)[:160],
                        expiry_date=expiry_date,
                        days_before=days_left,
                    )
                except IntegrityError:
                    created = False
                if not created:
                    continue
                subject = f"Reminder: {document.get_doc_type_display()} expires in {days_left} day(s)"
                body = (
                    f"Hello {document.user.get_short_name() or document.user.username},\n\n"
                    f"Your {document.get_doc_type_display()} has an expiry date of "
                    f"{expiry_date:%d %b %Y}. Please check the issuing authority's renewal process.\n\n"
                    "This is an automated reminder from Ask Me. Verify all details with the issuing authority."
                )
                try:
                    send_mail(subject, body, settings.DEFAULT_FROM_EMAIL or None, [document.user.email], fail_silently=False)
                    sent += 1
                except Exception:
                    log.delete()  # permit retry on the next scheduled run
                    logger.exception("Expiry reminder email failed for document %s", document.pk)
    return {"checked_fields": checked, "sent": sent}
