# core/views_offline.py - Offline-first document handling
import json
import logging
import tempfile
import os
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.contrib import messages
from django.utils import timezone
from django.conf import settings
from django.core.exceptions import ValidationError
from django.core.files.uploadedfile import UploadedFile

from .models import (Document, DocumentRevisionConflict, convert_numpy, validate_file_extension, validate_file_content)
from .ai_extract import extract_document_ai
from .ai_utils import detect_document_type, clean_ocr_text
from .utils import build_document_text_and_fields

logger = logging.getLogger(__name__)


@login_required
def offline_upload(request):
    """Persist online uploads and offline syncs, then queue Celery extraction.

    This endpoint intentionally does not run Gemini/OCR inside the web request.
    """
    if request.method != "POST":
        return JsonResponse({"error": "Method not allowed"}, status=405)
    if not settings.DEBUG and not settings.AI_PROVIDER_APPROVED_FOR_PERSONAL_DATA:
        return JsonResponse({"error": "AI processing is disabled until the administrator approves the configured provider for personal documents."}, status=503)
    if request.POST.get("confirm_ai_processing") != "1":
        return JsonResponse({"error": "Please confirm the AI processing disclosure before upload."}, status=400)
    uploaded_file = request.FILES.get("file")
    doc_type = request.POST.get("doc_type", "other_document")
    offline_id = (request.POST.get("offline_id") or "").strip()[:50]
    allowed_doc_types = {key for key, _label in Document.DOC_TYPES}
    if doc_type not in allowed_doc_types:
        return JsonResponse({"error": "Unsupported document type."}, status=400)
    if not uploaded_file:
        return JsonResponse({"error": "No file uploaded"}, status=400)
    if uploaded_file.size > 10 * 1024 * 1024:
        return JsonResponse({"error": "File size must be under 10MB"}, status=400)
    try:
        validate_file_extension(uploaded_file)
        validate_file_content(uploaded_file)
    except ValidationError as exc:
        return JsonResponse({"error": " ".join(exc.messages)}, status=400)

    if offline_id:
        existing = Document.objects.filter(user=request.user, offline_id=offline_id).first()
        if existing:
            return JsonResponse({"success": True, "message": "This offline upload was already received.", "document": {
                "id": existing.pk, "file_name": existing.original_filename or existing.file_name,
                "doc_type": existing.doc_type, "processed": existing.processed,
                "processing_status": existing.processing_status,
                "processing_progress": existing.processing_progress,
                "processing_message": existing.processing_message,
                "status_url": f"/document/{existing.pk}/status/",
                "detail_url": f"/document/{existing.pk}/",
                "revision": existing.revision,
            }}, status=200)

    document = Document.objects.create(
        user=request.user,
        file=uploaded_file,
        doc_type=doc_type,
        offline_id=offline_id or None,
        original_filename=uploaded_file.name,
        processed=False,
        processing_status="queued",
        processing_progress=0,
        processing_message="Waiting for a document worker",
    )
    try:
        from .tasks import enqueue_document_processing
        task = enqueue_document_processing(document)
    except Exception:
        logger.exception("Could not queue API upload %s", document.pk)
        document.processing_status = "failed"
        document.processing_message = "Processing queue unavailable"
        document.error_message = "The background worker is unavailable. Please try again later."
        document.save()
        return JsonResponse({"error": "Document saved, but the processing queue is unavailable. Please try again later."}, status=503)

    return JsonResponse({
        "success": True,
        "message": "Upload saved and queued for secure processing.",
        "document": {
            "id": document.pk,
            "file_name": document.original_filename or uploaded_file.name,
            "doc_type": document.doc_type,
            "doc_type_display": document.get_doc_type_display(),
            "processed": False,
            "processing_status": "queued",
            "processing_progress": 2,
            "processing_message": "Waiting for a document worker",
            "status_url": f"/document/{document.pk}/status/",
            "detail_url": f"/document/{document.pk}/",
            "revision": document.revision,
        },
        "task_id": task.id,
    }, status=202)


@login_required
def offline_documents_api(request):
    """
    API endpoint for offline document management.

    GET: returns every one of the current user's documents - including
    their extracted_data/user_edited_data field values - as JSON, so the
    browser can cache them all in IndexedDB (see static/js/db.js and the
    sync call in static/js/pwa.js). Without this, the offline chatbot
    could only ever answer questions about documents that happened to be
    uploaded through the chat page's own upload widget while online - any
    document added via the regular "Upload Document" page, or fields
    edited on the document-detail page, were invisible to it. This makes
    every one of the user's documents (and their latest edits) available
    for offline lookup, not just ones uploaded through one specific path.
    DELETE/PUT: owner-scoped server deletion and revision-checked updates.
    """
    if request.method == 'GET':
        documents = Document.objects.filter(user=request.user).order_by('-created_at')
        docs_payload = []
        for doc in documents:
            docs_payload.append({
                'id': doc.id,
                'user_id': request.user.pk,
                'revision': doc.revision,
                'updated_at': doc.updated_at.isoformat() if doc.updated_at else None,
                'file_name': doc.original_filename or (
                    os.path.basename(doc.file.name) if doc.file else ''
                ),
                'doc_type': doc.doc_type,
                'doc_type_display': doc.get_doc_type_display(),
                # Both are sent so the client can apply the same "edited
                # data wins over originally extracted data" rule the
                # server itself uses (see DocumentManager.get_display_data).
                'extracted_data': convert_numpy(doc.extracted_data) if doc.extracted_data else {},
                'user_edited_data': convert_numpy(doc.user_edited_data) if doc.user_edited_data else None,
                'extracted_text': (doc.extracted_text or '')[:5000],
                'processed': doc.processed,
                'processing_status': doc.processing_status,
                'processing_progress': doc.processing_progress,
                'processing_message': doc.processing_message,
                'needs_review': doc.needs_review,
                'error_message': doc.error_message or '',
                'created_at': doc.created_at.isoformat() if doc.created_at else None,
                'processed_at': doc.processed_at.isoformat() if doc.processed_at else None,
            })
        response = JsonResponse({'documents': docs_payload})
        response['Cache-Control'] = 'private, no-store'
        response['X-Content-Type-Options'] = 'nosniff'
        return response

    if request.method == 'DELETE':
        try:
            data = json.loads(request.body or b"{}")
            doc_id = data.get('id')
            if not doc_id:
                return JsonResponse({'error': 'Document ID required'}, status=400)
            document = get_object_or_404(Document, pk=doc_id, user=request.user)
            document.delete()
            return JsonResponse({'success': True, 'deleted_id': int(doc_id)})
        except json.JSONDecodeError:
            return JsonResponse({'error': 'Invalid JSON'}, status=400)

    if request.method == 'PUT':
        try:
            data = json.loads(request.body or b"{}")
            doc_id = data.get('id')
            update_data = data.get('data', {})
            if not doc_id:
                return JsonResponse({'error': 'Document ID required'}, status=400)
            if not isinstance(update_data, dict):
                return JsonResponse({'error': 'data must be a JSON object'}, status=400)
            document = get_object_or_404(Document, pk=doc_id, user=request.user)
            if 'user_edited_data' in update_data:
                if not isinstance(update_data['user_edited_data'], dict):
                    return JsonResponse({'error': 'user_edited_data must be a JSON object'}, status=400)
                expected_revision = data.get('expected_revision')
                if not isinstance(expected_revision, int) or expected_revision < 1:
                    return JsonResponse({'error': 'expected_revision is required and must be a positive integer.'}, status=400)
                try:
                    document.update_user_data(update_data['user_edited_data'], expected_revision=expected_revision)
                except (DocumentRevisionConflict, ValueError, TypeError) as exc:
                    current = Document.objects.get(pk=document.pk, user=request.user)
                    return JsonResponse({
                        'error': 'revision_conflict',
                        'message': 'This document changed on another device. Review the latest server version before saving again.',
                        'current_revision': current.revision,
                        'server_user_edited_data': convert_numpy(current.user_edited_data or {}),
                        'server_extracted_data': convert_numpy(current.extracted_data or {}),
                    }, status=409)
            return JsonResponse({
                'success': True,
                'id': document.pk,
                'revision': document.revision,
                'updated_at': document.updated_at.isoformat() if document.updated_at else None,
                'user_edited_data': convert_numpy(document.user_edited_data or {}),
            })
        except json.JSONDecodeError:
            return JsonResponse({'error': 'Invalid JSON'}, status=400)

    return JsonResponse({'error': 'Method not allowed'}, status=405)
