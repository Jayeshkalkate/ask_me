import json
import logging
import uuid
import base64
import os
import zipfile
import io
import tempfile
from shutil import copyfileobj
from datetime import timedelta
from typing import Dict, List, Any, Optional


from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib.auth import logout
from django.conf import settings
from django.core.exceptions import ValidationError
from django.core.files.uploadedfile import SimpleUploadedFile
from django.http import JsonResponse, HttpResponseRedirect, Http404
from django.views.decorators.csrf import csrf_exempt, csrf_protect, ensure_csrf_cookie
from django.contrib import messages
from django.utils import timezone
from django.db.models import Q, Count
from django.core.paginator import Paginator
from django.urls import reverse
from django.http import HttpResponse

from rapidfuzz import fuzz

# Import from utils
from .utils import build_document_text_and_fields, INTERNAL_KEYS

from .models import (
    Document,
    SharedLink,
    convert_numpy,
    validate_file_size,
    validate_file_extension,
    validate_file_content,
    DocumentRevisionConflict,
)
from .forms import DocumentEditForm
from .ai_utils import detect_document_type, extract_structured_data, generic_extraction
from . import ai_chat
from .field_lookup import get_exact_field_answer
from .ocr_utils import (
    batch_process_documents,
    validate_ocr_environment,
    get_supported_document_types,
    is_image_blurry,
    DocumentAnalyzer,
)

logger = logging.getLogger(__name__)


# ============================================================
#  HOMEPAGE
# ============================================================
@login_required
def homepage(request):
    """Dashboard showing recent documents and statistics."""
    recent_docs = Document.objects.filter(user=request.user).order_by("-created_at")[:5]
    total_processed = Document.objects.filter(user=request.user, processed=True).count()
    context = {
        "recent_docs": recent_docs,
        "processed_documents": total_processed,
        "ai_provider_ready": settings.DEBUG or settings.AI_PROVIDER_APPROVED_FOR_PERSONAL_DATA,
    }
    return render(request, "index.html", context)


# ============================================================
#  DOCUMENT LIBRARY (with filtering & pagination)
# ============================================================
@login_required
def document_library(request):
    """Display user documents with filters and pagination."""
    qs = Document.objects.filter(user=request.user).order_by("-created_at")

    doc_type = request.GET.get("doc_type")
    status = request.GET.get("status")
    search_query = request.GET.get("search")

    if doc_type and doc_type != "all":
        qs = qs.filter(doc_type=doc_type)

    if status == "processed":
        qs = qs.filter(processed=True, error_message__isnull=True)
    elif status == "failed":
        qs = qs.filter(error_message__isnull=False)
    elif status == "pending":
        qs = qs.filter(processed=False, error_message__isnull=True)

    if search_query:
        qs = qs.filter(
            Q(extracted_text__icontains=search_query)
            | Q(file__icontains=search_query)
            | Q(doc_type__icontains=search_query)
        )

    paginator = Paginator(qs, 10)
    page_number = request.GET.get("page")
    page_obj = paginator.get_page(page_number)

    # (key, label) pairs matching Document.doc_type's stored values exactly,
    # so the filter dropdown's selected value actually matches documents
    # (get_supported_document_types() returns display names, which never
    # equal the stored keys - that bug meant this filter matched nothing).
    doc_types = Document.DOC_TYPES

    context = {
        "page_obj": page_obj,
        "doc_types": doc_types,
        "total_docs": qs.count(),
        "current_filters": {
            "doc_type": doc_type,
            "status": status,
            "search": search_query,
        },
    }
    return render(request, "document_library.html", context)


# ============================================================
#  UPLOAD DOCUMENT
# ============================================================
@login_required
def upload_document(request):
    """Handle single document upload with background processing."""
    if request.method == "POST":
        if not settings.DEBUG and not settings.AI_PROVIDER_APPROVED_FOR_PERSONAL_DATA:
            messages.error(request, "Uploads are disabled until the administrator confirms that the configured AI provider's terms are suitable for personal documents.")
            return redirect("core:upload")
        if request.POST.get("confirm_ai_processing") != "1":
            messages.error(request, "Please review and accept the AI processing notice before uploading.")
            return redirect("core:upload")
        uploaded_file = request.FILES.get("file")
        if not uploaded_file:
            messages.error(request, "No file uploaded.")
            return redirect("core:upload")

        # Document.objects.create() does NOT call full_clean(), so the
        # model's file validators (size/extension) never actually ran here -
        # a request bypassing any client-side checks could upload an
        # oversized or unsupported file straight to disk/DB. Validate
        # explicitly before creating the row.
        try:
            validate_file_size(uploaded_file)
            validate_file_extension(uploaded_file)
            validate_file_content(uploaded_file)
        except ValidationError as e:
            for msg in e.messages:
                messages.error(request, msg)
            return redirect("core:upload")

        doc_type = request.POST.get("doc_type", "other_document")
        if doc_type not in {key for key, _label in Document.DOC_TYPES}:
            messages.error(request, "Please choose a supported document type.")
            return redirect("core:upload")

        document = Document.objects.create(
            user=request.user,
            file=uploaded_file,
            doc_type=doc_type,
            processed=False,
            processing_status="queued",
            processing_progress=0,
            processing_message="Waiting for a document worker",
        )
        try:
            from .tasks import enqueue_document_processing
            enqueue_document_processing(document)
            messages.success(request, "Your document was uploaded and added to the secure processing queue.")
        except Exception:
            logger.exception("Could not queue document %s", document.pk)
            document.processing_status = "failed"
            document.processing_message = "Processing queue unavailable"
            document.error_message = "The background worker is unavailable. Please try again later or contact support."
            document.save()
            messages.error(request, "The document was saved, but the processing queue is unavailable. Please try again later.")
        return redirect("core:document_detail", pk=document.pk)

    return render(request, "upload_document.html", {
        "ai_provider_ready": settings.DEBUG or settings.AI_PROVIDER_APPROVED_FOR_PERSONAL_DATA,
    })


# ============================================================
#  DOCUMENT DETAIL
# ============================================================
def _build_pages_data(document, mask_sensitive=False):
    """Build template-ready fields, optionally masking identifiers for public shares."""
    from .templatetags.privacy_tags import is_sensitive_field, mask_sensitive_value
    pages_data = []
    display_data = document.display_data
    if display_data:
        for page_key, page_data in display_data.items():
            if isinstance(page_data, dict):
                metadata = page_data.get("_metadata", {})
                # Skip internal keys
                page_confidence = (document.field_confidence or {}).get(page_key, {})
                fields = [
                    (
                        k,
                        mask_sensitive_value(v, k) if mask_sensitive and is_sensitive_field(k) else v,
                        round(float(page_confidence.get(k, 0)) * 100),
                    )
                    for k, v in page_data.items()
                    if k not in INTERNAL_KEYS and not k.startswith("_")
                ]
                detection_confidence_pct = round(metadata.get("detection_confidence", 0) * 100)
                pages_data.append({
                    "page_key": page_key,
                    "fields": fields,
                    "metadata": metadata,
                    "detection_confidence_pct": detection_confidence_pct,
                })
    return pages_data


@login_required
def document_detail(request, pk):
    """Show document details and extracted data."""
    document = get_object_or_404(Document, pk=pk, user=request.user)

    pages_data = _build_pages_data(document)
    expiry_alerts = []
    from dateutil import parser as date_parser
    from dateutil.parser import ParserError
    from datetime import date
    for page_key, page_data in (document.display_data or {}).items():
        if not isinstance(page_data, dict):
            continue
        for field_name, field_value in page_data.items():
            lowered = str(field_name).lower()
            if not field_value or not any(hint in lowered for hint in ("expiry", "expiration", "valid until", "valid till", "validity", "expires on")):
                continue
            try:
                expiry_date = date_parser.parse(str(field_value), dayfirst=True, fuzzy=True).date()
            except (ParserError, ValueError, TypeError, OverflowError):
                continue
            days_left = (expiry_date - timezone.localdate()).days
            if days_left <= 60:
                expiry_alerts.append({"field": field_name, "date": expiry_date, "days_left": days_left, "page": page_key})

    has_user_edits = bool(document.user_edited_data)
    can_reprocess = True

    return render(request, "document_detail.html", {
        "document": document,
        "pages_data": pages_data,
        "has_user_edits": has_user_edits,
        "can_reprocess": can_reprocess,
        "field_confidence": document.field_confidence or {},
        "needs_review": document.needs_review,
        "review_reasons": document.review_reasons or [],
        "expiry_alerts": expiry_alerts,
    })


# ============================================================
#  EDIT DOCUMENT
# ============================================================
@login_required
def edit_document(request, pk):
    """Edit document JSON data."""
    document = get_object_or_404(Document, pk=pk, user=request.user)

    if request.method == "POST" and request.POST.get("reset_to_extracted") == "1":
        expected_revision = request.POST.get("expected_revision")
        if expected_revision in (None, ""):
            messages.error(request, "The document revision is missing. Reload the editor before resetting.")
            return redirect("core:edit_document", pk=document.pk)
        try:
            document.reset_to_extracted(expected_revision=expected_revision)
            messages.success(request, "Original extracted values restored. Your previous corrections were removed.")
            return redirect("core:document_detail", pk=document.pk)
        except (DocumentRevisionConflict, ValueError, TypeError):
            messages.error(request, "This document changed on another device. Reload it before resetting.")
            return redirect("core:edit_document", pk=document.pk)

    if request.method == "POST":
        form = DocumentEditForm(request.POST, instance=document)
        if form.is_valid():
            user_edited_data = form.cleaned_data["user_edited_data"]
            expected_revision = request.POST.get("expected_revision")
            if expected_revision in (None, ""):
                messages.error(request, "The document revision is missing. Reload the editor before saving.")
                return redirect("core:edit_document", pk=document.pk)
            try:
                document.update_user_data(user_edited_data, expected_revision=expected_revision)
            except (DocumentRevisionConflict, ValueError, TypeError):
                messages.error(request, "This document changed on another device. Reload the latest version before saving your edits.")
                return redirect("core:edit_document", pk=document.pk)
            messages.success(request, "Document corrections saved. The original extraction is preserved and can be restored.")
            return redirect("core:document_detail", pk=document.pk)
        else:
            messages.error(request, "❌ Please correct the errors below.")
    else:
        form = DocumentEditForm(instance=document)

    # Build page data for visual editor – skip internal keys
    page_data = []
    display_data = document.display_data
    if display_data:
        for page_key, fields in display_data.items():
            if isinstance(fields, dict):
                page_data.append({
                    "page_number": page_key,
                    "fields": [(k, v) for k, v in fields.items() if k not in INTERNAL_KEYS and not k.startswith("_")],
                    "metadata": fields.get("_metadata", {}),
                })

    context = {
        "document": document,
        "form": form,
        "page_data": page_data,
        "has_quality_issues": any(
            page.get("metadata", {}).get("warnings", []) for page in page_data
        ),
        "has_user_edits": document.is_edited,
    }
    return render(request, "edit_document.html", context)


# ============================================================
#  REPROCESS DOCUMENT
# ============================================================
@login_required
def reprocess_document(request, pk):
    """Reprocess a document with new settings."""
    document = get_object_or_404(Document, pk=pk, user=request.user)

    if request.method == "POST":
        if not settings.DEBUG and not settings.AI_PROVIDER_APPROVED_FOR_PERSONAL_DATA:
            messages.error(request, "Reprocessing is disabled until the administrator approves the configured AI provider for personal documents.")
            return redirect("core:document_detail", pk=document.pk)
        new_doc_type = request.POST.get("doc_type", document.doc_type)
        if new_doc_type not in {key for key, _label in Document.DOC_TYPES}:
            messages.error(request, "Please choose a supported document type.")
            return redirect("core:reprocess_document", pk=document.pk)
        document.doc_type = new_doc_type or document.doc_type
        document.processed = False
        document.processing_status = "queued"
        document.processing_progress = 0
        document.processing_message = "Reprocessing queued"
        document.error_message = None
        document.field_confidence = {}
        document.needs_review = False
        document.review_reasons = []
        document.save()
        try:
            from .tasks import enqueue_document_processing
            enqueue_document_processing(document)
            messages.success(request, "Document reprocessing has been queued.")
        except Exception:
            logger.exception("Could not queue document reprocessing for %s", document.pk)
            document.processing_status = "failed"
            document.processing_message = "Processing queue unavailable"
            document.error_message = "The background worker is unavailable. Please try again later."
            document.save()
            messages.error(request, "The processing queue is unavailable. Please try again later.")
        return redirect("core:document_detail", pk=document.pk)

    return render(
        request,
        "reprocess_document.html",
        {
            "document": document,
            # (key, label) pairs - see document_library() above for why this
            # must match Document.DOC_TYPES rather than the OCR display names.
            "supported_doc_types": Document.DOC_TYPES,
        },
    )


# ============================================================
#  DELETE DOCUMENT
# ============================================================
@login_required
def delete_document(request, pk):
    """Delete a document after confirmation."""
    document = get_object_or_404(Document, pk=pk, user=request.user)

    if request.method == "POST":
        document.delete()
        messages.success(request, "✅ Document deleted successfully.")
        return redirect("core:document_library")

    return render(request, "confirm_delete.html", {"document": document})


# ============================================================
#  SEARCH DOCUMENT FIELD (used in chat interface)
# ============================================================
@login_required
def search_document_field(request):
    query = request.GET.get("q", "").strip()
    if not query:
        return render(request, "search_results.html", {"error": "Please enter a search term.", "query": ""})

    documents = Document.objects.filter(user=request.user, processed=True)
    threshold = 60

    aggregated_results = []

    for doc in documents:
        doc_matches = {
            "document": doc,
            "text_matches": [],
            "field_matches": [],
            "best_score": 0
        }

        # Search in raw text
        if doc.extracted_text:
            text_score = fuzz.partial_ratio(query.lower(), doc.extracted_text.lower())
            if text_score >= threshold:
                doc_matches["text_matches"].append({"score": text_score, "snippet": doc.extracted_text[:300]})
                doc_matches["best_score"] = max(doc_matches["best_score"], text_score)

        # Search in structured fields
        search_data = doc.user_edited_data if doc.user_edited_data else doc.extracted_data
        if search_data:
            for page_key, page_data in search_data.items():
                if not isinstance(page_data, dict):
                    continue
                for field_key, field_value in page_data.items():
                    if field_key.startswith("_") or field_key in ("_metadata", "status", "raw_text", "structured_data"):
                        continue
                    if not field_value:
                        continue
                    name_score = fuzz.partial_ratio(query.lower(), field_key.lower())
                    val_score = fuzz.partial_ratio(query.lower(), str(field_value).lower())
                    best = max(name_score, val_score)
                    if best >= threshold:
                        doc_matches["field_matches"].append({
                            "field": field_key,
                            "value": field_value,
                            "score": best,
                            "page": page_key
                        })
                        doc_matches["best_score"] = max(doc_matches["best_score"], best)

        if doc_matches["best_score"] > 0:
            # Sort field matches by score descending
            doc_matches["field_matches"].sort(key=lambda x: x["score"], reverse=True)
            # Keep only top 5 field matches to avoid cluttering
            doc_matches["field_matches"] = doc_matches["field_matches"][:5]
            aggregated_results.append(doc_matches)

    # Sort aggregated results by best_score descending
    aggregated_results.sort(key=lambda x: x["best_score"], reverse=True)

    # Paginate
    paginator = Paginator(aggregated_results, 10)
    page_number = request.GET.get("page")
    page_obj = paginator.get_page(page_number)

    context = {
        "query": query,
        "page_obj": page_obj,
        "total_results": len(aggregated_results),
        "error": f'No matches found for "{query}".' if not aggregated_results else None,
    }
    return render(request, "search_results.html", context)


# ============================================================
#  CHAT API (AI‑powered query)
# ============================================================
@login_required
@csrf_protect
def chat_api(request):
    """API endpoint for document Q&A."""
    if request.method != "POST":
        return JsonResponse({"error": "Method not allowed"}, status=405)

    try:
        data = json.loads(request.body)
    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid JSON"}, status=400)

    user_message = data.get("message", "").strip()
    conversation_id = data.get("conversation_id", str(uuid.uuid4()))
    redact_sensitive = data.get("redact_sensitive", getattr(settings, "REDACT_BEFORE_AI", True))
    if isinstance(redact_sensitive, str):
        redact_sensitive = redact_sensitive.strip().lower() in {"1", "true", "yes", "on"}

    if not user_message:
        return JsonResponse({"error": "No message provided"}, status=400)

    return _handle_chat_query(request, user_message, conversation_id, redact_sensitive=bool(redact_sensitive))


def _handle_chat_query(request, user_message, conversation_id, redact_sensitive=True):
    """Core chat logic – returns JsonResponse."""
    docs = Document.objects.filter(user=request.user, processed=True)
    if not docs.exists():
        return JsonResponse({
            "response": "I couldn't find any processed documents in your library. Please upload some documents first.",
            "conversation_id": conversation_id,
        })

    # ------------------------------------------------------------------
    # STEP 1 — exact predefined-field lookup, tried before any fuzzy/AI
    # matching. If the question maps unambiguously to a stored field (e.g.
    # "what's my date of birth" -> the "Date of Birth" key), return that
    # exact stored value verbatim. No paraphrasing, no rounding, no
    # regeneration - see core/field_lookup.py for the matching rules.
    # Most-recently-processed documents are checked first so a re-uploaded
    # or newer document wins over an older one with the same field.
    # ------------------------------------------------------------------
    for doc in docs.order_by("-created_at"):
        flat_fields = {}
        matched_page = "page_1"
        for page_key, page_data in (doc.display_data or {}).items():
            if not isinstance(page_data, dict):
                continue
            for field_key, field_value in page_data.items():
                if field_key.startswith("_") or field_key in INTERNAL_KEYS or not field_value:
                    continue
                if field_key not in flat_fields:
                    flat_fields[field_key] = (field_value, page_key)

        match = get_exact_field_answer(user_message, {key: value[0] for key, value in flat_fields.items()})
        if match:
            field_key, field_value = match
            matched_page = flat_fields.get(field_key, (field_value, "page_1"))[1]
            source = "✏️ From your edited data" if doc.user_edited_data else "📄 From your document"
            return JsonResponse({
                "response": f"{field_key}: {field_value}",
                "confidence": "exact",
                "document_id": doc.id,
                "document_type": doc.get_doc_type_display(),
                "data_source": "user_edited" if doc.user_edited_data else "extracted",
                "matched_field": field_key,
                "ai_generated": False,
                "source_note": source,
                "citations": [{"source_id": "D1", "document_id": doc.pk, "document_type": doc.get_doc_type_display(),
                               "document_name": doc.original_filename or doc.get_doc_type_display(),
                               "page": matched_page, "field": field_key,
                               "url": reverse("core:document_detail", kwargs={"pk": doc.pk})}],
                "conversation_id": conversation_id,
            })

    # ------------------------------------------------------------------
    # STEP 2 — semantic retrieval (Gemini embeddings + pgvector when enabled).
    # Chunks carry page/field metadata so every answer can cite its source.
    # Exact deterministic field lookup above remains local and takes priority.
    # ------------------------------------------------------------------
    semantic_results = []
    external_ai_allowed = settings.DEBUG or settings.AI_PROVIDER_APPROVED_FOR_PERSONAL_DATA
    if external_ai_allowed:
        try:
            from .embeddings import semantic_search
            semantic_results = semantic_search(request.user, user_message, limit=6, redact_sensitive=redact_sensitive)
        except Exception:
            logger.exception("Semantic retrieval failed; trying lexical fallback")

    if semantic_results:
        context_docs = []
        citations = []
        for index, result in enumerate(semantic_results, start=1):
            chunk = result["chunk"]
            document = chunk.document
            source_id = f"D{index}"
            content = chunk.chunk_text or ""
            if redact_sensitive:
                from .privacy import redact_field_value, redact_sensitive_text
                # Redact by semantic field label as well as identifier pattern.
                # This covers names, addresses and dates of birth that cannot
                # be safely detected from a value-only regex.
                label = chunk.field_name or "Document field"
                raw_value = content.split(":", 1)[-1].strip() if ":" in content else content
                safe_value = redact_field_value(label, raw_value)
                content = f"{label}: {safe_value}"
                content = redact_sensitive_text(content)
            context_docs.append({
                "source_id": source_id,
                "doc_type": document.get_doc_type_display(),
                "fields": {chunk.field_name or "Document text": content},
                "extracted_text": content,
                "page_key": chunk.page_key,
            })
            citations.append({
                "source_id": source_id,
                "document_id": document.pk,
                "document_type": document.get_doc_type_display(),
                "document_name": document.original_filename or document.get_doc_type_display(),
                "page": chunk.page_key,
                "field": chunk.field_name,
                "similarity": round(float(result["score"]), 3),
                "url": reverse("core:document_detail", kwargs={"pk": document.pk}),
            })
        ai_answer = None
        if external_ai_allowed:
            try:
                ai_question = user_message
                if redact_sensitive:
                    from .privacy import redact_sensitive_text
                    ai_question = redact_sensitive_text(user_message)
                ai_answer = ai_chat.generate_ai_answer(ai_question, context_docs)
            except Exception:
                logger.exception("RAG answer generation failed")
        if ai_answer:
            return JsonResponse({
                "response": ai_answer,
                "confidence": "semantic",
                "ai_generated": True,
                "citations": citations,
                "redacted_before_ai": redact_sensitive,
                "conversation_id": conversation_id,
            })
        best_chunk = semantic_results[0]["chunk"]
        return JsonResponse({
            "response": f"A relevant source was found: {best_chunk.field_name}: {best_chunk.chunk_text}",
            "confidence": "semantic_retrieval",
            "ai_generated": False,
            "citations": citations,
            "redacted_before_ai": redact_sensitive,
            "conversation_id": conversation_id,
        })

    # ------------------------------------------------------------------
    # STEP 3 — no confident semantic match. Fall back to fuzzy content search.
    # fuzzy content search (for free-text questions that don't map to a
    # single predefined field), optionally phrased by the AI layer.
    # ------------------------------------------------------------------
    best_matches = []
    threshold = 65
    user_message_lower = user_message.lower()

    for doc in docs:
        search_data = doc.display_data
        search_text = doc.extracted_text or ""

        if search_text:
            ratio = fuzz.partial_ratio(user_message_lower, search_text.lower())
            if ratio >= threshold:
                best_matches.append((doc, ratio, "direct_match", bool(doc.user_edited_data)))

        if search_data:
            for page_data in search_data.values():
                if not isinstance(page_data, dict):
                    continue
                for field_key, field_value in page_data.items():
                    if field_key.startswith("_") or field_key in INTERNAL_KEYS or not field_value:
                        continue
                    field_ratio = fuzz.partial_ratio(user_message_lower, field_key.lower())
                    value_ratio = fuzz.partial_ratio(user_message_lower, str(field_value).lower())
                    combined = max(field_ratio, value_ratio)
                    if combined >= threshold:
                        best_matches.append(
                            (doc, combined, "structured_match", field_key, field_value, bool(doc.user_edited_data))
                        )

    if not best_matches:
        suggestion = _generate_search_suggestion(user_message, docs)
        return JsonResponse({
            "response": f"I couldn't find specific information matching '{user_message}' in your documents. {suggestion}",
            "conversation_id": conversation_id,
        })

    best_matches.sort(key=lambda x: x[1], reverse=True)
    best = best_matches[0]

    if best[2] == "direct_match":
        doc, score, _, is_user_edited = best
        snippet = _extract_relevant_snippet(user_message, search_text)
        source = "✏️ (from your edited data)" if is_user_edited else "📄 (from original extraction)"
        fallback_response_text = f"{snippet} {source}"
        doc_id = doc.id
        doc_type = doc.get_doc_type_display()
        data_source = "user_edited" if is_user_edited else "extracted"
    else:
        doc, score, _, field_key, field_value, is_user_edited = best
        source = "✏️ From your edited data" if is_user_edited else "📄 From original extraction"
        fallback_response_text = f"{source}:\n**{field_key}**: {field_value}"
        doc_id = doc.id
        doc_type = doc.get_doc_type_display()
        data_source = "user_edited" if is_user_edited else "extracted"

    confidence = "high" if score >= 85 else "medium" if score >= 70 else "low"

    # Try the free-tier Gemini AI layer first, grounded in the same matches
    # rapidfuzz already found. If it's not configured or fails for any reason,
    # fall back to the rule-based response above - the chat never breaks.
    ai_generated = False
    response_text = fallback_response_text
    try:
        context_docs = ai_chat.build_context_from_matches(best_matches)
        if redact_sensitive:
            from .privacy import redact_fields, redact_sensitive_text
            for context_doc in context_docs:
                context_doc["fields"] = redact_fields(context_doc.get("fields", {}))
                context_doc["extracted_text"] = redact_sensitive_text(context_doc.get("extracted_text", ""))
        ai_question = user_message
        if redact_sensitive:
            from .privacy import redact_sensitive_text
            ai_question = redact_sensitive_text(user_message)
        ai_answer = ai_chat.generate_ai_answer(ai_question, context_docs)
        if ai_answer:
            response_text = ai_answer
            ai_generated = True
    except Exception as e:
        logger.warning(f"AI chat layer failed, using rule-based fallback: {e}")

    return JsonResponse({
        "response": response_text,
        "confidence": confidence,
        "document_id": doc_id,
        "document_type": doc_type,
        "data_source": data_source,
        "ai_generated": ai_generated,
        "citations": [{"source_id": "D1", "document_id": doc_id, "document_type": doc_type,
                       "document_name": doc_type, "page": "page_1", "field": best[3] if best[2] == "structured_match" else "Document text",
                       "url": reverse("core:document_detail", kwargs={"pk": doc_id})}],
        "redacted_before_ai": redact_sensitive,
        "conversation_id": conversation_id,
    })


def _extract_relevant_snippet(query: str, text: str, max_length: int = 200) -> str:
    """Extract a snippet around the query."""
    query_lower = query.lower()
    text_lower = text.lower()
    for word in query_lower.split():
        if len(word) < 4:
            continue
        idx = text_lower.find(word)
        if idx != -1:
            start = max(0, idx - 50)
            end = min(len(text), idx + len(word) + 150)
            return f'📄 Found relevant information:\n"...{text[start:end]}..."'
    return f"📄 Found in your documents:\n{text[:max_length]}..."


def _generate_search_suggestion(query: str, documents) -> str:
    """Suggest alternative search terms."""
    common_fields = [
        "name", "father_name", "mother_name", "date", "dob", "number", "id",
        "address", "issue", "expiry", "gender", "document_type", "place_of_issue",
        "nationality", "photo", "signature", "vehicle_number", "vehicle_type",
        "registration_date", "engine_number", "chassis_number",
    ]
    for field in common_fields:
        if field in query:
            return "Try searching for specific values like 'John Doe' or '123 Main Street' instead of field names."
    return "Try using specific keywords from your documents or ask about particular fields like name, date, or ID number."


# ============================================================
#  BASE64 UPLOAD (for API clients)
# ============================================================
@login_required
@csrf_protect
def handle_base64_upload(request):
    """Accept a base64 upload and queue extraction in Celery (never inline)."""
    if request.method != "POST":
        return JsonResponse({"error": "Method not allowed"}, status=405)
    if not settings.DEBUG and not settings.AI_PROVIDER_APPROVED_FOR_PERSONAL_DATA:
        return JsonResponse({"error": "AI processing is disabled until the administrator approves the configured provider for personal documents."}, status=503)
    try:
        data = json.loads(request.body)
        data_uri = data.get("file", "")
        file_type = data.get("type", "application/octet-stream")
        file_name = data.get("filename", "")
        doc_type = data.get("doc_type", "other_document")
        confirmed = data.get("confirm_ai_processing")
    except (json.JSONDecodeError, AttributeError):
        return JsonResponse({"error": "Invalid JSON"}, status=400)

    if confirmed not in (True, 1, "1", "true", "yes"):
        return JsonResponse({"error": "Please confirm the AI processing disclosure before upload."}, status=400)
    if not isinstance(data_uri, str) or not data_uri.startswith("data:") or "," not in data_uri:
        return JsonResponse({"error": "Invalid base64 data URL"}, status=400)

    try:
        encoded = data_uri.split(",", 1)[1]
        decoded = base64.b64decode(encoded, validate=True)
    except (ValueError, base64.binascii.Error):
        return JsonResponse({"error": "Invalid base64 file data"}, status=400)

    if not decoded:
        return JsonResponse({"error": "The uploaded file is empty"}, status=400)
    if len(decoded) > 10 * 1024 * 1024:
        return JsonResponse({"error": "File size must be under 10MB"}, status=400)

    extension_by_type = {
        "application/pdf": ".pdf", "image/jpeg": ".jpg", "image/png": ".png",
        "image/tiff": ".tif",
    }
    extension = extension_by_type.get(file_type)
    if not extension:
        return JsonResponse({"error": "Supported formats are PDF, JPG, PNG and TIFF."}, status=400)
    safe_name = os.path.basename(file_name or f"document{extension}")
    if "." not in safe_name:
        safe_name += extension
    upload = SimpleUploadedFile(safe_name, decoded, content_type=file_type)
    try:
        validate_file_size(upload)
        validate_file_extension(upload)
        validate_file_content(upload)
    except ValidationError as exc:
        return JsonResponse({"error": " ".join(exc.messages)}, status=400)

    if doc_type not in {key for key, _label in Document.DOC_TYPES}:
        return JsonResponse({"error": "Unsupported document type."}, status=400)

    document = Document.objects.create(
        user=request.user, file=upload, doc_type=doc_type,
        processed=False, processing_status="queued", processing_progress=0,
        processing_message="Waiting for a document worker",
    )
    try:
        from .tasks import enqueue_document_processing
        task = enqueue_document_processing(document)
    except Exception:
        logger.exception("Could not queue base64 upload %s", document.pk)
        document.processing_status = "failed"
        document.processing_message = "Processing queue unavailable"
        document.error_message = "The background worker is unavailable. Please try again later."
        document.save()
        return JsonResponse({"error": document.error_message}, status=503)

    return JsonResponse({
        "success": True,
        "message": "Upload saved and queued for processing.",
        "document": {
            "id": document.pk, "doc_type": document.doc_type,
            "processed": False, "processing_status": "queued",
            "processing_progress": 2,
            "status_url": reverse("core:document_processing_status", kwargs={"pk": document.pk}),
            "detail_url": reverse("core:document_detail", kwargs={"pk": document.pk}),
        },
        "task_id": task.id,
    }, status=202)


# ============================================================
#  DOCUMENT QUALITY ANALYSIS (API)
# ============================================================
@login_required
@csrf_protect
def analyze_document_quality(request, pk):
    """Analyze image quality of a document."""
    if request.method != "POST":
        return JsonResponse({"error": "Method not allowed"}, status=405)

    document = get_object_or_404(Document, pk=pk, user=request.user)
    if not document.file:
        return JsonResponse({"error": "Original file is unavailable."}, status=404)
    if document.file_extension not in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
        return JsonResponse({"error": "Image quality analysis is available for image documents only."}, status=400)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix="askme-quality-", suffix=document.file_extension, delete=False) as temp_file:
            temp_path = temp_file.name
            with document.file.open("rb") as source:
                copyfileobj(source, temp_file)
        analyzer = DocumentAnalyzer()
        quality_scores = analyzer.calculate_image_quality_score(temp_path)
        is_blurry, blur_score = is_image_blurry(temp_path)

        recommendations = []
        if is_blurry or quality_scores.get("blur_score", 0) < 0.3:
            recommendations.append("Use a brighter environment with better focus")
        if quality_scores.get("contrast_score", 0) < 0.4:
            recommendations.append("Improve lighting to increase contrast")
        if quality_scores.get("brightness_score", 0) < 0.4:
            recommendations.append("Increase brightness or use flash")
        elif quality_scores.get("brightness_score", 0) > 0.8:
            recommendations.append("Reduce brightness to avoid overexposure")
        if quality_scores.get("overall_score", 0) < 0.6:
            recommendations.append("Retake the photo with steady hands and good lighting")

        return JsonResponse({
            "quality_scores": quality_scores,
            "is_blurry": is_blurry,
            "blur_score": blur_score,
            "recommendations": recommendations,
        })
    except Exception as e:
        logger.error("Quality analysis failed: %s", e)
        return JsonResponse({"error": "Quality analysis failed."}, status=500)
    finally:
        if temp_path:
            try:
                os.remove(temp_path)
            except OSError:
                logger.warning("Could not remove temporary quality-analysis file %s", temp_path)


# ============================================================
#  SYSTEM STATUS
# ============================================================
@login_required
def system_status(request):
    """Display system OCR readiness and user statistics."""
    ocr_status = validate_ocr_environment()
    user_doc_count = Document.objects.filter(user=request.user).count()
    user_processed = Document.objects.filter(user=request.user, processed=True).count()
    success_rate = 100.0
    if user_doc_count > 0:
        success_rate = round((user_processed / user_doc_count) * 100, 1)

    try:
        doc_types = get_supported_document_types()
    except Exception:
        doc_types = []

    context = {
        "ocr_status": ocr_status,
        "supported_doc_types": doc_types,
        "user_statistics": {
            "documents_uploaded": user_doc_count,
            "documents_processed": user_processed,
            "success_rate": success_rate,
        },
        "system_ready": all(ocr_status.values()),
    }
    return render(request, "system_status.html", context)


# ============================================================
#  BULK EXPORT (selected documents as a ZIP)
# ============================================================
@login_required
def export_documents(request):
    """Bundle the selected documents' files + a summary of extracted data into a ZIP."""
    if request.method != "POST":
        messages.error(request, "Invalid export request.")
        return redirect("core:document_library")

    doc_ids = request.POST.getlist("doc_ids")
    if not doc_ids:
        messages.error(request, "Please select at least one document to export.")
        return redirect("core:document_library")

    # Always scope to request.user so nobody can export another user's documents
    # by tampering with the posted IDs.
    documents = Document.objects.filter(user=request.user, id__in=doc_ids)
    if not documents.exists():
        messages.error(request, "No matching documents found to export.")
        return redirect("core:document_library")

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for document in documents:
            folder = f"document_{document.id}"

            # Original uploaded file: use Django's storage API so local and
            # remote backends (for example Cloudinary) behave consistently.
            if document.file:
                original_name = os.path.basename(document.file.name)
                try:
                    with document.file.open("rb") as original_file:
                        zip_file.writestr(f"{folder}/{original_name}", original_file.read())
                except (FileNotFoundError, OSError):
                    logger.warning("Original file missing during export for document %s", document.pk)

            # Human-readable summary of the extracted/edited data
            summary_lines = [
                f"Document type: {document.get_doc_type_display()}",
                f"Uploaded: {document.created_at}",
                f"Status: {'Edited by user' if document.is_edited else 'Original extraction'}",
                "",
                "Extracted fields:",
            ]
            display_data = document.display_data or {}
            for page_key, page_data in display_data.items():
                if not isinstance(page_data, dict):
                    continue
                summary_lines.append(f"\n[{page_key}]")
                for field_key, field_value in page_data.items():
                    if field_key.startswith("_") or field_key in INTERNAL_KEYS or not field_value:
                        continue
                    summary_lines.append(f"  {field_key}: {field_value}")

            zip_file.writestr(f"{folder}/summary.txt", "\n".join(summary_lines))

            # Structured export keeps the original extraction separate from
            # user corrections so a later import/reset can preserve provenance.
            structured_payload = {
                "schema_version": 1,
                "document": {
                    "id": document.pk,
                    "type": document.doc_type,
                    "type_display": document.get_doc_type_display(),
                    "filename": document.original_filename or document.file_name,
                    "created_at": document.created_at.isoformat() if document.created_at else None,
                    "updated_at": document.updated_at.isoformat() if document.updated_at else None,
                    "revision": document.revision,
                    "processing_status": document.processing_status,
                    "needs_review": document.needs_review,
                },
                "extraction": {
                    "raw_text": document.extracted_text or "",
                    "fields": convert_numpy(document.ai_extracted_json or document.extracted_data or {}),
                },
                "corrections": convert_numpy(document.user_edited_data or {}),
                "current_fields": convert_numpy(display_data),
                "field_confidence": convert_numpy(document.field_confidence or {}),
            }
            zip_file.writestr(
                f"{folder}/data.json",
                json.dumps(structured_payload, ensure_ascii=False, indent=2, default=str),
            )

    zip_buffer.seek(0)
    response = HttpResponse(zip_buffer.getvalue(), content_type="application/zip")
    response["Content-Disposition"] = 'attachment; filename="ask_me_documents_export.zip"'
    response["Cache-Control"] = "private, no-store"
    response["X-Content-Type-Options"] = "nosniff"
    return response


# ============================================================
#  AUTHENTICATED ORIGINAL DOCUMENT PREVIEW
# ============================================================
@login_required
def document_file_preview(request, pk):
    """Stream the source file only to its authenticated owner."""
    from django.http import FileResponse, Http404
    import mimetypes

    document = get_object_or_404(Document, pk=pk, user=request.user)
    if not document.file:
        raise Http404("No source document is available.")
    content_type, _encoding = mimetypes.guess_type(document.file.name)
    if content_type not in {"application/pdf", "image/jpeg", "image/png", "image/tiff"}:
        content_type = "application/octet-stream"
    try:
        source = document.file.open("rb")
    except (FileNotFoundError, OSError):
        raise Http404("The source document is unavailable.")
    response = FileResponse(source, content_type=content_type, as_attachment=False,
                            filename=os.path.basename(document.file.name))
    response["X-Content-Type-Options"] = "nosniff"
    response["Cache-Control"] = "private, no-store"
    return response


# ============================================================
#  DOCUMENT PROCESSING STATUS
# ============================================================
@login_required
def document_processing_status(request, pk):
    document = get_object_or_404(Document, pk=pk, user=request.user)
    return JsonResponse({
        "id": document.pk,
        "status": document.processing_status,
        "progress": document.processing_progress,
        "message": document.processing_message,
        "processed": document.processed,
        "needs_review": document.needs_review,
        "error": document.error_message or "",
        "detail_url": reverse("core:document_detail", kwargs={"pk": document.pk}),
    })


@login_required
def export_document_json(request, pk):
    """Download the selected document's original extraction and corrections."""
    document = get_object_or_404(Document, pk=pk, user=request.user)
    payload = {
        "schema_version": 1,
        "document": {
            "id": document.pk,
            "type": document.doc_type,
            "type_display": document.get_doc_type_display(),
            "filename": document.original_filename or document.file_name,
            "created_at": document.created_at.isoformat() if document.created_at else None,
            "updated_at": document.updated_at.isoformat() if document.updated_at else None,
            "revision": document.revision,
            "processing_status": document.processing_status,
            "needs_review": document.needs_review,
        },
        "extraction": {
            "raw_text": document.extracted_text or "",
            "fields": convert_numpy(document.ai_extracted_json or document.extracted_data or {}),
        },
        "corrections": convert_numpy(document.user_edited_data or {}),
        "current_fields": convert_numpy(document.display_data or {}),
        "field_confidence": convert_numpy(document.field_confidence or {}),
    }
    response = HttpResponse(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        content_type="application/json; charset=utf-8",
    )
    response["Content-Disposition"] = f'attachment; filename="ask_me_document_{document.pk}.json"'
    response["Cache-Control"] = "private, no-store"
    response["X-Content-Type-Options"] = "nosniff"
    return response


# ============================================================
#  SINGLE-DOCUMENT PDF EXPORT
# ============================================================
@login_required
def export_document_pdf(request, pk):
    """Download a readable PDF summary of one owned document."""
    document = get_object_or_404(Document, pk=pk, user=request.user)
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from xml.sax.saxutils import escape

    buffer = io.BytesIO()
    pdf = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm, topMargin=18*mm, bottomMargin=18*mm)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("AskMeTitle", parent=styles["Title"], textColor=colors.HexColor("#2457A6"), alignment=TA_CENTER)
    story = [Paragraph("ASK ME — Document Summary", title_style), Spacer(1, 8*mm)]
    story.append(Paragraph(f"<b>Document type:</b> {escape(document.get_doc_type_display())}", styles["BodyText"]))
    story.append(Paragraph(f"<b>Uploaded:</b> {document.created_at:%d %b %Y, %H:%M}", styles["BodyText"]))
    story.append(Paragraph(f"<b>Review status:</b> {'Needs review' if document.needs_review else 'No review flag'}", styles["BodyText"]))
    story.append(Spacer(1, 5*mm))
    rows = [["Page", "Field", "Value", "Estimated confidence"]]
    data = document.display_data or {}
    for page_key, page in data.items():
        if not isinstance(page, dict):
            continue
        confidence = (document.field_confidence or {}).get(page_key, {})
        for field, value in page.items():
            if str(field).startswith("_") or field in INTERNAL_KEYS or value in (None, "", [], {}):
                continue
            score = confidence.get(field)
            rows.append([escape(str(page_key)), escape(str(field)), escape(str(value))[:1500], f"{round(float(score)*100)}%" if isinstance(score, (int, float)) else "Not available"])
    if len(rows) == 1:
        rows.append(["—", "No fields", "No structured fields were extracted.", "—"])
    table = Table(rows, colWidths=[22*mm, 38*mm, 95*mm, 28*mm], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#2457A6")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("GRID", (0,0), (-1,-1), 0.35, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F3F6FA")]),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("FONTSIZE", (0,0), (-1,-1), 8),
        ("LEFTPADDING", (0,0), (-1,-1), 5),
        ("RIGHTPADDING", (0,0), (-1,-1), 5),
    ]))
    story.append(table)
    if document.review_reasons:
        story += [Spacer(1, 5*mm), Paragraph("<b>Review notes</b>", styles["Heading2"])]
        for reason in document.review_reasons:
            story.append(Paragraph("• " + escape(str(reason)), styles["BodyText"]))
    pdf.build(story)
    response = HttpResponse(buffer.getvalue(), content_type="application/pdf")
    response["Content-Disposition"] = f'attachment; filename="ask_me_document_{document.pk}.pdf"'
    response["Cache-Control"] = "private, no-store"
    response["X-Content-Type-Options"] = "nosniff"
    return response


# ============================================================
#  PRIVACY — DELETE MY ACCOUNT AND ASSOCIATED DATA
# ============================================================
@login_required
def delete_my_data(request):
    if request.method == "POST":
        confirmation = request.POST.get("confirmation", "").strip()
        password = request.POST.get("password", "")
        if confirmation != "DELETE":
            messages.error(request, "Type DELETE exactly to confirm account and document removal.")
            return render(request, "delete_my_data.html")
        if request.user.has_usable_password() and not request.user.check_password(password):
            messages.error(request, "Your password was not correct. No data was deleted.")
            return render(request, "delete_my_data.html")

        user = request.user
        # Remove file objects from the configured storage backend before DB cascade.
        # If a provider is temporarily unavailable, finish deleting account data
        # but explicitly tell the user that an orphaned file may need support.
        storage_cleanup_failed = False
        for document in Document.objects.filter(user=user).only("id", "file"):
            if document.file:
                try:
                    document.file.delete(save=False)
                except Exception:
                    storage_cleanup_failed = True
                    logger.exception("Could not remove stored file for document %s during account deletion", document.pk)
        username = user.get_username()
        logout(request)
        user.delete()  # cascades documents, chunks, share links and expiry logs
        logger.info("User account and associated data deleted after self-service request: %s", username)
        return render(request, "delete_my_data_complete.html", {"storage_cleanup_failed": storage_cleanup_failed})
    return render(request, "delete_my_data.html")


# ============================================================
#  SHAREABLE, EXPIRING DOCUMENT LINKS
# ============================================================
SHARE_LINK_DURATION_CHOICES = {
    "1h": timedelta(hours=1),
    "24h": timedelta(hours=24),
    "7d": timedelta(days=7),
}
DEFAULT_SHARE_DURATION = "24h"


@login_required
def create_share_link(request, pk):
    """Owner-only: generate (or show existing) shareable links for a document."""
    document = get_object_or_404(Document, pk=pk, user=request.user)

    if request.method == "POST":
        duration_key = request.POST.get("duration", DEFAULT_SHARE_DURATION)
        duration = SHARE_LINK_DURATION_CHOICES.get(duration_key, SHARE_LINK_DURATION_CHOICES[DEFAULT_SHARE_DURATION])

        share_link = SharedLink.objects.create(
            document=document,
            expires_at=timezone.now() + duration,
        )
        messages.success(request, "Share link created.")
        return redirect("core:manage_share_links", pk=document.pk)

    active_links = document.share_links.filter(revoked=False).order_by("-created_at")

    return render(request, "manage_share_links.html", {
        "document": document,
        "active_links": active_links,
        "duration_choices": SHARE_LINK_DURATION_CHOICES.keys(),
    })


@login_required
def revoke_share_link(request, pk, link_id):
    """Owner-only: revoke a share link immediately."""
    document = get_object_or_404(Document, pk=pk, user=request.user)
    link = get_object_or_404(SharedLink, id=link_id, document=document)

    if request.method == "POST":
        link.revoked = True
        link.save(update_fields=["revoked"])
        messages.success(request, "Link revoked.")

    return redirect("core:manage_share_links", pk=document.pk)


def view_shared_document(request, token):
    """
    Public, read-only view of a single document via its share token.
    Deliberately has NO @login_required - this is the whole point of the feature.
    """
    share_link = get_object_or_404(SharedLink, token=token)

    if not share_link.is_valid():
        return render(request, "shared_link_expired.html", status=410)

    share_link.register_view()
    document = share_link.document
    # Public bearer links never reveal recognized high-risk identifiers by
    # default. This is a conservative display layer, not a substitute for
    # reviewing the remaining fields before sharing.
    pages_data = _build_pages_data(document, mask_sensitive=True)

    return render(request, "shared_document_view.html", {
        "document": document,
        "pages_data": pages_data,
        "share_link": share_link,
    })
