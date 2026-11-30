"""Transparent, heuristic extraction-quality estimates.

These are review signals, not calibrated probabilities. They should not be
presented as a model accuracy metric until a labelled evaluation set is run.
"""
import re

REVIEW_THRESHOLD = 0.75


def _normalise(value):
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def estimate_field_confidence(extracted_data: dict, source_text: str) -> tuple[dict, bool, list]:
    """Score non-empty fields using evidence overlap and basic value checks."""
    source = _normalise(source_text)
    scores = {}
    reasons = []
    for page_key, page in (extracted_data or {}).items():
        if not isinstance(page, dict):
            continue
        page_scores = {}
        for field, value in page.items():
            if str(field).startswith("_") or field == "raw_text":
                continue
            if value in (None, "", [], {}):
                page_scores[field] = 0.0
                reasons.append(f"{field} is missing and should be checked.")
                continue
            normalized_value = _normalise(value)
            # An exact text overlap is stronger evidence than an LLM-only field.
            if normalized_value and len(normalized_value) >= 2 and normalized_value in source:
                score = 0.94
            elif len(normalized_value) <= 1:
                score = 0.35
            elif len(normalized_value) >= 4:
                score = 0.68
            else:
                score = 0.58
            page_scores[field] = round(score, 2)
            if score < REVIEW_THRESHOLD:
                reasons.append(f"{field} has limited source-text evidence.")
        scores[page_key] = page_scores

    has_fields = any(page for page in scores.values())
    needs_review = bool(reasons) or not has_fields
    if not has_fields:
        reasons.append("No structured fields were extracted.")
    return scores, needs_review, list(dict.fromkeys(reasons))


def mean_confidence(field_confidence: dict) -> float | None:
    values = [score for page in (field_confidence or {}).values() for score in (page or {}).values() if isinstance(score, (int, float))]
    return round(sum(values) / len(values), 2) if values else None
