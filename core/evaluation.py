"""Small, reproducible exact-field evaluation for labelled extraction examples."""
import re
from collections import defaultdict


def normalize_eval_value(value):
    """Normalize punctuation and whitespace without hiding value differences."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(value or "").casefold())).strip()


def evaluate_extraction_records(records):
    """Return aggregate and per-document-type exact-match field metrics.

    Each record has `doc_type`, `expected_fields`, and `actual_fields` mappings.
    Blank expected values are ignored. This intentionally reports exact-match
    field accuracy rather than inventing confidence/accuracy from unlabelled data.
    """
    groups = defaultdict(lambda: {"matched": 0, "evaluated": 0, "documents": 0, "exact_documents": 0})
    total_matched = total_evaluated = 0
    document_count = exact_documents = 0

    for record in records:
        doc_type = record.get("doc_type") or "unspecified"
        expected = record.get("expected_fields") or {}
        actual = record.get("actual_fields") or {}
        if not isinstance(expected, dict) or not isinstance(actual, dict):
            continue
        group = groups[doc_type]
        group["documents"] += 1
        document_count += 1
        doc_exact = True
        evaluated_here = 0
        for field, expected_value in expected.items():
            if expected_value in (None, "", [], {}):
                continue
            evaluated_here += 1
            group["evaluated"] += 1
            total_evaluated += 1
            match = normalize_eval_value(expected_value) == normalize_eval_value(actual.get(field, ""))
            if match:
                group["matched"] += 1
                total_matched += 1
            else:
                doc_exact = False
        if evaluated_here == 0:
            doc_exact = False
        if doc_exact:
            group["exact_documents"] += 1
            exact_documents += 1

    per_type = {}
    for doc_type, values in sorted(groups.items()):
        per_type[doc_type] = {
            **values,
            "field_accuracy": round(values["matched"] / values["evaluated"], 4) if values["evaluated"] else None,
            "document_exact_match_rate": round(values["exact_documents"] / values["documents"], 4) if values["documents"] else None,
        }
    return {
        "documents": document_count,
        "fields_evaluated": total_evaluated,
        "fields_matched": total_matched,
        "field_accuracy": round(total_matched / total_evaluated, 4) if total_evaluated else None,
        "exact_documents": exact_documents,
        "document_exact_match_rate": round(exact_documents / document_count, 4) if document_count else None,
        "per_document_type": per_type,
    }
