"""Privacy helpers for keeping sensitive values out of model prompts.

Redaction is deliberately conservative and runs before RAG context is sent to
an external model. The user's exact-field lookup can still answer exact field
queries locally, without sending the value to Gemini.
"""
import re

_REDACTION_PATTERNS = [
    # Aadhaar-like 12 digit numbers (allow common separators).
    (re.compile(r"(?<!\d)(\d{4})[\s-]?(\d{4})[\s-]?(\d{4})(?!\d)"), r"XXXX-XXXX-\3"),
    # PAN number.
    (re.compile(r"\b([A-Z]{5})\d{4}([A-Z])\b", re.IGNORECASE), r"\1XXXX\2"),
    # Indian mobile number.
    (re.compile(r"(?<!\d)(?:\+91[ -]?)?[6-9]\d{9}(?!\d)"), "[REDACTED PHONE]"),
    # Email address.
    (re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE), "[REDACTED EMAIL]"),
    # Passport numbers are usually 1 letter followed by 7 digits in India.
    (re.compile(r"\b[A-Z][0-9]{7}\b", re.IGNORECASE), "[REDACTED PASSPORT]"),
]

SENSITIVE_FIELD_HINTS = (
    "aadhaar", "pan number", "passport number", "license number",
    "account number", "bank account", "mobile number", "phone number",
    "email", "password", "otp", "signature", "full address", "address",
    "name", "date of birth", "dob", "father", "mother", "guardian",
)


def redact_sensitive_text(value: str) -> str:
    """Mask common identifiers in a string before it is sent to an LLM."""
    text = str(value or "")
    for pattern, replacement in _REDACTION_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def redact_fields(fields: dict) -> dict:
    """Return a redacted copy of extracted fields; never mutate stored data."""
    safe = {}
    for key, value in (fields or {}).items():
        label = str(key).lower()
        if any(hint in label for hint in SENSITIVE_FIELD_HINTS):
            safe[key] = "[REDACTED]" if value else value
        elif isinstance(value, dict):
            safe[key] = redact_fields(value)
        elif isinstance(value, list):
            safe[key] = [redact_fields(item) if isinstance(item, dict) else redact_sensitive_text(item) for item in value]
        else:
            safe[key] = redact_sensitive_text(value) if value else value
    return safe


def redact_field_value(field_name: str, value):
    """Redact a single value using its field label plus identifier patterns."""
    key = str(field_name or "Document field")
    result = redact_fields({key: value})
    return result.get(key)
