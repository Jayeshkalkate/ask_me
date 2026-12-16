"""Presentation-only masking helpers for sensitive identifier fields."""
import re
from django import template

register = template.Library()

_IDENTIFIER_HINTS = (
    "aadhaar", "pan number", "passport number", "license number",
    "licence number", "voter id", "account number", "bank account",
    "mobile number", "phone number", "contact number",
)

def _is_identifier_field(field_name):
    name = str(field_name or "").strip().lower()
    return any(hint in name for hint in _IDENTIFIER_HINTS)

@register.filter
def is_sensitive_field(field_name):
    """True for identifiers that should be visually masked by default."""
    return _is_identifier_field(field_name)

@register.filter
def mask_sensitive_value(value, field_name):
    """Mask identifiers in the UI while retaining a reveal action for owners.

    This is a display aid, not an access-control boundary: the authenticated
    owner can reveal the value, and the source remains protected server-side.
    """
    if value in (None, "") or not _is_identifier_field(field_name):
        return value
    text = str(value)
    digits = re.sub(r"\D", "", text)
    label = str(field_name or "").lower()
    if "aadhaar" in label and len(digits) == 12:
        return f"XXXX-XXXX-{digits[-4:]}"
    if "pan" in label and len(text.strip()) == 10:
        compact = text.strip()
        return f"{compact[:2]}******{compact[-2:]}"
    if len(text) <= 4:
        return "•" * len(text)
    return "•••• " + text[-4:]
