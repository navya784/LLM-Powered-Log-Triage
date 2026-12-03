"""Field-aware redaction for RCAEval log messages before external processing."""
from __future__ import annotations

import re
from collections import Counter

_SENSITIVE_KEYS = (
    r"credit[_-]?card[_-]?number|card[_-]?number|pan|"
    r"credit[_-]?card[_-]?cvv|cvv|cvc|"
    r"credit[_-]?card[_-]?expiration[_-]?(?:month|year)|expiration[_-]?(?:month|year)|"
    r"email(?:_address)?|authorization|access[_-]?token|refresh[_-]?token|password|secret"
)

# Supports both quoted JSON keys with numeric values and ordinary key/value logs:
#   "credit_card_cvv": 123
#   "credit_card_cvv":"123"
#   credit_card_cvv=123
#   password="secret"
_FIELD_RE = re.compile(
    rf"""(?P<key>
        "(?:{_SENSITIVE_KEYS})"
        |'(?:{_SENSITIVE_KEYS})'
        |(?<![A-Za-z0-9_])(?:{_SENSITIVE_KEYS})(?![A-Za-z0-9_])
    )
    (?P<separator>\s*[:=]\s*)
    (?:
        (?P<quote>["'])(?P<quoted_value>.*?)(?P=quote)
        |
        (?P<unquoted_value>[^,\s}}\]]+)
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

_EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
_UUID_RE = re.compile(
    r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"
)


def _marker_for_key(key: str) -> tuple[str, str]:
    """Return the replacement marker and manifest counter for a sensitive key."""
    lower = key.lower()

    if "email" in lower:
        return "<EMAIL>", "email_field"

    if "card" in lower or "pan" in lower:
        if "cvv" in lower or "cvc" in lower:
            return "<PAYMENT_SECURITY_CODE>", "payment_security_code_field"
        if "expiration" in lower:
            return "<PAYMENT_EXPIRY>", "payment_expiry_field"
        return "<PAYMENT_CARD>", "payment_card_field"

    if "cvv" in lower or "cvc" in lower:
        return "<PAYMENT_SECURITY_CODE>", "payment_security_code_field"

    if "expiration" in lower or "month" in lower or "year" in lower:
        return "<PAYMENT_EXPIRY>", "payment_expiry_field"

    return "<SECRET>", "credential_field"


def redact_log_message(message: str) -> tuple[str, dict[str, int]]:
    """Redact payment/credential fields, email addresses, and UUIDs.

    Redaction runs before template extraction and event-ID creation. Counts are
    returned for provenance; the original raw log file is never modified.

    Quoted JSON keys with unquoted numeric values are rewritten with a quoted
    marker so the resulting JSON remains valid, e.g. ``"cvv":123`` becomes
    ``"cvv":"<PAYMENT_SECURITY_CODE>"``.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a string")

    counts: Counter[str] = Counter()

    def replace_field(match: re.Match[str]) -> str:
        key = match.group("key")
        marker, count_key = _marker_for_key(key)
        counts[count_key] += 1
        prefix = f"{key}{match.group('separator')}"

        quote = match.group("quote")
        if quote:
            return f"{prefix}{quote}{marker}{quote}"

        # For quoted JSON keys and numeric/unquoted values, quote the marker
        # using the key's quote style so the output remains valid JSON.
        stripped_key = key.strip()
        if stripped_key.startswith(('"', "'")):
            key_quote = stripped_key[0]
            return f"{prefix}{key_quote}{marker}{key_quote}"

        # Preserve trailing whitespace for ordinary unquoted key/value logs.
        raw_value = match.group("unquoted_value") or ""
        trailing = raw_value[len(raw_value.rstrip()):]
        return f"{prefix}{marker}{trailing}"

    redacted = _FIELD_RE.sub(replace_field, message)
    redacted, email_count = _EMAIL_RE.subn("<EMAIL>", redacted)
    redacted, uuid_count = _UUID_RE.subn("<UUID>", redacted)

    counts["email_address"] += email_count
    counts["uuid"] += uuid_count
    return redacted, dict(sorted(counts.items()))
 