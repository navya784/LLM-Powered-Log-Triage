"""Secret / PII redaction applied at the ingestion boundary.

Every physical line is redacted BEFORE parsing, so message, raw, extra, templates,
event IDs, parse failures and all downstream artifacts only ever see redacted text.
(Event IDs hash the redacted raw text, so they are stable for a given redaction config.)
The original log file remains the only place unredacted data exists - keep it access-controlled.

Built-in patterns are best-effort heuristics, not a guarantee. Add `extra_patterns`
for your own formats and review a sample of output before sharing artifacts.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional, Pattern, Tuple

PLACEHOLDER = "[REDACTED:{}]"

_BUILTIN: List[Tuple[str, str, int]] = [
    ("private_key", r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)", 0),
    ("jwt", r"\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\b", 0),
    ("bearer_token", r"(?i)\b(bearer|basic)\s+[A-Za-z0-9\-._~+/]{8,}=*", 0),
    ("aws_access_key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b", 0),
    ("url_credentials", r"(?i)\b([a-z][a-z0-9+.\-]*://)[^\s/:@]+:[^\s/@]+@", 0),
    ("email", r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b", 0),
    # key=value / "key":"value" secrets; the VALUE (group 3) is replaced
    ("secret_kv", r"(?i)\b(password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key|authorization|session[_-]?id|cookie)\b(\"?\s*[:=]\s*\"?)([^\s\"',;&]+)", 3),
]
_IPV4 = ("ip_address", r"\b\d{1,3}(?:\.\d{1,3}){3}\b", 0)


class RedactionError(ValueError):
    pass


class Redactor:
    def __init__(self, redact_ips: bool = False, extra_patterns: Optional[List[Dict[str, str]]] = None):
        specs = list(_BUILTIN) + ([_IPV4] if redact_ips else [])
        for i, ep in enumerate(extra_patterns or []):
            if not isinstance(ep, dict) or "name" not in ep or "regex" not in ep:
                raise RedactionError(f"redaction.extra_patterns[{i}] needs 'name' and 'regex'")
            specs.append((str(ep["name"]), str(ep["regex"]), 0))
        self._rules: List[Tuple[str, Pattern[str], int]] = []
        for name, rx, grp in specs:
            try:
                self._rules.append((name, re.compile(rx), grp))
            except re.error as exc:
                raise RedactionError(f"invalid redaction regex for {name!r}: {exc}") from exc
        self.names = [n for n, _, _ in self._rules]

    def redact(self, text: str) -> Tuple[str, Counter]:
        counts: Counter = Counter()
        for name, pat, grp in self._rules:
            tag = PLACEHOLDER.format(name)
            if grp:
                def sub(m, tag=tag, grp=grp):
                    counts[name] += 1
                    s, e = m.span(grp)
                    base = m.start(0)
                    return m.group(0)[: s - base] + tag + m.group(0)[e - base:]
                text = pat.sub(sub, text)
            else:
                text, n = pat.subn(tag, text)
                if n:
                    counts[name] += n
        return text, counts
