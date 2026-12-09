"""Secret / PII redaction applied at the ingestion boundary, with a fail-closed leak scan.

Design
------
* Every physical line is redacted BEFORE parsing, so message, raw, extra, templates, event IDs,
  parse failures and all downstream artifacts only ever see redacted text.
* Redaction is STATEFUL per input stream: a PEM private-key block spanning many lines is removed
  entirely (BEGIN line -> placeholder, body lines dropped, END line dropped).
* JSON-lines input is redacted on the DECODED structure (no escape-sequence blind spots) and
  re-serialised; any value stored under a credential-looking key is replaced whatever its type.
* Key/value credentials: key names are matched by *containing* a credential word
  (client_secret, refresh_token, AWS_SECRET_ACCESS_KEY, x-api-key, ...); quoted values are replaced
  as COMPLETE quoted strings (spaces and escaped quotes included); `{..}`/`[..]` values are replaced
  as balanced blocks; cookie / authorization values are replaced through the scheme+token or line end.
* After all artifacts are written the pipeline re-scans them (`scan_file`). Redaction must be
  idempotent, so any string that the redactor would still change is a leak -> the run FAILS CLOSED
  (offending artifacts deleted, status `failed_redaction_check`, exit code 3).

Honest limits: heuristics, not a guarantee. Unquoted credential values containing spaces cannot be
delimited (only the first token is replaced); free-text secrets with no recognisable key or shape
are not detected; credential-looking keys over-redact (e.g. `tokens: 5`) - use `allow_keys`.
Always review a sample of the output before sharing artifacts, and keep the original logs access-controlled.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Pattern, Tuple

PLACEHOLDER = "[REDACTED:{}]"
PLACEHOLDER_PREFIX = "[REDACTED:"
MAX_PEM_LINES = 500          # threshold for logging long PEM blocks (stream continues discarding until END)

_PEM_KIND = r"PRIVATE KEY(?: BLOCK)?"
_PEM_BEGIN = re.compile(rf"-----BEGIN [A-Z0-9 ]*{_PEM_KIND}-----")
_PEM_END = re.compile(rf"-----END [A-Z0-9 ]*{_PEM_KIND}-----")
_PEM_FULL = re.compile(rf"-----BEGIN [A-Z0-9 ]*{_PEM_KIND}-----[\s\S]*?-----END [A-Z0-9 ]*{_PEM_KIND}-----")

_CRED_WORDS = (r"(?:password|passwd|passphrase|pwd|secret|token|api[_\-]?key|apikey|access[_\-]?key|"
               r"private[_\-]?key|authorization|credentials?|session[_\-]?id|sessionid|cookie)")
_KEY_BODY = rf"[\w.\-]*?{_CRED_WORDS}[\w.\-]*"
_KV = re.compile(rf"(?<![\w.\-])(?P<key>{_KEY_BODY})(?P<sep>[\"']?[ \t]*(?:=>|[:=])[ \t]*)", re.I)
_KEY_ONLY = re.compile(rf"^{_KEY_BODY}$", re.I)
_AUTH_VALUE = re.compile(r"[A-Za-z]+[ \t]+[^\s\"']+")

_BUILTIN: List[Tuple[str, str]] = [
    ("jwt", r"\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\b"),
    ("bearer_token", r"(?i)\b(?:bearer|basic)[ \t]+[A-Za-z0-9\-._~+/]{8,}=*"),
    ("aws_access_key_id", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ("github_token", r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    ("slack_token", r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    ("google_api_key", r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    ("stripe_key", r"\b(?:sk|rk)_(?:live|test)_[0-9A-Za-z]{16,}\b"),
    ("url_credentials", r"(?i)\b[a-z][a-z0-9+.\-]*://[^\s/:@]+:[^\s/@]+@"),
    ("email", r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
]
_IPV4 = ("ip_address", r"\b\d{1,3}(?:\.\d{1,3}){3}\b")


class RedactionError(ValueError):
    pass


def _balanced_end(text: str, i: int) -> int:
    """Index just past the {..} / [..] block starting at i (string-aware); len(text) if unterminated."""
    depth, j, n = 0, i, len(text)
    while j < n:
        c = text[j]
        if c in "\"'":
            q, j = c, j + 1
            while j < n and text[j] != q:
                j += 2 if text[j] == "\\" else 1
        elif c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    return n


class Redactor:
    def __init__(self, redact_ips: bool = False, extra_patterns: Optional[List[Dict[str, str]]] = None,
                 allow_keys: Optional[Iterable[str]] = None):
        specs = list(_BUILTIN) + ([_IPV4] if redact_ips else [])
        for i, ep in enumerate(extra_patterns or []):
            if not isinstance(ep, dict) or "name" not in ep or "regex" not in ep:
                raise RedactionError(f"redaction.extra_patterns[{i}] needs 'name' and 'regex'")
            specs.append((str(ep["name"]), str(ep["regex"])))
        self._rules: List[Tuple[str, Pattern[str]]] = []
        for name, rx in specs:
            try:
                self._rules.append((name, re.compile(rx)))
            except re.error as exc:
                raise RedactionError(f"invalid redaction regex for {name!r}: {exc}") from exc
        self.allow_keys = {str(k).lower() for k in (allow_keys or [])}
        self.names = [n for n, _ in self._rules] + ["secret_kv", "private_key"]
        # Idempotence self-test: no rule may fire on any placeholder (else the leak scan would false-alarm).
        for n in self.names:
            ph = PLACEHOLDER.format(n)
            if self.redact(ph)[0] != ph:
                raise RedactionError(f"redaction pattern {n!r} matches its own placeholder; fix the regex")

    # ----------------------------------------------------------------- key/value credentials
    def is_sensitive_key(self, key: str) -> bool:
        return bool(_KEY_ONLY.match(key)) and key.lower() not in self.allow_keys

    @staticmethod
    def _value_end(text: str, i: int, key: str, json_ctx: bool = False) -> Tuple[int, Optional[str]]:
        n = len(text)
        if i >= n:
            return i, None
        kl = key.lower()
        if "cookie" in kl:
            return n, None
        c = text[i]
        if "authorization" in kl and c not in "\"'{[":
            m = _AUTH_VALUE.match(text, i)
            if m:
                return m.end(), None
        if c in "\"'":
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == c:
                    return j + 1, c
                j += 1
            return n, c                      # unterminated quote: to end of line
        if c in "{[":
            return _balanced_end(text, i), None
        stop = "\"'&,}]" if json_ctx else "\"'&"      # in JSON-like context ',' '}' ']' end the value
        j = i
        while j < n and not text[j].isspace() and text[j] not in stop:
            j += 1
        return j, None

    def _redact_kv(self, text: str, counts: Counter) -> str:
        res, pos = [], 0
        while True:
            m = _KV.search(text, pos)
            if not m:
                res.append(text[pos:])
                break
            key, vstart = m.group("key"), m.end()
            if key.lower() in self.allow_keys:
                res.append(text[pos:vstart]); pos = vstart
                continue
            json_ctx = m.group("sep")[:1] in ("\"", "'")
            vend, quote = self._value_end(text, vstart, key, json_ctx)
            if vend <= vstart:
                res.append(text[pos:vstart]); pos = vstart
                continue
            value = text[vstart:vend]
            if value.startswith(PLACEHOLDER_PREFIX):          # already redacted by another rule
                close = text.find("]", vstart)
                newpos = close + 1 if close != -1 else vend
                res.append(text[pos:newpos]); pos = newpos
                continue
            ph = PLACEHOLDER.format("secret_kv")
            new = quote + ph + quote if quote else ('"' + ph + '"' if json_ctx else ph)
            res.append(text[pos:vstart]); res.append(new)
            counts["secret_kv"] += 1
            pos = vend
        return "".join(res)

    # ----------------------------------------------------------------- text
    def _apply(self, text: str, counts: Counter) -> str:
        text, n = _PEM_FULL.subn(PLACEHOLDER.format("private_key"), text)
        if n:
            counts["private_key"] += n
        m = _PEM_BEGIN.search(text)
        if m:                                              # BEGIN without END in this string
            text = text[: m.start()] + PLACEHOLDER.format("private_key")
            counts["private_key"] += 1
        for name, pat in self._rules:
            tag = PLACEHOLDER.format(name)
            text, k = pat.subn(tag, text)
            if k:
                counts[name] += k
        return self._redact_kv(text, counts)

    def redact(self, text: str) -> Tuple[str, Counter]:
        """Stateless: for a single string (an unterminated PEM block is cut to the end of the string)."""
        counts: Counter = Counter()
        return self._apply(text, counts), counts

    def new_stream(self) -> "RedactionStream":
        return RedactionStream(self)

    # ----------------------------------------------------------------- JSON
    def redact_json(self, obj: Any) -> Tuple[Any, Counter]:
        counts: Counter = Counter()
        return self._walk(obj, counts, False, stream=None), counts

    def redact_json_stream(self, obj: Any, stream: "RedactionStream") -> Tuple[Any, Counter]:
        """Stateful JSON redaction preserving multi-record PEM state across JSONL lines."""
        counts: Counter = Counter()
        return self._walk(obj, counts, False, stream=stream), counts

    def _apply_stream_text(self, text: str, counts: Counter, stream: Optional["RedactionStream"]) -> str:
        if stream is None:
            return self._apply(text, counts)
        if stream.in_pem:
            m = _PEM_END.search(text)
            if m:
                stream.in_pem = False
                stream.pem_lines = 0
                counts["private_key_lines"] += 1
                return self._apply(text[m.end():], counts)
            stream.pem_lines += 1
            counts["private_key_lines"] += 1
            if stream.pem_lines == MAX_PEM_LINES:
                counts["private_key_long_block"] += 1
            return PLACEHOLDER.format("private_key")
        out, n = _PEM_FULL.subn(PLACEHOLDER.format("private_key"), text)
        if n:
            counts["private_key"] += n
        m = _PEM_BEGIN.search(out)
        if m:
            out = out[: m.start()] + PLACEHOLDER.format("private_key")
            counts["private_key"] += 1
            stream.in_pem, stream.pem_lines = True, 0
        return self._apply(out, counts)

    def _walk(self, o: Any, counts: Counter, sensitive: bool,
              stream: Optional["RedactionStream"] = None) -> Any:
        if sensitive and o not in (None, "", [], {}) and not (isinstance(o, str) and o.startswith(PLACEHOLDER_PREFIX)):
            counts["secret_kv"] += 1
            if isinstance(o, str) and stream is not None:
                self._apply_stream_text(o, counts, stream)
            return PLACEHOLDER.format("secret_kv")
        if isinstance(o, dict):
            out = {}
            for k, v in o.items():
                ks = str(k)
                new_k = self._apply_stream_text(ks, counts, stream)
                out[new_k] = self._walk(v, counts, self.is_sensitive_key(ks), stream=stream)
            return out
        if isinstance(o, list):
            return [self._walk(x, counts, False, stream=stream) for x in o]
        if isinstance(o, str):
            return self._apply_stream_text(o, counts, stream)
        return o

    # ----------------------------------------------------------------- leak scan (post-persistence)
    def _scan_obj(self, o: Any, key_sensitive: bool = False, numeric: bool = True) -> int:
        if isinstance(o, dict):
            return sum(self._scan_obj(str(k), False, numeric) + self._scan_obj(v, self.is_sensitive_key(str(k)), numeric)
                       for k, v in o.items())
        if isinstance(o, list):
            return sum(self._scan_obj(x, key_sensitive, numeric) for x in o)
        if isinstance(o, str):
            if key_sensitive and o and not o.startswith(PLACEHOLDER_PREFIX):
                return 1
            return 0 if self.redact(o)[0] == o else 1
        if numeric and key_sensitive and isinstance(o, (int, float)) and not isinstance(o, bool):
            return 1
        return 0

    def scan_file(self, path: str, numeric: bool = True) -> int:
        """Number of residual (still-redactable) values in a text artifact. 0 = clean. Never returns secrets.
        numeric=False skips the 'number under a credential-looking key' rule (for metadata artifacts whose
        counters are legitimately named e.g. `redaction:private_key`)."""
        import json
        total = 0
        with open(path, encoding="utf-8") as fh:
            if path.endswith(".jsonl"):
                for line in fh:
                    if line.strip():
                        try:
                            total += self._scan_obj(json.loads(line), False, numeric)
                        except json.JSONDecodeError:
                            total += 0 if self.redact(line)[0] == line else 1
            elif path.endswith(".json"):
                try:
                    total += self._scan_obj(json.load(fh), False, numeric)
                except json.JSONDecodeError:
                    fh.seek(0)
                    total += sum(0 if self.redact(l)[0] == l else 1 for l in fh)
            else:
                stream = self.new_stream()
                for l in fh:
                    l = l.rstrip("\r\n")
                    out, _ = stream.redact(l)
                    total += 0 if out == l else 1
        return total


class RedactionStream:
    """Per-input redaction state (multi-line PEM blocks)."""

    def __init__(self, redactor: Redactor):
        self.r = redactor
        self.in_pem = False
        self.pem_lines = 0

    def redact(self, line: str) -> Tuple[str, Counter]:
        counts: Counter = Counter()
        if self.in_pem:
            m = _PEM_END.search(line)
            if m:
                self.in_pem = False
                self.pem_lines = 0
                counts["private_key_lines"] += 1
                return self.r._apply(line[m.end():], counts), counts      # text after the END marker, if any
            self.pem_lines += 1
            counts["private_key_lines"] += 1
            if self.pem_lines == MAX_PEM_LINES:
                counts["private_key_long_block"] += 1
            return "", counts
        text, n = _PEM_FULL.subn(PLACEHOLDER.format("private_key"), line)
        if n:
            counts["private_key"] += n
        m = _PEM_BEGIN.search(text)
        if m:
            text = text[: m.start()] + PLACEHOLDER.format("private_key")
            counts["private_key"] += 1
            self.in_pem, self.pem_lines = True, 0
        return self.r._apply(text, counts), counts
