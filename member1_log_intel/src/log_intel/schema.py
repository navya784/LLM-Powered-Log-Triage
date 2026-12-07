"""Canonical LogEvent schema (the Member 1 -> Member 2/3/4 contract).

Versioning policy: ``schema_version`` is ``MAJOR.MINOR``. Minor bumps only add
optional fields; consumers must ignore unknown keys. A MAJOR mismatch is
rejected by ``LogEvent.from_record``.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Mapping, Optional

from .timeutil import TIMESTAMP_STATUSES, iso_to_datetime

SCHEMA_VERSION = "1.0"
CANONICAL_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL", "UNKNOWN")
EVENT_ID_RE = re.compile(r"^evt_[0-9a-f]{16}$")
TEMPLATE_ID_RE = re.compile(r"^tpl_[0-9a-f]{12}$")

LEVEL_ALIASES = {
    "TRACE": "DEBUG", "DEBUG": "DEBUG", "FINE": "DEBUG", "FINER": "DEBUG", "FINEST": "DEBUG",
    "INFO": "INFO", "INFORMATION": "INFO", "NOTICE": "INFO",
    "WARN": "WARNING", "WARNING": "WARNING",
    "ERR": "ERROR", "ERROR": "ERROR", "SEVERE": "ERROR", "FAILURE": "ERROR",
    "CRIT": "CRITICAL", "CRITICAL": "CRITICAL", "FATAL": "CRITICAL",
    "ALERT": "CRITICAL", "EMERG": "CRITICAL", "EMERGENCY": "CRITICAL", "PANIC": "CRITICAL",
}


class SchemaError(ValueError):
    """Raised when a record violates the canonical LogEvent contract."""


def normalize_level(raw: Optional[str]) -> tuple[str, bool]:
    """Return (canonical_level, recognized)."""
    if raw is None or not str(raw).strip():
        return "UNKNOWN", False
    key = str(raw).strip().strip("[]").upper()
    if key in LEVEL_ALIASES:
        return LEVEL_ALIASES[key], True
    return "UNKNOWN", False


def make_event_id(dataset: str, source_file: str, line_number: int, raw: str) -> str:
    """Stable ID: depends only on dataset, source file name, line number, raw text."""
    h = hashlib.sha256(f"{dataset}\x1f{source_file}\x1f{line_number}\x1f{raw}".encode("utf-8")).hexdigest()
    return "evt_" + h[:16]


def make_template_id(template: str) -> str:
    return "tpl_" + hashlib.sha1(template.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class LogEvent:
    event_id: str
    dataset: str
    source_file: str
    line_number: int
    timestamp_iso: Optional[str]          # canonical UTC "...Z" or None (see timestamp_status)
    timestamp_status: str
    level: str
    service: str
    message: str
    template: str
    template_id: str
    end_line: int = 0                      # last physical line; defaults to line_number
    trace_id: Optional[str] = None
    request_id: Optional[str] = None
    duplicate_of: Optional[str] = None     # event_id of first identical event, if any
    raw: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.end_line and isinstance(self.line_number, int):
            object.__setattr__(self, "end_line", self.line_number)   # canonical: always populated

    # ------------------------------------------------------------------ validation
    def validate(self) -> "LogEvent":
        if not isinstance(self.event_id, str) or not EVENT_ID_RE.match(self.event_id):
            raise SchemaError(f"bad event_id: {self.event_id!r}")
        if not isinstance(self.line_number, int) or isinstance(self.line_number, bool) or self.line_number < 1:
            raise SchemaError(f"line_number must be int >= 1, got {self.line_number!r}")
        if self.end_line and self.end_line < self.line_number:
            raise SchemaError("end_line < line_number")
        if self.level not in CANONICAL_LEVELS:
            raise SchemaError(f"non-canonical level: {self.level!r}")
        if self.timestamp_status not in TIMESTAMP_STATUSES:
            raise SchemaError(f"unknown timestamp_status: {self.timestamp_status!r}")
        if self.timestamp_iso is None:
            if self.timestamp_status in ("ok", "assumed_tz"):
                raise SchemaError("timestamp_status says a timestamp exists but timestamp_iso is None")
        else:
            if self.timestamp_status not in ("ok", "assumed_tz"):
                raise SchemaError("timestamp_iso present but timestamp_status indicates no valid timestamp")
            try:
                iso_to_datetime(self.timestamp_iso)
            except ValueError as exc:
                raise SchemaError(f"timestamp_iso not timezone-aware ISO-8601: {self.timestamp_iso!r}") from exc
        if not isinstance(self.message, str) or not self.message.strip():
            raise SchemaError("message must be a non-empty string")
        if not isinstance(self.service, str) or not self.service.strip():
            raise SchemaError("service must be a non-empty string (use 'unknown')")
        if not TEMPLATE_ID_RE.match(self.template_id or ""):
            raise SchemaError(f"bad template_id: {self.template_id!r}")
        if self.duplicate_of is not None and not EVENT_ID_RE.match(self.duplicate_of):
            raise SchemaError("bad duplicate_of")
        if not isinstance(self.extra, Mapping):
            raise SchemaError("extra must be a mapping")
        major = self.schema_version.split(".")[0]
        if major != SCHEMA_VERSION.split(".")[0]:
            raise SchemaError(f"unsupported schema_version {self.schema_version!r}")
        return self

    # ------------------------------------------------------------------ (de)serialisation
    def to_record(self) -> Dict[str, Any]:
        """Plain-JSON dict. This is the object Member 2/3 consume."""
        return {
            "schema_version": self.schema_version,
            "event_id": self.event_id,
            "dataset": self.dataset,
            "source_file": self.source_file,
            "line_number": self.line_number,
            "end_line": self.end_line,
            "timestamp_iso": self.timestamp_iso,
            "timestamp_status": self.timestamp_status,
            "level": self.level,
            "service": self.service,
            "message": self.message,
            "template": self.template,
            "template_id": self.template_id,
            "trace_id": self.trace_id,
            "request_id": self.request_id,
            "duplicate_of": self.duplicate_of,
            "raw": self.raw,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_record(cls, rec: Mapping[str, Any]) -> "LogEvent":
        required = ("event_id", "dataset", "source_file", "line_number", "timestamp_iso",
                    "timestamp_status", "level", "service", "message", "template", "template_id")
        missing = [k for k in required if k not in rec]
        if missing:
            raise SchemaError(f"record missing required fields: {missing}")
        ev = cls(
            event_id=rec["event_id"], dataset=rec["dataset"], source_file=rec["source_file"],
            line_number=rec["line_number"], timestamp_iso=rec["timestamp_iso"],
            timestamp_status=rec["timestamp_status"], level=rec["level"], service=rec["service"],
            message=rec["message"], template=rec["template"], template_id=rec["template_id"],
            end_line=rec.get("end_line") or 0, trace_id=rec.get("trace_id"),
            request_id=rec.get("request_id"), duplicate_of=rec.get("duplicate_of"),
            raw=rec.get("raw", ""), extra=dict(rec.get("extra") or {}),
            schema_version=rec.get("schema_version", SCHEMA_VERSION),
        )
        return ev.validate()

    def with_duplicate_of(self, other_id: str) -> "LogEvent":
        return replace(self, duplicate_of=other_id)
