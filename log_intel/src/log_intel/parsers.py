"""Ingestion + parsing + normalisation: raw lines -> LogEvent / ParseFailure.

Supported formats: hdfs, bgl, iso (generic app logs), syslog, jsonl, auto.
Every line is accounted for: parsed, blank, continuation (merged), or failure.
"""
from __future__ import annotations

import itertools
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from .redaction import Redactor
from .schema import LEVEL_ALIASES, LogEvent, SchemaError, make_event_id, normalize_level, make_template_id
from .templates import extract_template
from .timeutil import DEFAULT_MAX_YEAR, DEFAULT_MIN_YEAR, parse_timestamp

FORMATS = ("hdfs", "bgl", "iso", "syslog", "jsonl")


class ParseError(Exception):
    def __init__(self, code: str, reason: str):
        super().__init__(f"{code}: {reason}")
        self.code, self.reason = code, reason


@dataclass
class ParseConfig:
    dataset: str = "dataset"
    fmt: str = "auto"
    naive_policy: str = "assume_tz"
    default_tz: str = "UTC"
    year_hint: Optional[int] = None
    multiline: bool = True
    min_year: int = DEFAULT_MIN_YEAR
    max_year: int = DEFAULT_MAX_YEAR
    max_line_length: int = 100_000
    default_service: str = "unknown"
    redactor: Optional[Redactor] = None    # applied to every physical line BEFORE parsing


@dataclass
class ParseFailure:
    source_file: str
    line_number: int
    code: str
    reason: str
    raw: str

    def to_record(self) -> Dict[str, Any]:
        return {"source_file": self.source_file, "line_number": self.line_number,
                "code": self.code, "reason": self.reason, "raw": self.raw[:2000]}


@dataclass
class ParseResult:
    events: List[LogEvent] = field(default_factory=list)
    failures: List[ParseFailure] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- helpers
_TRACE = re.compile(r"(?:trace[_-]?id|traceid|trace)\s*[=:]\s*([A-Za-z0-9_\-]+)", re.I)
_REQ = re.compile(r"(?:request[_-]?id|requestid|req[_-]?id)\s*[=:]\s*([A-Za-z0-9_\-]+)", re.I)
_BLK = re.compile(r"blk_-?\d+")
_LEVEL_ALT = "|".join(sorted(LEVEL_ALIASES, key=len, reverse=True))


def _ids(*texts: str) -> Dict[str, Optional[str]]:
    blob = " ".join(t for t in texts if t)
    t, r = _TRACE.search(blob), _REQ.search(blob)
    return {"trace_id": t.group(1) if t else None, "request_id": r.group(1) if r else None}


# --------------------------------------------------------------------------- line parsers
# Each returns a dict of raw fields, None if the line is not a record start,
# or raises ParseError when it *is* a record start but unusable.
_HDFS = re.compile(
    r"^(?P<date>\d{6})\s+(?P<time>\d{6})\s+(?P<pid>\d+)\s+(?P<level>[A-Za-z]+)\s+"
    r"(?P<component>[\w.$\-]+):\s?(?P<msg>.*)$")


def _parse_hdfs(line: str, cfg: ParseConfig) -> Optional[dict]:
    m = _HDFS.match(line)
    if not m:
        return None
    d, t = m["date"], m["time"]
    ts = f"20{d[0:2]}-{d[2:4]}-{d[4:6]}T{t[0:2]}:{t[2:4]}:{t[4:6]}"
    extra = {"pid": int(m["pid"])}
    blk = _BLK.search(m["msg"])
    if blk:
        extra["block_id"] = blk.group(0)
    return {"ts": ts, "level": m["level"], "service": m["component"], "message": m["msg"], "extra": extra,
            **_ids(m["msg"])}


_BGL = re.compile(
    r"^(?P<label>\S+)\s+(?P<epoch>\d+)\s+(?P<date>\d{4}\.\d{2}\.\d{2})\s+(?P<node>\S+)\s+"
    r"(?P<ts>\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}(?:\.\d+)?)\s+(?P<node2>\S+)\s+(?P<type>\S+)\s+"
    r"(?P<component>\S+)\s+(?P<level>\S+)\s+(?P<msg>.*)$")


def _parse_bgl(line: str, cfg: ParseConfig) -> Optional[dict]:
    m = _BGL.match(line)
    if not m:
        return None
    extra = {"node": m["node"], "bgl_label": m["label"], "bgl_type": m["type"],
             "is_alert": m["label"] != "-"}
    return {"ts": m["ts"], "level": m["level"], "service": m["component"], "message": m["msg"],
            "extra": extra, **_ids(m["msg"])}


_ISO_TS = r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
_ISO_A = re.compile(
    rf"^(?P<ts>{_ISO_TS})\s+\[?(?P<level>{_LEVEL_ALT})\]?\s+(?P<service>[\w.\-/]+)\s*"
    r"(?:\[(?P<ctx>[^\]]*)\])?\s*:\s*(?P<msg>.*)$", re.I)
_ISO_B = re.compile(rf"^(?P<ts>{_ISO_TS})\s+\[?(?P<level>{_LEVEL_ALT})\]?\s+(?P<msg>.*)$", re.I)


def _parse_iso(line: str, cfg: ParseConfig) -> Optional[dict]:
    m = _ISO_A.match(line)
    if m:
        ctx = m["ctx"] or ""
        return {"ts": m["ts"], "level": m["level"], "service": m["service"], "message": m["msg"],
                "extra": {}, **_ids(ctx, m["msg"])}
    m = _ISO_B.match(line)
    if m:
        return {"ts": m["ts"], "level": m["level"], "service": None, "message": m["msg"],
                "extra": {}, **_ids(m["msg"])}
    return None


_SYSLOG = re.compile(
    r"^(?P<ts>[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\s+(?P<host>\S+)\s+"
    r"(?P<proc>[\w.\-/]+)(?:\[(?P<pid>\d+)\])?:\s*(?P<msg>.*)$")


def _parse_syslog(line: str, cfg: ParseConfig) -> Optional[dict]:
    m = _SYSLOG.match(line)
    if not m:
        return None
    extra = {"host": m["host"]}
    if m["pid"]:
        extra["pid"] = int(m["pid"])
    return {"ts": m["ts"], "level": None, "service": m["proc"], "message": m["msg"], "extra": extra,
            **_ids(m["msg"])}


_TS_KEYS = ("timestamp", "@timestamp", "ts", "time", "timestamp_iso", "datetime")
_LVL_KEYS = ("level", "severity", "lvl", "log_level", "loglevel")
_SVC_KEYS = ("service", "service_name", "app", "component", "logger", "application")
_MSG_KEYS = ("message", "msg", "log", "text", "body")
_TRACE_KEYS = ("trace_id", "traceId", "trace")
_REQ_KEYS = ("request_id", "requestId", "req_id")


def _first(d: dict, keys) -> tuple:
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return k, d[k]
    return None, None


def _parse_jsonl(line: str, cfg: ParseConfig) -> Optional[dict]:
    s = line.strip()
    if s.startswith("["):
        raise ParseError("json_not_object", "top-level JSON value is not an object")
    if not s.startswith("{"):
        return None
    try:
        obj = json.loads(s)
    except json.JSONDecodeError as exc:
        raise ParseError("invalid_json", str(exc))
    if not isinstance(obj, dict):
        raise ParseError("json_not_object", "top-level JSON value is not an object")
    used, vals = set(), {}
    for name, keys in (("ts", _TS_KEYS), ("level", _LVL_KEYS), ("service", _SVC_KEYS),
                       ("message", _MSG_KEYS), ("trace_id", _TRACE_KEYS), ("request_id", _REQ_KEYS)):
        k, v = _first(obj, keys)
        vals[name] = v
        if k:
            used.add(k)
    msg = vals["message"]
    if msg is not None and not isinstance(msg, str):
        msg = json.dumps(msg, ensure_ascii=False, sort_keys=True)
    extra = {k: v for k, v in obj.items() if k not in used}
    return {"ts": vals["ts"], "level": None if vals["level"] is None else str(vals["level"]),
            "service": None if vals["service"] is None else str(vals["service"]),
            "message": msg, "extra": extra,
            "trace_id": None if vals["trace_id"] is None else str(vals["trace_id"]),
            "request_id": None if vals["request_id"] is None else str(vals["request_id"])}


_CONT = re.compile(r"^(\s+\S|Caused by:|Traceback \(most recent call last\)|\.\.\. \d+ more|[\w.$]+(?:Exception|Error)\b)")


def is_continuation(line: str) -> bool:
    """Conservative: only indented lines / stack-trace markers extend the previous record.
    Anything else that does not match the format is a parse failure (never silently merged)."""
    return bool(_CONT.match(line))


_LINE_PARSERS: Dict[str, Callable] = {
    "hdfs": _parse_hdfs, "bgl": _parse_bgl, "iso": _parse_iso,
    "syslog": _parse_syslog, "jsonl": _parse_jsonl,
}


def detect_format(lines: Iterable[str], sample: int = 50, min_ratio: float = 0.5) -> str:
    """Pick the format matching most of the first `sample` non-blank lines."""
    cfg = ParseConfig()
    sampled: List[str] = []
    for ln in lines:
        if ln.strip():
            sampled.append(ln.rstrip("\r\n"))
        if len(sampled) >= sample:
            break
    if not sampled:
        raise ParseError("empty_input", "cannot detect format of an empty input")
    best, best_ratio = None, 0.0
    for name in ("jsonl", "hdfs", "bgl", "iso", "syslog"):   # order = tie-break priority
        hits = 0
        for ln in sampled:
            try:
                hits += _LINE_PARSERS[name](ln, cfg) is not None
            except ParseError:
                pass
        ratio = hits / len(sampled)
        if ratio > best_ratio:
            best, best_ratio = name, ratio
    if best is None or best_ratio < min_ratio:
        raise ParseError("format_undetected", f"no format matched >= {min_ratio:.0%} of sampled lines")
    return best


# --------------------------------------------------------------------------- main driver
def _build_event(rec: dict, cfg: ParseConfig, source_file: str, stats: Counter) -> LogEvent:
    message = (rec["fields"]["message"] or "")
    if not message.strip():
        raise ParseError("missing_message", "record has no message text")
    f = rec["fields"]
    ts = parse_timestamp(f["ts"], naive_policy=cfg.naive_policy, default_tz=cfg.default_tz,
                         year_hint=cfg.year_hint, min_year=cfg.min_year, max_year=cfg.max_year)
    if ts.status == "naive_rejected":
        raise ParseError("naive_timestamp_rejected", "timestamp has no timezone and policy=reject")
    level, recognized = normalize_level(f["level"])
    extra = dict(f["extra"])
    if f["level"] is not None and not recognized:
        extra["level_raw"] = str(f["level"])
    service = (f["service"] or "").strip()
    if not service:
        service = cfg.default_service
        stats["missing_service"] += 1
    if f["level"] is None:
        stats["missing_level"] += 1
    stats[f"timestamp_status:{ts.status}"] += 1
    stats[f"level:{level}"] += 1
    template = extract_template(message)
    raw = "\n".join(rec["raw_lines"])
    last = rec["last_line"]
    ev = LogEvent(
        event_id=make_event_id(cfg.dataset, source_file, rec["line_number"], raw),
        dataset=cfg.dataset, source_file=source_file, line_number=rec["line_number"],
        end_line=last,
        timestamp_iso=ts.iso, timestamp_status=ts.status, level=level, service=service,
        message=message if len(rec["raw_lines"]) == 1 else message + "\n" + "\n".join(rec["continuations"]),
        template=template, template_id=make_template_id(template),
        trace_id=f.get("trace_id"), request_id=f.get("request_id"), raw=raw, extra=extra,
    )
    return ev.validate()


def _redact_line(redactor: Redactor, stream, line: str, fmt: str):
    """JSON lines are redacted on the decoded structure (preserving cross-record PEM state) and re-serialised;
    everything else (and unparseable JSON, conservatively) goes through the stateful text stream."""
    if fmt == "jsonl" and line.lstrip()[:1] in ("{", "["):
        try:
            obj = json.loads(line)
        except (json.JSONDecodeError, RecursionError):
            return stream.redact(line.replace('\\"', '"'))
        new, counts = redactor.redact_json_stream(obj, stream)
        return json.dumps(new, ensure_ascii=False, sort_keys=True, separators=(",", ":")), counts
    return stream.redact(line)


def _peek_sample(lines: Iterator[str], sample: int = 50) -> Tuple[List[str], Iterator[str]]:
    """Read just enough lines to cover `sample` non-blank ones; return (buffer, full iterator)."""
    buf: List[str] = []
    nonblank = 0
    for ln in lines:
        buf.append(ln)
        if ln.strip():
            nonblank += 1
            if nonblank >= sample:
                break
    return buf, itertools.chain(buf, lines)


def parse_lines(lines: Iterable[str], source_file: str, cfg: ParseConfig) -> ParseResult:
    """Streaming: the input is consumed lazily (only a 50-line sample is buffered for auto-detect)."""
    it = iter(lines)
    fmt = cfg.fmt
    if fmt == "auto":
        buf, it = _peek_sample(it)
        if cfg.redactor:
            st = cfg.redactor.new_stream()
            sample_red = [st.redact(x.rstrip("\r\n"))[0] for x in buf]
        else:
            sample_red = buf
        fmt = detect_format(sample_red)
    if fmt not in _LINE_PARSERS:
        raise ValueError(f"unknown format {fmt!r}; choose from {FORMATS + ('auto',)}")
    lines = it
    line_parser = _LINE_PARSERS[fmt]

    res = ParseResult()
    counts: Counter = Counter()
    pending: Optional[dict] = None
    rstream = cfg.redactor.new_stream() if cfg.redactor is not None else None     # per-file state (PEM blocks)
    counts["total_lines"] = 0

    def fail(n: int, code: str, reason: str, raw: str) -> None:
        res.failures.append(ParseFailure(source_file, n, code, reason, raw))
        counts[f"failure:{code}"] += 1

    def flush() -> None:
        nonlocal pending
        if pending is None:
            return
        rec, pending = pending, None
        try:
            res.events.append(_build_event(rec, cfg, source_file, counts))
        except ParseError as exc:
            fail(rec["line_number"], exc.code, exc.reason, "\n".join(rec["raw_lines"]))
        except SchemaError as exc:
            fail(rec["line_number"], "schema_violation", str(exc), "\n".join(rec["raw_lines"]))

    for n, raw_line in enumerate(lines, 1):
        counts["total_lines"] += 1
        line = raw_line.rstrip("\r\n")
        if rstream is not None and (line or rstream.in_pem):
            line, red = _redact_line(cfg.redactor, rstream, line, fmt)
            if red:
                counts["redacted_lines"] += 1
                for k, v in red.items():
                    counts[f"redaction:{k}"] += v
        if not line.strip():
            counts["blank_lines"] += 1
            continue
        if len(line) > cfg.max_line_length:
            flush()
            fail(n, "line_too_long", f"{len(line)} chars > max_line_length", line[:200])
            continue
        try:
            fields = line_parser(line, cfg)
        except ParseError as exc:
            flush()
            fail(n, exc.code, exc.reason, line)
            continue
        if fields is None:
            if cfg.multiline and pending is not None and fmt != "jsonl" and is_continuation(line):
                pending["raw_lines"].append(line)
                pending["continuations"].append(line)
                pending["last_line"] = n
                counts["continuation_lines"] += 1
            else:
                flush()
                fail(n, "no_match", f"line does not match format '{fmt}'", line)
            continue
        flush()
        pending = {"fields": fields, "line_number": n, "last_line": n,
                   "raw_lines": [line], "continuations": []}
    flush()

    res.failures.sort(key=lambda f: f.line_number)
    res.stats = dict(sorted(counts.items()))
    res.stats["format"] = fmt
    res.stats["parsed_events"] = len(res.events)
    res.stats["failed_records"] = len(res.failures)
    return res


def parse_file(path: str, source_file: str, cfg: ParseConfig, encoding: str = "utf-8") -> ParseResult:
    """Stream the file line by line (no read()/splitlines() copy of the whole file)."""
    bad = 0

    def gen(fh):
        nonlocal bad
        for ln in fh:
            if "\ufffd" in ln:
                bad += 1
            yield ln

    with open(path, "r", encoding=encoding, errors="replace", newline="") as fh:
        res = parse_lines(gen(fh), source_file, cfg)
    if bad:
        res.stats["lines_with_decoding_replacement"] = bad
    return res


def mark_duplicates(events: List[LogEvent], policy: str = "keep_flagged") -> tuple[List[LogEvent], int]:
    """Flag (or drop) later events identical in (timestamp, service, level, message)."""
    if policy not in ("keep_flagged", "drop", "off"):
        raise ValueError("duplicate policy must be keep_flagged|drop|off")
    if policy == "off":
        return events, 0
    seen: Dict[tuple, str] = {}
    out: List[LogEvent] = []
    dups = 0
    for ev in events:
        if ev.timestamp_iso is None:      # not comparable without a timestamp
            out.append(ev)
            continue
        key = (ev.timestamp_iso, ev.service, ev.level, ev.message)
        first = seen.get(key)
        if first is None:
            seen[key] = ev.event_id
            out.append(ev)
        else:
            dups += 1
            if policy == "keep_flagged":
                out.append(ev.with_duplicate_of(first))
    return out, dups
