from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Iterable

import pandas as pd

KEYWORD_PATTERNS = {
    "error": re.compile(r"\berror\b", re.IGNORECASE),
    "exception": re.compile(r"\bexception\b", re.IGNORECASE),
    "failed": re.compile(r"\bfailed?\b", re.IGNORECASE),
    "timeout": re.compile(r"\btimeout\b|\btimed out\b", re.IGNORECASE),
    "retry": re.compile(r"\bretr(?:y|ies|ied|ying)\b", re.IGNORECASE),
    "unavailable": re.compile(r"\bunavailable\b", re.IGNORECASE),
    "refused": re.compile(r"\brefused\b", re.IGNORECASE),
    "reset": re.compile(r"\breset\b", re.IGNORECASE),
    "deadline": re.compile(r"\bdeadline\b", re.IGNORECASE),
    "panic": re.compile(r"\bpanic\b", re.IGNORECASE),
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def _keyword_matches(message: str) -> list[str]:
    return [name for name, pattern in KEYWORD_PATTERNS.items() if pattern.search(message)]


def build_log_profile(
    rows: Iterable[dict[str, Any]], *, window_seconds: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if isinstance(window_seconds, bool) or not isinstance(window_seconds, int) or window_seconds <= 0:
        raise ValueError("window_seconds must be a positive integer")

    service_counts: dict[str, Counter[str]] = defaultdict(Counter)
    template_counts: Counter[tuple[str, str]] = Counter()
    minute_counts: Counter[tuple[str, int]] = Counter()
    severity_counts: Counter[str] = Counter()
    keyword_counts: Counter[str] = Counter()
    candidate_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    n_events = 0
    n_before = 0
    n_at_or_after = 0

    for row in rows:
        event_id = row.get("event_id")
        service = row.get("service")
        message = row.get("message")
        offset = row.get("seconds_from_injection")
        template = row.get("template") or message
        if not isinstance(event_id, str) or not event_id.strip():
            raise ValueError("Each event must have a non-empty event_id")
        if event_id in seen_ids:
            raise ValueError(f"Duplicate event_id in event review: {event_id}")
        seen_ids.add(event_id)
        if not isinstance(service, str) or not service.strip():
            raise ValueError(f"Event {event_id} has no valid service")
        if not isinstance(message, str):
            raise ValueError(f"Event {event_id} has no string message")
        if isinstance(offset, bool) or not isinstance(offset, (int, float)) or not math.isfinite(float(offset)):
            raise ValueError(f"Event {event_id} has an invalid seconds_from_injection")
        offset = float(offset)
        if abs(offset) > window_seconds:
            continue

        n_events += 1
        side = "before" if offset < 0 else "at_or_after"
        if side == "before":
            n_before += 1
        else:
            n_at_or_after += 1
        service_counts[service][side] += 1
        service_counts[service]["total"] += 1
        template_counts[(service, str(template))] += 1
        minute_bucket = math.floor(offset / 60)
        minute_counts[(service, minute_bucket)] += 1

        severity = row.get("severity")
        severity_key = str(severity) if severity is not None else "<missing>"
        severity_counts[severity_key] += 1

        matches = _keyword_matches(message)
        for match in matches:
            keyword_counts[match] += 1
        if matches:
            candidate_rows.append({
                "event_id": event_id,
                "service": service,
                "seconds_from_injection": offset,
                "timestamp_iso": row.get("timestamp_iso"),
                "template": str(template),
                "matched_keywords": matches,
                "message": message,
                "interpretation": "keyword_match_for_human_review_only_not_root_cause_evidence",
            })

    service_summary = []
    for service, counts in sorted(service_counts.items()):
        service_summary.append({
            "service": service,
            "events_before_injection": counts["before"],
            "events_at_or_after_injection": counts["at_or_after"],
            "events_total": counts["total"],
        })

    top_templates = [
        {"service": service, "template": template, "count": count,
         "interpretation": "frequency_only_not_causal_evidence"}
        for (service, template), count in template_counts.most_common(50)
    ]

    minute_series = [
        {"service": service, "minute_from_injection": minute, "event_count": count}
        for (service, minute), count in sorted(minute_counts.items())
    ]

    # Shortlist is for inspection only. Do not pass it to the RCA ranker as evidence
    # unless it is independently linked to a validated evidence relationship.
    candidate_rows.sort(key=lambda item: (abs(item["seconds_from_injection"]), item["service"], item["event_id"]))
    candidate_shortlist = candidate_rows[:500]

    profile = {
        "schema_version": 1,
        "window_seconds_each_side": window_seconds,
        "n_events_in_window": n_events,
        "n_events_before_injection": n_before,
        "n_events_at_or_after_injection": n_at_or_after,
        "n_services": len(service_summary),
        "n_keyword_matched_events": len(candidate_rows),
        "keyword_match_counts": dict(sorted(keyword_counts.items())),
        "severity_values": dict(sorted(severity_counts.items())),
        "service_activity": service_summary,
        "top_templates": top_templates,
        "minute_series": minute_series,
        "limitations": [
            "This profile is descriptive triage context, not a root-cause decision.",
            "Keyword matches can be symptoms, benign messages, or unrelated noise.",
            "Missing severity is retained as <missing>; severity is not inferred.",
            "No ground-truth labels are read by this profiler.",
        ],
    }
    return profile, candidate_shortlist


def build_trace_profile_from_frame(
    traces: pd.DataFrame, *, inject_time_epoch_seconds: int, window_seconds: int
) -> dict[str, Any]:
    required = {"startTimeMillis", "serviceName", "duration", "statusCode"}
    missing = required - set(traces.columns)
    if missing:
        raise ValueError(f"Trace parquet is missing columns: {sorted(missing)}")

    start_seconds = pd.to_numeric(traces["startTimeMillis"], errors="coerce") / 1000.0
    in_window = start_seconds.between(
        inject_time_epoch_seconds - window_seconds,
        inject_time_epoch_seconds + window_seconds,
        inclusive="both",
    )
    selected = traces.loc[in_window].copy()
    selected["_start_seconds"] = start_seconds.loc[in_window]
    selected["_seconds_from_injection"] = selected["_start_seconds"] - inject_time_epoch_seconds

    per_service = []
    for service, group in selected.groupby("serviceName", dropna=False):
        durations = pd.to_numeric(group["duration"], errors="coerce").dropna()
        status_counts = {
            str(key): int(value)
            for key, value in group["statusCode"].value_counts(dropna=False).items()
        }
        per_service.append({
            "service": str(service),
            "span_count": int(len(group)),
            "status_code_values": status_counts,
            "duration_p50_source_units": float(durations.quantile(0.50)) if len(durations) else None,
            "duration_p95_source_units": float(durations.quantile(0.95)) if len(durations) else None,
            "duration_unit": "not_assumed; values reported in source parquet units",
        })

    return {
        "schema_version": 1,
        "input_rows": int(len(traces)),
        "spans_in_window": int(len(selected)),
        "window_seconds_each_side": window_seconds,
        "services": sorted(per_service, key=lambda item: item["service"]),
        "limitations": [
            "Status codes are reported as raw values; their semantics are not inferred here.",
            "Duration units are not inferred from the numeric values.",
            "Span counts and durations are descriptive, not proof of root cause.",
            "No ground-truth labels are read by this profiler.",
        ],
    }


def build_trace_profile(path: Path, *, inject_time_epoch_seconds: int, window_seconds: int) -> dict[str, Any]:
    traces = pd.read_parquet(path)
    return build_trace_profile_from_frame(
        traces,
        inject_time_epoch_seconds=inject_time_epoch_seconds,
        window_seconds=window_seconds,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a label-blind descriptive profile of one RCAEval incident.")
    parser.add_argument("--event-review", type=Path, required=True)
    parser.add_argument("--traces-parquet", type=Path, required=True)
    parser.add_argument("--inject-time", type=int, required=True, help="Unix epoch seconds from inject_time.txt")
    parser.add_argument("--window-seconds", type=int, default=600)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if not args.event_review.is_file():
        raise FileNotFoundError(args.event_review)
    if not args.traces_parquet.is_file():
        raise FileNotFoundError(args.traces_parquet)
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.out}")

    events = read_jsonl(args.event_review)
    log_profile, shortlist = build_log_profile(events, window_seconds=args.window_seconds)
    trace_profile = build_trace_profile(
        args.traces_parquet,
        inject_time_epoch_seconds=args.inject_time,
        window_seconds=args.window_seconds,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "log_profile.json").write_text(json.dumps(log_profile, indent=2), encoding="utf-8")
    (args.out / "trace_profile.json").write_text(json.dumps(trace_profile, indent=2), encoding="utf-8")
    with (args.out / "keyword_event_review.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in shortlist:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "log_events_profiled": log_profile["n_events_in_window"],
        "keyword_matched_events": log_profile["n_keyword_matched_events"],
        "trace_spans_profiled": trace_profile["spans_in_window"],
        "services_in_logs": log_profile["n_services"],
        "services_in_traces": len(trace_profile["services"]),
        "ground_truth_read": False,
        "output_dir": str(args.out),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
