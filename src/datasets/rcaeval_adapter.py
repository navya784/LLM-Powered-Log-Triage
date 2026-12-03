"""Prepare an RCAEval RE2 case for the project's canonical log pipeline.

This adapter consumes only telemetry (logs, traces, injection time). It never
loads the separately stored root-cause labels. It writes:

* ``normalized_logs.jsonl``: JSONL accepted by Member 1's ``JsonLinesParser``;
* ``event_catalog.jsonl``: stable event IDs and source-row provenance;
* ``normalized_traces.jsonl``: normalized span records;
* ``service_dependencies.json``: caller -> callee service edges derived from
  parent/child spans in the same trace;
* ``service_activity_summary.json``: descriptive pre/post-injection counts;
* ``adapter_manifest.json``: source, window, parsing and artifact metadata.

The event IDs are computed from the exact JSONL lines and ``pipeline_source_name``
using Member 1's ``make_event_id`` function. Pass that same source name into
``IncidentPlan.source_name`` when running the incident pipeline.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from src.datasets.privacy import redact_log_message

from src.log_intelligence import (
    extract_template,
    make_event_id,
    make_template_id,
)




@dataclass(frozen=True)
class RCAEvalPreparation:
    incident_id: str
    output_dir: str
    pipeline_input_path: str
    pipeline_source_name: str
    normalized_log_count: int
    normalized_trace_count: int
    service_dependency_count: int
    dropped_log_count: int
    dropped_trace_count: int
    unresolved_parent_count: int
    inject_time_epoch_seconds: int
    window_start_epoch_seconds: int
    window_end_epoch_seconds: int
    manifest_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_missing(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return value is None


def _to_finite_number(value: Any, field: str, row_index: int) -> float:
    if isinstance(value, bool) or _is_missing(value):
        raise ValueError(f"row {row_index}: {field} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"row {row_index}: {field} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"row {row_index}: {field} must be a finite number")
    return number


def _epoch_seconds_to_iso(value: Any, field: str, row_index: int) -> tuple[float, str]:
    seconds = _to_finite_number(value, field, row_index)
    try:
        moment = datetime.fromtimestamp(seconds, tz=timezone.utc)
    except (OverflowError, OSError, ValueError) as exc:
        raise ValueError(f"row {row_index}: {field} is outside supported datetime range") from exc
    return seconds, moment.isoformat()


def _epoch_millis_to_iso(value: Any, field: str, row_index: int) -> tuple[float, str]:
    millis = _to_finite_number(value, field, row_index)
    seconds = millis / 1000.0
    try:
        moment = datetime.fromtimestamp(seconds, tz=timezone.utc)
    except (OverflowError, OSError, ValueError) as exc:
        raise ValueError(f"row {row_index}: {field} is outside supported datetime range") from exc
    # Preserve the source value in its declared unit. Callers store this as
    # start_time_epoch_millis; returning seconds here caused downstream code
    # to divide by 1000 a second time.
    return millis, moment.isoformat()


def _clean_text(value: Any, field: str, row_index: int, *, allow_blank: bool = False) -> str | None:
    if _is_missing(value):
        return None
    if not isinstance(value, str):
        value = str(value)
    text = value.strip() if field != "message" else value
    if not allow_blank and not text.strip():
        raise ValueError(f"row {row_index}: {field} must not be blank")
    return text


def _canonical_json_line(record: Mapping[str, Any]) -> str:
    return json.dumps(
        dict(record),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _write_jsonl(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "" if not lines else "\n".join(lines) + "\n"
    path.write_text(content, encoding="utf-8", newline="\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_window(before_seconds: int, after_seconds: int) -> None:
    for name, value in (("before_seconds", before_seconds), ("after_seconds", after_seconds)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")


def _filter_window(
    frame: pd.DataFrame,
    timestamp_column: str,
    inject_time: int,
    before_seconds: int,
    after_seconds: int,
    *,
    unit: str,
) -> tuple[pd.DataFrame, int, int]:
    """Return rows within the inclusive injection window and invalid count."""
    numeric = pd.to_numeric(frame[timestamp_column], errors="coerce")
    valid_mask = numeric.notna() & numeric.map(lambda item: math.isfinite(float(item)) if not pd.isna(item) else False)
    invalid_count = int((~valid_mask).sum())
    valid = frame.loc[valid_mask].copy()
    valid["__rcaeval_epoch_seconds"] = numeric.loc[valid_mask].astype(float)
    if unit == "milliseconds":
        valid["__rcaeval_epoch_seconds"] = valid["__rcaeval_epoch_seconds"] / 1000.0
    elif unit != "seconds":
        raise ValueError("unit must be 'seconds' or 'milliseconds'")
    start = inject_time - before_seconds
    end = inject_time + after_seconds
    within = valid[
        (valid["__rcaeval_epoch_seconds"] >= start)
        & (valid["__rcaeval_epoch_seconds"] <= end)
    ].copy()
    within = within.sort_values(
        ["__rcaeval_epoch_seconds", "__rcaeval_original_index"],
        kind="mergesort",
    )
    dropped = len(frame) - len(within)
    return within, invalid_count, dropped


def prepare_rcaeval_frames(
    logs: pd.DataFrame,
    traces: pd.DataFrame,
    inject_time_epoch_seconds: int,
    output_dir: str | Path,
    *,
    incident_id: str = "incident_001",
    before_seconds: int = 600,
    after_seconds: int = 600,
) -> RCAEvalPreparation:
    """Normalize already-loaded RCAEval logs/traces into project artifacts.

    ``logs`` is expected to contain ``timestamp``, ``container_name`` and
    ``message``. ``traces`` is expected to contain ``traceID``, ``spanID``,
    ``parentSpanID``, ``serviceName`` and ``startTimeMillis``. These are the
    columns observed in the selected RE2-OB pilot case.
    """
    _validate_window(before_seconds, after_seconds)
    if isinstance(inject_time_epoch_seconds, bool) or not isinstance(inject_time_epoch_seconds, int):
        raise ValueError("inject_time_epoch_seconds must be an integer Unix timestamp")
    if not isinstance(incident_id, str) or not incident_id.strip() or incident_id != incident_id.strip():
        raise ValueError("incident_id must be non-blank and have no surrounding whitespace")

    required_log_columns = {"timestamp", "container_name", "message"}
    required_trace_columns = {
        "traceID", "spanID", "parentSpanID", "serviceName", "startTimeMillis"
    }
    missing_logs = sorted(required_log_columns - set(logs.columns))
    missing_traces = sorted(required_trace_columns - set(traces.columns))
    if missing_logs:
        raise ValueError(f"logs.parquet is missing required columns: {missing_logs}")
    if missing_traces:
        raise ValueError(f"traces.parquet is missing required columns: {missing_traces}")

    output = Path(output_dir)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"output directory must be new or empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    inject_time = inject_time_epoch_seconds
    window_start = inject_time - before_seconds
    window_end = inject_time + after_seconds

    log_frame = logs.copy().reset_index(drop=True)
    log_frame["__rcaeval_original_index"] = range(len(log_frame))
    selected_logs, invalid_log_timestamp_count, dropped_logs = _filter_window(
        log_frame,
        "timestamp",
        inject_time,
        before_seconds,
        after_seconds,
        unit="seconds",
    )

    pipeline_source_name = f"RCAEval:{incident_id}:normalized_logs.jsonl"
    normalized_log_lines: list[str] = []
    event_catalog_lines: list[str] = []
    service_pre_counts: Counter[str] = Counter()
    service_post_counts: Counter[str] = Counter()
    privacy_redaction_counts: Counter[str] = Counter()
    log_conversion_failures: list[dict[str, Any]] = []

    for line_number, (_, row) in enumerate(selected_logs.iterrows(), start=1):
        original_index = int(row["__rcaeval_original_index"])
        try:
            epoch_seconds, timestamp_iso = _epoch_seconds_to_iso(
                row["timestamp"], "timestamp", original_index
            )
            message = _clean_text(row["message"], "message", original_index)
            service = _clean_text(
                row["container_name"], "container_name", original_index, allow_blank=True
            )
            if message is None:
                raise ValueError(f"row {original_index}: message is missing")
            redacted_message, redactions = redact_log_message(message)
            privacy_redaction_counts.update(redactions)
            if service is None:
                service = "unknown_service"
            record = {
                "message": redacted_message,
                "rcaeval_original_row_index": original_index,
                "service": service,
                "source_timestamp_epoch_seconds": epoch_seconds,
                "timestamp": timestamp_iso,
            }
            raw_jsonl_line = _canonical_json_line(record)
            event_id = make_event_id(pipeline_source_name, line_number, raw_jsonl_line)
            template, parameters = extract_template(redacted_message)
            event_catalog = {
                "event_id": event_id,
                "source_line_number": line_number,
                "rcaeval_original_row_index": original_index,
                "timestamp_iso": timestamp_iso,
                "timestamp_epoch_seconds": epoch_seconds,
                "service": service,
                "message": redacted_message,
                "template": template,
                "template_id": make_template_id(template),
                "parameters": list(parameters),
            }
            normalized_log_lines.append(raw_jsonl_line)
            event_catalog_lines.append(_canonical_json_line(event_catalog))
            if epoch_seconds < inject_time:
                service_pre_counts[service] += 1
            else:
                service_post_counts[service] += 1
        except (TypeError, ValueError, OverflowError) as exc:
            log_conversion_failures.append(
                {"source_row_index": original_index, "reason": str(exc)}
            )

    if not normalized_log_lines:
        raise ValueError("No valid log records remain in the selected injection window")

    trace_frame = traces.copy().reset_index(drop=True)
    trace_frame["__rcaeval_original_index"] = range(len(trace_frame))
    selected_traces, invalid_trace_timestamp_count, dropped_traces = _filter_window(
        trace_frame,
        "startTimeMillis",
        inject_time,
        before_seconds,
        after_seconds,
        unit="milliseconds",
    )

    normalized_trace_lines: list[str] = []
    spans_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    trace_conversion_failures: list[dict[str, Any]] = []

    optional_columns = ("methodName", "operationName", "duration", "statusCode")
    for _, row in selected_traces.iterrows():
        original_index = int(row["__rcaeval_original_index"])
        try:
            trace_id = _clean_text(row["traceID"], "traceID", original_index)
            span_id = _clean_text(row["spanID"], "spanID", original_index)
            service = _clean_text(row["serviceName"], "serviceName", original_index)
            parent_span_id = _clean_text(
                row["parentSpanID"], "parentSpanID", original_index, allow_blank=True
            )
            epoch_ms, start_time_iso = _epoch_millis_to_iso(
                row["startTimeMillis"], "startTimeMillis", original_index
            )
            if trace_id is None or span_id is None or service is None:
                raise ValueError(f"row {original_index}: trace/span/service identifier is missing")
            if parent_span_id in {None, "", "0", "None", "nan"}:
                parent_span_id = None

            span = {
                "trace_id": trace_id,
                "span_id": span_id,
                "parent_span_id": parent_span_id,
                "service": service,
                "method": _clean_text(row.get("methodName"), "methodName", original_index, allow_blank=True),
                "operation": _clean_text(row.get("operationName"), "operationName", original_index, allow_blank=True),
                "start_time_iso": start_time_iso,
                "start_time_epoch_millis": epoch_ms,
                "duration_raw": None if _is_missing(row.get("duration")) else str(row.get("duration")),
                "status_code": None if _is_missing(row.get("statusCode")) else str(row.get("statusCode")),
                "source_row_index": original_index,
            }
            key = (trace_id, span_id)
            if key in spans_by_key:
                raise ValueError(f"duplicate trace/span identity {key!r}")
            spans_by_key[key] = span
            normalized_trace_lines.append(_canonical_json_line(span))
        except (TypeError, ValueError, OverflowError) as exc:
            trace_conversion_failures.append(
                {"source_row_index": original_index, "reason": str(exc)}
            )

    dependencies: dict[tuple[str, str], dict[str, Any]] = {}
    unresolved_parent_count = 0
    same_service_parent_count = 0
    for span in spans_by_key.values():
        parent_id = span["parent_span_id"]
        if parent_id is None:
            continue
        parent = spans_by_key.get((span["trace_id"], parent_id))
        if parent is None:
            unresolved_parent_count += 1
            continue
        caller = parent["service"]
        callee = span["service"]
        if caller == callee:
            same_service_parent_count += 1
            continue
        key = (caller, callee)
        edge = dependencies.setdefault(
            key,
            {
                "consumer_service": caller,
                "dependency_service": callee,
                "direction": "caller_depends_on_callee",
                "relationship": "trace_parent_child_call",
                "call_count": 0,
                "example_trace_ids": [],
                "example_parent_span_ids": [],
                "example_child_span_ids": [],
            },
        )
        edge["call_count"] += 1
        if len(edge["example_trace_ids"]) < 5 and span["trace_id"] not in edge["example_trace_ids"]:
            edge["example_trace_ids"].append(span["trace_id"])
            edge["example_parent_span_ids"].append(parent_id)
            edge["example_child_span_ids"].append(span["span_id"])

    dependency_payload = {
        "schema_version": 1,
        "direction_convention": "consumer_service -> dependency_service",
        "source": "RCAEval trace parentSpanID relationships",
        "n_unique_service_dependencies": len(dependencies),
        "n_unresolved_parent_spans": unresolved_parent_count,
        "n_same_service_parent_child_pairs": same_service_parent_count,
        "edges": [dependencies[key] for key in sorted(dependencies)],
    }

    activity_services = sorted(set(service_pre_counts) | set(service_post_counts))
    activity = []
    for service in activity_services:
        activity.append(
            {
                "service": service,
                "logs_before_injection": service_pre_counts[service],
                "logs_after_or_at_injection": service_post_counts[service],
                "interpretation": "descriptive_counts_only_not_root_cause_evidence",
            }
        )

    normalized_logs_path = output / "normalized_logs.jsonl"
    event_catalog_path = output / "event_catalog.jsonl"
    normalized_traces_path = output / "normalized_traces.jsonl"
    dependencies_path = output / "service_dependencies.json"
    activity_path = output / "service_activity_summary.json"
    failures_path = output / "conversion_failures.json"

    _write_jsonl(normalized_logs_path, normalized_log_lines)
    _write_jsonl(event_catalog_path, event_catalog_lines)
    _write_jsonl(normalized_traces_path, normalized_trace_lines)
    dependencies_path.write_text(
        json.dumps(dependency_payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    activity_path.write_text(
        json.dumps(
            {
                "incident_id": incident_id,
                "inject_time_epoch_seconds": inject_time,
                "window_start_epoch_seconds": window_start,
                "window_end_epoch_seconds": window_end,
                "counts": activity,
                "scope_note": "Activity counts are descriptive triage context, not causal labels.",
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )
    failures_path.write_text(
        json.dumps(
            {
                "log_conversion_failures": log_conversion_failures,
                "trace_conversion_failures": trace_conversion_failures,
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    artifacts = [
        normalized_logs_path,
        event_catalog_path,
        normalized_traces_path,
        dependencies_path,
        activity_path,
        failures_path,
    ]
    manifest = {
        "adapter_version": "rcaeval-adapter-v3",
        "incident_id": incident_id,
        "dataset": "RCAEval",
        "suite": "RE2-OB",
        "telemetry_inputs": ["logs.parquet", "traces.parquet", "inject_time.txt"],
        "ground_truth_loaded": False,
        "root_cause_label_exposed_to_pipeline": False,
        "pipeline_input_path": normalized_logs_path.name,
        "pipeline_source_name": pipeline_source_name,
        "pipeline_parser": "jsonl",
        "timestamp_policy": "logs.timestamp is Unix seconds; traces.startTimeMillis is Unix milliseconds; both normalized to UTC ISO-8601",
        "window": {
            "before_seconds": before_seconds,
            "after_seconds": after_seconds,
            "start_epoch_seconds": window_start,
            "end_epoch_seconds": window_end,
            "inclusive": True,
        },
        "counts": {
            "source_logs": int(len(logs)),
            "logs_in_window": int(len(selected_logs)),
            "normalized_logs": len(normalized_log_lines),
            "invalid_log_timestamps": invalid_log_timestamp_count,
            "dropped_logs_outside_window_or_invalid_timestamp": dropped_logs,
            "log_conversion_failures": len(log_conversion_failures),
            "source_traces": int(len(traces)),
            "traces_in_window": int(len(selected_traces)),
            "normalized_traces": len(normalized_trace_lines),
            "invalid_trace_timestamps": invalid_trace_timestamp_count,
            "dropped_traces_outside_window_or_invalid_timestamp": dropped_traces,
            "trace_conversion_failures": len(trace_conversion_failures),
            "sensitive_values_redacted_from_log_messages": dict(sorted(privacy_redaction_counts.items())),
            "privacy_policy": "field-aware redaction for payment-card, CVV/CVC, expiry, email, credential and UUID values before template extraction and event-ID generation",
            "unique_service_dependencies": len(dependencies),
            "unresolved_parent_spans": unresolved_parent_count,
        },
        "artifacts": {
            path.name: {"sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in artifacts
        },
        "limitations": [
            "No root-cause labels were read by this adapter.",
            "Parent-child spans establish caller/callee structure, not root cause by themselves.",
            "Trace duration is retained as a raw source value; its unit is not inferred here.",
            "Logs without a source severity field are not assigned a fabricated severity.",
            "Event IDs depend on this adapter version, incident ID, window and normalized JSONL bytes.",
        ],
    }
    manifest_path = output / "adapter_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    return RCAEvalPreparation(
        incident_id=incident_id,
        output_dir=str(output),
        pipeline_input_path=str(normalized_logs_path),
        pipeline_source_name=pipeline_source_name,
        normalized_log_count=len(normalized_log_lines),
        normalized_trace_count=len(normalized_trace_lines),
        service_dependency_count=len(dependencies),
        dropped_log_count=dropped_logs,
        dropped_trace_count=dropped_traces,
        unresolved_parent_count=unresolved_parent_count,
        inject_time_epoch_seconds=inject_time,
        window_start_epoch_seconds=window_start,
        window_end_epoch_seconds=window_end,
        manifest_path=str(manifest_path),
    )


def prepare_rcaeval_case(
    case_dir: str | Path,
    output_dir: str | Path,
    *,
    incident_id: str = "incident_001",
    before_seconds: int = 600,
    after_seconds: int = 600,
) -> RCAEvalPreparation:
    """Read RCAEval Parquet case files and prepare project-compatible artifacts."""
    source = Path(case_dir)
    for name in ("logs.parquet", "traces.parquet", "inject_time.txt"):
        if not (source / name).is_file():
            raise FileNotFoundError(f"Missing RCAEval input: {source / name}")
    try:
        inject_time_text = (source / "inject_time.txt").read_text(encoding="utf-8").strip()
        inject_time = int(inject_time_text)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError("inject_time.txt must contain an integer Unix timestamp") from exc
    logs = pd.read_parquet(source / "logs.parquet")
    traces = pd.read_parquet(source / "traces.parquet")
    return prepare_rcaeval_frames(
        logs,
        traces,
        inject_time,
        output_dir,
        incident_id=incident_id,
        before_seconds=before_seconds,
        after_seconds=after_seconds,
    )
