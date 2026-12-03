"""Build a ground-truth-blind, human-review bundle for one RCAEval incident.

This tool creates a shortlist of telemetry signals and a plan scaffold. It does
not select root-cause events, assign evidence polarity, or open ground-truth data.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


class CandidateReviewError(RuntimeError):
    pass


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CandidateReviewError(f"cannot read {label} {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise CandidateReviewError(f"{label} must be a JSON object")
    return value


def _read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    raise CandidateReviewError(f"blank {label} row at {path}:{line_no}")
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise CandidateReviewError(f"invalid {label} JSON at {path}:{line_no}") from exc
                if not isinstance(row, dict):
                    raise CandidateReviewError(f"{label} row must be an object at {path}:{line_no}")
                rows.append(row)
    except OSError as exc:
        raise CandidateReviewError(f"cannot read {label} {path}: {exc}") from exc
    return rows


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")


def _base_service_name(value: str) -> str:
    lower = value.strip().lower()
    return lower[:-7] if lower.endswith("service") else lower


def _service_alignment(log_services: set[str], trace_services: set[str]) -> dict[str, Any]:
    exact = sorted(log_services & trace_services)
    log_only = sorted(log_services - trace_services)
    trace_only = sorted(trace_services - log_services)
    aliases: list[dict[str, str]] = []
    for log_service in log_only:
        candidates = [name for name in trace_only if _base_service_name(name) == _base_service_name(log_service)]
        if len(candidates) == 1:
            aliases.append({
                "log_service": log_service,
                "trace_service": candidates[0],
                "status": "proposed_unverified",
                "action": "human_confirmation_required; not applied automatically",
            })
    return {
        "log_services": sorted(log_services),
        "trace_services": sorted(trace_services),
        "exact_matches": exact,
        "log_only_services": log_only,
        "trace_only_services": trace_only,
        "proposed_aliases": aliases,
        "mapping_applied": False,
        "scope_note": "Service-name similarity is not proof of identity. No alias is applied until a researcher confirms it.",
    }


def _duration_review(spans: list[dict[str, Any]], limit_per_service: int) -> list[dict[str, Any]]:
    grouped: dict[str, list[tuple[float, dict[str, Any]]]] = defaultdict(list)
    for span in spans:
        value = span.get("duration_raw")
        service = span.get("service")
        if not isinstance(service, str) or not service:
            continue
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(number):
            continue
        grouped[service].append((number, span))

    output: list[dict[str, Any]] = []
    for service, items in sorted(grouped.items()):
        items.sort(key=lambda pair: (pair[0], str(pair[1].get("span_id", ""))), reverse=True)
        denominator = len(items)
        for rank, (number, span) in enumerate(items[:limit_per_service], start=1):
            output.append({
                "service": service,
                "trace_id": span.get("trace_id"),
                "span_id": span.get("span_id"),
                "parent_span_id": span.get("parent_span_id"),
                "operation": span.get("operation"),
                "start_time_iso": span.get("start_time_iso"),
                "duration_raw": span.get("duration_raw"),
                "duration_numeric_source_value": number,
                "duration_unit": "unknown; source unit not inferred",
                "status_code_raw": span.get("status_code"),
                "descending_rank_within_service": rank,
                "service_spans_with_numeric_duration": denominator,
                "interpretation": "long_duration_review_candidate_only_not_causal_evidence",
            })
    return output


def build_rcaeval_candidate_review(
    prepared_dir: str | Path,
    pipeline_review_dir: str | Path,
    analysis_dir: str | Path,
    output_dir: str | Path,
    *,
    trace_spans_per_service: int = 10,
) -> dict[str, Any]:
    if isinstance(trace_spans_per_service, bool) or not isinstance(trace_spans_per_service, int) or not 1 <= trace_spans_per_service <= 100:
        raise ValueError("trace_spans_per_service must be an integer between 1 and 100")

    prepared = Path(prepared_dir).resolve()
    review = Path(pipeline_review_dir).resolve()
    analysis = Path(analysis_dir).resolve()
    output = Path(output_dir).resolve()
    for path, label in ((prepared, "prepared directory"), (review, "pipeline review directory"), (analysis, "analysis directory")):
        if not path.is_dir():
            raise FileNotFoundError(f"{label} does not exist: {path}")
    if output in {prepared, review, analysis} or any(path in output.parents for path in (prepared, review, analysis)):
        raise ValueError("output directory must not be inside an input directory")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"output directory must be new or empty: {output}")

    adapter_manifest_path = prepared / "adapter_manifest.json"
    adapter_manifest = _read_json(adapter_manifest_path, "adapter manifest")
    preflight_manifest = _read_json(review / "preflight_manifest.json", "preflight manifest")
    log_profile = _read_json(analysis / "log_profile.json", "log profile")
    trace_profile = _read_json(analysis / "trace_profile.json", "trace profile")
    dependency_review = _read_json(review / "trace_dependency_review.json", "trace dependency review")

    if adapter_manifest.get("ground_truth_loaded") is not False or adapter_manifest.get("root_cause_label_exposed_to_pipeline") is not False:
        raise CandidateReviewError("adapter must explicitly confirm ground truth was not loaded/exposed")
    if preflight_manifest.get("ground_truth_read") is not False:
        raise CandidateReviewError("preflight must explicitly confirm ground truth was not read")
    if log_profile.get("limitations") is None or "No ground-truth labels are read by this profiler." not in log_profile.get("limitations", []):
        raise CandidateReviewError("log profile does not confirm label-blind profiling")
    if trace_profile.get("limitations") is None or "No ground-truth labels are read by this profiler." not in trace_profile.get("limitations", []):
        raise CandidateReviewError("trace profile does not confirm label-blind profiling")

    source_name = adapter_manifest.get("pipeline_source_name")
    incident_id = adapter_manifest.get("incident_id")
    window = adapter_manifest.get("window")
    if not isinstance(source_name, str) or not source_name or not isinstance(incident_id, str) or not isinstance(window, dict):
        raise CandidateReviewError("adapter manifest is missing source name, incident ID or window metadata")
    inject_epoch = window.get("start_epoch_seconds")
    before_seconds = window.get("before_seconds")
    if isinstance(inject_epoch, bool) or not isinstance(inject_epoch, (int, float)) or isinstance(before_seconds, bool) or not isinstance(before_seconds, (int, float)):
        raise CandidateReviewError("adapter window metadata is invalid")
    inject_epoch = float(inject_epoch) + float(before_seconds)

    event_review_path = review / "event_review.jsonl"
    event_sample_path = review / "event_review_sample.jsonl"
    keyword_path = analysis / "keyword_event_review.jsonl"
    trace_path = prepared / "normalized_traces.jsonl"
    dependencies_path = prepared / "service_dependencies.json"
    for path in (event_review_path, event_sample_path, keyword_path, trace_path, dependencies_path):
        if not path.is_file():
            raise FileNotFoundError(f"required input missing: {path}")

    all_events = _read_jsonl(event_review_path, "event review")
    sample_events = _read_jsonl(event_sample_path, "event review sample")
    keyword_events = _read_jsonl(keyword_path, "keyword event review")
    spans = _read_jsonl(trace_path, "normalized traces")
    dependencies = _read_json(dependencies_path, "service dependencies")
    if dependencies.get("direction_convention") != "consumer_service -> dependency_service":
        raise CandidateReviewError("prepared service dependency direction is not the documented caller-to-callee convention")
    if dependencies.get("edges") != dependency_review.get("edges"):
        raise CandidateReviewError("prepared and reviewed service dependency edges do not match")

    # Merge candidate signals, but do not choose a causal candidate or add polarity.
    merged: dict[str, dict[str, Any]] = {}
    for row in keyword_events:
        event_id = row.get("event_id")
        if not isinstance(event_id, str) or not event_id:
            raise CandidateReviewError("keyword review contains an invalid event ID")
        item = dict(row)
        item["review_signals"] = ["keyword_match"]
        item["review_only"] = True
        item["causal_status"] = "not_assessed"
        merged[event_id] = item
    for row in sample_events:
        event_id = row.get("event_id")
        if not isinstance(event_id, str) or not event_id:
            raise CandidateReviewError("event sample contains an invalid event ID")
        if event_id in merged:
            merged[event_id]["review_signals"].append("nearest_injection_sample")
        else:
            item = dict(row)
            item["review_signals"] = ["nearest_injection_sample"]
            item["review_only"] = True
            item["causal_status"] = "not_assessed"
            merged[event_id] = item

    candidate_rows = sorted(
        merged.values(),
        key=lambda row: (abs(float(row.get("seconds_from_injection", 0.0))), str(row.get("service", "")), str(row.get("event_id", ""))),
    )

    log_services = {str(row.get("service")) for row in all_events if isinstance(row.get("service"), str) and row.get("service")}
    trace_services = {str(row.get("service")) for row in spans if isinstance(row.get("service"), str) and row.get("service")}
    alignment = _service_alignment(log_services, trace_services)

    log_offsets = [float(row["seconds_from_injection"]) for row in all_events if isinstance(row.get("seconds_from_injection"), (int, float)) and not isinstance(row.get("seconds_from_injection"), bool) and math.isfinite(float(row["seconds_from_injection"]))]
    trace_offsets = [
        float(row["start_time_epoch_millis"]) / 1000.0 - inject_epoch
        for row in spans
        if isinstance(row.get("start_time_epoch_millis"), (int, float)) and not isinstance(row.get("start_time_epoch_millis"), bool) and math.isfinite(float(row["start_time_epoch_millis"]))
    ]
    requested_before = float(window.get("before_seconds", 0))
    requested_after = float(window.get("after_seconds", 0))
    coverage = {
        "requested_before_seconds": requested_before,
        "requested_after_seconds": requested_after,
        "logs": {
            "n_events": len(log_offsets),
            "min_seconds_from_injection": min(log_offsets) if log_offsets else None,
            "max_seconds_from_injection": max(log_offsets) if log_offsets else None,
            "observed_post_injection_max_seconds": max((v for v in log_offsets if v >= 0), default=None),
        },
        "traces": {
            "n_spans": len(trace_offsets),
            "min_seconds_from_injection": min(trace_offsets) if trace_offsets else None,
            "max_seconds_from_injection": max(trace_offsets) if trace_offsets else None,
            "observed_post_injection_max_seconds": max((v for v in trace_offsets if v >= 0), default=None),
        },
        "interpretation": "Observed event/span time extent is not proof that telemetry collection was active throughout empty intervals.",
    }

    duration_review = _duration_review(spans, trace_spans_per_service)
    edges = dependency_review.get("edges")
    if not isinstance(edges, list):
        raise CandidateReviewError("trace dependency review must contain an edges list")
    dependency_edges: list[list[str]] = []
    for edge in edges:
        if not isinstance(edge, dict):
            raise CandidateReviewError("dependency edge must be a JSON object")
        caller = edge.get("consumer_service")
        callee = edge.get("dependency_service")
        if isinstance(caller, str) and caller and isinstance(callee, str) and callee:
            dependency_edges.append([caller, callee])

    plan_template = {
        "incident_id": incident_id,
        "source_name": source_name,
        "candidate_event_ids": [],
        "max_gap_seconds": 300.0,
        "max_propagation_hops": 5,
        "dependency_edges": dependency_edges,
        "temporal_annotations": [],
        "dependency_annotations": [],
        "manual_evidence_links": [],
        "severity_scores": {},
        "_template_note": "INCOMPLETE: researcher must select candidate event IDs and explicitly annotate evidence; do not fill using ground-truth labels.",
    }

    output.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output / "candidate_event_review.jsonl", candidate_rows)
    _write_jsonl(output / "long_duration_trace_review.jsonl", duration_review)
    _write_json(output / "service_name_alignment.json", alignment)
    _write_json(output / "observed_time_coverage.json", coverage)
    _write_json(output / "incident_plan.template.json", plan_template)

    inputs = [adapter_manifest_path, review / "preflight_manifest.json", analysis / "log_profile.json", analysis / "trace_profile.json", event_review_path, event_sample_path, keyword_path, trace_path, dependencies_path]
    summary = {
        "incident_id": incident_id,
        "candidate_event_review_rows": len(candidate_rows),
        "keyword_event_rows": len(keyword_events),
        "nearest_injection_sample_rows": len(sample_events),
        "trace_duration_review_rows": len(duration_review),
        "log_services": len(log_services),
        "trace_services": len(trace_services),
        "exact_service_name_matches": len(alignment["exact_matches"]),
        "proposed_unverified_aliases": len(alignment["proposed_aliases"]),
        "ground_truth_read": False,
        "candidate_selection_performed": False,
        "evidence_polarity_assigned": False,
    }
    manifest = {
        "review_version": "rcaeval-blind-candidate-review-v1",
        **summary,
        "input_sha256": {path.name + "@" + str(path.parent.name): _sha256(path) for path in inputs},
        "outputs": {
            path.name: _sha256(path)
            for path in sorted(output.iterdir()) if path.is_file()
        },
        "limitations": [
            "Keyword and nearest-injection records are review leads, not evidence or root-cause predictions.",
            "Trace duration values are kept in raw source units; no unit conversion is assumed.",
            "Service-name aliases are proposed for manual review only and are not applied.",
            "No ground-truth annotation, source case name or root-cause label is read by this utility.",
            "The incident plan is intentionally incomplete until candidate IDs and evidence annotations are independently reviewed.",
        ],
    }
    _write_json(output / "candidate_review_manifest.json", manifest)
    return {**summary, "output_dir": str(output), "observed_log_max_seconds_from_injection": coverage["logs"]["max_seconds_from_injection"], "observed_trace_max_seconds_from_injection": coverage["traces"]["max_seconds_from_injection"]}
