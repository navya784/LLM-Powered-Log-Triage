"""Blind preflight integration of prepared RCAEval telemetry with Member 1 ingestion.

This module deliberately does not read any ground-truth annotation file. It:
1. verifies the adapter's manifest and artifact hashes;
2. re-ingests normalized JSONL with Member 1's parser and exact source namespace;
3. checks event IDs against the adapter's event catalog;
4. creates human-review artifacts and an incomplete IncidentPlan template.

The plan template is intentionally not runnable until a researcher selects candidate
EVENT IDs and adds explicit evidence annotations after reviewing the telemetry.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from src.log_intelligence import IngestConfig, ingest_file


class RCAEvalPreflightError(RuntimeError):
    """Raised when prepared RCAEval telemetry cannot be safely integrated."""


def _read_json(path: Path, description: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RCAEvalPreflightError(f"cannot read {description} {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RCAEvalPreflightError(f"{description} must contain a JSON object: {path}")
    return value


def _read_jsonl(path: Path, description: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    raise RCAEvalPreflightError(
                        f"blank {description} record at {path}:{line_number}"
                    )
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise RCAEvalPreflightError(
                        f"invalid {description} JSON at {path}:{line_number}"
                    ) from exc
                if not isinstance(value, dict):
                    raise RCAEvalPreflightError(
                        f"{description} record must be an object at {path}:{line_number}"
                    )
                records.append(value)
    except OSError as exc:
        raise RCAEvalPreflightError(f"cannot read {description} {path}: {exc}") from exc
    return records


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_adapter_manifest(prepared_dir: Path) -> dict[str, Any]:
    manifest_path = prepared_dir / "adapter_manifest.json"
    manifest = _read_json(manifest_path, "adapter manifest")

    if manifest.get("ground_truth_loaded") is not False:
        raise RCAEvalPreflightError(
            "adapter manifest must explicitly confirm ground_truth_loaded=false"
        )
    if manifest.get("root_cause_label_exposed_to_pipeline") is not False:
        raise RCAEvalPreflightError(
            "adapter manifest must confirm root-cause labels were not exposed"
        )
    if manifest.get("pipeline_parser") != "jsonl":
        raise RCAEvalPreflightError("prepared logs must declare the jsonl parser")
    source_name = manifest.get("pipeline_source_name")
    if not isinstance(source_name, str) or not source_name.strip():
        raise RCAEvalPreflightError("adapter manifest has no valid pipeline_source_name")

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise RCAEvalPreflightError("adapter manifest must contain an artifact hash map")

    root = prepared_dir.resolve()
    for relative, expected in artifacts.items():
        if not isinstance(relative, str) or not relative:
            raise RCAEvalPreflightError("adapter manifest contains an invalid artifact path")
        pure = PurePosixPath(relative)
        windows = PureWindowsPath(relative)
        if (
            pure.is_absolute()
            or windows.is_absolute()
            or windows.drive
            or pure.name != relative
            or ".." in pure.parts
            or "/" in relative
            or "\\" in relative
        ):
            raise RCAEvalPreflightError(f"unsafe adapter artifact path: {relative!r}")
        artifact = (prepared_dir / relative).resolve()
        try:
            artifact.relative_to(root)
        except ValueError as exc:
            raise RCAEvalPreflightError(f"artifact escapes prepared directory: {relative!r}") from exc
        if not artifact.is_file():
            raise RCAEvalPreflightError(f"adapter artifact is missing: {relative}")
        if not isinstance(expected, dict) or expected.get("sha256") != _sha256(artifact):
            raise RCAEvalPreflightError(f"adapter artifact hash mismatch: {relative}")
        if expected.get("bytes") != artifact.stat().st_size:
            raise RCAEvalPreflightError(f"adapter artifact byte-count mismatch: {relative}")
    return manifest


def _aware_datetime(value: str, event_id: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise RCAEvalPreflightError(f"event {event_id!r} has an invalid timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise RCAEvalPreflightError(f"event {event_id!r} timestamp has no UTC offset")
    return parsed


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(
                json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                + "\n"
            )


def prepare_rcaeval_pipeline_review(
    prepared_dir: str | Path,
    output_dir: str | Path,
    *,
    max_examples_per_service: int = 12,
    max_templates_per_service: int = 10,
) -> dict[str, Any]:
    """Re-ingest normalized RCAEval logs and write a blinded manual-review bundle.

    The function uses only prepared telemetry artifacts. It never opens a sibling
    ``ground_truth`` directory or reads root-cause service/fault labels.
    """
    if isinstance(max_examples_per_service, bool) or not isinstance(max_examples_per_service, int) or max_examples_per_service < 1:
        raise ValueError("max_examples_per_service must be a positive integer")
    if isinstance(max_templates_per_service, bool) or not isinstance(max_templates_per_service, int) or max_templates_per_service < 1:
        raise ValueError("max_templates_per_service must be a positive integer")

    prepared = Path(prepared_dir).resolve()
    output = Path(output_dir).resolve()
    if not prepared.is_dir():
        raise FileNotFoundError(f"prepared RCAEval directory does not exist: {prepared}")
    if output == prepared or prepared in output.parents:
        raise ValueError("review output must not be inside the prepared telemetry directory")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"review output directory must be new or empty: {output}")

    adapter_manifest = _verify_adapter_manifest(prepared)
    pipeline_input_name = adapter_manifest.get("pipeline_input_path")
    if pipeline_input_name != "normalized_logs.jsonl":
        raise RCAEvalPreflightError(
            "pipeline_input_path must be the adapter's normalized_logs.jsonl artifact"
        )
    normalized_path = prepared / pipeline_input_name
    catalog_path = prepared / "event_catalog.jsonl"
    dependencies_path = prepared / "service_dependencies.json"
    activity_path = prepared / "service_activity_summary.json"
    declared_artifacts = adapter_manifest.get("artifacts", {})
    required_names = {
        normalized_path.name,
        catalog_path.name,
        dependencies_path.name,
        activity_path.name,
    }
    undeclared = required_names - set(declared_artifacts)
    if undeclared:
        raise RCAEvalPreflightError(
            f"required prepared files are not hash-declared: {sorted(undeclared)}"
        )
    for required in (normalized_path, catalog_path, dependencies_path, activity_path):
        if not required.is_file():
            raise FileNotFoundError(f"required prepared artifact missing: {required}")

    catalog = _read_jsonl(catalog_path, "event catalog")
    dependencies = _read_json(dependencies_path, "service dependency artifact")
    activity = _read_json(activity_path, "service activity summary")
    if dependencies.get("direction_convention") != "consumer_service -> dependency_service":
        raise RCAEvalPreflightError("unexpected service dependency direction convention")
    edges = dependencies.get("edges")
    if not isinstance(edges, list):
        raise RCAEvalPreflightError("service dependency artifact must contain an edges list")

    source_name = str(adapter_manifest["pipeline_source_name"])
    ingest = ingest_file(
        normalized_path,
        IngestConfig(parser="jsonl", attach_continuations=False),
        source_name=source_name,
    )
    if not ingest.accounting_ok():
        raise RCAEvalPreflightError("Member 1 ingestion line accounting failed")
    if not ingest.events:
        raise RCAEvalPreflightError("Member 1 ingestion produced no events")

    parsed_ids = [event.event_id for event in ingest.events]
    catalog_ids = [item.get("event_id") for item in catalog]
    if parsed_ids != catalog_ids:
        first_difference = next(
            (i for i, pair in enumerate(zip(parsed_ids, catalog_ids)) if pair[0] != pair[1]),
            min(len(parsed_ids), len(catalog_ids)),
        )
        raise RCAEvalPreflightError(
            "Member 1 event IDs do not match adapter event catalog; "
            f"first difference at zero-based index {first_difference} "
            f"(ingested={len(parsed_ids)}, catalog={len(catalog_ids)})"
        )

    inject_epoch = adapter_manifest.get("window", {}).get("start_epoch_seconds")
    before_seconds = adapter_manifest.get("window", {}).get("before_seconds")
    if isinstance(inject_epoch, bool) or not isinstance(inject_epoch, (int, float)):
        raise RCAEvalPreflightError("adapter manifest has invalid window start epoch")
    if isinstance(before_seconds, bool) or not isinstance(before_seconds, (int, float)):
        raise RCAEvalPreflightError("adapter manifest has invalid before_seconds")
    injection_time = float(inject_epoch) + float(before_seconds)

    service_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    review_records: list[dict[str, Any]] = []
    for event in ingest.events:
        timestamp = _aware_datetime(event.timestamp_iso or "", event.event_id)
        epoch = timestamp.timestamp()
        relative = round(epoch - injection_time, 6)
        service = event.service or "unknown_service"
        record = {
            "event_id": event.event_id,
            "timestamp_iso": event.timestamp_iso,
            "seconds_from_injection": relative,
            "service": service,
            "severity": event.severity,
            "message": event.message,
            "template": event.template,
            "template_id": event.template_id,
            "source_line_number": event.line_number,
        }
        review_records.append(record)
        service_records[service].append(record)

    # A review sample is based only on temporal proximity, not on ground-truth labels.
    review_sample: list[dict[str, Any]] = []
    service_summary: list[dict[str, Any]] = []
    for service in sorted(service_records):
        records = service_records[service]
        template_counts = Counter(record["template"] or "<NO_TEMPLATE>" for record in records)
        examples_by_template: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            examples_by_template[record["template"] or "<NO_TEMPLATE>"].append(record)
        top_templates = []
        for template, count in sorted(template_counts.items(), key=lambda item: (-item[1], item[0]))[:max_templates_per_service]:
            examples = sorted(
                examples_by_template[template],
                key=lambda item: (abs(item["seconds_from_injection"]), item["event_id"]),
            )[:3]
            top_templates.append(
                {
                    "template": template,
                    "count": count,
                    "example_event_ids": [item["event_id"] for item in examples],
                    "example_messages": [item["message"] for item in examples],
                }
            )
        proximity_examples = sorted(
            records,
            key=lambda item: (abs(item["seconds_from_injection"]), item["event_id"]),
        )[:max_examples_per_service]
        review_sample.extend(proximity_examples)
        service_summary.append(
            {
                "service": service,
                "n_events": len(records),
                "top_templates": top_templates,
                "events_nearest_to_injection": [
                    {
                        "event_id": item["event_id"],
                        "timestamp_iso": item["timestamp_iso"],
                        "seconds_from_injection": item["seconds_from_injection"],
                        "message": item["message"],
                        "template": item["template"],
                    }
                    for item in proximity_examples
                ],
                "interpretation": "manual_review_index_only_not_root_cause_prediction",
            }
        )

    output.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output / "canonical_events.jsonl", [event.to_record() for event in ingest.events])
    _write_jsonl(output / "event_review.jsonl", review_records)
    _write_jsonl(output / "event_review_sample.jsonl", review_sample)
    _write_json(output / "service_review.json", {
        "incident_id": adapter_manifest.get("incident_id"),
        "n_events": len(ingest.events),
        "n_services": len(service_summary),
        "services": service_summary,
        "service_activity_summary": activity.get("counts", []),
        "activity_scope_note": "Pre/post counts are descriptive triage context, not causal labels.",
        "sample_policy": f"Up to {max_examples_per_service} events per service nearest to injection timestamp; not a causal ranking.",
    })
    _write_json(output / "trace_dependency_review.json", {
        "direction_convention": dependencies["direction_convention"],
        "source": dependencies.get("source"),
        "n_edges": len(edges),
        "n_unresolved_parent_spans": dependencies.get("n_unresolved_parent_spans"),
        "edges": edges,
        "scope_note": "Trace parent-child relationships describe caller/callee structure; they do not prove root cause or event-level polarity.",
    })

    plan_template = {
        "incident_id": adapter_manifest.get("incident_id"),
        "source_name": source_name,
        "candidate_event_ids": [],
        "max_gap_seconds": 300.0,
        "max_propagation_hops": 5,
        "dependency_edges": [
            [edge["consumer_service"], edge["dependency_service"]]
            for edge in edges
            if isinstance(edge, dict)
            and isinstance(edge.get("consumer_service"), str)
            and isinstance(edge.get("dependency_service"), str)
        ],
        "temporal_annotations": [],
        "dependency_annotations": [],
        "manual_evidence_links": [],
        "severity_scores": {},
    }
    _write_json(output / "incident_plan.template.json", plan_template)
    _write_jsonl(
        output / "parse_failures.jsonl",
        [failure.model_dump(mode="json") for failure in ingest.failures],
    )
    _write_json(output / "ingestion_report.json", {
        "parser": ingest.parser,
        "source_name": ingest.source_name,
        "total_lines": ingest.total_lines,
        "events": len(ingest.events),
        "parse_failures": len(ingest.failures),
        "blank_lines": ingest.blank_lines,
        "continuation_lines": ingest.continuation_lines,
        "accounting_ok": ingest.accounting_ok(),
        "event_ids_match_adapter_catalog": True,
        "ground_truth_read": False,
    })

    output_files = sorted(path for path in output.iterdir() if path.is_file())
    manifest = {
        "preflight_version": "rcaeval-member1-ingestion-review-v1",
        "incident_id": adapter_manifest.get("incident_id"),
        "pipeline_source_name": source_name,
        "adapter_manifest_sha256": _sha256(prepared / "adapter_manifest.json"),
        "normalized_logs_sha256": _sha256(normalized_path),
        "event_catalog_sha256": _sha256(catalog_path),
        "n_events": len(ingest.events),
        "n_services": len(service_summary),
        "n_parse_failures": len(ingest.failures),
        "event_ids_match_adapter_catalog": True,
        "ground_truth_read": False,
        "artifacts": {
            path.name: {"sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in output_files
        },
        "limitations": [
            "No ground-truth annotation file was opened or used.",
            "The event review sample is selected by proximity to injection time, not by root-cause relevance.",
            "Candidate event selection and evidence polarity remain manual researcher decisions.",
            "This preflight runs Member 1 ingestion only; it does not run LLM inference or claim RCA accuracy.",
        ],
    }
    _write_json(output / "preflight_manifest.json", manifest)
    return {
        "incident_id": manifest["incident_id"],
        "n_events": len(ingest.events),
        "n_services": len(service_summary),
        "n_parse_failures": len(ingest.failures),
        "n_dependency_edges": len(edges),
        "event_ids_match_adapter_catalog": True,
        "ground_truth_read": False,
        "output_dir": str(output),
    }
