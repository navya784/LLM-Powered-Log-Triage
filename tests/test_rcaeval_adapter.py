from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.datasets.rcaeval_adapter import prepare_rcaeval_frames
from src.log_intelligence import IngestConfig, ingest_file


def _logs() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "timestamp": 1708475350,
                "container_name": "frontendservice",
                "message": "request started userId=8a217b1d-507e-4916-83b0-4e8c4c55c098",
            },
            {
                "timestamp": 1708475361,
                "container_name": "checkoutservice",
                "message": "checkout calculation failed",
            },
            {
                "timestamp": 1708475390,
                "container_name": "currencyservice",
                "message": "currency conversion complete",
            },
            {
                "timestamp": 1708474000,
                "container_name": "oldservice",
                "message": "outside selected window",
            },
        ]
    )


def _traces() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "traceID": "trace-1",
                "spanID": "parent-1",
                "parentSpanID": None,
                "serviceName": "frontendservice",
                "startTimeMillis": 1708475350000,
                "methodName": "Checkout",
                "operationName": "frontend.checkout",
                "duration": 2500,
                "statusCode": 0,
            },
            {
                "traceID": "trace-1",
                "spanID": "child-1",
                "parentSpanID": "parent-1",
                "serviceName": "checkoutservice",
                "startTimeMillis": 1708475351000,
                "methodName": "PlaceOrder",
                "operationName": "checkout.placeOrder",
                "duration": 1200,
                "statusCode": 0,
            },
            {
                "traceID": "trace-2",
                "spanID": "child-2",
                "parentSpanID": "missing-parent",
                "serviceName": "currencyservice",
                "startTimeMillis": 1708475400000,
                "methodName": "Convert",
                "operationName": "currency.convert",
                "duration": 600,
                "statusCode": 0,
            },
            {
                "traceID": "trace-3",
                "spanID": "outside-1",
                "parentSpanID": None,
                "serviceName": "outside-service",
                "startTimeMillis": 1708474000000,
                "methodName": "Outside",
                "operationName": "outside",
                "duration": 100,
                "statusCode": 0,
            },
        ]
    )


def _prepare(tmp_path: Path):
    out = tmp_path / "prepared"
    result = prepare_rcaeval_frames(
        _logs(),
        _traces(),
        1708475361,
        out,
        incident_id="incident_001",
        before_seconds=600,
        after_seconds=600,
    )
    return out, result


def test_adapter_writes_normalized_logs_and_stable_event_catalog(tmp_path: Path) -> None:
    out, result = _prepare(tmp_path)
    normalized = out / "normalized_logs.jsonl"
    catalog = out / "event_catalog.jsonl"

    lines = normalized.read_text(encoding="utf-8").splitlines()
    catalog_records = [json.loads(line) for line in catalog.read_text(encoding="utf-8").splitlines()]

    assert result.normalized_log_count == 3
    assert len(lines) == len(catalog_records) == 3
    assert catalog_records[0]["service"] == "frontendservice"
    assert "<UUID>" in catalog_records[0]["message"]
    assert "8a217b1d" not in catalog_records[0]["message"]
    assert all(item["event_id"].startswith("evt_") for item in catalog_records)

    # Trace epoch value must remain in milliseconds because the field name
    # explicitly declares that unit. The ISO timestamp is derived separately.
    trace_records = [
        json.loads(line)
        for line in (out / "normalized_traces.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert trace_records[0]["start_time_epoch_millis"] == 1708475350000
    assert trace_records[0]["start_time_iso"] == "2024-02-21T00:29:10+00:00"


def test_pipeline_reingestion_reproduces_event_ids_exactly(tmp_path: Path) -> None:
    out, result = _prepare(tmp_path)
    ingest = ingest_file(
        out / "normalized_logs.jsonl",
        IngestConfig(parser="jsonl"),
        source_name=result.pipeline_source_name,
    )
    catalog = [
        json.loads(line)
        for line in (out / "event_catalog.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert len(ingest.events) == len(catalog)
    assert [event.event_id for event in ingest.events] == [item["event_id"] for item in catalog]
    assert all(event.timestamp_iso.endswith("+00:00") for event in ingest.events)


def test_adapter_builds_caller_to_callee_service_dependencies(tmp_path: Path) -> None:
    out, result = _prepare(tmp_path)
    payload = json.loads((out / "service_dependencies.json").read_text(encoding="utf-8"))

    assert result.service_dependency_count == 1
    assert payload["direction_convention"] == "consumer_service -> dependency_service"
    edge = payload["edges"][0]
    assert edge["consumer_service"] == "frontendservice"
    assert edge["dependency_service"] == "checkoutservice"
    assert edge["call_count"] == 1


def test_adapter_records_unresolved_parent_spans_without_inventing_edges(tmp_path: Path) -> None:
    out, result = _prepare(tmp_path)
    payload = json.loads((out / "service_dependencies.json").read_text(encoding="utf-8"))

    assert result.unresolved_parent_count == 1
    assert payload["n_unresolved_parent_spans"] == 1
    assert len(payload["edges"]) == 1


def test_adapter_uses_injection_window_and_reports_dropped_rows(tmp_path: Path) -> None:
    out, result = _prepare(tmp_path)
    manifest = json.loads((out / "adapter_manifest.json").read_text(encoding="utf-8"))

    assert result.dropped_log_count == 1
    assert result.dropped_trace_count == 1
    assert manifest["window"]["start_epoch_seconds"] == 1708474761
    assert manifest["window"]["end_epoch_seconds"] == 1708475961
    assert manifest["ground_truth_loaded"] is False
    assert manifest["root_cause_label_exposed_to_pipeline"] is False


def test_adapter_fails_when_required_columns_are_missing(tmp_path: Path) -> None:
    logs = _logs().drop(columns=["message"])
    with pytest.raises(ValueError, match="logs.parquet is missing required columns"):
        prepare_rcaeval_frames(logs, _traces(), 1708475361, tmp_path / "out")


def test_adapter_rejects_nonempty_output_directory(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "stale.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="new or empty"):
        prepare_rcaeval_frames(_logs(), _traces(), 1708475361, out)


def test_adapter_validates_nonnegative_window_values(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="before_seconds"):
        prepare_rcaeval_frames(
            _logs(), _traces(), 1708475361, tmp_path / "out", before_seconds=-1
        )


def test_manifest_records_artifact_hashes(tmp_path: Path) -> None:
    out, _ = _prepare(tmp_path)
    manifest = json.loads((out / "adapter_manifest.json").read_text(encoding="utf-8"))

    for filename, metadata in manifest["artifacts"].items():
        artifact = out / filename
        assert artifact.is_file()
        assert len(metadata["sha256"]) == 64
        assert metadata["bytes"] == artifact.stat().st_size
