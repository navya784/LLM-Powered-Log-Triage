from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.datasets.rcaeval_adapter import prepare_rcaeval_frames
from src.datasets.rcaeval_pipeline import RCAEvalPreflightError, prepare_rcaeval_pipeline_review


def _prepare(tmp_path: Path) -> Path:
    logs = pd.DataFrame([
        {"timestamp": 1708475350, "container_name": "frontendservice", "message": "request started userId=8a217b1d-507e-4916-83b0-4e8c4c55c098"},
        {"timestamp": 1708475361, "container_name": "checkoutservice", "message": "checkout calculation failed"},
        {"timestamp": 1708475390, "container_name": "currencyservice", "message": "currency conversion complete"},
    ])
    traces = pd.DataFrame([
        {"traceID": "trace-1", "spanID": "parent-1", "parentSpanID": None, "serviceName": "frontendservice", "startTimeMillis": 1708475350000, "methodName": "Checkout", "operationName": "frontend.checkout", "duration": 2500, "statusCode": 0},
        {"traceID": "trace-1", "spanID": "child-1", "parentSpanID": "parent-1", "serviceName": "checkoutservice", "startTimeMillis": 1708475351000, "methodName": "PlaceOrder", "operationName": "checkout.placeOrder", "duration": 1200, "statusCode": 0},
    ])
    out = tmp_path / "prepared"
    prepare_rcaeval_frames(logs, traces, 1708475361, out, before_seconds=600, after_seconds=600)
    return out


def test_preflight_reingests_and_preserves_adapter_event_ids(tmp_path: Path) -> None:
    prepared = _prepare(tmp_path)
    result = prepare_rcaeval_pipeline_review(prepared, tmp_path / "review")
    assert result["n_events"] == 3
    assert result["n_services"] == 3
    assert result["n_parse_failures"] == 0
    assert result["event_ids_match_adapter_catalog"] is True
    assert result["ground_truth_read"] is False
    report = json.loads((tmp_path / "review" / "ingestion_report.json").read_text())
    assert report["parser"] == "jsonl"
    assert report["accounting_ok"] is True


def test_review_plan_uses_exact_source_namespace_and_trace_dependency_direction(tmp_path: Path) -> None:
    prepared = _prepare(tmp_path)
    prepare_rcaeval_pipeline_review(prepared, tmp_path / "review")
    plan = json.loads((tmp_path / "review" / "incident_plan.template.json").read_text())
    adapter = json.loads((prepared / "adapter_manifest.json").read_text())
    assert plan["source_name"] == adapter["pipeline_source_name"]
    assert plan["dependency_edges"] == [["frontendservice", "checkoutservice"]]
    assert plan["candidate_event_ids"] == []
    assert plan["dependency_annotations"] == []


def test_review_outputs_do_not_include_ground_truth_fields(tmp_path: Path) -> None:
    prepared = _prepare(tmp_path)
    output = tmp_path / "review"
    prepare_rcaeval_pipeline_review(prepared, output)
    for path in output.iterdir():
        if path.suffix not in {".json", ".jsonl"}:
            continue
        text = path.read_text(encoding="utf-8")
        assert '"root_cause_service"' not in text
        assert '"ground_truth_source"' not in text


def test_preflight_rejects_tampered_adapter_artifact(tmp_path: Path) -> None:
    prepared = _prepare(tmp_path)
    with (prepared / "normalized_logs.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("{}\n")
    with pytest.raises(RCAEvalPreflightError, match="hash mismatch"):
        prepare_rcaeval_pipeline_review(prepared, tmp_path / "review")


def test_preflight_rejects_catalog_event_id_mismatch(tmp_path: Path) -> None:
    prepared = _prepare(tmp_path)
    catalog_path = prepared / "event_catalog.jsonl"
    rows = [json.loads(line) for line in catalog_path.read_text().splitlines()]
    rows[0]["event_id"] = "evt_0000000000000000"
    catalog_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    # Update its manifest digest to isolate the event-ID parity check.
    manifest_path = prepared / "adapter_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    import hashlib
    data = catalog_path.read_bytes()
    manifest["artifacts"]["event_catalog.jsonl"]["sha256"] = hashlib.sha256(data).hexdigest()
    manifest["artifacts"]["event_catalog.jsonl"]["bytes"] = len(data)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    # Adapter manifest itself is intentionally not self-hashed.
    with pytest.raises(RCAEvalPreflightError, match="event IDs do not match"):
        prepare_rcaeval_pipeline_review(prepared, tmp_path / "review")


def test_preflight_rejects_nonempty_output_directory(tmp_path: Path) -> None:
    prepared = _prepare(tmp_path)
    output = tmp_path / "review"
    output.mkdir()
    marker = output / "do-not-overwrite.txt"
    marker.write_text("keep")
    with pytest.raises(FileExistsError, match="new or empty"):
        prepare_rcaeval_pipeline_review(prepared, output)
    assert marker.read_text() == "keep"


def test_preflight_rejects_ground_truth_exposed_adapter_manifest(tmp_path: Path) -> None:
    prepared = _prepare(tmp_path)
    manifest_path = prepared / "adapter_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["ground_truth_loaded"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2))
    with pytest.raises(RCAEvalPreflightError, match="ground_truth_loaded=false"):
        prepare_rcaeval_pipeline_review(prepared, tmp_path / "review")
