from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.datasets.rcaeval_candidate_review import build_rcaeval_candidate_review


def _json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _fixture(tmp_path: Path):
    prepared = tmp_path / "prepared"
    review = tmp_path / "review"
    analysis = tmp_path / "analysis"
    out = tmp_path / "out"

    _json(prepared / "adapter_manifest.json", {
        "incident_id": "incident_001",
        "pipeline_source_name": "RCAEval:incident_001:normalized_logs.jsonl",
        "ground_truth_loaded": False,
        "root_cause_label_exposed_to_pipeline": False,
        "window": {"start_epoch_seconds": 1000, "before_seconds": 600, "after_seconds": 600},
    })
    _json(review / "preflight_manifest.json", {"ground_truth_read": False})
    fixture_edges = [{"consumer_service": "checkoutservice", "dependency_service": "currencyservice"}]
    _json(review / "trace_dependency_review.json", {
        "direction_convention": "consumer_service -> dependency_service",
        "edges": fixture_edges,
    })
    _jsonl(review / "event_review.jsonl", [
        {"event_id": "evt1", "service": "frontend", "seconds_from_injection": 155.0, "message": "request error"},
        {"event_id": "evt2", "service": "checkoutservice", "seconds_from_injection": 1.0, "message": "place order"},
    ])
    _jsonl(review / "event_review_sample.jsonl", [
        {"event_id": "evt2", "service": "checkoutservice", "seconds_from_injection": 1.0, "message": "place order"}
    ])
    _jsonl(analysis / "keyword_event_review.jsonl", [
        {"event_id": "evt1", "service": "frontend", "seconds_from_injection": 155.0, "message": "request error", "matched_keywords": ["error"]}
    ])
    _json(analysis / "log_profile.json", {"limitations": ["No ground-truth labels are read by this profiler."]})
    _json(analysis / "trace_profile.json", {"limitations": ["No ground-truth labels are read by this profiler."]})
    _json(prepared / "service_dependencies.json", {
        "direction_convention": "consumer_service -> dependency_service",
        "edges": fixture_edges,
    })
    _jsonl(prepared / "normalized_traces.jsonl", [
        {"trace_id": "t1", "span_id": "s1", "service": "frontendservice", "start_time_epoch_millis": 1755000, "duration_raw": "900", "status_code": "0"},
        {"trace_id": "t2", "span_id": "s2", "service": "checkoutservice", "start_time_epoch_millis": 1001000, "duration_raw": "300", "status_code": "0"},
    ])
    return prepared, review, analysis, out


def test_builds_candidate_review_without_assigning_causality_or_ground_truth(tmp_path):
    prepared, review, analysis, out = _fixture(tmp_path)
    result = build_rcaeval_candidate_review(prepared, review, analysis, out)

    assert result["ground_truth_read"] is False
    assert result["candidate_selection_performed"] is False
    assert result["evidence_polarity_assigned"] is False
    candidates = [json.loads(line) for line in (out / "candidate_event_review.jsonl").read_text().splitlines()]
    assert {row["event_id"] for row in candidates} == {"evt1", "evt2"}
    assert all(row["causal_status"] == "not_assessed" for row in candidates)
    plan = json.loads((out / "incident_plan.template.json").read_text())
    assert plan["candidate_event_ids"] == []
    assert plan["dependency_edges"] == [["checkoutservice", "currencyservice"]]


def test_proposes_frontend_alias_but_does_not_apply_it(tmp_path):
    prepared, review, analysis, out = _fixture(tmp_path)
    build_rcaeval_candidate_review(prepared, review, analysis, out)
    alignment = json.loads((out / "service_name_alignment.json").read_text())
    assert alignment["mapping_applied"] is False
    assert alignment["proposed_aliases"] == [{
        "log_service": "frontend",
        "trace_service": "frontendservice",
        "status": "proposed_unverified",
        "action": "human_confirmation_required; not applied automatically",
    }]


def test_reports_actual_observed_time_extent(tmp_path):
    prepared, review, analysis, out = _fixture(tmp_path)
    result = build_rcaeval_candidate_review(prepared, review, analysis, out)
    coverage = json.loads((out / "observed_time_coverage.json").read_text())
    assert coverage["logs"]["max_seconds_from_injection"] == 155.0
    assert coverage["traces"]["max_seconds_from_injection"] == pytest.approx(155.0)
    assert result["observed_log_max_seconds_from_injection"] == 155.0


def test_requires_blind_profiling_and_nonempty_inputs(tmp_path):
    prepared, review, analysis, out = _fixture(tmp_path)
    _json(review / "preflight_manifest.json", {"ground_truth_read": True})
    with pytest.raises(Exception, match="ground truth was not read"):
        build_rcaeval_candidate_review(prepared, review, analysis, out)


def test_rejects_nonempty_output_directory(tmp_path):
    prepared, review, analysis, out = _fixture(tmp_path)
    out.mkdir()
    (out / "stale.txt").write_text("stale")
    with pytest.raises(FileExistsError):
        build_rcaeval_candidate_review(prepared, review, analysis, out)


def test_rejects_invalid_trace_duration_count(tmp_path):
    prepared, review, analysis, out = _fixture(tmp_path)
    with pytest.raises(ValueError, match="between 1 and 100"):
        build_rcaeval_candidate_review(prepared, review, analysis, out, trace_spans_per_service=0)
