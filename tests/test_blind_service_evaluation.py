from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.evaluation.blind_predictions import (
    PredictionSpec,
    run_blind_predictions,
    verify_prediction_bundle,
)
from src.evaluation.service_scoring import ServiceBenchmark, score_frozen_predictions


def _write_prediction_inputs(root: Path) -> Path:
    (root / "incident.log").write_text("2026-10-08 10:00:00 [ERROR] auth: failed\n", encoding="utf-8")
    (root / "plan.json").write_text(
        json.dumps({"incident_id": "i-1", "candidate_event_ids": ["evt_1", "evt_2", "evt_3"]}),
        encoding="utf-8",
    )
    spec = {
        "schema_version": 1,
        "experiment_id": "blind-pilot-1",
        "dataset_name": "fixture",
        "dataset_version": "1",
        "dataset_split": "test",
        "cases": [{"case_id": "case-001", "log_path": "incident.log", "plan_path": "plan.json"}],
    }
    path = root / "prediction_spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def _fake_runner(log_path, plan, out_dir, *, llm_mode, model):
    assert llm_mode == "openai"
    assert model == "fake-model"
    # Ground-truth fields are not part of the plan passed to inference.
    assert "ground_truth_candidate_event_ids" not in plan
    out_dir.mkdir(parents=True)
    (out_dir / "rca_ranking.json").write_text(json.dumps({
        "status": "ranked",
        "ranked_hypotheses": [
            {"candidate_event_id": "evt_2"},
            {"candidate_event_id": "evt_1"},
            {"candidate_event_id": "evt_3"},
        ],
    }), encoding="utf-8")
    (out_dir / "incident_timeline.json").write_text(json.dumps({
        "incident_timeline": [
            {"event_id": "evt_1", "service": "auth"},
            {"event_id": "evt_2", "service": "payments"},
            {"event_id": "evt_3", "service": "payments"},
        ],
    }), encoding="utf-8")
    return {"summary": {"elapsed_ms": 10}, "run_manifest": {"llm": {"model": model}}}


def test_prediction_spec_rejects_ground_truth_fields() -> None:
    with pytest.raises(ValidationError, match="extra"):
        PredictionSpec.model_validate({
            "experiment_id": "x", "dataset_name": "d", "dataset_version": "1", "dataset_split": "test",
            "cases": [{
                "case_id": "c1", "log_path": "log", "plan_path": "plan",
                "ground_truth_candidate_event_ids": ["evt_1"],
            }],
        })


def test_blind_prediction_freezes_event_and_service_rankings(tmp_path: Path) -> None:
    spec_path = _write_prediction_inputs(tmp_path)
    result = run_blind_predictions(
        spec_path,
        tmp_path / "predictions",
        model="fake-model",
        pipeline_runner=_fake_runner,
    )
    record = result["case_results"][0]
    assert record["ranked_event_ids"] == ["evt_2", "evt_1", "evt_3"]
    assert record["ranked_service_names"] == ["payments", "auth"]
    assert record["candidate_service_names"] == ["auth", "payments"]
    assert result["manifest"]["ground_truth_accessed"] is False
    serialized = (tmp_path / "predictions" / "predictions.json").read_text(encoding="utf-8")
    assert "ground_truth_candidate_event_ids" not in serialized
    assert "faulty_services" not in serialized
    frozen, _, _ = verify_prediction_bundle(tmp_path / "predictions" / "predictions.json")
    assert frozen["prediction_mode"] == "ground_truth_blind"


def test_service_metrics_coverage_and_optional_event_metrics(tmp_path: Path) -> None:
    spec_path = _write_prediction_inputs(tmp_path)
    run_blind_predictions(spec_path, tmp_path / "predictions", model="fake-model", pipeline_runner=_fake_runner)
    benchmark = {
        "schema_version": 1,
        "benchmark_name": "fixture-services",
        "benchmark_version": "1",
        "benchmark_split": "test",
        "cases": [{
            "case_id": "case-001",
            "faulty_services": ["auth"],
            "ground_truth_source": "independent service annotation",
            "ground_truth_candidate_event_ids": ["evt_1"],
            "event_ground_truth_source": "independent event annotation",
        }],
    }
    benchmark_path = tmp_path / "benchmark.json"
    benchmark_path.write_text(json.dumps(benchmark), encoding="utf-8")
    result = score_frozen_predictions(
        tmp_path / "predictions" / "predictions.json",
        benchmark_path,
        tmp_path / "scoring",
    )
    summary = result["summary"]
    assert summary["service_ranking_metrics"]["top_1_accuracy"] == 0.0
    assert summary["service_ranking_metrics"]["top_3_accuracy"] == 1.0
    assert summary["service_ranking_metrics"]["mean_reciprocal_rank"] == pytest.approx(0.5)
    assert summary["faulty_service_candidate_coverage"]["rate"] == 1.0
    assert summary["event_ranking_metrics"]["n_event_annotated_cases"] == 1
    assert summary["event_ranking_metrics"]["mean_reciprocal_rank"] == pytest.approx(0.5)


def test_event_metrics_are_omitted_without_independent_event_labels(tmp_path: Path) -> None:
    spec_path = _write_prediction_inputs(tmp_path)
    run_blind_predictions(spec_path, tmp_path / "predictions", model="fake-model", pipeline_runner=_fake_runner)
    benchmark_path = tmp_path / "benchmark.json"
    benchmark_path.write_text(json.dumps({
        "benchmark_name": "fixture-services", "benchmark_version": "1", "benchmark_split": "test",
        "cases": [{"case_id": "case-001", "faulty_services": ["auth"], "ground_truth_source": "service annotation"}],
    }), encoding="utf-8")
    result = score_frozen_predictions(
        tmp_path / "predictions" / "predictions.json", benchmark_path, tmp_path / "scoring"
    )
    assert result["summary"]["event_ranking_metrics"] is None


def test_prediction_bundle_detects_tampering(tmp_path: Path) -> None:
    spec_path = _write_prediction_inputs(tmp_path)
    run_blind_predictions(spec_path, tmp_path / "predictions", model="fake-model", pipeline_runner=_fake_runner)
    frozen_path = tmp_path / "predictions" / "predictions.json"
    frozen_path.write_text(frozen_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_prediction_bundle(frozen_path)


def test_benchmark_requires_event_source_when_event_labels_exist() -> None:
    with pytest.raises(ValidationError, match="event labels"):
        ServiceBenchmark.model_validate({
            "benchmark_name": "b", "benchmark_version": "1", "benchmark_split": "test",
            "cases": [{
                "case_id": "c1", "faulty_services": ["auth"], "ground_truth_source": "annotation",
                "ground_truth_candidate_event_ids": ["evt_1"],
            }],
        })


def test_live_execution_requires_explicit_opt_in(tmp_path: Path, monkeypatch) -> None:
    spec_path = _write_prediction_inputs(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-used")
    with pytest.raises(ValueError, match="allow_live_api=True"):
        run_blind_predictions(spec_path, tmp_path / "predictions", model="fake-model")
    assert not (tmp_path / "predictions").exists()


def test_zero_candidate_case_runs_deterministic_abstention_without_api(tmp_path: Path, monkeypatch) -> None:
    """An explicit empty review plan can produce a frozen abstention without an API key."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    log_path = tmp_path / "incident.log"
    log_path.write_text(
        "2026-10-08 10:00:00 [ERROR] database: connection pool exhausted\n"
        "2026-10-08 10:00:01 [ERROR] checkout: request timed out\n",
        encoding="utf-8",
    )
    plan_path = tmp_path / "incident_plan.blind.json"
    plan_path.write_text(
        json.dumps({"incident_id": "incident-no-candidates", "candidate_event_ids": []}),
        encoding="utf-8",
    )
    spec_path = tmp_path / "prediction_spec.json"
    spec_path.write_text(
        json.dumps({
            "schema_version": 1,
            "experiment_id": "abstention-only-test",
            "dataset_name": "synthetic-fixture",
            "dataset_version": "1",
            "dataset_split": "test",
            "cases": [{
                "case_id": "case-abstain",
                "log_path": "incident.log",
                "plan_path": "incident_plan.blind.json",
            }],
        }),
        encoding="utf-8",
    )

    result = run_blind_predictions(
        spec_path,
        tmp_path / "predictions",
        model=None,
        allow_live_api=False,
    )

    record = result["case_results"][0]
    assert record["status"] == "completed"
    assert record["prediction_outcome"] == "abstained_insufficient_evidence"
    assert record["candidate_count"] == 0
    assert record["ranked_event_ids"] == []
    assert record["ranked_service_names"] == []
    assert record["hypothesis_status"] == "insufficient_evidence"
    assert record["verification_status"] == "insufficient_evidence"
    assert record["ranking_status"] == "insufficient_evidence"
    assert record["llm_invoked"] is False
    assert result["predictions"]["n_cases_abstained"] == 1
    assert result["manifest"]["execution_mode"] == "deterministic_abstention"
    assert result["manifest"]["model_requested"] is None
    assert result["manifest"]["ground_truth_accessed"] is False

    frozen, manifest, _ = verify_prediction_bundle(
        tmp_path / "predictions" / "predictions.json"
    )
    assert frozen["n_cases_successful"] == 1
    assert frozen["n_cases_failed"] == 0
    assert manifest["execution_mode"] == "deterministic_abstention"

    benchmark_path = tmp_path / "service_benchmark.json"
    benchmark_path.write_text(
        json.dumps({
            "schema_version": 1,
            "benchmark_name": "synthetic-fixture",
            "benchmark_version": "1",
            "benchmark_split": "test",
            "cases": [{
                "case_id": "case-abstain",
                "faulty_services": ["database"],
                "ground_truth_source": "synthetic test fixture only",
            }],
        }),
        encoding="utf-8",
    )
    scored = score_frozen_predictions(
        tmp_path / "predictions" / "predictions.json",
        benchmark_path,
        tmp_path / "scoring",
    )
    assert scored["summary"]["service_ranking_metrics"]["top_1_accuracy"] == 0.0
    assert scored["summary"]["service_ranking_metrics"]["top_3_accuracy"] == 0.0
    assert scored["summary"]["service_ranking_metrics"]["mean_reciprocal_rank"] == 0.0
    assert scored["summary"]["faulty_service_candidate_coverage"]["rate"] == 0.0
    assert scored["summary"]["n_prediction_cases_abstained"] == 1
    assert scored["summary"]["prediction_abstention_rate"] == 1.0
