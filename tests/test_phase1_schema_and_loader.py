"""Phase 1 tests: schema validation, dataset loading/auditing, and mock adapter."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evaluation.dataset_loader import load_rca_fixture
from evaluation.pipeline_adapter import MockTriageAdapter, evaluate_fixture_with_adapter
from evaluation.schemas import (
    RESULT_SCHEMA_VERSION,
    EvaluationResult,
    EvaluationSummary,
    IncidentCase,
    IncidentPrediction,
    ModelConfigSnapshot,
    RCADatasetFixture,
    export_result_json_schema,
    load_evaluation_result,
    save_evaluation_result,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_FIXTURE_PATH = REPO_ROOT / "data" / "synthetic_rca_fixture.json"


def test_load_synthetic_rca_fixture_and_audit_labels() -> None:
    fixture, audit = load_rca_fixture(SYNTHETIC_FIXTURE_PATH)
    assert fixture.is_synthetic is True
    assert audit.is_synthetic is True
    assert audit.n_cases == 4
    assert audit.split_counts == {"smoke": 4}
    assert audit.root_cause_service_counts == {
        "auth": 1,
        "cache": 1,
        "database": 1,
        "shipping": 1,
    }
    assert len(audit.dataset_sha256) == 64


def test_load_rca_fixture_missing_split_raises() -> None:
    with pytest.raises(ValueError, match="no cases found"):
        load_rca_fixture(SYNTHETIC_FIXTURE_PATH, split="test")


def test_fixture_rejects_duplicate_case_ids_and_invalid_labels(tmp_path: Path) -> None:
    base = json.loads(SYNTHETIC_FIXTURE_PATH.read_text(encoding="utf-8"))
    base["cases"].append(dict(base["cases"][0]))
    dup_path = tmp_path / "dup.json"
    dup_path.write_text(json.dumps(base), encoding="utf-8")

    with pytest.raises(ValidationError, match="unique case_id"):
        load_rca_fixture(dup_path)

    with pytest.raises(ValidationError, match="candidate_services"):
        IncidentCase(
            case_id="c1",
            split="smoke",
            root_cause_service="unknown_svc",
            candidate_services=["database", "api"],
            log_lines=["2026-10-11 10:00:00 [ERROR] database: failed"],
        )

    with pytest.raises(ValidationError, match="non-blank"):
        IncidentCase(
            case_id="c2",
            split="smoke",
            root_cause_service="   ",
            candidate_services=["database"],
            log_lines=["2026-10-11 10:00:00 [ERROR] database: failed"],
        )


def test_mock_adapter_end_to_end_saves_and_reloads_schema_valid_result(tmp_path: Path) -> None:
    fixture, audit = load_rca_fixture(SYNTHETIC_FIXTURE_PATH)
    adapter = MockTriageAdapter()
    result = evaluate_fixture_with_adapter(
        fixture,
        adapter,
        run_id="phase1-smoke-001",
        dataset_sha256=audit.dataset_sha256,
    )

    assert result.schema_version == RESULT_SCHEMA_VERSION
    assert result.dataset.is_synthetic is True
    assert result.summary.n_incidents == 4
    assert result.summary.n_succeeded == 4
    assert result.summary.n_failed == 0
    assert result.summary.structured_output_failure_rate == 0.0
    assert result.summary.top_1_accuracy is not None

    out_path = tmp_path / "phase1_result.json"
    save_evaluation_result(result, out_path)
    reloaded = load_evaluation_result(out_path)
    assert reloaded == result

    json_schema = export_result_json_schema()
    assert json_schema["title"] == "EvaluationResult"
    assert "summary" in json_schema["properties"]


def test_failed_prediction_counts_in_denominator() -> None:
    fixture, _ = load_rca_fixture(SYNTHETIC_FIXTURE_PATH)

    class FailingAdapter:
        def config_snapshot(self) -> ModelConfigSnapshot:
            return ModelConfigSnapshot(method_name="failing_mock")

        def run_case(self, case: IncidentCase) -> IncidentPrediction:
            if case.case_id == "syn_inc_001":
                return IncidentPrediction(
                    case_id=case.case_id,
                    status="invalid_output",
                    ranked_services=[],
                    latency_ms=1.0,
                    error_message="unparseable JSON from mock",
                )
            return IncidentPrediction(
                case_id=case.case_id,
                status="ok",
                ranked_services=[case.root_cause_service],
                latency_ms=1.0,
            )

    result = evaluate_fixture_with_adapter(fixture, FailingAdapter(), run_id="fail-test")
    assert result.summary.n_incidents == 4
    assert result.summary.n_succeeded == 3
    assert result.summary.n_failed == 1
    assert result.summary.structured_output_failure_rate == pytest.approx(0.25)
    assert result.summary.top_1_accuracy == pytest.approx(0.75)
    assert result.summary.mean_reciprocal_rank == pytest.approx(0.75)


def test_evaluation_result_rejects_inconsistent_counts_and_extra_fields() -> None:
    with pytest.raises(ValidationError, match="n_succeeded \\+ n_failed"):
        EvaluationSummary(
            n_incidents=4,
            n_succeeded=2,
            n_failed=1,
        )

    with pytest.raises(ValidationError):
        RCADatasetFixture.model_validate({"unexpected_field": 123})
