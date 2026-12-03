from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.evaluation.live_llm_experiment import (
    ExperimentSpec,
    compute_ranking_metrics,
    load_experiment_spec,
    run_live_llm_experiment,
    main as experiment_main,
)


def test_ranking_metrics_topk_and_mrr() -> None:
    result = compute_ranking_metrics(
        [["a", "b", "c"], ["x", "truth", "z"], []],
        [["a"], ["truth"], ["miss"]],
    )
    assert result["n_cases"] == 3
    assert result["top_k_accuracy"] == {"1": pytest.approx(1 / 3), "3": pytest.approx(2 / 3)}
    assert result["mean_reciprocal_rank"] == pytest.approx((1 + 0.5 + 0) / 3)


def test_ranking_metrics_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="equal case counts"):
        compute_ranking_metrics([["a"]], [["a"], ["b"]])
    with pytest.raises(ValueError, match="ground truth must not be empty"):
        compute_ranking_metrics([["a"]], [[]])
    with pytest.raises(ValueError, match="positive integer"):
        compute_ranking_metrics([["a"]], [["a"]], ks=(0,))
    with pytest.raises(ValueError, match="must be unique"):
        compute_ranking_metrics([["a", "a"]], [["a"]])


def _write_case(root: Path) -> Path:
    (root / "incident.log").write_text("2026-10-08 10:00:00 [ERROR] db: failed\n", encoding="utf-8")
    (root / "plan.json").write_text(json.dumps({"incident_id": "i-1", "candidate_event_ids": ["evt_1"]}), encoding="utf-8")
    spec = {
        "schema_version": 1,
        "experiment_id": "pilot-1",
        "dataset_name": "fixture",
        "dataset_version": "1",
        "dataset_split": "test",
        "cases": [{
            "case_id": "case-001",
            "log_path": "incident.log",
            "plan_path": "plan.json",
            "ground_truth_candidate_event_ids": ["evt_1"],
            "ground_truth_source": "test fixture annotation",
        }],
    }
    path = root / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def test_experiment_spec_rejects_duplicate_case_ids() -> None:
    base = {
        "experiment_id": "x", "dataset_name": "d", "dataset_version": "1", "dataset_split": "test",
        "cases": [
            {"case_id": "same", "log_path": "a", "plan_path": "p", "ground_truth_candidate_event_ids": ["a"], "ground_truth_source": "annotation"},
            {"case_id": "same", "log_path": "b", "plan_path": "p", "ground_truth_candidate_event_ids": ["b"], "ground_truth_source": "annotation"},
        ],
    }
    with pytest.raises(ValidationError, match="unique"):
        ExperimentSpec.model_validate(base)


def test_experiment_requires_ground_truth_and_safe_case_id() -> None:
    with pytest.raises(ValidationError):
        ExperimentSpec.model_validate({
            "experiment_id": "x", "dataset_name": "d", "dataset_version": "1", "dataset_split": "test",
            "cases": [{"case_id": "../bad", "log_path": "a", "plan_path": "p", "ground_truth_candidate_event_ids": ["a"], "ground_truth_source": "annotation"}],
        })


def test_load_spec_and_hash(tmp_path: Path) -> None:
    spec_path = _write_case(tmp_path)
    spec, base, digest = load_experiment_spec(spec_path)
    assert spec.experiment_id == "pilot-1"
    assert base == tmp_path
    assert len(digest) == 64


def test_experiment_runner_records_results_and_cost_without_real_api(tmp_path: Path) -> None:
    spec_path = _write_case(tmp_path)

    def fake_runner(log_path, plan, out_dir, *, llm_mode, model):
        assert llm_mode == "openai"
        assert model == "fake-model"
        out_dir.mkdir(parents=True)
        (out_dir / "verification_report.json").write_text(json.dumps({
            "status": "verified",
            "hypotheses": [{
                "hypothesis_id": "h1", "candidate_event_id": "evt_1", "status": "supported",
                "valid_cited_event_ids": ["evt_1"], "invalid_cited_event_ids": [],
                "unaddressed_contradiction_event_ids": [], "issues": [],
                "relationship_assessments": [{"status": "valid"}],
            }],
        }), encoding="utf-8")
        (out_dir / "rca_ranking.json").write_text(json.dumps({
            "status": "ranked", "ranked_hypotheses": [{"candidate_event_id": "evt_1"}],
        }), encoding="utf-8")
        (out_dir / "hypothesis_response.json").write_text(json.dumps({
            "generation_metadata": {"elapsed_ms": 125.0},
        }), encoding="utf-8")
        return {
            "summary": {"elapsed_ms": 250.0},
            "run_manifest": {"llm": {"model": "fake-model", "prompt_tokens": 100, "completion_tokens": 20}, "runtime_ms": 250.0},
        }

    result = run_live_llm_experiment(
        spec_path,
        tmp_path / "results",
        model="fake-model",
        input_cost_per_1m_tokens=1.0,
        output_cost_per_1m_tokens=2.0,
        pipeline_runner=fake_runner,
    )
    summary = result["summary"]
    assert summary["n_cases_successful"] == 1
    assert summary["candidate_pool_ground_truth_coverage"]["rate"] == 1.0
    assert summary["ranking_metrics"]["top_k_accuracy"]["1"] == 1.0
    assert summary["verification_metrics"]["citation_validity_rate"] == 1.0
    assert summary["usage_and_latency"]["prompt_tokens_total"] == 100
    assert summary["usage_and_latency"]["pricing"]["estimated_cost"] == pytest.approx(0.00014)
    manifest_text = (tmp_path / "results" / "evaluation_manifest.json").read_text(encoding="utf-8")
    assert "OPENAI_API_KEY" not in manifest_text
    assert "api_key" in manifest_text  # explicit false flag only; no credential value is stored


def test_experiment_requires_both_pricing_rates(tmp_path: Path) -> None:
    spec_path = _write_case(tmp_path)
    with pytest.raises(ValueError, match="both input and output"):
        run_live_llm_experiment(
            spec_path,
            tmp_path / "results",
            model="fake-model",
            input_cost_per_1m_tokens=1.0,
            pipeline_runner=lambda *args, **kwargs: {},
        )


def test_experiment_rejects_nonempty_output_directory(tmp_path: Path) -> None:
    spec_path = _write_case(tmp_path)
    output = tmp_path / "results"
    output.mkdir()
    (output / "do-not-overwrite.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="must be empty"):
        run_live_llm_experiment(
            spec_path, output, model="fake-model", pipeline_runner=lambda *args, **kwargs: {}
        )
    assert (output / "do-not-overwrite.txt").read_text(encoding="utf-8") == "keep"


def test_experiment_counts_pipeline_failures_as_misses(tmp_path: Path) -> None:
    spec_path = _write_case(tmp_path)

    def failing_runner(*args, **kwargs):
        raise RuntimeError("provider details must not be persisted")

    result = run_live_llm_experiment(
        spec_path, tmp_path / "results", model="fake-model", pipeline_runner=failing_runner
    )
    summary = result["summary"]
    assert summary["n_cases_failed"] == 1
    assert summary["ranking_metrics"]["top_k_accuracy"]["1"] == 0.0
    case_line = (tmp_path / "results" / "case_results.jsonl").read_text(encoding="utf-8")
    assert "provider details must not be persisted" not in case_line
    assert '"error_type": "RuntimeError"' in case_line


def test_unpriced_run_leaves_cost_unknown(tmp_path: Path) -> None:
    spec_path = _write_case(tmp_path)

    def fake_runner(log_path, plan, out_dir, *, llm_mode, model):
        out_dir.mkdir(parents=True)
        (out_dir / "verification_report.json").write_text(
            json.dumps({"status": "insufficient_evidence", "hypotheses": []}), encoding="utf-8"
        )
        (out_dir / "rca_ranking.json").write_text(
            json.dumps({"status": "insufficient_evidence", "ranked_hypotheses": []}), encoding="utf-8"
        )
        (out_dir / "hypothesis_response.json").write_text(
            json.dumps({"generation_metadata": {"elapsed_ms": 10.0}}), encoding="utf-8"
        )
        return {"summary": {}, "run_manifest": {"llm": {"model": model, "prompt_tokens": None, "completion_tokens": None}}}

    result = run_live_llm_experiment(
        spec_path, tmp_path / "results", model="fake-model", pipeline_runner=fake_runner
    )
    pricing = result["summary"]["usage_and_latency"]["pricing"]
    assert pricing["estimated_cost"] is None
    assert result["summary"]["usage_and_latency"]["usage_missing_case_count"] == 1


def test_cli_dry_run_validates_plan_without_api_key(tmp_path: Path, monkeypatch, capsys) -> None:
    spec_path = _write_case(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    code = experiment_main([
        "--spec", str(spec_path), "--out", str(tmp_path / "out"),
        "--model", "fake-model", "--dry-run",
    ])
    assert code == 0
    assert "no provider calls made" in capsys.readouterr().out


def test_cli_dry_run_rejects_invalid_incident_plan(tmp_path: Path, capsys) -> None:
    spec_path = _write_case(tmp_path)
    (tmp_path / "plan.json").write_text(json.dumps({"incident_id": "missing-candidates"}), encoding="utf-8")
    code = experiment_main([
        "--spec", str(spec_path), "--out", str(tmp_path / "out"),
        "--model", "fake-model", "--dry-run",
    ])
    assert code == 2
    assert "candidate_event_ids" in capsys.readouterr().err
