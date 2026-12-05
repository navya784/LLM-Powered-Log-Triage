from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.smoke_blind_predictions import main, validate_prediction_inputs


def _write_case(
    root: Path,
    *,
    source_name: str = "RCAEval:incident_001:normalized_logs.jsonl",
    candidate_event_ids: list[str] | None = None,
) -> Path:
    spec_dir = root / "benchmarks" / "rcaeval"
    data_dir = root / "data" / "prepared"
    plan_dir = root / "data" / "review"
    spec_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)
    plan_dir.mkdir(parents=True)

    log_path = data_dir / "normalized_logs.jsonl"
    log_path.write_text('{"timestamp":"2024-02-21T00:00:00Z","service":"frontend","message":"home"}\n', encoding="utf-8")
    catalog_path = data_dir / "event_catalog.jsonl"
    catalog_path.write_text('{"event_id":"evt_1","service":"frontend"}\n', encoding="utf-8")

    manifest = {
        "ground_truth_loaded": False,
        "root_cause_label_exposed_to_pipeline": False,
        "pipeline_source_name": "RCAEval:incident_001:normalized_logs.jsonl",
        "artifacts": {
            "normalized_logs.jsonl": {"sha256": hashlib.sha256(log_path.read_bytes()).hexdigest()},
            "event_catalog.jsonl": {"sha256": hashlib.sha256(catalog_path.read_bytes()).hexdigest()},
        },
    }
    (data_dir / "adapter_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    plan_path = plan_dir / "incident_plan.blind.json"
    plan = {
        "incident_id": "incident_001",
        "candidate_event_ids": ["evt_1"] if candidate_event_ids is None else candidate_event_ids,
        "source_name": source_name,
    }
    plan_path.write_text(json.dumps(plan), encoding="utf-8")

    spec = {
        "schema_version": 1,
        "experiment_id": "test-pilot",
        "dataset_name": "RCAEval",
        "dataset_version": "adapter-v3",
        "dataset_split": "incident_001",
        "cases": [{
            "case_id": "incident_001",
            "log_path": "../../data/prepared/normalized_logs.jsonl",
            "plan_path": "../../data/review/incident_plan.blind.json",
        }],
    }
    spec_path = spec_dir / "prediction_spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    return spec_path


def test_preflight_validates_label_free_rcaeval_inputs(tmp_path: Path) -> None:
    spec_path = _write_case(tmp_path)
    result = validate_prediction_inputs(spec_path)
    assert result["spec"].experiment_id == "test-pilot"
    assert result["case_results"][0]["candidate_count"] == 1
    assert result["case_results"][0]["adapter_manifest"] is not None


def test_preflight_rejects_source_name_mismatch(tmp_path: Path) -> None:
    spec_path = _write_case(tmp_path, source_name="normalized_logs.jsonl")
    with pytest.raises(ValueError, match="source_name must exactly match"):
        validate_prediction_inputs(spec_path)


def test_preflight_rejects_candidate_missing_from_catalog(tmp_path: Path) -> None:
    spec_path = _write_case(tmp_path)
    plan_path = tmp_path / "data" / "review" / "incident_plan.blind.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["candidate_event_ids"] = ["missing_evt"]
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError, match="not found in the adjacent event_catalog"):
        validate_prediction_inputs(spec_path)


def test_preflight_rejects_ground_truth_manifest(tmp_path: Path) -> None:
    spec_path = _write_case(tmp_path)
    manifest_path = tmp_path / "data" / "prepared" / "adapter_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["ground_truth_loaded"] = True
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="ground_truth_loaded=false"):
        validate_prediction_inputs(spec_path)


def test_cli_defaults_to_preflight_and_does_not_run_provider(tmp_path: Path, monkeypatch, capsys) -> None:
    spec_path = _write_case(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    exit_code = main(["--spec", str(spec_path), "--out", str(tmp_path / "predictions")])
    output = capsys.readouterr().out
    assert exit_code == 0
    assert "PRE-FLIGHT ONLY" in output
    assert not (tmp_path / "predictions").exists()


def test_preflight_accepts_explicit_empty_candidate_list(tmp_path: Path) -> None:
    spec_path = _write_case(tmp_path, candidate_event_ids=[])
    result = validate_prediction_inputs(spec_path)
    assert result["case_results"][0]["candidate_count"] == 0
    assert result["case_results"][0]["abstention_expected"] is True


def test_cli_run_abstentions_writes_bundle_without_model_or_api_key(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    spec_path = _write_case(tmp_path, candidate_event_ids=[])
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    output_dir = tmp_path / "predictions"

    exit_code = main([
        "--spec", str(spec_path),
        "--out", str(output_dir),
        "--run-abstentions",
    ])

    output = capsys.readouterr().out
    assert exit_code == 0, output
    assert "DETERMINISTIC ABSTENTION RUN" in output
    assert "Cases successful: 1 | failed: 0 | abstained: 1" in output
    assert (output_dir / "predictions.json").is_file()
    assert (output_dir / "prediction_manifest.json").is_file()


def test_cli_rejects_abstention_mode_if_any_case_has_candidates(
    tmp_path: Path, capsys
) -> None:
    spec_path = _write_case(tmp_path, candidate_event_ids=["evt_1"])
    output_dir = tmp_path / "predictions"

    exit_code = main([
        "--spec", str(spec_path),
        "--out", str(output_dir),
        "--run-abstentions",
    ])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "requires every case to have an empty" in captured.err
    assert not output_dir.exists()
