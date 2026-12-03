from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from examples.demo_end_to_end_incident import build_demo_plan
from src.pipeline import IncidentPipelineError, IncidentPlan, run_incident_pipeline


def _fixture_log(tmp_path: Path) -> Path:
    path = tmp_path / "part5_demo_incident.log"
    path.write_text(
        "2026-10-08 10:00:00 [ERROR] database: connection pool exhausted\n"
        "2026-10-08 10:00:01 [ERROR] checkout: request timed out\n",
        encoding="utf-8",
    )
    return path


def test_end_to_end_pipeline_writes_traceable_artifacts(tmp_path: Path) -> None:
    input_path = _fixture_log(tmp_path)
    plan = build_demo_plan(input_path)
    output = tmp_path / "run"

    result = run_incident_pipeline(input_path, plan, output, llm_mode="mock")

    summary = result["summary"]
    assert summary["n_events"] == 2
    assert summary["n_candidates"] == 1
    assert summary["n_evidence_links"] == 2
    assert summary["hypothesis_status"] == "generated"
    assert summary["verification_status"] == "verified"
    assert summary["ranking_status"] == "ranked"
    assert summary["demo_only"] is True
    assert summary["top_ranked_hypothesis"]["eligible_for_recommendation"] is True

    required = {
        "temporal_graph.json",
        "dependency_graph.json",
        "propagation_paths.json",
        "temporal_features.json",
        "dependency_features.json",
        "evidence_package.json",
        "hypothesis_response.json",
        "verification_report.json",
        "rca_ranking.json",
        "incident_timeline.json",
        "pipeline_summary.json",
        "incident_plan.json",
        "run_manifest.json",
        "ingestion/events.jsonl",
        "ingestion/clusters.json",
    }
    assert required.issubset({p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()})

    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["llm"]["client_mode"] == "mock"
    assert "api_key" not in json.dumps(manifest).lower()
    for relative, expected_hash in manifest["artifacts"].items():
        content = (output / relative).read_bytes()
        import hashlib
        assert hashlib.sha256(content).hexdigest() == expected_hash

    timeline = json.loads((output / "incident_timeline.json").read_text(encoding="utf-8"))
    assert [item["service"] for item in timeline["incident_timeline"]] == ["database", "checkout"]


def test_pipeline_requires_explicit_candidate_ids() -> None:
    with pytest.raises(ValidationError, match="candidate_event_ids"):
        IncidentPlan.model_validate({"incident_id": "x"})


def test_pipeline_rejects_candidate_missing_from_ingested_events(tmp_path: Path) -> None:
    input_path = _fixture_log(tmp_path)
    plan = build_demo_plan(input_path)
    plan["candidate_event_ids"] = ["evt_does_not_exist"]
    with pytest.raises(IncidentPipelineError, match="not present in this ingestion run"):
        run_incident_pipeline(input_path, plan, tmp_path / "run", llm_mode="mock")


def test_pipeline_does_not_infer_polarity_when_no_annotations_are_supplied(tmp_path: Path) -> None:
    input_path = _fixture_log(tmp_path)
    plan = build_demo_plan(input_path)
    plan["temporal_annotations"] = []
    plan["dependency_annotations"] = []
    plan["dependency_edges"] = []

    result = run_incident_pipeline(input_path, plan, tmp_path / "run", llm_mode="mock")

    assert result["summary"]["n_evidence_links"] == 0
    assert result["summary"]["hypothesis_status"] == "insufficient_evidence"
    assert result["summary"]["verification_status"] == "insufficient_evidence"
    assert result["summary"]["ranking_status"] == "insufficient_evidence"


def test_pipeline_rejects_temporal_annotation_that_is_not_a_graph_edge(tmp_path: Path) -> None:
    input_path = _fixture_log(tmp_path)
    plan = build_demo_plan(input_path)
    plan["temporal_annotations"][0]["source_event_id"] = "evt_wrong_source"
    with pytest.raises(ValueError, match="Annotated temporal edge does not exist"):
        run_incident_pipeline(input_path, plan, tmp_path / "run", llm_mode="mock")


def test_pipeline_validates_dependency_direction_before_packaging(tmp_path: Path) -> None:
    input_path = _fixture_log(tmp_path)
    plan = build_demo_plan(input_path)
    plan["dependency_edges"] = []
    with pytest.raises(ValueError, match="No service dependency"):
        run_incident_pipeline(input_path, plan, tmp_path / "run", llm_mode="mock")


def test_plan_rejects_duplicate_and_self_dependency_edges() -> None:
    with pytest.raises(ValidationError, match="self-dependencies"):
        IncidentPlan.model_validate(
            {"incident_id": "x", "candidate_event_ids": ["evt_1"], "dependency_edges": [["api", "api"]]}
        )
    with pytest.raises(ValidationError, match="duplicate dependency edge"):
        IncidentPlan.model_validate(
            {"incident_id": "x", "candidate_event_ids": ["evt_1"], "dependency_edges": [["api", "db"], ["api", "db"]]}
        )



def test_pipeline_rejects_output_directory_that_contains_input_log(tmp_path: Path) -> None:
    input_path = _fixture_log(tmp_path)
    plan = build_demo_plan(input_path)

    with pytest.raises(ValueError, match="parent directory containing the input log"):
        run_incident_pipeline(input_path, plan, tmp_path, llm_mode="mock")

    assert not (tmp_path / "ingestion").exists()


def test_pipeline_rejects_nonempty_output_directory_to_prevent_stale_artifacts(
    tmp_path: Path,
) -> None:
    input_path = _fixture_log(tmp_path)
    plan = build_demo_plan(input_path)
    output = tmp_path / "occupied-run"
    output.mkdir()
    marker = output / "keep-me.txt"
    marker.write_text("unrelated user data", encoding="utf-8")

    with pytest.raises(FileExistsError, match="must be empty"):
        run_incident_pipeline(input_path, plan, output, llm_mode="mock")

    assert marker.read_text(encoding="utf-8") == "unrelated user data"
    assert not (output / "ingestion").exists()
