"""Phase 5 tests: artifact discovery, validation, normalization, filtering, integrity, and UI smoke."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from evaluation.dashboard_data import (
    compute_overview_counts,
    filter_experiments,
    inspect_llm_availability,
    load_dashboard_snapshot,
)
from experiments.rca_experiment_runner import ExperimentConfig, run_rca_experiment

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_RCA_FIXTURE = REPO_ROOT / "data" / "synthetic_rca_fixture.json"


def test_missing_and_empty_artifact_roots_do_not_crash(tmp_path: Path) -> None:
    missing = load_dashboard_snapshot(tmp_path / "does_not_exist", repo_root=REPO_ROOT)
    assert missing.experiments == []
    assert missing.dataset_classification == "none"
    assert missing.warnings

    empty_dir = tmp_path / "empty_artifacts"
    empty_dir.mkdir()
    empty = load_dashboard_snapshot(empty_dir, repo_root=REPO_ROOT)
    assert empty.experiments == []
    assert empty.robustness_bundles == []
    assert empty.performance_bundles == []
    assert compute_overview_counts(empty)["total_experiments"] == 0


def test_corrupted_incomplete_and_unsupported_manifest_handling(tmp_path: Path) -> None:
    exp_root = tmp_path / "experiments"
    exp_root.mkdir()

    # 1. Malformed JSON manifest
    bad_json = exp_root / "bad_json_exp"
    bad_json.mkdir()
    (bad_json / "manifest.json").write_text("{not valid json", encoding="utf-8")

    # 2. Unsupported schema version
    bad_ver = exp_root / "bad_ver_exp"
    bad_ver.mkdir()
    (bad_ver / "manifest.json").write_text(
        json.dumps({"manifest_schema_version": "99.0.0", "experiment_id": "bad_ver_exp"}),
        encoding="utf-8",
    )

    # 3. Incomplete directory (config.json without manifest.json)
    incomplete = exp_root / "incomplete_exp"
    incomplete.mkdir()
    (incomplete / "config.json").write_text("{}", encoding="utf-8")

    # 4. Valid experiment alongside corrupted ones
    cfg = ExperimentConfig(
        experiment_name="valid_kw",
        run_kind="baseline",
        target_name="keyword_severity",
        dataset_path=str(SYNTHETIC_RCA_FIXTURE),
    )
    run_rca_experiment(cfg, out_root=exp_root, experiment_id="valid_exp")

    snap = load_dashboard_snapshot(tmp_path, repo_root=REPO_ROOT)
    by_id = {e.experiment_id: e for e in snap.experiments}
    assert by_id["bad_json_exp"].status == "corrupted"
    assert by_id["bad_ver_exp"].status == "corrupted"
    assert "Unsupported manifest_schema_version" in (by_id["bad_ver_exp"].error_message or "")
    assert by_id["incomplete_exp"].status == "incomplete"
    assert by_id["valid_exp"].status == "completed"
    assert by_id["valid_exp"].verification["ok"] is True

    counts = compute_overview_counts(snap)
    assert counts["total_experiments"] == 4
    assert counts["completed"] == 1
    assert counts["corrupted_or_incomplete"] == 3


def test_filtering_and_integrity_tamper_detection(tmp_path: Path) -> None:
    exp_root = tmp_path / "experiments"
    for target, exp_id in [("keyword_severity", "e_kw"), ("rca_ablate_no_keywords", "e_ab")]:
        cfg = ExperimentConfig(
            experiment_name=exp_id,
            run_kind="baseline" if target == "keyword_severity" else "ablation",
            target_name=target,
            dataset_path=str(SYNTHETIC_RCA_FIXTURE),
        )
        run_rca_experiment(cfg, out_root=exp_root, experiment_id=exp_id)

    # Tamper with e_ab/summary.json
    (exp_root / "e_ab" / "summary.json").write_text('{"tampered":true}\n', encoding="utf-8")

    snap = load_dashboard_snapshot(tmp_path, repo_root=REPO_ROOT)
    assert len(filter_experiments(snap.experiments, run_kind="ablation")) == 1
    assert len(filter_experiments(snap.experiments, dataset_type="synthetic")) == 2
    assert len(filter_experiments(snap.experiments, search_id="e_kw")) == 1

    by_id = {e.experiment_id: e for e in snap.experiments}
    assert by_id["e_kw"].verification["ok"] is True
    assert by_id["e_ab"].verification["ok"] is False


def test_real_repo_artifacts_discovery_provenance_and_llm_status() -> None:
    snap = load_dashboard_snapshot(REPO_ROOT / "artifacts", repo_root=REPO_ROOT)
    assert len(snap.experiments) >= 3
    assert len(snap.robustness_bundles) >= 1
    assert len(snap.performance_bundles) >= 1
    assert snap.dataset_classification == "synthetic"

    llm = inspect_llm_availability(REPO_ROOT)
    assert llm.llm_available is False
    assert len(llm.missing_modules) > 0
    assert all(b["status"] == "blocked" for b in llm.blocked_baselines)


def test_streamlit_dashboard_app_renders_empty_and_real_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Render on empty artifact root
    monkeypatch.setenv("TRIAGE_ARTIFACT_ROOT", str(tmp_path))
    at_empty = AppTest.from_file(str(REPO_ROOT / "app" / "dashboard.py"), default_timeout=15)
    at_empty.run()
    assert not at_empty.exception

    # 2. Render on real repository artifacts/
    monkeypatch.setenv("TRIAGE_ARTIFACT_ROOT", str(REPO_ROOT / "artifacts"))
    at_real = AppTest.from_file(str(REPO_ROOT / "app" / "dashboard.py"), default_timeout=20)
    at_real.run()
    assert not at_real.exception
    assert any("SYNTHETIC / DEMO ONLY" in w.value for w in at_real.warning)
