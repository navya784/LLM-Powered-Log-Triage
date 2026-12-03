"""Phase 3 unit tests: RCA experiment runner, manifests, ablations, verification, and reproduction."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.schemas import IncidentCase, IncidentPrediction, ModelConfigSnapshot
from experiments.rca_experiment_runner import (
    MANIFEST_SCHEMA_VERSION,
    ExperimentConfig,
    main as runner_main,
    reproduce_experiment,
    run_pipeline_ablation,
    run_rca_experiment,
    verify_experiment_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_RCA_FIXTURE = REPO_ROOT / "data" / "synthetic_rca_fixture.json"
SYNTHETIC_LOG_FIXTURE = REPO_ROOT / "data" / "synthetic_review1_incident.log"


# ---------------------------------------------------------------------------
# Experiment Execution & Collisions
# ---------------------------------------------------------------------------


def test_single_baseline_run_writes_complete_artifacts_and_verifies(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        experiment_name="smoke_keyword_severity",
        run_kind="baseline",
        target_name="keyword_severity",
        dataset_path=str(SYNTHETIC_RCA_FIXTURE),
        seed=7,
    )
    out_dir, manifest = run_rca_experiment(cfg, out_root=tmp_path, experiment_id="exp_001")

    assert out_dir == (tmp_path / "exp_001").resolve()
    assert manifest["manifest_schema_version"] == MANIFEST_SCHEMA_VERSION
    assert manifest["status"] == "completed"
    assert manifest["random_seed"] == 7
    assert manifest["dataset"]["is_synthetic"] is True
    assert manifest["dataset"]["n_cases"] == 4
    if (REPO_ROOT / ".git").exists():
        assert manifest["git_commit"] is not None
        assert manifest["environment"]["git_unavailable_note"] is None
    else:
        assert manifest["git_commit"] is None
        assert "no .git directory" in manifest["environment"]["git_unavailable_note"]

    for fname in (
        "config.json",
        "manifest.json",
        "predictions.jsonl",
        "evaluation.json",
        "summary.json",
        "environment.json",
        "checksums.json",
        "run.log",
    ):
        assert (out_dir / fname).is_file()

    # Check predictions.jsonl has 4 lines
    pred_lines = (out_dir / "predictions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(pred_lines) == 4

    # Verify checksums
    verification = verify_experiment_dir(out_dir)
    assert verification["ok"] is True
    assert verification["n_hash_failures"] == 0
    assert verification["n_hashes_checked"] >= 7


def test_existing_directory_collision_is_rejected(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        experiment_name="collision_test",
        run_kind="baseline",
        target_name="first_error_timestamp",
        dataset_path=str(SYNTHETIC_RCA_FIXTURE),
    )
    run_rca_experiment(cfg, out_root=tmp_path, experiment_id="same_id")
    with pytest.raises(FileExistsError, match="already exists"):
        run_rca_experiment(cfg, out_root=tmp_path, experiment_id="same_id")


def test_dataset_validation_failure_records_failed_manifest(tmp_path: Path) -> None:
    bad_dataset = tmp_path / "bad.json"
    bad_dataset.write_text("{not valid json", encoding="utf-8")

    cfg = ExperimentConfig(
        experiment_name="bad_dataset_test",
        run_kind="baseline",
        target_name="keyword_severity",
        dataset_path=str(bad_dataset),
    )
    out_dir, manifest = run_rca_experiment(cfg, out_root=tmp_path, experiment_id="exp_bad_ds")
    assert manifest["status"] == "failed"
    assert manifest["error"]["type"] == "ValueError"
    assert verify_experiment_dir(out_dir)["ok"] is True


def test_partial_failure_adapter_records_partial_failure_status(tmp_path: Path) -> None:
    class PartialFailAdapter:
        def config_snapshot(self) -> ModelConfigSnapshot:
            return ModelConfigSnapshot(method_name="partial_fail_mock")

        def run_case(self, case: IncidentCase) -> IncidentPrediction:
            if case.case_id == "syn_inc_001":
                return IncidentPrediction(
                    case_id=case.case_id,
                    status="invalid_output",
                    ranked_services=[],
                    latency_ms=1.0,
                    error_message="simulated schema failure",
                )
            return IncidentPrediction(
                case_id=case.case_id,
                status="ok",
                ranked_services=[case.root_cause_service],
                latency_ms=1.0,
            )

    cfg = ExperimentConfig(
        experiment_name="partial_fail",
        run_kind="baseline",
        target_name="keyword_severity",
        dataset_path=str(SYNTHETIC_RCA_FIXTURE),
    )
    _, manifest = run_rca_experiment(
        cfg,
        out_root=tmp_path,
        experiment_id="exp_partial",
        adapter_override=PartialFailAdapter(),
    )
    assert manifest["status"] == "partial_failure"
    rca = manifest["evaluation_summary"]["rca_metrics"]
    assert rca["n_failed"] == 1
    assert rca["top_1_accuracy"] == pytest.approx(0.75)


def test_blocked_llm_baseline_and_unsupported_baseline_rejected(tmp_path: Path) -> None:
    blocked_cfg = ExperimentConfig(
        experiment_name="blocked",
        run_kind="baseline",
        target_name="B1_direct_llm",
        dataset_path=str(SYNTHETIC_RCA_FIXTURE),
    )
    with pytest.raises(NotImplementedError, match="blocked pending teammate modules"):
        run_rca_experiment(blocked_cfg, out_root=tmp_path)

    bad_cfg = ExperimentConfig(
        experiment_name="unknown",
        run_kind="baseline",
        target_name="nonexistent_baseline",
        dataset_path=str(SYNTHETIC_RCA_FIXTURE),
    )
    _, bad_manifest = run_rca_experiment(bad_cfg, out_root=tmp_path, experiment_id="exp_unknown")
    assert bad_manifest["status"] == "failed"
    assert bad_manifest["error"]["type"] == "ValueError"


def test_cli_blocks_llm_baseline_with_exit_code_2(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc_info:
        runner_main([
            "--baseline",
            "B1_direct_llm",
            "--dataset",
            str(SYNTHETIC_RCA_FIXTURE),
            "--out-root",
            str(tmp_path),
        ])
    assert exc_info.value.code == 2


# ---------------------------------------------------------------------------
# Artifact Tampering & Verification
# ---------------------------------------------------------------------------


def test_verifier_detects_modified_and_missing_artifacts(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        experiment_name="verify_tamper",
        run_kind="baseline",
        target_name="majority_service",
        dataset_path=str(SYNTHETIC_RCA_FIXTURE),
    )
    out_dir, _ = run_rca_experiment(cfg, out_root=tmp_path, experiment_id="exp_tamper")

    # Tamper with summary.json
    (out_dir / "summary.json").write_text('{"tampered": true}\n', encoding="utf-8")
    res_mod = verify_experiment_dir(out_dir)
    assert res_mod["ok"] is False
    assert any(c["artifact"] == "summary.json" and c["status"] == "hash_mismatch" for c in res_mod["checks"])

    # Delete predictions.jsonl
    (out_dir / "predictions.jsonl").unlink()
    res_miss = verify_experiment_dir(out_dir)
    assert res_miss["ok"] is False
    assert any(c["artifact"] == "predictions.jsonl" and c["status"] == "missing" for c in res_miss["checks"])


# ---------------------------------------------------------------------------
# Ablations & Reproduction
# ---------------------------------------------------------------------------


def test_rca_heuristic_ablations_and_reproduction(tmp_path: Path) -> None:
    ab_ids = ("rca_full_heuristic", "rca_ablate_no_keywords", "rca_ablate_no_severity")
    manifests = []
    dirs = []
    for ab_id in ab_ids:
        cfg = ExperimentConfig(
            experiment_name=f"ab_{ab_id}",
            run_kind="ablation",
            target_name=ab_id,
            dataset_path=str(SYNTHETIC_RCA_FIXTURE),
            seed=11,
        )
        d, m = run_rca_experiment(cfg, out_root=tmp_path, experiment_id=f"exp_{ab_id}")
        dirs.append(d)
        manifests.append(m)
        assert m["status"] == "completed"
        assert verify_experiment_dir(d)["ok"] is True

    assert manifests[1]["baseline_or_ablation"]["ablation"]["changed_parameter"] == "use_keywords"
    assert manifests[2]["baseline_or_ablation"]["ablation"]["changed_parameter"] == "use_severity"

    # Reproduce first ablation from its saved config.json into a new directory
    repro_dir, repro_manifest = reproduce_experiment(
        dirs[0] / "config.json",
        out_root=tmp_path,
        experiment_id="exp_repro_001",
    )
    assert repro_manifest["status"] == "completed"
    assert repro_manifest["config"] == manifests[0]["config"]
    assert (
        repro_manifest["evaluation_summary"]["rca_metrics"]["mean_reciprocal_rank"]
        == manifests[0]["evaluation_summary"]["rca_metrics"]["mean_reciprocal_rank"]
    )
    assert verify_experiment_dir(repro_dir)["ok"] is True


def test_pipeline_clustering_ablations_execute_and_verify(tmp_path: Path) -> None:
    for ab_id in ("pipeline_default", "pipeline_ablate_raw_message", "pipeline_ablate_dbscan"):
        cfg = ExperimentConfig(
            experiment_name=f"pipe_{ab_id}",
            run_kind="ablation",
            target_name=ab_id,
            dataset_path=str(SYNTHETIC_LOG_FIXTURE),
            seed=0,
        )
        out_dir, manifest = run_pipeline_ablation(cfg, out_root=tmp_path, experiment_id=f"exp_{ab_id}")
        assert manifest["status"] == "completed"
        assert manifest["evaluation_summary"]["n_events"] == 10
        assert verify_experiment_dir(out_dir)["ok"] is True


def test_cli_suite_and_list_commands(tmp_path: Path) -> None:
    assert runner_main(["--list-baselines"]) == 0
    assert runner_main(["--list-ablations"]) == 0
    rc = runner_main([
        "--suite",
        "--dataset",
        str(SYNTHETIC_RCA_FIXTURE),
        "--out-root",
        str(tmp_path),
    ])
    assert rc == 0
    created_dirs = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert len(created_dirs) == 3
    for d in created_dirs:
        assert verify_experiment_dir(d)["ok"] is True
