"""Phase 4 unit tests: robustness scenarios, performance measurement, scale, and bundle integrity."""
from __future__ import annotations

from pathlib import Path

import pytest

from evaluation.performance import (
    generate_synthetic_log_lines,
    measure_pipeline_stages,
    run_repeated_benchmark,
    run_scale_benchmark,
    run_seed_and_config_sensitivity,
    save_phase4_bundle,
    summarize_repeated_timings_ms,
)
from evaluation.robustness import run_robustness_suite
from experiments.rca_experiment_runner import verify_experiment_dir


def test_robustness_suite_passes_all_scenarios() -> None:
    report = run_robustness_suite()
    assert report.is_synthetic is True
    assert report.n_scenarios == 15
    assert report.n_failed == 0
    assert report.n_error == 0
    assert report.n_passed == 15
    categories = {s.category for s in report.scenarios}
    assert categories == {"input_quality", "duplicate_and_ordering", "failure_handling"}


def test_performance_stages_empty_and_non_empty_throughput(tmp_path: Path) -> None:
    empty_log = tmp_path / "empty.log"
    empty_log.write_text("", encoding="utf-8")
    empty_res = measure_pipeline_stages(empty_log)
    assert empty_res["n_events"] == 0
    assert empty_res["throughput"]["events_per_second"] is None
    assert empty_res["throughput"]["bytes_per_second"] is None
    assert empty_res["memory_python_heap"]["method"] == "python_tracemalloc"

    sample_log = tmp_path / "sample.log"
    sample_log.write_text("\n".join(generate_synthetic_log_lines(25)) + "\n", encoding="utf-8")
    res = measure_pipeline_stages(sample_log)
    assert res["n_events"] == 25
    assert res["timing_ms"]["total_ms"] >= 0.0
    assert res["throughput"]["events_per_second"] > 0.0
    assert res["memory_python_heap"]["peak_kb"] >= 0.0


def test_repeated_timings_cold_vs_warm_and_empty() -> None:
    empty_stats = summarize_repeated_timings_ms([])
    assert empty_stats["n_samples"] == 0
    assert empty_stats["cold_start_ms"] is None
    assert empty_stats["p95_ms"] is None

    stats = summarize_repeated_timings_ms([50.0, 10.0, 12.0, 11.0, 13.0], warm_up_runs=1)
    assert stats["cold_start_ms"] == pytest.approx(50.0)
    assert stats["warm_summary_ms"]["n_samples"] == 4
    assert stats["warm_summary_ms"]["median_ms"] == pytest.approx(11.5)
    assert stats["p95_ms"] == pytest.approx(50.0)
    assert "n < 20" in stats["p95_note"]


def test_repeated_benchmark_and_bounded_scale_respects_cap(tmp_path: Path) -> None:
    log_file = tmp_path / "bench.log"
    log_file.write_text("\n".join(generate_synthetic_log_lines(20)) + "\n", encoding="utf-8")
    rep = run_repeated_benchmark(log_file, repeats=3)
    assert rep["repeats"] == 3
    assert rep["total_ms_stats"]["warm_summary_ms"]["n_samples"] == 2

    scale = run_scale_benchmark(sizes=(10, 50, 999_999), max_events_cap=100)
    assert scale[0]["status"] == "completed"
    assert scale[1]["status"] == "completed"
    assert scale[2]["status"] == "skipped"


def test_seed_and_config_sensitivity() -> None:
    sens = run_seed_and_config_sensitivity(seeds=(0, 1))
    assert sens["is_synthetic"] is True
    assert len(sens["seed_sensitivity"]) == 2
    assert len(sens["config_sensitivity"]) == 4


def test_phase4_bundle_saves_verifies_and_detects_tampering(tmp_path: Path) -> None:
    out_dir, manifest = save_phase4_bundle(
        out_root=tmp_path,
        run_id="p4_test_bundle",
        scale_sizes=(10, 50),
        repeats=3,
    )
    assert manifest["status"] == "completed"
    assert manifest["evaluation_summary"]["llm_telemetry_status"] == "blocked_pending_member3_llm_pipeline"
    for fname in (
        "robustness_results.json",
        "performance_results.json",
        "scenario_manifest.json",
        "environment.json",
        "summary.json",
        "checksums.json",
        "manifest.json",
        "run.log",
    ):
        assert (out_dir / fname).is_file()

    assert verify_experiment_dir(out_dir)["ok"] is True

    # Collision rejected
    with pytest.raises(FileExistsError, match="already exists"):
        save_phase4_bundle(out_root=tmp_path, run_id="p4_test_bundle", scale_sizes=(10,), repeats=2)

    # Tampering detected
    (out_dir / "performance_results.json").write_text('{"tampered":true}\n', encoding="utf-8")
    assert verify_experiment_dir(out_dir)["ok"] is False
