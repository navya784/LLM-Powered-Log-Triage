"""Reproducible performance, scale, and sensitivity evaluation for the log-triage pipeline.

Measurements use ``time.perf_counter()`` for monotonic wall-clock latency and
``tracemalloc`` for Python heap allocation (explicitly labelled as Python
allocations, not total OS process RSS). LLM latency, token usage, and API cost
remain explicitly pending until Member 3 completes the LLM pipeline.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import tempfile
import time
import tracemalloc
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any

from evaluation.metrics import latency_summary_ms
from evaluation.robustness import RobustnessReport, run_robustness_suite
from experiments.rca_experiment_runner import (
    MANIFEST_SCHEMA_VERSION,
    _canonical_json,
    _safe_environment_metadata,
    _sha256_file,
    generate_experiment_id,
)
from src.log_intelligence import (
    ClusteringConfig,
    EmbeddingConfig,
    IngestConfig,
    PipelineConfig,
    cluster_events,
    evaluate_events,
    ingest_file,
    run_pipeline,
)

PERFORMANCE_SCHEMA_VERSION = "1.0.0"

_SYNTHETIC_TEMPLATES: tuple[tuple[str, str, str], ...] = (
    ("ERROR", "database", "Connection pool exhausted on primary node"),
    ("WARN", "database", "Retry attempt 1 failed for pool acquisition"),
    ("ERROR", "checkout", "Request to database timed out after 3000ms"),
    ("ERROR", "payment", "Payment authorization request timed out"),
    ("WARN", "api", "Elevated checkout latency detected"),
    ("INFO", "database", "Connection pool recovered"),
    ("INFO", "checkout", "Checkout request completed successfully"),
    ("ERROR", "auth", "JWT signing key verification failed"),
    ("ERROR", "cache", "Connection reset by peer during key eviction"),
    ("ERROR", "shipping", "Invalid YAML key in carrier configuration"),
)


def generate_synthetic_log_lines(n_events: int) -> list[str]:
    """Generate deterministic synthetic project-format log lines for scale tests."""
    if n_events < 0:
        raise ValueError("n_events must be non-negative")
    lines: list[str] = []
    for idx in range(n_events):
        sev, svc, msg = _SYNTHETIC_TEMPLATES[idx % len(_SYNTHETIC_TEMPLATES)]
        sec = idx % 60
        minute = (idx // 60) % 60
        hour = 10 + ((idx // 3600) % 12)
        lines.append(
            f"2026-10-11 {hour:02d}:{minute:02d}:{sec:02d} [{sev}] {svc}: {msg} (req={idx})"
        )
    return lines


def summarize_repeated_timings_ms(
    samples_ms: Sequence[float],
    *,
    warm_up_runs: int = 1,
) -> dict[str, Any]:
    """Summarize repeated timings, separating cold start from warm runs."""
    base = latency_summary_ms(samples_ms)
    n = len(samples_ms)
    if n == 0:
        return {
            **base,
            "warm_up_runs": warm_up_runs,
            "cold_start_ms": None,
            "warm_summary_ms": latency_summary_ms([]),
            "std_ms": None,
            "p95_note": "No samples recorded.",
        }

    cold = float(samples_ms[0])
    warm = [float(x) for x in samples_ms[warm_up_runs:]] if n > warm_up_runs else []
    std_val = stdev(samples_ms) if n >= 2 else 0.0
    p95_note = (
        "Nearest-rank p95 on small sample (n < 20) equals max; interpret with caution."
        if n < 20
        else "Nearest-rank p95."
    )
    return {
        **base,
        "warm_up_runs": warm_up_runs,
        "cold_start_ms": cold,
        "warm_summary_ms": latency_summary_ms(warm),
        "std_ms": std_val,
        "p95_note": p95_note,
    }


def measure_pipeline_stages(
    log_path: str | Path,
    config: PipelineConfig = PipelineConfig(),
    *,
    measure_memory: bool = True,
) -> dict[str, Any]:
    """Measure separable ingest, clustering, and end-to-end runtime + throughput."""
    src = Path(log_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"log file does not exist: {src}")
    input_bytes = src.stat().st_size

    if measure_memory:
        tracemalloc.start()
        mem_before_bytes, _ = tracemalloc.get_traced_memory()
    else:
        mem_before_bytes = 0

    t_total_start = time.perf_counter()

    t0 = time.perf_counter()
    ingest_res = ingest_file(src, config.ingest)
    ingest_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    _, clusters_doc, _, _ = cluster_events(ingest_res.events, config)
    cluster_s = time.perf_counter() - t1

    total_s = time.perf_counter() - t_total_start

    if measure_memory:
        mem_after_bytes, mem_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        memory_info: dict[str, Any] = {
            "method": "python_tracemalloc",
            "scope_note": "Python heap allocations only, not total OS process RSS.",
            "before_kb": round(mem_before_bytes / 1024.0, 3),
            "after_kb": round(mem_after_bytes / 1024.0, 3),
            "delta_kb": round((mem_after_bytes - mem_before_bytes) / 1024.0, 3),
            "peak_kb": round(mem_peak_bytes / 1024.0, 3),
        }
    else:
        memory_info = {
            "method": None,
            "scope_note": "Memory measurement disabled.",
            "before_kb": None,
            "after_kb": None,
            "delta_kb": None,
            "peak_kb": None,
        }

    n_events = len(ingest_res.events)
    events_per_s = (n_events / total_s) if (total_s > 0 and n_events > 0) else None
    bytes_per_s = (input_bytes / total_s) if (total_s > 0 and input_bytes > 0) else None
    parse_events_per_s = (n_events / ingest_s) if (ingest_s > 0 and n_events > 0) else None

    return {
        "n_events": n_events,
        "n_parse_failures": len(ingest_res.failures),
        "n_clusters": clusters_doc["n_clusters"],
        "input_bytes": input_bytes,
        "timing_ms": {
            "ingest_ms": round(ingest_s * 1000.0, 4),
            "cluster_ms": round(cluster_s * 1000.0, 4),
            "total_ms": round(total_s * 1000.0, 4),
        },
        "throughput": {
            "events_per_second": round(events_per_s, 3) if events_per_s is not None else None,
            "bytes_per_second": round(bytes_per_s, 3) if bytes_per_s is not None else None,
            "parsing_events_per_second": (
                round(parse_events_per_s, 3) if parse_events_per_s is not None else None
            ),
        },
        "memory_python_heap": memory_info,
    }


def run_repeated_benchmark(
    log_path: str | Path,
    *,
    repeats: int = 5,
    config: PipelineConfig = PipelineConfig(),
) -> dict[str, Any]:
    """Run ``measure_pipeline_stages`` repeatedly to separate cold start from warm runs."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    runs = [measure_pipeline_stages(log_path, config, measure_memory=(i == 0)) for i in range(repeats)]
    totals = [r["timing_ms"]["total_ms"] for r in runs]
    ingests = [r["timing_ms"]["ingest_ms"] for r in runs]
    clusters = [r["timing_ms"]["cluster_ms"] for r in runs]
    return {
        "repeats": repeats,
        "n_events": runs[0]["n_events"],
        "input_bytes": runs[0]["input_bytes"],
        "total_ms_stats": summarize_repeated_timings_ms(totals, warm_up_runs=1),
        "ingest_ms_stats": summarize_repeated_timings_ms(ingests, warm_up_runs=1),
        "cluster_ms_stats": summarize_repeated_timings_ms(clusters, warm_up_runs=1),
        "cold_run_memory": runs[0]["memory_python_heap"],
    }


def run_scale_benchmark(
    sizes: Sequence[int] = (10, 100, 1000, 5000),
    *,
    config: PipelineConfig = PipelineConfig(),
    max_events_cap: int = 10_000,
) -> list[dict[str, Any]]:
    """Run bounded synthetic scale benchmarks across increasing log sizes."""
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for size in sizes:
            if size > max_events_cap:
                results.append({
                    "requested_events": size,
                    "status": "skipped",
                    "reason": f"Exceeded safety cap max_events_cap={max_events_cap}",
                })
                continue
            log_file = tmp_dir / f"scale_{size}.log"
            lines = generate_synthetic_log_lines(size)
            log_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            measurement = measure_pipeline_stages(log_file, config, measure_memory=True)
            results.append({
                "requested_events": size,
                "status": "completed",
                **measurement,
            })
    return results


def run_seed_and_config_sensitivity(
    *,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
) -> dict[str, Any]:
    """Measure clustering stability across seeds and PipelineConfig variants on synthetic logs."""
    lines = generate_synthetic_log_lines(50)
    # Assign deterministic synthetic ground-truth group labels by template index
    labels_by_line = {i + 1: f"tpl_{i % len(_SYNTHETIC_TEMPLATES)}" for i in range(len(lines))}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        log_file = tmp_dir / "sens.log"
        log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        seed_runs: list[dict[str, Any]] = []
        for s in seeds:
            cfg = PipelineConfig(
                embedding=EmbeddingConfig(backend="tfidf_svd", seed=s),
                clustering=ClusteringConfig(algorithm="agglomerative", seed=s),
            )
            out_dir = tmp_dir / f"seed_{s}"
            manifest = run_pipeline(log_file, out_dir, cfg)
            ev_clusters = [
                json.loads(line)
                for line in (out_dir / "event_clusters.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            events = [
                json.loads(line)
                for line in (out_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            eval_res = evaluate_events(
                [e["line_number"] for e in events],
                [c["cluster_id"] for c in ev_clusters],
                [c["template_id"] for c in ev_clusters],
                labels_by_line,
                seed=s,
            )
            seed_runs.append({
                "seed": s,
                "n_clusters": manifest["n_clusters"],
                "ari": eval_res["clustering"]["adjusted_rand_index"],
                "shuffled_baseline_ari": eval_res["baselines"]["shuffled_assignments"]["adjusted_rand_index"],
            })

        config_variants: list[dict[str, Any]] = []
        variants = [
            ("agglomerative_template", PipelineConfig(text_field="template", clustering=ClusteringConfig(algorithm="agglomerative", seed=0))),
            ("agglomerative_message", PipelineConfig(text_field="message", clustering=ClusteringConfig(algorithm="agglomerative", seed=0))),
            ("dbscan_template", PipelineConfig(text_field="template", clustering=ClusteringConfig(algorithm="dbscan", seed=0))),
            ("kmeans_k10_template", PipelineConfig(text_field="template", clustering=ClusteringConfig(algorithm="kmeans", n_clusters=10, seed=0))),
        ]
        for name, cfg in variants:
            out_dir = tmp_dir / f"cfg_{name}"
            manifest = run_pipeline(log_file, out_dir, cfg)
            ev_clusters = [
                json.loads(line)
                for line in (out_dir / "event_clusters.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            events = [
                json.loads(line)
                for line in (out_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            eval_res = evaluate_events(
                [e["line_number"] for e in events],
                [c["cluster_id"] for c in ev_clusters],
                [c["template_id"] for c in ev_clusters],
                labels_by_line,
                seed=0,
            )
            config_variants.append({
                "variant": name,
                "n_clusters": manifest["n_clusters"],
                "ari": eval_res["clustering"]["adjusted_rand_index"],
                "nmi": eval_res["clustering"]["normalized_mutual_info"],
            })

    return {
        "is_synthetic": True,
        "n_events": len(lines),
        "seed_sensitivity": seed_runs,
        "config_sensitivity": config_variants,
    }


def save_phase4_bundle(
    *,
    out_root: str | Path = Path("artifacts") / "phase4",
    run_id: str | None = None,
    scale_sizes: Sequence[int] = (10, 100, 1000, 5000),
    repeats: int = 5,
) -> tuple[Path, dict[str, Any]]:
    """Execute robustness + performance evaluations and save a checksum-verified bundle."""
    repo_root = Path(__file__).resolve().parents[1]
    exp_id = run_id or generate_experiment_id("phase4_eval")
    out_dir = (Path(out_root) / exp_id).resolve()
    if out_dir.exists():
        raise FileExistsError(f"Phase 4 output directory already exists: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)

    started_at = datetime.now(timezone.utc).isoformat()
    log_lines = [f"[{started_at}] Starting Phase 4 robustness & performance evaluation (id={exp_id})"]

    env_meta = {
        **_safe_environment_metadata(repo_root),
        "architecture": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_count": os.cpu_count(),
    }

    robustness_report: RobustnessReport = run_robustness_suite()
    log_lines.append(
        f"Robustness suite: {robustness_report.n_passed}/{robustness_report.n_scenarios} passed, "
        f"failed={robustness_report.n_failed}, error={robustness_report.n_error}"
    )

    sample_log = repo_root / "data" / "synthetic_review1_incident.log"
    repeated_bench = run_repeated_benchmark(sample_log, repeats=repeats)
    scale_bench = run_scale_benchmark(sizes=scale_sizes)
    sensitivity = run_seed_and_config_sensitivity()
    log_lines.append(
        f"Performance suite: repeated({repeats}x) median_ms={repeated_bench['total_ms_stats']['median_ms']}, "
        f"scale_sizes={list(scale_sizes)}"
    )

    perf_payload = {
        "schema_version": PERFORMANCE_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "is_synthetic": True,
        "repeated_benchmark_synthetic_10_lines": repeated_bench,
        "scale_benchmark": scale_bench,
        "seed_and_config_sensitivity": sensitivity,
        "llm_telemetry_status": "blocked_pending_member3_llm_pipeline",
    }

    scenario_manifest = {
        "schema_version": robustness_report.schema_version,
        "scenarios": [
            {
                "scenario_id": s.scenario_id,
                "name": s.name,
                "category": s.category,
                "expected_behavior": s.expected_behavior,
                "status": s.status,
            }
            for s in robustness_report.scenarios
        ],
    }

    summary_payload = {
        "status": "completed" if (robustness_report.n_failed == 0 and robustness_report.n_error == 0) else "partial_failure",
        "is_synthetic": True,
        "robustness": {
            "n_scenarios": robustness_report.n_scenarios,
            "n_passed": robustness_report.n_passed,
            "n_failed": robustness_report.n_failed,
            "n_error": robustness_report.n_error,
        },
        "scale_summary": [
            {
                "n_events": row.get("n_events"),
                "total_ms": row.get("timing_ms", {}).get("total_ms"),
                "events_per_second": row.get("throughput", {}).get("events_per_second"),
                "peak_python_heap_kb": row.get("memory_python_heap", {}).get("peak_kb"),
            }
            for row in scale_bench
            if row.get("status") == "completed"
        ],
        "llm_telemetry_status": "blocked_pending_member3_llm_pipeline",
    }

    (out_dir / "environment.json").write_text(_canonical_json(env_meta), encoding="utf-8")
    (out_dir / "robustness_results.json").write_text(
        _canonical_json(robustness_report.model_dump(mode="json")), encoding="utf-8"
    )
    (out_dir / "performance_results.json").write_text(_canonical_json(perf_payload), encoding="utf-8")
    (out_dir / "scenario_manifest.json").write_text(_canonical_json(scenario_manifest), encoding="utf-8")
    (out_dir / "summary.json").write_text(_canonical_json(summary_payload), encoding="utf-8")
    (out_dir / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    checksums: dict[str, str] = {}
    for item in sorted(out_dir.rglob("*")):
        if item.is_file() and item.name not in {"checksums.json", "manifest.json"}:
            checksums[item.relative_to(out_dir).as_posix()] = _sha256_file(item)
    (out_dir / "checksums.json").write_text(_canonical_json(checksums), encoding="utf-8")
    checksums_with_file = {**checksums, "checksums.json": _sha256_file(out_dir / "checksums.json")}

    finished_at = datetime.now(timezone.utc).isoformat()
    manifest_payload = {
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "experiment_id": exp_id,
        "experiment_name": "phase4_robustness_and_performance",
        "run_kind": "robustness_and_performance",
        "status": summary_payload["status"],
        "dataset": {"is_synthetic": True, "scale_sizes": list(scale_sizes)},
        "baseline_or_ablation": {"name": "phase4_suite"},
        "config": {"scale_sizes": list(scale_sizes), "repeats": repeats},
        "random_seed": 0,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "environment": env_meta,
        "git_commit": env_meta["git_commit"],
        "output_artifacts": sorted(checksums_with_file.keys()),
        "checksums": checksums_with_file,
        "evaluation_summary": summary_payload,
        "error": None,
    }
    (out_dir / "manifest.json").write_text(_canonical_json(manifest_payload), encoding="utf-8")
    return out_dir, manifest_payload
