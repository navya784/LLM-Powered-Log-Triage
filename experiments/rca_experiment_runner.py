"""Reproducible RCA baseline & ablation experiment runner with versioned manifests.

This module complements ``experiments/run_experiments.py`` (which wraps the raw-log
``src.log_intelligence.run_pipeline`` stage) by supporting:
- Incident-level RCA baselines (``majority_service``, ``first_error_timestamp``,
  ``keyword_severity``) via ``evaluation.pipeline_adapter.TriageAdapter``.
- Controlled single-variable ablations:
  - RCA heuristic ablations (``rca_full_heuristic``, ``rca_ablate_no_keywords``,
    ``rca_ablate_no_severity``).
  - Log-pipeline clustering ablations (``pipeline_default``,
    ``pipeline_ablate_raw_message``, ``pipeline_ablate_dbscan``,
    ``pipeline_ablate_kmeans``, ``pipeline_ablate_sentence_transformer``).
- Explicit rejection of blocked LLM baselines (``B1_direct_llm``,
  ``B2_semantic_only_llm``, ``B3_evidence_grounded_llm``) and pending LLM ablations.
- Isolated per-run directories (``artifacts/experiments/<experiment_id>/``) with
  ``config.json``, ``manifest.json``, ``predictions.jsonl``, ``evaluation.json``,
  ``summary.json``, ``environment.json``, ``checksums.json``, and ``run.log``.
- Safe non-overwriting output handling, SHA-256 verification, and ``--reproduce``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from evaluation.baselines import (
    PENDING_RCA_BASELINES,
    FirstErrorTimestampBaseline,
    KeywordSeverityHeuristicBaseline,
    MajorityServiceBaseline,
    build_pending_rca_baseline,
)
from evaluation.dataset_loader import load_rca_fixture
from evaluation.metrics import efficiency_summary, rca_evaluation_metrics
from evaluation.pipeline_adapter import TriageAdapter, evaluate_fixture_with_adapter
from evaluation.schemas import (
    IncidentCase,
    IncidentPrediction,
    SplitName,
    save_evaluation_result,
)
from src.log_intelligence import (
    ClusteringConfig,
    EmbeddingConfig,
    PipelineConfig,
    run_pipeline,
)

MANIFEST_SCHEMA_VERSION = "1.0.0"

SUPPORTED_RCA_BASELINES: dict[str, str] = {
    "majority_service": "Naive baseline ranking candidate services by training-split frequency.",
    "first_error_timestamp": "Deterministic baseline ranking by earliest parsed ERROR/WARN timestamp.",
    "keyword_severity": "Deterministic severity-weight + fault-keyword heuristic.",
}

SUPPORTED_CLUSTERING_BASELINES: dict[str, str] = {
    "template_identity": "Cluster events by extracted template ID (via src.log_intelligence.evaluate_events).",
    "single_cluster": "Assign all events to a single cluster (via src.log_intelligence.evaluate_events).",
    "shuffled_assignments": "Deterministic seed-controlled shuffled cluster baseline.",
}


@dataclass(frozen=True)
class AblationSpec:
    """Definition of a single-variable controlled ablation."""

    ablation_id: str
    family: Literal["rca_heuristic", "pipeline_clustering"]
    description: str
    baseline_ref: str
    changed_parameter: str
    default_value: Any
    ablated_value: Any


SUPPORTED_ABLATIONS: dict[str, AblationSpec] = {
    "rca_full_heuristic": AblationSpec(
        ablation_id="rca_full_heuristic",
        family="rca_heuristic",
        description="Default KeywordSeverityHeuristicBaseline (severity + keywords enabled).",
        baseline_ref="keyword_severity",
        changed_parameter="none (reference)",
        default_value={"use_severity": True, "use_keywords": True},
        ablated_value={"use_severity": True, "use_keywords": True},
    ),
    "rca_ablate_no_keywords": AblationSpec(
        ablation_id="rca_ablate_no_keywords",
        family="rca_heuristic",
        description="Disable fault-keyword matching; retain severity weights only.",
        baseline_ref="keyword_severity",
        changed_parameter="use_keywords",
        default_value=True,
        ablated_value=False,
    ),
    "rca_ablate_no_severity": AblationSpec(
        ablation_id="rca_ablate_no_severity",
        family="rca_heuristic",
        description="Disable severity weights; retain fault-keyword matching only.",
        baseline_ref="keyword_severity",
        changed_parameter="use_severity",
        default_value=True,
        ablated_value=False,
    ),
    "pipeline_default": AblationSpec(
        ablation_id="pipeline_default",
        family="pipeline_clustering",
        description="Default PipelineConfig (template text, tfidf_svd, agglomerative).",
        baseline_ref="pipeline",
        changed_parameter="none (reference)",
        default_value={"text_field": "template", "backend": "tfidf_svd", "algorithm": "agglomerative"},
        ablated_value={"text_field": "template", "backend": "tfidf_svd", "algorithm": "agglomerative"},
    ),
    "pipeline_ablate_raw_message": AblationSpec(
        ablation_id="pipeline_ablate_raw_message",
        family="pipeline_clustering",
        description="Embed raw normalized message instead of masked template.",
        baseline_ref="pipeline",
        changed_parameter="text_field",
        default_value="template",
        ablated_value="message",
    ),
    "pipeline_ablate_dbscan": AblationSpec(
        ablation_id="pipeline_ablate_dbscan",
        family="pipeline_clustering",
        description="Switch clustering algorithm from agglomerative to dbscan.",
        baseline_ref="pipeline",
        changed_parameter="clustering.algorithm",
        default_value="agglomerative",
        ablated_value="dbscan",
    ),
    "pipeline_ablate_kmeans": AblationSpec(
        ablation_id="pipeline_ablate_kmeans",
        family="pipeline_clustering",
        description="Switch clustering algorithm from agglomerative to kmeans (n_clusters=4).",
        baseline_ref="pipeline",
        changed_parameter="clustering.algorithm",
        default_value="agglomerative",
        ablated_value="kmeans",
    ),
    "pipeline_ablate_sentence_transformer": AblationSpec(
        ablation_id="pipeline_ablate_sentence_transformer",
        family="pipeline_clustering",
        description="Switch embedding backend from tfidf_svd to sentence_transformer (requires local weights/pkg).",
        baseline_ref="pipeline",
        changed_parameter="embedding.backend",
        default_value="tfidf_svd",
        ablated_value="sentence_transformer",
    ),
}

PENDING_ABLATIONS: dict[str, str] = {
    "llm_ablate_no_semantic": "Blocked on Member 3 src/llm/ and src/pipeline/incident_pipeline.py.",
    "llm_ablate_no_temporal": "Blocked on Member 3 src/llm/ and src/pipeline/incident_pipeline.py.",
    "llm_ablate_no_dependency": "Blocked on Member 3 src/llm/ and src/pipeline/incident_pipeline.py.",
    "llm_ablate_no_verification": "Blocked on Member 3 src/evidence/verifier.py.",
}


class ExperimentConfig(BaseModel):
    """Serializable configuration for reproducing an experiment run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment_name: str = Field(min_length=1)
    run_kind: Literal["baseline", "ablation"]
    target_name: str = Field(min_length=1)
    dataset_path: str = Field(min_length=1)
    split: SplitName | None = None
    seed: int = 0
    ks: list[int] = Field(default_factory=lambda: [1, 3])
    labels_path: str | None = None
    extra_params: dict[str, Any] = Field(default_factory=dict)


def _canonical_json(obj: Any) -> str:
    return (
        json.dumps(
            obj,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit_for_repo(repo_root: Path) -> tuple[str | None, str | None]:
    """Return (commit_sha, unavailable_reason) only if repo_root itself is a Git checkout."""
    if not (repo_root / ".git").exists():
        return None, "Repository root has no .git directory (extracted archive); Git commit unavailable."
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
        sha = proc.stdout.strip()
        return (sha or None), (None if sha else "git rev-parse HEAD returned empty output.")
    except (subprocess.SubprocessError, OSError) as exc:
        return None, f"git rev-parse failed: {exc}"


def _safe_environment_metadata(repo_root: Path) -> dict[str, Any]:
    """Capture safe runtime and package metadata without reading secrets/env vars."""
    tracked_pkgs = ("numpy", "pandas", "scikit-learn", "pydantic", "PyYAML", "networkx", "pytest")
    pkg_versions: dict[str, str | None] = {}
    for pkg in tracked_pkgs:
        try:
            pkg_versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            pkg_versions[pkg] = None

    git_commit, git_note = _git_commit_for_repo(repo_root)
    return {
        "python_version": platform.python_version(),
        "python_executable_basename": Path(sys.executable).name,
        "platform": platform.platform(),
        "os_name": platform.system(),
        "git_commit": git_commit,
        "git_unavailable_note": git_note,
        "package_versions": pkg_versions,
    }


def generate_experiment_id(prefix: str) -> str:
    """Generate a unique, filesystem-safe experiment ID."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid.uuid4().hex[:8]
    safe_prefix = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in prefix).strip("_")
    return f"{safe_prefix}_{stamp}_{suffix}"


def _build_rca_adapter(
    target_name: str,
    *,
    train_cases: list[IncidentCase] | None = None,
) -> TriageAdapter:
    if target_name in PENDING_RCA_BASELINES:
        build_pending_rca_baseline(target_name)
    if target_name == "majority_service":
        return MajorityServiceBaseline(train_cases=train_cases or [])
    if target_name == "first_error_timestamp":
        return FirstErrorTimestampBaseline()
    if target_name == "keyword_severity" or target_name == "rca_full_heuristic":
        return KeywordSeverityHeuristicBaseline(use_severity=True, use_keywords=True)
    if target_name == "rca_ablate_no_keywords":
        return KeywordSeverityHeuristicBaseline(
            method_name="ablation_no_keywords",
            use_severity=True,
            use_keywords=False,
        )
    if target_name == "rca_ablate_no_severity":
        return KeywordSeverityHeuristicBaseline(
            method_name="ablation_no_severity",
            use_severity=False,
            use_keywords=True,
        )
    raise ValueError(f"unsupported RCA baseline or ablation: {target_name!r}")


def _build_pipeline_config(ablation_id: str, seed: int) -> PipelineConfig:
    if ablation_id == "pipeline_default":
        return PipelineConfig(
            embedding=EmbeddingConfig(backend="tfidf_svd", seed=seed),
            clustering=ClusteringConfig(algorithm="agglomerative", seed=seed),
            text_field="template",
        )
    if ablation_id == "pipeline_ablate_raw_message":
        return PipelineConfig(
            embedding=EmbeddingConfig(backend="tfidf_svd", seed=seed),
            clustering=ClusteringConfig(algorithm="agglomerative", seed=seed),
            text_field="message",
        )
    if ablation_id == "pipeline_ablate_dbscan":
        return PipelineConfig(
            embedding=EmbeddingConfig(backend="tfidf_svd", seed=seed),
            clustering=ClusteringConfig(algorithm="dbscan", seed=seed),
            text_field="template",
        )
    if ablation_id == "pipeline_ablate_kmeans":
        return PipelineConfig(
            embedding=EmbeddingConfig(backend="tfidf_svd", seed=seed),
            clustering=ClusteringConfig(algorithm="kmeans", n_clusters=4, seed=seed),
            text_field="template",
        )
    if ablation_id == "pipeline_ablate_sentence_transformer":
        return PipelineConfig(
            embedding=EmbeddingConfig(backend="sentence_transformer", seed=seed),
            clustering=ClusteringConfig(algorithm="agglomerative", seed=seed),
            text_field="template",
        )
    raise ValueError(f"unsupported pipeline ablation: {ablation_id!r}")


def _finalize_artifacts(
    out_dir: Path,
    manifest_payload: dict[str, Any],
    log_lines: list[str],
) -> dict[str, Any]:
    (out_dir / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    checksums: dict[str, str] = {}
    for item in sorted(out_dir.rglob("*")):
        if item.is_file() and item.name not in {"checksums.json", "manifest.json"}:
            rel = item.relative_to(out_dir).as_posix()
            checksums[rel] = _sha256_file(item)

    (out_dir / "checksums.json").write_text(_canonical_json(checksums), encoding="utf-8")
    checksums_with_file = {**checksums, "checksums.json": _sha256_file(out_dir / "checksums.json")}

    manifest_payload["output_artifacts"] = sorted(checksums_with_file.keys())
    manifest_payload["checksums"] = checksums_with_file
    (out_dir / "manifest.json").write_text(_canonical_json(manifest_payload), encoding="utf-8")
    return manifest_payload


def run_rca_experiment(
    config: ExperimentConfig,
    *,
    out_root: str | Path = Path("artifacts") / "experiments",
    experiment_id: str | None = None,
    adapter_override: TriageAdapter | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Execute one RCA baseline or RCA heuristic ablation in an isolated directory."""
    if config.target_name in PENDING_RCA_BASELINES:
        build_pending_rca_baseline(config.target_name)
    if config.target_name in PENDING_ABLATIONS:
        raise NotImplementedError(f"{config.target_name} is blocked: {PENDING_ABLATIONS[config.target_name]}")

    repo_root = Path(__file__).resolve().parents[1]
    exp_id = experiment_id or generate_experiment_id(f"{config.run_kind}_{config.target_name}")
    out_dir = (Path(out_root) / exp_id).resolve()
    if out_dir.exists():
        raise FileExistsError(f"experiment output directory already exists: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)

    started_at = datetime.now(timezone.utc).isoformat()
    log_lines = [f"[{started_at}] Starting {config.run_kind} '{config.target_name}' (id={exp_id})"]
    env_meta = _safe_environment_metadata(repo_root)

    (out_dir / "config.json").write_text(_canonical_json(config.model_dump(mode="json")), encoding="utf-8")
    (out_dir / "environment.json").write_text(_canonical_json(env_meta), encoding="utf-8")

    dataset_file = Path(config.dataset_path).resolve()
    status: Literal["completed", "partial_failure", "failed"] = "completed"
    error_info: dict[str, Any] | None = None
    eval_summary: dict[str, Any] | None = None
    dataset_meta: dict[str, Any] = {
        "dataset_path": str(config.dataset_path),
        "dataset_sha256": _sha256_file(dataset_file) if dataset_file.is_file() else None,
    }
    baseline_meta: dict[str, Any] = {"name": config.target_name, "run_kind": config.run_kind}
    if config.target_name in SUPPORTED_ABLATIONS:
        spec = SUPPORTED_ABLATIONS[config.target_name]
        baseline_meta["ablation"] = {
            "family": spec.family,
            "changed_parameter": spec.changed_parameter,
            "default_value": spec.default_value,
            "ablated_value": spec.ablated_value,
        }

    try:
        fixture, audit = load_rca_fixture(dataset_file, split=config.split)
        dataset_meta.update(
            {
                "dataset_name": fixture.dataset_name,
                "dataset_version": fixture.dataset_version,
                "is_synthetic": fixture.is_synthetic,
                "n_cases": audit.n_cases,
                "split_counts": audit.split_counts,
                "root_cause_service_counts": audit.root_cause_service_counts,
                "dataset_sha256": audit.dataset_sha256,
            }
        )
        log_lines.append(
            f"Loaded dataset={fixture.dataset_name} v={fixture.dataset_version} "
            f"is_synthetic={fixture.is_synthetic} n_cases={audit.n_cases}"
        )

        adapter = adapter_override or _build_rca_adapter(
            config.target_name,
            train_cases=list(fixture.cases),
        )
        baseline_meta["model_config_snapshot"] = adapter.config_snapshot().model_dump(mode="json")

        result = evaluate_fixture_with_adapter(
            fixture,
            adapter,
            run_id=exp_id,
            dataset_sha256=audit.dataset_sha256,
        )
        rca_metrics = rca_evaluation_metrics(
            result.predictions,
            fixture.cases,
            ks=tuple(config.ks),
        )
        eff_metrics = efficiency_summary(result.predictions)

        if rca_metrics["n_failed"] == rca_metrics["n_incidents"] and rca_metrics["n_incidents"] > 0:
            status = "failed"
        elif rca_metrics["n_failed"] > 0:
            status = "partial_failure"

        # Save raw predictions separately as JSONL
        pred_lines = [
            json.dumps(p.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
            for p in result.predictions
        ]
        (out_dir / "predictions.jsonl").write_text(
            ("\n".join(pred_lines) + "\n") if pred_lines else "",
            encoding="utf-8",
        )
        save_evaluation_result(result, out_dir / "evaluation.json")

        eval_summary = {
            "status": status,
            "is_synthetic": fixture.is_synthetic,
            "rca_metrics": rca_metrics,
            "efficiency_metrics": eff_metrics,
        }
        (out_dir / "summary.json").write_text(_canonical_json(eval_summary), encoding="utf-8")
        log_lines.append(
            f"Completed evaluation status={status} top1={rca_metrics['top_1_accuracy']} "
            f"mrr={rca_metrics['mean_reciprocal_rank']} failed={rca_metrics['n_failed']}"
        )
    except Exception as exc:
        status = "failed"
        error_info = {"type": type(exc).__name__, "message": str(exc)}
        log_lines.append(f"ERROR: {type(exc).__name__}: {exc}")
        (out_dir / "summary.json").write_text(
            _canonical_json({"status": "failed", "error": error_info}),
            encoding="utf-8",
        )

    finished_at = datetime.now(timezone.utc).isoformat()
    manifest_payload: dict[str, Any] = {
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "experiment_id": exp_id,
        "experiment_name": config.experiment_name,
        "run_kind": config.run_kind,
        "status": status,
        "dataset": dataset_meta,
        "baseline_or_ablation": baseline_meta,
        "config": config.model_dump(mode="json"),
        "random_seed": config.seed,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "environment": env_meta,
        "git_commit": env_meta["git_commit"],
        "input_artifacts": {
            "dataset_path": str(config.dataset_path),
            "dataset_sha256": dataset_meta.get("dataset_sha256"),
        },
        "evaluation_summary": eval_summary,
        "error": error_info,
    }
    manifest = _finalize_artifacts(out_dir, manifest_payload, log_lines)
    return out_dir, manifest


def run_pipeline_ablation(
    config: ExperimentConfig,
    *,
    out_root: str | Path = Path("artifacts") / "experiments",
    experiment_id: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Execute one controlled PipelineConfig ablation on a raw log file."""
    repo_root = Path(__file__).resolve().parents[1]
    exp_id = experiment_id or generate_experiment_id(f"ablation_{config.target_name}")
    out_dir = (Path(out_root) / exp_id).resolve()
    if out_dir.exists():
        raise FileExistsError(f"experiment output directory already exists: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)

    started_at = datetime.now(timezone.utc).isoformat()
    log_lines = [f"[{started_at}] Starting pipeline ablation '{config.target_name}' (id={exp_id})"]
    env_meta = _safe_environment_metadata(repo_root)
    (out_dir / "config.json").write_text(_canonical_json(config.model_dump(mode="json")), encoding="utf-8")
    (out_dir / "environment.json").write_text(_canonical_json(env_meta), encoding="utf-8")

    input_path = Path(config.dataset_path).resolve()
    labels_path = Path(config.labels_path).resolve() if config.labels_path else None
    spec = SUPPORTED_ABLATIONS[config.target_name]

    status: Literal["completed", "partial_failure", "failed"] = "completed"
    error_info: dict[str, Any] | None = None
    summary_payload: dict[str, Any] | None = None

    try:
        if not input_path.is_file():
            raise FileNotFoundError(f"input log file does not exist: {input_path}")
        pipe_cfg = _build_pipeline_config(config.target_name, config.seed)
        pipeline_out = out_dir / "pipeline_outputs"
        t0 = time.perf_counter()
        pipe_manifest = run_pipeline(
            input_path,
            pipeline_out,
            pipe_cfg,
            labels_path=labels_path,
            source_name=input_path.name,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        clusters_doc = json.loads((pipeline_out / "clusters.json").read_text(encoding="utf-8"))
        skipped_reason = clusters_doc.get("skipped")
        if skipped_reason and str(skipped_reason).startswith("embedding_failed"):
            status = "failed"
            error_info = {"type": "EmbeddingError", "message": str(skipped_reason)}

        summary_payload = {
            "status": status,
            "ablation_id": config.target_name,
            "changed_parameter": spec.changed_parameter,
            "default_value": spec.default_value,
            "ablated_value": spec.ablated_value,
            "wall_time_ms": elapsed_ms,
            "n_events": pipe_manifest["ingest"]["n_events"],
            "n_failures": pipe_manifest["ingest"]["n_failures"],
            "n_unique_templates": pipe_manifest["n_unique_templates"],
            "n_clusters": pipe_manifest["n_clusters"],
            "skipped": skipped_reason,
        }
        (out_dir / "summary.json").write_text(_canonical_json(summary_payload), encoding="utf-8")
        log_lines.append(
            f"Pipeline ablation finished status={status} events={pipe_manifest['ingest']['n_events']} "
            f"clusters={pipe_manifest['n_clusters']} wall_ms={elapsed_ms}"
        )
    except Exception as exc:
        status = "failed"
        error_info = {"type": type(exc).__name__, "message": str(exc)}
        log_lines.append(f"ERROR: {type(exc).__name__}: {exc}")
        (out_dir / "summary.json").write_text(
            _canonical_json({"status": "failed", "error": error_info}),
            encoding="utf-8",
        )

    finished_at = datetime.now(timezone.utc).isoformat()
    manifest_payload: dict[str, Any] = {
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "experiment_id": exp_id,
        "experiment_name": config.experiment_name,
        "run_kind": "ablation",
        "status": status,
        "dataset": {
            "dataset_path": str(config.dataset_path),
            "dataset_sha256": _sha256_file(input_path) if input_path.is_file() else None,
            "is_synthetic": "synthetic" in input_path.name.lower(),
        },
        "baseline_or_ablation": {
            "name": config.target_name,
            "family": spec.family,
            "changed_parameter": spec.changed_parameter,
            "default_value": spec.default_value,
            "ablated_value": spec.ablated_value,
        },
        "config": config.model_dump(mode="json"),
        "random_seed": config.seed,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "environment": env_meta,
        "git_commit": env_meta["git_commit"],
        "input_artifacts": {
            "dataset_path": str(config.dataset_path),
            "dataset_sha256": _sha256_file(input_path) if input_path.is_file() else None,
        },
        "evaluation_summary": summary_payload,
        "error": error_info,
    }
    manifest = _finalize_artifacts(out_dir, manifest_payload, log_lines)
    return out_dir, manifest


def verify_experiment_dir(experiment_dir: str | Path) -> dict[str, Any]:
    """Verify manifest.json, checksums.json, and all SHA-256 hashes in an experiment dir."""
    root = Path(experiment_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"experiment directory does not exist: {root}")
    manifest_path = root / "manifest.json"
    checksums_path = root / "checksums.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest.json missing in {root}")
    if not checksums_path.is_file():
        raise FileNotFoundError(f"checksums.json missing in {root}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checksums = json.loads(checksums_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(checksums, dict):
        raise ValueError("manifest.json and checksums.json must be JSON objects")

    manifest_checksums = manifest.get("checksums")
    if not isinstance(manifest_checksums, dict):
        raise ValueError("manifest.json missing 'checksums' object")

    checks: list[dict[str, Any]] = []
    for rel_name, expected in sorted(manifest_checksums.items()):
        candidate = (root / rel_name).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            checks.append({"artifact": rel_name, "status": "unsafe_path"})
            continue
        if not candidate.is_file():
            checks.append({"artifact": rel_name, "status": "missing"})
            continue
        actual = _sha256_file(candidate)
        checks.append({
            "artifact": rel_name,
            "status": "ok" if actual == expected else "hash_mismatch",
            "expected_sha256": expected,
            "actual_sha256": actual,
        })

    failures = [c for c in checks if c["status"] != "ok"]
    return {
        "experiment_id": manifest.get("experiment_id"),
        "status": manifest.get("status"),
        "manifest_schema_version": manifest.get("manifest_schema_version"),
        "n_hashes_checked": len(checks),
        "n_hashes_ok": len(checks) - len(failures),
        "n_hash_failures": len(failures),
        "ok": not failures,
        "checks": checks,
    }


def reproduce_experiment(
    config_path: str | Path,
    *,
    out_root: str | Path = Path("artifacts") / "experiments",
    experiment_id: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Re-run an experiment from a saved config.json into a new isolated directory."""
    src = Path(config_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"config.json does not exist: {src}")
    raw = json.loads(src.read_text(encoding="utf-8"))
    cfg = ExperimentConfig.model_validate(raw)
    if cfg.target_name in SUPPORTED_ABLATIONS and SUPPORTED_ABLATIONS[cfg.target_name].family == "pipeline_clustering":
        return run_pipeline_ablation(cfg, out_root=out_root, experiment_id=experiment_id)
    return run_rca_experiment(cfg, out_root=out_root, experiment_id=experiment_id)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-baselines", action="store_true", help="List available and blocked baselines.")
    parser.add_argument("--list-ablations", action="store_true", help="List supported and pending ablations.")
    parser.add_argument("--baseline", help="Run a single RCA baseline (e.g. keyword_severity).")
    parser.add_argument("--suite", action="store_true", help="Run all implemented RCA baselines.")
    parser.add_argument("--ablation", help="Run a single controlled ablation.")
    parser.add_argument("--ablation-suite", choices=["rca", "pipeline"], help="Run all ablations in a family.")
    parser.add_argument("--dataset", type=Path, help="Path to RCA fixture JSON or raw log file.")
    parser.add_argument("--split", choices=["train", "dev", "test", "smoke"], default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-root", type=Path, default=Path("artifacts") / "experiments")
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--reproduce", type=Path, help="Path to a saved config.json to reproduce.")
    parser.add_argument("--verify", type=Path, help="Path to an experiment directory to verify.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_baselines:
        print(json.dumps({
            "rca_baselines": SUPPORTED_RCA_BASELINES,
            "clustering_baselines": SUPPORTED_CLUSTERING_BASELINES,
            "blocked_llm_baselines": {k: v.required_modules for k, v in PENDING_RCA_BASELINES.items()},
        }, indent=2))
        return 0

    if args.list_ablations:
        print(json.dumps({
            "supported_ablations": {
                k: {
                    "family": v.family,
                    "changed_parameter": v.changed_parameter,
                    "default_value": v.default_value,
                    "ablated_value": v.ablated_value,
                    "description": v.description,
                }
                for k, v in SUPPORTED_ABLATIONS.items()
            },
            "pending_ablations": PENDING_ABLATIONS,
        }, indent=2))
        return 0

    if args.verify:
        try:
            report = verify_experiment_dir(args.verify)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.exit(2, f"error: {exc}\n")
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1

    if args.reproduce:
        try:
            out_dir, manifest = reproduce_experiment(
                args.reproduce,
                out_root=args.out_root,
                experiment_id=args.experiment_id,
            )
        except (OSError, ValueError, NotImplementedError, json.JSONDecodeError) as exc:
            parser.exit(2, f"error: {exc}\n")
        print(json.dumps({"experiment_dir": str(out_dir), "status": manifest["status"]}, indent=2))
        return 0 if manifest["status"] == "completed" else 1

    if not args.dataset:
        parser.error("--dataset is required when running baselines or ablations")

    runs: list[tuple[Path, dict[str, Any]]] = []
    try:
        if args.baseline:
            cfg = ExperimentConfig(
                experiment_name=f"baseline_{args.baseline}",
                run_kind="baseline",
                target_name=args.baseline,
                dataset_path=str(args.dataset),
                split=args.split,
                seed=args.seed,
            )
            runs.append(run_rca_experiment(cfg, out_root=args.out_root, experiment_id=args.experiment_id))
        elif args.suite:
            for name in SUPPORTED_RCA_BASELINES:
                cfg = ExperimentConfig(
                    experiment_name=f"suite_{name}",
                    run_kind="baseline",
                    target_name=name,
                    dataset_path=str(args.dataset),
                    split=args.split,
                    seed=args.seed,
                )
                runs.append(run_rca_experiment(cfg, out_root=args.out_root))
        elif args.ablation:
            if args.ablation in PENDING_ABLATIONS:
                raise NotImplementedError(f"{args.ablation} is blocked: {PENDING_ABLATIONS[args.ablation]}")
            if args.ablation not in SUPPORTED_ABLATIONS:
                raise ValueError(f"unsupported ablation: {args.ablation!r}")
            spec = SUPPORTED_ABLATIONS[args.ablation]
            cfg = ExperimentConfig(
                experiment_name=f"ablation_{args.ablation}",
                run_kind="ablation",
                target_name=args.ablation,
                dataset_path=str(args.dataset),
                split=args.split,
                seed=args.seed,
            )
            if spec.family == "pipeline_clustering":
                runs.append(run_pipeline_ablation(cfg, out_root=args.out_root, experiment_id=args.experiment_id))
            else:
                runs.append(run_rca_experiment(cfg, out_root=args.out_root, experiment_id=args.experiment_id))
        elif args.ablation_suite:
            family = "rca_heuristic" if args.ablation_suite == "rca" else "pipeline_clustering"
            for name, spec in SUPPORTED_ABLATIONS.items():
                if spec.family != family:
                    continue
                cfg = ExperimentConfig(
                    experiment_name=f"ablation_suite_{name}",
                    run_kind="ablation",
                    target_name=name,
                    dataset_path=str(args.dataset),
                    split=args.split,
                    seed=args.seed,
                )
                if family == "pipeline_clustering":
                    runs.append(run_pipeline_ablation(cfg, out_root=args.out_root))
                else:
                    runs.append(run_rca_experiment(cfg, out_root=args.out_root))
        else:
            parser.error("specify one of --baseline, --suite, --ablation, --ablation-suite, --reproduce, or --verify")
    except (OSError, ValueError, NotImplementedError) as exc:
        parser.exit(2, f"error: {exc}\n")

    output = [
        {
            "experiment_id": m["experiment_id"],
            "target": m["baseline_or_ablation"]["name"],
            "status": m["status"],
            "dir": str(d),
        }
        for d, m in runs
    ]
    print(json.dumps(output, indent=2))
    return 0 if all(m["status"] == "completed" for _, m in runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
