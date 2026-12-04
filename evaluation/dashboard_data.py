"""Artifact-driven discovery, validation, and normalization for the evaluation dashboard.

All values are loaded dynamically from saved Phase 1–4 artifacts under a
configured ``artifact_root``. Missing values remain ``None`` (never coerced to
zero), corrupted directories are surfaced explicitly without crashing the
dashboard, and SHA-256 verification reuses ``verify_experiment_dir`` and
``verify_run_dir``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evaluation.baselines import PENDING_RCA_BASELINES
from experiments.rca_experiment_runner import (
    SUPPORTED_ABLATIONS,
    SUPPORTED_CLUSTERING_BASELINES,
    SUPPORTED_RCA_BASELINES,
    verify_experiment_dir,
)
from experiments.verify_run_artifacts import verify_run_dir

SUPPORTED_EXPERIMENT_MANIFEST_VERSIONS = {"1.0.0"}


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _read_json_safe(path: Path, root: Path) -> tuple[Any | None, str | None]:
    if not _is_within(path, root):
        return None, f"Path escapes artifact root: {path}"
    if not path.is_file():
        return None, f"Missing file: {path.name}"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"Invalid JSON in {path.name}: {exc}"


def _classify_dataset_type(is_synthetic: bool | None) -> str:
    if is_synthetic is True:
        return "synthetic"
    if is_synthetic is False:
        return "real"
    return "unknown"


@dataclass(frozen=True)
class ExperimentRecord:
    """Normalized view of a discovered experiment or pipeline run."""

    experiment_id: str
    experiment_name: str
    run_kind: str
    status: str
    target_name: str
    started_at_utc: str | None
    finished_at_utc: str | None
    dataset_name: str | None
    dataset_type: str
    is_synthetic: bool | None
    schema_version: str | None
    artifact_dir: str
    metrics: dict[str, Any]
    ablation_diff: dict[str, Any] | None
    verification: dict[str, Any] | None
    error_message: str | None
    raw_manifest: dict[str, Any] | None


@dataclass(frozen=True)
class RobustnessBundle:
    """Normalized Phase 4 robustness evaluation bundle."""

    bundle_id: str
    artifact_dir: str
    is_synthetic: bool | None
    n_scenarios: int
    n_passed: int
    n_failed: int
    n_error: int
    n_skipped: int
    success_rate: float | None
    scenarios: list[dict[str, Any]]
    verification: dict[str, Any] | None
    error_message: str | None


@dataclass(frozen=True)
class PerformanceBundle:
    """Normalized Phase 4 performance, scale, and sensitivity bundle."""

    bundle_id: str
    artifact_dir: str
    is_synthetic: bool | None
    repeated_benchmark: dict[str, Any] | None
    scale_benchmark: list[dict[str, Any]]
    seed_sensitivity: list[dict[str, Any]]
    config_sensitivity: list[dict[str, Any]]
    llm_telemetry_status: str | None
    verification: dict[str, Any] | None
    error_message: str | None


@dataclass(frozen=True)
class LLMStatusInfo:
    """Live inspection of whether LLM RCA baselines are unblocked."""

    llm_available: bool
    missing_modules: list[str]
    blocked_baselines: list[dict[str, Any]]


@dataclass(frozen=True)
class DashboardSnapshot:
    """Complete artifact-driven state for the evaluation dashboard."""

    artifact_root: str
    experiments: list[ExperimentRecord] = field(default_factory=list)
    robustness_bundles: list[RobustnessBundle] = field(default_factory=list)
    performance_bundles: list[PerformanceBundle] = field(default_factory=list)
    llm_status: LLMStatusInfo | None = None
    registered_rca_baselines: dict[str, str] = field(default_factory=dict)
    registered_clustering_baselines: dict[str, str] = field(default_factory=dict)
    registered_ablations: dict[str, dict[str, Any]] = field(default_factory=dict)
    dataset_classification: str = "none"
    warnings: list[str] = field(default_factory=list)


def inspect_llm_availability(repo_root: str | Path) -> LLMStatusInfo:
    """Check actual repository files to determine if LLM baselines remain blocked."""
    root = Path(repo_root).resolve()
    required = [
        "src/llm/client.py",
        "src/llm/prompts.py",
        "src/llm/schemas.py",
        "src/evidence/verifier.py",
        "src/ranking/rca_ranker.py",
        "src/pipeline/incident_pipeline.py",
    ]
    missing = [rel for rel in required if not (root / rel).is_file()]
    blocked = [
        {
            "baseline_id": spec.baseline_id,
            "display_name": spec.display_name,
            "status": "blocked" if missing else "ready_for_integration",
            "required_modules": list(spec.required_modules),
            "missing_modules": [m for m in spec.required_modules if not (root / m).is_file()],
        }
        for spec in PENDING_RCA_BASELINES.values()
    ]
    return LLMStatusInfo(
        llm_available=len(missing) == 0,
        missing_modules=missing,
        blocked_baselines=blocked,
    )


def _safe_verify_experiment(exp_dir: Path) -> dict[str, Any]:
    try:
        return verify_experiment_dir(exp_dir)
    except Exception as exc:
        return {"ok": False, "n_hashes_checked": 0, "n_hashes_ok": 0, "n_hash_failures": 0, "error": str(exc), "checks": []}


def _safe_verify_run(run_dir: Path) -> dict[str, Any]:
    try:
        return verify_run_dir(run_dir)
    except Exception as exc:
        return {"ok": False, "n_hashes_checked": 0, "n_hashes_ok": 0, "n_hash_failures": 0, "error": str(exc), "checks": []}


def _parse_phase3_or_phase4_experiment(exp_dir: Path, root: Path) -> ExperimentRecord:
    manifest_data, err = _read_json_safe(exp_dir / "manifest.json", root)
    verification = _safe_verify_experiment(exp_dir)

    if err or not isinstance(manifest_data, dict):
        return ExperimentRecord(
            experiment_id=exp_dir.name,
            experiment_name=exp_dir.name,
            run_kind="corrupted",
            status="corrupted",
            target_name="unknown",
            started_at_utc=None,
            finished_at_utc=None,
            dataset_name=None,
            dataset_type="unknown",
            is_synthetic=None,
            schema_version=None,
            artifact_dir=str(exp_dir),
            metrics={},
            ablation_diff=None,
            verification=verification,
            error_message=err or "manifest.json must be a JSON object",
            raw_manifest=None,
        )

    schema_ver = manifest_data.get("manifest_schema_version")
    if schema_ver not in SUPPORTED_EXPERIMENT_MANIFEST_VERSIONS:
        return ExperimentRecord(
            experiment_id=str(manifest_data.get("experiment_id") or exp_dir.name),
            experiment_name=str(manifest_data.get("experiment_name") or exp_dir.name),
            run_kind=str(manifest_data.get("run_kind") or "unknown"),
            status="corrupted",
            target_name="unknown",
            started_at_utc=manifest_data.get("started_at_utc"),
            finished_at_utc=manifest_data.get("finished_at_utc"),
            dataset_name=None,
            dataset_type="unknown",
            is_synthetic=None,
            schema_version=str(schema_ver) if schema_ver is not None else None,
            artifact_dir=str(exp_dir),
            metrics={},
            ablation_diff=None,
            verification=verification,
            error_message=f"Unsupported manifest_schema_version: {schema_ver!r}",
            raw_manifest=manifest_data,
        )

    dataset = manifest_data.get("dataset") if isinstance(manifest_data.get("dataset"), dict) else {}
    is_synth = dataset.get("is_synthetic") if isinstance(dataset.get("is_synthetic"), bool) else None
    dataset_name = dataset.get("dataset_name") or (
        Path(str(dataset.get("dataset_path"))).name if dataset.get("dataset_path") else None
    )

    boa = manifest_data.get("baseline_or_ablation")
    boa_dict = boa if isinstance(boa, dict) else {}
    target_name = str(boa_dict.get("name") or "unknown")
    ablation_diff = boa_dict.get("ablation") if isinstance(boa_dict.get("ablation"), dict) else (
        {
            "family": boa_dict.get("family"),
            "changed_parameter": boa_dict.get("changed_parameter"),
            "default_value": boa_dict.get("default_value"),
            "ablated_value": boa_dict.get("ablated_value"),
        }
        if "changed_parameter" in boa_dict
        else None
    )

    eval_summary = manifest_data.get("evaluation_summary")
    metrics: dict[str, Any] = {}
    if isinstance(eval_summary, dict):
        if isinstance(eval_summary.get("rca_metrics"), dict):
            metrics["rca_metrics"] = eval_summary["rca_metrics"]
        if isinstance(eval_summary.get("efficiency_metrics"), dict):
            metrics["efficiency_metrics"] = eval_summary["efficiency_metrics"]
        for k in ("n_events", "n_failures", "n_unique_templates", "n_clusters", "wall_time_ms", "skipped"):
            if k in eval_summary:
                metrics[k] = eval_summary[k]

    err_obj = manifest_data.get("error")
    err_msg = None
    if isinstance(err_obj, dict):
        err_msg = f"{err_obj.get('type', 'Error')}: {err_obj.get('message', '')}"
    elif isinstance(err_obj, str):
        err_msg = err_obj

    return ExperimentRecord(
        experiment_id=str(manifest_data.get("experiment_id") or exp_dir.name),
        experiment_name=str(manifest_data.get("experiment_name") or exp_dir.name),
        run_kind=str(manifest_data.get("run_kind") or "unknown"),
        status=str(manifest_data.get("status") or "incomplete"),
        target_name=target_name,
        started_at_utc=manifest_data.get("started_at_utc"),
        finished_at_utc=manifest_data.get("finished_at_utc"),
        dataset_name=str(dataset_name) if dataset_name else None,
        dataset_type=_classify_dataset_type(is_synth),
        is_synthetic=is_synth,
        schema_version=str(schema_ver),
        artifact_dir=str(exp_dir),
        metrics=metrics,
        ablation_diff=ablation_diff,
        verification=verification,
        error_message=err_msg,
        raw_manifest=manifest_data,
    )


def _parse_review1_pipeline_run(run_dir: Path, root: Path) -> ExperimentRecord:
    exp_manifest, err = _read_json_safe(run_dir / "experiment_manifest.json", root)
    verification = _safe_verify_run(run_dir)
    if err or not isinstance(exp_manifest, dict):
        return ExperimentRecord(
            experiment_id=run_dir.name,
            experiment_name=run_dir.name,
            run_kind="corrupted",
            status="corrupted",
            target_name="log_pipeline",
            started_at_utc=None,
            finished_at_utc=None,
            dataset_name=None,
            dataset_type="unknown",
            is_synthetic=None,
            schema_version=None,
            artifact_dir=str(run_dir),
            metrics={},
            ablation_diff=None,
            verification=verification,
            error_message=err or "Invalid experiment_manifest.json",
            raw_manifest=None,
        )

    dataset = exp_manifest.get("dataset") if isinstance(exp_manifest.get("dataset"), dict) else {}
    ds_name = str(dataset.get("name") or run_dir.name)
    is_synth = "synthetic" in ds_name.lower() or "synthetic" in str(dataset.get("source_url", "")).lower()
    pipe_manifest = exp_manifest.get("pipeline_manifest") if isinstance(exp_manifest.get("pipeline_manifest"), dict) else {}
    ingest = pipe_manifest.get("ingest") if isinstance(pipe_manifest.get("ingest"), dict) else {}
    runtime = exp_manifest.get("runtime") if isinstance(exp_manifest.get("runtime"), dict) else {}
    metrics = {
        "n_events": ingest.get("n_events"),
        "n_failures": ingest.get("n_failures"),
        "n_unique_templates": pipe_manifest.get("n_unique_templates"),
        "n_clusters": pipe_manifest.get("n_clusters"),
        "wall_time_ms": runtime.get("pipeline_wall_time_ms"),
    }
    evaluation = exp_manifest.get("evaluation")
    if isinstance(evaluation, dict):
        metrics["clustering_evaluation"] = evaluation

    return ExperimentRecord(
        experiment_id=run_dir.name,
        experiment_name=run_dir.name,
        run_kind="pipeline",
        status="completed" if exp_manifest.get("experiment_status") == "completed_pipeline_run" else "incomplete",
        target_name="log_intelligence_pipeline",
        started_at_utc=exp_manifest.get("created_at_utc"),
        finished_at_utc=exp_manifest.get("created_at_utc"),
        dataset_name=ds_name,
        dataset_type=_classify_dataset_type(True if is_synth else None),
        is_synthetic=True if is_synth else None,
        schema_version=str(exp_manifest.get("schema_version")),
        artifact_dir=str(run_dir),
        metrics=metrics,
        ablation_diff=None,
        verification=verification,
        error_message=None,
        raw_manifest=exp_manifest,
    )


def _parse_robustness_bundle(bundle_dir: Path, root: Path) -> RobustnessBundle | None:
    rob_path = bundle_dir / "robustness_results.json"
    if not rob_path.is_file():
        return None
    data, err = _read_json_safe(rob_path, root)
    verification = _safe_verify_experiment(bundle_dir)
    if err or not isinstance(data, dict):
        return RobustnessBundle(
            bundle_id=bundle_dir.name,
            artifact_dir=str(bundle_dir),
            is_synthetic=None,
            n_scenarios=0,
            n_passed=0,
            n_failed=0,
            n_error=0,
            n_skipped=0,
            success_rate=None,
            scenarios=[],
            verification=verification,
            error_message=err or "robustness_results.json must be a JSON object",
        )
    scenarios = data.get("scenarios") if isinstance(data.get("scenarios"), list) else []
    n_total = int(data.get("n_scenarios", len(scenarios)))
    n_passed = int(data.get("n_passed", 0))
    return RobustnessBundle(
        bundle_id=bundle_dir.name,
        artifact_dir=str(bundle_dir),
        is_synthetic=data.get("is_synthetic") if isinstance(data.get("is_synthetic"), bool) else None,
        n_scenarios=n_total,
        n_passed=n_passed,
        n_failed=int(data.get("n_failed", 0)),
        n_error=int(data.get("n_error", 0)),
        n_skipped=int(data.get("n_skipped", 0)),
        success_rate=(n_passed / n_total) if n_total > 0 else None,
        scenarios=[s for s in scenarios if isinstance(s, dict)],
        verification=verification,
        error_message=None,
    )


def _parse_performance_bundle(bundle_dir: Path, root: Path) -> PerformanceBundle | None:
    perf_path = bundle_dir / "performance_results.json"
    if not perf_path.is_file():
        return None
    data, err = _read_json_safe(perf_path, root)
    verification = _safe_verify_experiment(bundle_dir)
    if err or not isinstance(data, dict):
        return PerformanceBundle(
            bundle_id=bundle_dir.name,
            artifact_dir=str(bundle_dir),
            is_synthetic=None,
            repeated_benchmark=None,
            scale_benchmark=[],
            seed_sensitivity=[],
            config_sensitivity=[],
            llm_telemetry_status=None,
            verification=verification,
            error_message=err or "performance_results.json must be a JSON object",
        )
    sens = data.get("seed_and_config_sensitivity")
    sens_dict = sens if isinstance(sens, dict) else {}
    return PerformanceBundle(
        bundle_id=bundle_dir.name,
        artifact_dir=str(bundle_dir),
        is_synthetic=data.get("is_synthetic") if isinstance(data.get("is_synthetic"), bool) else None,
        repeated_benchmark=data.get("repeated_benchmark_synthetic_10_lines")
        if isinstance(data.get("repeated_benchmark_synthetic_10_lines"), dict)
        else None,
        scale_benchmark=[r for r in data.get("scale_benchmark", []) if isinstance(r, dict)],
        seed_sensitivity=[r for r in sens_dict.get("seed_sensitivity", []) if isinstance(r, dict)],
        config_sensitivity=[r for r in sens_dict.get("config_sensitivity", []) if isinstance(r, dict)],
        llm_telemetry_status=data.get("llm_telemetry_status"),
        verification=verification,
        error_message=None,
    )


def load_dashboard_snapshot(
    artifact_root: str | Path = Path("artifacts"),
    *,
    repo_root: str | Path | None = None,
) -> DashboardSnapshot:
    """Discover and normalize all available evaluation artifacts safely."""
    resolved_repo = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[1]
    root = Path(artifact_root).resolve()
    llm_info = inspect_llm_availability(resolved_repo)
    ablations_meta = {
        k: {
            "family": v.family,
            "changed_parameter": v.changed_parameter,
            "default_value": v.default_value,
            "ablated_value": v.ablated_value,
            "description": v.description,
        }
        for k, v in SUPPORTED_ABLATIONS.items()
    }

    if not root.is_dir():
        return DashboardSnapshot(
            artifact_root=str(root),
            llm_status=llm_info,
            registered_rca_baselines=dict(SUPPORTED_RCA_BASELINES),
            registered_clustering_baselines=dict(SUPPORTED_CLUSTERING_BASELINES),
            registered_ablations=ablations_meta,
            dataset_classification="none",
            warnings=[f"Artifact root does not exist: {root}"],
        )

    experiments: list[ExperimentRecord] = []
    robustness_bundles: list[RobustnessBundle] = []
    performance_bundles: list[PerformanceBundle] = []
    warnings: list[str] = []

    candidate_dirs: list[Path] = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        if sub.name in {"experiments", "phase4"}:
            for nested in sorted(sub.iterdir()):
                if nested.is_dir():
                    candidate_dirs.append(nested)
        else:
            candidate_dirs.append(sub)

    for cand in candidate_dirs:
        if not _is_within(cand, root):
            warnings.append(f"Skipped directory outside artifact root: {cand}")
            continue
        has_manifest = (cand / "manifest.json").is_file()
        has_exp_manifest = (cand / "experiment_manifest.json").is_file()
        has_rob = (cand / "robustness_results.json").is_file()
        has_perf = (cand / "performance_results.json").is_file()

        if has_manifest:
            experiments.append(_parse_phase3_or_phase4_experiment(cand, root))
        elif has_exp_manifest:
            experiments.append(_parse_review1_pipeline_run(cand, root))
        elif (cand / "config.json").is_file() or (cand / "summary.json").is_file():
            experiments.append(
                ExperimentRecord(
                    experiment_id=cand.name,
                    experiment_name=cand.name,
                    run_kind="incomplete",
                    status="incomplete",
                    target_name="unknown",
                    started_at_utc=None,
                    finished_at_utc=None,
                    dataset_name=None,
                    dataset_type="unknown",
                    is_synthetic=None,
                    schema_version=None,
                    artifact_dir=str(cand),
                    metrics={},
                    ablation_diff=None,
                    verification=_safe_verify_experiment(cand),
                    error_message="Incomplete experiment directory (missing manifest.json).",
                    raw_manifest=None,
                )
            )

        if has_rob:
            rob = _parse_robustness_bundle(cand, root)
            if rob is not None:
                robustness_bundles.append(rob)
        if has_perf:
            perf = _parse_performance_bundle(cand, root)
            if perf is not None:
                performance_bundles.append(perf)

    types_seen = {e.dataset_type for e in experiments} - {"unknown"}
    if not experiments and not robustness_bundles and not performance_bundles:
        ds_class = "none"
    elif types_seen == {"synthetic"}:
        ds_class = "synthetic"
    elif types_seen == {"real"}:
        ds_class = "real"
    elif len(types_seen) > 1:
        ds_class = "mixed"
    else:
        ds_class = "synthetic" if any(
            b.is_synthetic for b in robustness_bundles
        ) or any(b.is_synthetic for b in performance_bundles) else "unknown"

    return DashboardSnapshot(
        artifact_root=str(root),
        experiments=experiments,
        robustness_bundles=robustness_bundles,
        performance_bundles=performance_bundles,
        llm_status=llm_info,
        registered_rca_baselines=dict(SUPPORTED_RCA_BASELINES),
        registered_clustering_baselines=dict(SUPPORTED_CLUSTERING_BASELINES),
        registered_ablations=ablations_meta,
        dataset_classification=ds_class,
        warnings=warnings,
    )


def filter_experiments(
    experiments: list[ExperimentRecord],
    *,
    status: str | None = None,
    run_kind: str | None = None,
    target_name: str | None = None,
    dataset_type: str | None = None,
    search_id: str | None = None,
) -> list[ExperimentRecord]:
    """Filter discovered experiments by status, kind, target, dataset type, or ID."""
    out = experiments
    if status and status != "all":
        out = [e for e in out if e.status == status]
    if run_kind and run_kind != "all":
        out = [e for e in out if e.run_kind == run_kind]
    if target_name and target_name != "all":
        out = [e for e in out if e.target_name == target_name]
    if dataset_type and dataset_type != "all":
        out = [e for e in out if e.dataset_type == dataset_type]
    if search_id:
        q = search_id.strip().lower()
        out = [e for e in out if q in e.experiment_id.lower() or q in e.experiment_name.lower()]
    return out


def compute_overview_counts(snapshot: DashboardSnapshot) -> dict[str, Any]:
    """Aggregate overview counts without dropping failed or corrupted experiments."""
    exps = snapshot.experiments
    verified_ok = sum(1 for e in exps if e.verification and e.verification.get("ok") is True)
    verified_failed = sum(1 for e in exps if e.verification and e.verification.get("ok") is False)
    return {
        "total_experiments": len(exps),
        "completed": sum(1 for e in exps if e.status == "completed"),
        "partial_failure": sum(1 for e in exps if e.status == "partial_failure"),
        "failed": sum(1 for e in exps if e.status == "failed"),
        "corrupted_or_incomplete": sum(1 for e in exps if e.status in {"corrupted", "incomplete"}),
        "verified_ok": verified_ok,
        "verified_failed": verified_failed,
        "dataset_classification": snapshot.dataset_classification,
    }
