"""Ground-truth-blind prediction stage for reproducible RCA evaluation.

This module intentionally has no benchmark-label fields or label-file inputs.
Predictions are frozen in a standalone bundle before a scorer can load labels.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.pipeline.incident_runner import IncidentPlan, run_incident_pipeline
from src.evaluation.prediction_artifacts import read_json as _read_json, sha256_file as _sha256, verify_prediction_bundle, write_json as _write_json

PREDICTION_RUNNER_VERSION = "blind-rca-predictions-v2"
_CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")


class PredictionCase(BaseModel):
    """Inputs for one prediction case. Ground truth is forbidden by the schema."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(min_length=1, max_length=80)
    log_path: str = Field(min_length=1)
    plan_path: str = Field(min_length=1)

    @field_validator("case_id")
    @classmethod
    def validate_case_id(cls, value: str) -> str:
        if not _CASE_ID_RE.fullmatch(value):
            raise ValueError("case_id must use only letters, digits, dot, underscore or hyphen")
        return value

    @field_validator("log_path", "plan_path")
    @classmethod
    def validate_paths(cls, value: str, info) -> str:
        if not value.strip() or value != value.strip():
            raise ValueError(f"{info.field_name} must be a non-blank path without surrounding whitespace")
        return value


class PredictionSpec(BaseModel):
    """Versioned input manifest with no ground-truth labels."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = 1
    experiment_id: str = Field(min_length=1, max_length=120)
    dataset_name: str = Field(min_length=1, max_length=200)
    dataset_version: str = Field(min_length=1, max_length=100)
    dataset_split: str = Field(min_length=1, max_length=100)
    dataset_source: str | None = Field(default=None, max_length=1000)
    cases: tuple[PredictionCase, ...] = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def validate_spec(self) -> "PredictionSpec":
        if self.schema_version != 1:
            raise ValueError("only prediction spec schema_version 1 is supported")
        ids = [case.case_id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("case_id values must be unique")
        return self


def load_prediction_spec(path: str | Path) -> tuple[PredictionSpec, Path, str]:
    """Load a label-free prediction spec and return its digest."""
    spec_path = Path(path).resolve()
    try:
        raw_bytes = spec_path.read_bytes()
        raw = json.loads(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read prediction spec {spec_path}: {type(exc).__name__}") from exc
    if not isinstance(raw, dict):
        raise ValueError("prediction spec must contain a top-level JSON object")
    spec = PredictionSpec.model_validate(raw)
    return spec, spec_path.parent, hashlib.sha256(raw_bytes).hexdigest()


def _resolve_case_file(base_dir: Path, raw_path: str, field_name: str) -> Path:
    path = Path(raw_path)
    resolved = (base_dir / path).resolve() if not path.is_absolute() else path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"case {field_name} does not exist: {resolved}")
    return resolved


def _service_mapping(timeline_path: Path) -> dict[str, str]:
    """Read event_id -> service from incident_runner's incident_timeline.json."""
    payload = _read_json(timeline_path, "incident timeline")
    if not isinstance(payload, dict) or not isinstance(payload.get("incident_timeline"), list):
        raise ValueError("incident_timeline.json must contain an incident_timeline array")
    mapping: dict[str, str] = {}
    for index, event in enumerate(payload["incident_timeline"]):
        if not isinstance(event, dict) or not isinstance(event.get("event_id"), str):
            raise ValueError(f"incident timeline event {index} has no valid event_id")
        event_id = event["event_id"]
        service = event.get("service")
        if service is None:
            continue
        if not isinstance(service, str) or not service.strip() or service != service.strip():
            raise ValueError(f"incident timeline event {event_id!r} has an invalid service")
        if event_id in mapping:
            raise ValueError(f"duplicate event_id in incident timeline: {event_id!r}")
        mapping[event_id] = service
    return mapping


def _unique_in_order(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _extract_predictions(case_output: Path, plan: Mapping[str, Any]) -> dict[str, Any]:
    ranking_path = case_output / "rca_ranking.json"
    timeline_path = case_output / "incident_timeline.json"
    ranking = _read_json(ranking_path, "RCA ranking")
    if not isinstance(ranking, dict) or not isinstance(ranking.get("ranked_hypotheses"), list):
        raise ValueError("rca_ranking.json must contain a ranked_hypotheses array")

    ranked_events: list[str] = []
    for index, item in enumerate(ranking["ranked_hypotheses"]):
        if not isinstance(item, dict) or not isinstance(item.get("candidate_event_id"), str):
            raise ValueError(f"ranked hypothesis {index} has no valid candidate_event_id")
        ranked_events.append(item["candidate_event_id"])
    if len(ranked_events) != len(set(ranked_events)):
        raise ValueError("RCA ranking contains duplicate candidate_event_id values")

    event_to_service = _service_mapping(timeline_path)
    candidate_events = list(plan["candidate_event_ids"])
    referenced_events = _unique_in_order(candidate_events + ranked_events)
    relevant_mapping = {event_id: event_to_service[event_id] for event_id in referenced_events if event_id in event_to_service}
    ranked_services = _unique_in_order(
        [event_to_service[event_id] for event_id in ranked_events if event_id in event_to_service]
    )
    candidate_services = _unique_in_order(
        [event_to_service[event_id] for event_id in candidate_events if event_id in event_to_service]
    )
    return {
        "ranked_event_ids": ranked_events,
        "ranked_service_names": ranked_services,
        "candidate_event_ids": candidate_events,
        "candidate_service_names": candidate_services,
        "event_to_service": relevant_mapping,
        "unmapped_ranked_event_ids": [event_id for event_id in ranked_events if event_id not in event_to_service],
        "unmapped_candidate_event_ids": [event_id for event_id in candidate_events if event_id not in event_to_service],
    }


def run_blind_predictions(
    spec_path: str | Path,
    output_dir: str | Path,
    *,
    model: str | None = None,
    pipeline_runner: Callable[..., Mapping[str, Any]] | None = None,
    allow_live_api: bool = False,
) -> dict[str, Any]:
    """Run predictions without loading or accepting benchmark labels.

    A production run with one or more candidate-bearing cases requires an
    explicit ``allow_live_api=True``, a model ID, and ``OPENAI_API_KEY``.
    If every plan explicitly has zero candidates, the pipeline can execute a
    deterministic abstention without constructing an LLM client or calling a
    provider. Offline tests may inject ``pipeline_runner``.
    """
    if model is not None and (
        not isinstance(model, str) or not model.strip() or model != model.strip()
    ):
        raise ValueError("model must be None or a non-blank string without surrounding whitespace")
    model_name = model.strip() if isinstance(model, str) else None

    spec, base_dir, spec_sha256 = load_prediction_spec(spec_path)
    resolved_cases: list[tuple[PredictionCase, Path, dict[str, Any], Path]] = []
    for case in spec.cases:
        log_path = _resolve_case_file(base_dir, case.log_path, "log_path")
        plan_path = _resolve_case_file(base_dir, case.plan_path, "plan_path")
        plan_payload = _read_json(plan_path, f"plan for case {case.case_id}")
        if not isinstance(plan_payload, dict):
            raise ValueError(f"plan for case {case.case_id} must be a JSON object")
        validated_plan = IncidentPlan.model_validate(plan_payload)
        resolved_cases.append((case, log_path, validated_plan.model_dump(mode="json"), plan_path))

    has_candidate_cases = any(bool(plan.get("candidate_event_ids")) for _, _, plan, _ in resolved_cases)
    if pipeline_runner is None and has_candidate_cases:
        if not allow_live_api:
            raise ValueError(
                "candidate-bearing cases require allow_live_api=True for an intentional live run"
            )
        if not model_name:
            raise ValueError("model must be explicitly provided for candidate-bearing live runs")
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY is not set; configure it before an intentional live run")

    output = Path(output_dir).resolve()
    if output.exists() and not output.is_dir():
        raise NotADirectoryError(f"output path is not a directory: {output}")
    if output.is_dir() and any(output.iterdir()):
        raise FileExistsError(f"prediction output directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    runner_injected = pipeline_runner is not None
    runner = pipeline_runner or run_incident_pipeline
    case_records: list[dict[str, Any]] = []
    for case, log_path, plan, plan_path in resolved_cases:
        case_output = output / "cases" / case.case_id
        base_record: dict[str, Any] = {
            "case_id": case.case_id,
            "input_sha256": {"log": _sha256(log_path), "plan": _sha256(plan_path)},
        }
        try:
            result = runner(
                log_path,
                plan,
                case_output,
                llm_mode="openai",
                model=model_name,
            )
            if not isinstance(result, Mapping):
                raise ValueError("pipeline runner must return a mapping")
            predicted = _extract_predictions(case_output, plan)
            run_manifest = result.get("run_manifest", {})
            summary = result.get("summary", {})
            if not isinstance(summary, Mapping):
                summary = {}
            if not isinstance(run_manifest, Mapping):
                run_manifest = {}
            llm_record = run_manifest.get("llm", {})
            if not isinstance(llm_record, Mapping):
                llm_record = {}
            llm_invoked = summary.get("llm_invoked", llm_record.get("invoked"))
            ranking_status = summary.get("ranking_status")
            if ranking_status == "insufficient_evidence":
                prediction_outcome = "abstained_insufficient_evidence"
            elif predicted["ranked_event_ids"]:
                prediction_outcome = "ranked"
            else:
                prediction_outcome = "completed_without_ranking"
            base_record.update(predicted)
            base_record.update({
                "status": "completed",
                "prediction_outcome": prediction_outcome,
                "candidate_count": len(plan.get("candidate_event_ids", [])),
                "hypothesis_status": summary.get("hypothesis_status"),
                "verification_status": summary.get("verification_status"),
                "ranking_status": ranking_status,
                "llm_invoked": llm_invoked,
                "pipeline_run_manifest": run_manifest,
                "output_directory": case_output.relative_to(output).as_posix(),
            })
        except Exception as exc:
            # Do not persist provider exception text or potentially sensitive request data.
            base_record.update({
                "status": "failed",
                "prediction_outcome": "failed",
                "candidate_count": len(plan.get("candidate_event_ids", [])),
                "error_type": type(exc).__name__,
                "ranked_event_ids": [],
                "ranked_service_names": [],
                "candidate_event_ids": list(plan.get("candidate_event_ids", [])),
                "candidate_service_names": [],
                "event_to_service": {},
                "unmapped_ranked_event_ids": [],
                "unmapped_candidate_event_ids": list(plan.get("candidate_event_ids", [])),
            })
            print(f"[prediction case {case.case_id}] failed: {type(exc).__name__}", file=sys.stderr)
        case_records.append(base_record)

    predictions_payload = {
        "schema_version": 1,
        "prediction_runner_version": PREDICTION_RUNNER_VERSION,
        "prediction_mode": "ground_truth_blind",
        "pipeline_runner_injected": runner_injected,
        "experiment": {
            "experiment_id": spec.experiment_id,
            "dataset_name": spec.dataset_name,
            "dataset_version": spec.dataset_version,
            "dataset_split": spec.dataset_split,
            "dataset_source": spec.dataset_source,
            "model_requested": model_name,
        },
        "n_cases_total": len(case_records),
        "n_cases_successful": sum(item["status"] == "completed" for item in case_records),
        "n_cases_failed": sum(item["status"] == "failed" for item in case_records),
        "n_cases_abstained": sum(
            item.get("prediction_outcome") == "abstained_insufficient_evidence"
            for item in case_records
        ),
        "cases": case_records,
    }
    predictions_path = output / "predictions.json"
    _write_json(predictions_path, predictions_payload)
    artifact_hashes = {
        path.relative_to(output).as_posix(): _sha256(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "prediction_manifest.json" and not path.name.endswith(".tmp")
    }
    manifest = {
        "schema_version": 1,
        "prediction_runner_version": PREDICTION_RUNNER_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_spec_sha256": spec_sha256,
        "experiment_id": spec.experiment_id,
        "model_requested": model_name,
        "execution_mode": (
            "injected_pipeline_runner"
            if runner_injected
            else ("live_llm" if has_candidate_cases else "deterministic_abstention")
        ),
        "api_key_recorded": False,
        "ground_truth_accessed": False,
        "pipeline_runner_injected": runner_injected,
        "artifact_sha256": artifact_hashes,
        "prediction_file": "predictions.json",
    }
    _write_json(output / "prediction_manifest.json", manifest)
    return {"predictions": predictions_payload, "manifest": manifest, "case_results": case_records}


