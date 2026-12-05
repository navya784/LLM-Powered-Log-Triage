"""Ground-truth scoring stage for frozen blind RCA predictions."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.evaluation.prediction_artifacts import sha256_file, verify_prediction_bundle, write_json

SCORER_VERSION = "service-level-scorer-v1"


class ServiceBenchmarkCase(BaseModel):
    """Ground-truth labels for one case, kept in a separate benchmark file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(min_length=1, max_length=80)
    faulty_services: tuple[str, ...] = Field(min_length=1, max_length=100)
    ground_truth_source: str = Field(min_length=1, max_length=500)
    # Optional event labels are evaluated only when independently annotated.
    ground_truth_candidate_event_ids: tuple[str, ...] | None = Field(default=None, max_length=100)
    event_ground_truth_source: str | None = Field(default=None, max_length=500)

    @field_validator("faulty_services")
    @classmethod
    def validate_services(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not value.strip() or value != value.strip() for value in values):
            raise ValueError("faulty_services must contain non-blank, unpadded service names")
        if len(values) != len(set(values)):
            raise ValueError("faulty_services must not contain duplicates")
        return values

    @field_validator("ground_truth_candidate_event_ids")
    @classmethod
    def validate_event_labels(cls, values: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if values is None:
            return None
        if not values:
            raise ValueError("event ground truth must not be empty when supplied")
        if any(not value.strip() or value != value.strip() for value in values):
            raise ValueError("event ground-truth IDs must be non-blank and unpadded")
        if len(values) != len(set(values)):
            raise ValueError("event ground-truth IDs must not contain duplicates")
        return values

    @model_validator(mode="after")
    def validate_event_source(self) -> "ServiceBenchmarkCase":
        has_event_labels = self.ground_truth_candidate_event_ids is not None
        has_event_source = self.event_ground_truth_source is not None
        if has_event_labels != has_event_source:
            raise ValueError("event labels and event_ground_truth_source must be supplied together")
        if self.event_ground_truth_source is not None:
            if not self.event_ground_truth_source.strip() or self.event_ground_truth_source != self.event_ground_truth_source.strip():
                raise ValueError("event_ground_truth_source must be non-blank and unpadded")
        return self


class ServiceBenchmark(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = 1
    benchmark_name: str = Field(min_length=1, max_length=200)
    benchmark_version: str = Field(min_length=1, max_length=100)
    benchmark_split: str = Field(min_length=1, max_length=100)
    cases: tuple[ServiceBenchmarkCase, ...] = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def validate_benchmark(self) -> "ServiceBenchmark":
        if self.schema_version != 1:
            raise ValueError("only service benchmark schema_version 1 is supported")
        ids = [case.case_id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("benchmark case_id values must be unique")
        return self



def _compute_ranking_metrics(
    ranked_ids: list[list[str]], ground_truth_ids: list[list[str]], *, ks: tuple[int, ...] = (1, 3)
) -> dict[str, Any]:
    """Compute case-level Top-k accuracy and MRR without importing the pipeline."""
    if len(ranked_ids) != len(ground_truth_ids):
        raise ValueError("rankings and ground truth must have equal case counts")
    if not ranked_ids:
        raise ValueError("at least one evaluation case is required")
    if any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError("each k must be a positive integer")
    hits = {k: 0 for k in dict.fromkeys(ks)}
    reciprocal_ranks: list[float] = []
    for index, (ranked, truth_values) in enumerate(zip(ranked_ids, ground_truth_ids)):
        if not truth_values:
            raise ValueError(f"case {index}: ground truth must not be empty")
        if len(ranked) != len(set(ranked)):
            raise ValueError(f"case {index}: ranked IDs must be unique")
        truth = set(truth_values)
        first_rank = next((rank for rank, value in enumerate(ranked, 1) if value in truth), None)
        reciprocal_ranks.append(1.0 / first_rank if first_rank is not None else 0.0)
        for k in hits:
            if any(value in truth for value in ranked[:k]):
                hits[k] += 1
    n_cases = len(ranked_ids)
    return {
        "n_cases": n_cases,
        "top_k_accuracy": {str(k): hits[k] / n_cases for k in hits},
        "mean_reciprocal_rank": sum(reciprocal_ranks) / n_cases,
        "denominator_note": "All annotated cases are included. Failed or empty rankings count as misses.",
    }

def load_service_benchmark(path: str | Path) -> tuple[ServiceBenchmark, str]:
    benchmark_path = Path(path).resolve()
    try:
        raw_bytes = benchmark_path.read_bytes()
        raw = json.loads(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read service benchmark {benchmark_path}: {type(exc).__name__}") from exc
    if not isinstance(raw, dict):
        raise ValueError("service benchmark must contain a top-level JSON object")
    return ServiceBenchmark.model_validate(raw), hashlib.sha256(raw_bytes).hexdigest()


def score_frozen_predictions(
    predictions_path: str | Path,
    benchmark_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Score only after verifying the standalone prediction bundle is unchanged."""
    predictions, prediction_manifest, prediction_manifest_sha256 = verify_prediction_bundle(predictions_path)
    benchmark, benchmark_sha256 = load_service_benchmark(benchmark_path)
    prediction_cases = predictions.get("cases")
    if not isinstance(prediction_cases, list):
        raise ValueError("frozen predictions must contain a cases array")

    prediction_by_id: dict[str, dict[str, Any]] = {}
    for item in prediction_cases:
        if not isinstance(item, dict) or not isinstance(item.get("case_id"), str):
            raise ValueError("every prediction record must contain a case_id")
        case_id = item["case_id"]
        if case_id in prediction_by_id:
            raise ValueError(f"duplicate case_id in frozen predictions: {case_id!r}")
        prediction_by_id[case_id] = item

    benchmark_ids = [case.case_id for case in benchmark.cases]
    if set(prediction_by_id) != set(benchmark_ids):
        missing_predictions = sorted(set(benchmark_ids) - set(prediction_by_id))
        extra_predictions = sorted(set(prediction_by_id) - set(benchmark_ids))
        raise ValueError(
            "prediction/benchmark case IDs must match exactly; "
            f"missing predictions={missing_predictions}, extra predictions={extra_predictions}"
        )

    ranked_services: list[list[str]] = []
    faulty_services: list[list[str]] = []
    candidate_services: list[list[str]] = []
    event_rankings: list[list[str]] = []
    event_truths: list[list[str]] = []
    event_annotated_cases = 0
    coverage_hits = 0

    for benchmark_case in benchmark.cases:
        predicted = prediction_by_id[benchmark_case.case_id]
        services = predicted.get("ranked_service_names", [])
        candidates = predicted.get("candidate_service_names", [])
        events = predicted.get("ranked_event_ids", [])
        if not isinstance(services, list) or any(not isinstance(value, str) for value in services):
            raise ValueError(f"invalid ranked_service_names for case {benchmark_case.case_id}")
        if not isinstance(candidates, list) or any(not isinstance(value, str) for value in candidates):
            raise ValueError(f"invalid candidate_service_names for case {benchmark_case.case_id}")
        if not isinstance(events, list) or any(not isinstance(value, str) for value in events):
            raise ValueError(f"invalid ranked_event_ids for case {benchmark_case.case_id}")
        ranked_services.append(services)
        faulty_services.append(list(benchmark_case.faulty_services))
        candidate_services.append(candidates)
        if set(candidates).intersection(benchmark_case.faulty_services):
            coverage_hits += 1
        if benchmark_case.ground_truth_candidate_event_ids is not None:
            event_annotated_cases += 1
            event_rankings.append(events)
            event_truths.append(list(benchmark_case.ground_truth_candidate_event_ids))

    n_cases = len(benchmark.cases)
    service_metrics = _compute_ranking_metrics(ranked_services, faulty_services, ks=(1, 3))
    service_metrics["top_1_accuracy"] = service_metrics["top_k_accuracy"]["1"]
    service_metrics["top_3_accuracy"] = service_metrics["top_k_accuracy"]["3"]
    coverage = {
        "n_cases_with_faulty_service_in_candidate_pool": coverage_hits,
        "n_cases": n_cases,
        "rate": coverage_hits / n_cases,
        "definition": "A case is covered when at least one annotated faulty service appears among services mapped from the incident plan's candidate_event_ids.",
    }
    event_metrics = None
    if event_annotated_cases:
        event_metrics = _compute_ranking_metrics(event_rankings, event_truths, ks=(1, 3))
        event_metrics["n_event_annotated_cases"] = event_annotated_cases
        event_metrics["scope_note"] = "Computed only for cases with independently sourced event-level annotations; service-only cases are excluded from this event-metric denominator."

    abstained_cases = sum(
        prediction_by_id[item].get("prediction_outcome") == "abstained_insufficient_evidence"
        for item in benchmark_ids
    )
    summary = {
        "schema_version": 1,
        "scorer_version": SCORER_VERSION,
        "experiment_id": predictions.get("experiment", {}).get("experiment_id"),
        "dataset": predictions.get("experiment", {}),
        "benchmark": {
            "name": benchmark.benchmark_name,
            "version": benchmark.benchmark_version,
            "split": benchmark.benchmark_split,
        },
        "n_cases": n_cases,
        "n_prediction_cases_successful": sum(prediction_by_id[item].get("status") == "completed" for item in benchmark_ids),
        "n_prediction_cases_failed": sum(prediction_by_id[item].get("status") == "failed" for item in benchmark_ids),
        "n_prediction_cases_abstained": abstained_cases,
        "prediction_abstention_rate": abstained_cases / n_cases,
        "service_ranking_metrics": service_metrics,
        "faulty_service_candidate_coverage": coverage,
        "event_ranking_metrics": event_metrics,
        "interpretation_notes": [
            "Service Top-k and MRR count failed or empty service rankings as misses.",
            "Faulty-service candidate coverage is an input-pool measure, not a ranking-quality measure.",
            "Service matching is exact and case-sensitive; benchmark labels are not normalized silently.",
            "Event metrics are omitted unless independent event-level annotations are supplied.",
        ],
    }

    output = Path(output_dir).resolve()
    if output.exists() and not output.is_dir():
        raise NotADirectoryError(f"scoring output path is not a directory: {output}")
    if output.is_dir() and any(output.iterdir()):
        raise FileExistsError(f"scoring output directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "service_evaluation_summary.json"
    write_json(summary_path, summary)
    manifest = {
        "schema_version": 1,
        "scorer_version": SCORER_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "prediction_manifest_sha256": prediction_manifest_sha256,
        "prediction_file_sha256": sha256_file(Path(predictions_path).resolve()),
        "benchmark_sha256": benchmark_sha256,
        "api_key_recorded": False,
        "artifact_sha256": {"service_evaluation_summary.json": sha256_file(summary_path)},
    }
    write_json(output / "service_evaluation_manifest.json", manifest)
    return {"summary": summary, "manifest": manifest}
