"""Versioned Pydantic schemas for incident-level RCA evaluation fixtures and results.

These contracts decouple Member 4's evaluation harness from unfinished teammate
modules (LLM generation, verification, ranking) while enforcing strict boundary
validation and honest reporting of synthetic vs. real datasets.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RESULT_SCHEMA_VERSION = "1.0.0"
FIXTURE_SCHEMA_VERSION = "1.0.0"

SplitName = Literal["train", "dev", "test", "smoke"]
PredictionStatus = Literal["ok", "invalid_output", "timeout", "error"]


def _require_non_blank(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-blank string")
    if value != value.strip():
        raise ValueError(f"{field_name} must not have leading or trailing whitespace")
    return value


class IncidentCase(BaseModel):
    """A single labelled incident case for RCA evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(min_length=1)
    split: SplitName
    description: str = ""
    fault_type: str | None = None
    root_cause_service: str = Field(min_length=1)
    root_cause_event_id: str | None = None
    candidate_services: list[str] = Field(min_length=1)
    log_lines: list[str] = Field(min_length=1)

    @field_validator("case_id", "root_cause_service")
    @classmethod
    def _validate_required_ids(cls, value: str, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("fault_type", "root_cause_event_id")
    @classmethod
    def _validate_optional_non_blank(cls, value: str | None, info: Any) -> str | None:
        if value is None:
            return None
        return _require_non_blank(value, info.field_name)

    @field_validator("candidate_services")
    @classmethod
    def _validate_candidates(cls, value: list[str]) -> list[str]:
        cleaned = [_require_non_blank(item, "candidate_services") for item in value]
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("candidate_services must not contain duplicates")
        return cleaned

    @field_validator("log_lines")
    @classmethod
    def _validate_log_lines(cls, value: list[str]) -> list[str]:
        for idx, line in enumerate(value):
            if not isinstance(line, str) or not line.strip():
                raise ValueError(f"log_lines[{idx}] must be a non-blank string")
        return value

    @model_validator(mode="after")
    def _check_root_cause_in_candidates(self) -> IncidentCase:
        if self.root_cause_service not in self.candidate_services:
            raise ValueError(
                f"root_cause_service '{self.root_cause_service}' must be present in candidate_services"
            )
        return self


class RCADatasetFixture(BaseModel):
    """A versioned incident-level RCA evaluation dataset or synthetic fixture."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = FIXTURE_SCHEMA_VERSION
    dataset_name: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    source: str = Field(min_length=1)
    license: str = Field(min_length=1)
    is_synthetic: bool
    warning: str | None = None
    cases: list[IncidentCase] = Field(min_length=1)

    @field_validator("schema_version", "dataset_name", "dataset_version", "source", "license")
    @classmethod
    def _validate_strings(cls, value: str, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @model_validator(mode="after")
    def _validate_unique_cases(self) -> RCADatasetFixture:
        ids = [case.case_id for case in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("cases must have unique case_id values")
        return self


class DatasetMetadata(BaseModel):
    """Provenance metadata recorded inside every evaluation result."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_name: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    source: str = Field(min_length=1)
    split: SplitName
    is_synthetic: bool
    n_cases: int = Field(ge=0)
    dataset_sha256: str | None = None


class ModelConfigSnapshot(BaseModel):
    """Configuration snapshot for the evaluated method or baseline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method_name: str = Field(min_length=1)
    provider: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    prompt_version: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    seed: int | None = None
    truncation_applied: bool = False
    extra_params: dict[str, Any] = Field(default_factory=dict)


class TokenUsageRecord(BaseModel):
    """Token and cost accounting for a single prediction."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    is_estimated: bool = False
    estimator_name: str | None = None
    estimated_cost_usd: float | None = Field(default=None, ge=0.0)
    pricing_source: str | None = None


class IncidentPrediction(BaseModel):
    """Normalized per-case prediction emitted by a TriageAdapter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(min_length=1)
    status: PredictionStatus
    ranked_services: list[str] = Field(default_factory=list)
    cited_event_ids: list[str] = Field(default_factory=list)
    explanation: str | None = None
    latency_ms: float = Field(ge=0.0)
    token_usage: TokenUsageRecord | None = None
    error_message: str | None = None
    raw_output: dict[str, Any] | None = None

    @field_validator("case_id")
    @classmethod
    def _validate_case_id(cls, value: str) -> str:
        return _require_non_blank(value, "case_id")

    @field_validator("ranked_services")
    @classmethod
    def _validate_ranked_services(cls, value: list[str]) -> list[str]:
        cleaned = [_require_non_blank(item, "ranked_services") for item in value]
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("ranked_services must not contain duplicates")
        return cleaned


class EvaluationSummary(BaseModel):
    """Aggregated evaluation metrics with explicit denominators and failure rates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n_incidents: int = Field(ge=0)
    n_succeeded: int = Field(ge=0)
    n_failed: int = Field(ge=0)
    structured_output_failure_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    top_1_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    top_3_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_reciprocal_rank: float | None = Field(default=None, ge=0.0, le=1.0)
    latency_ms: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_counts(self) -> EvaluationSummary:
        if self.n_succeeded + self.n_failed != self.n_incidents:
            raise ValueError("n_succeeded + n_failed must equal n_incidents")
        return self


class EvaluationResult(BaseModel):
    """Top-level versioned evaluation result artifact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = RESULT_SCHEMA_VERSION
    protocol_version: str = "1.1"
    run_id: str = Field(min_length=1)
    created_at_utc: str = Field(min_length=1)
    n_repeats: int = Field(default=1, ge=1)
    dataset: DatasetMetadata
    model_config_snapshot: ModelConfigSnapshot
    summary: EvaluationSummary
    predictions: list[IncidentPrediction] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @field_validator("schema_version", "protocol_version", "run_id", "created_at_utc")
    @classmethod
    def _validate_meta_strings(cls, value: str, info: Any) -> str:
        return _require_non_blank(value, info.field_name)


def save_evaluation_result(result: EvaluationResult, output_path: str | Path) -> Path:
    """Persist a schema-validated EvaluationResult as deterministic UTF-8 JSON."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        result.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    )
    target.write_text(payload + "\n", encoding="utf-8")
    return target


def load_evaluation_result(path: str | Path) -> EvaluationResult:
    """Load and schema-validate an EvaluationResult JSON artifact."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"evaluation result file does not exist: {source}")
    raw = json.loads(source.read_text(encoding="utf-8"))
    return EvaluationResult.model_validate(raw)


def export_result_json_schema() -> dict[str, Any]:
    """Return the JSON Schema for EvaluationResult."""
    return EvaluationResult.model_json_schema()
