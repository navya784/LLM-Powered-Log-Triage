"""Strict output contracts for LLM-generated RCA hypotheses.

These models validate structure and event references supplied by the model.
They do not establish that a hypothesis is causally true; that requires the
separate deterministic evidence-verification stage.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _identifier(value: str, field_name: str) -> str:
    if not value or not value.strip():
        raise ValueError(f"{field_name} must not be blank")
    if value != value.strip():
        raise ValueError(f"{field_name} must not have surrounding whitespace")
    return value


def _unique_ids(values: tuple[str, ...], field_name: str) -> tuple[str, ...]:
    if len(values) != len(set(values)):
        raise ValueError(f"{field_name} must not contain duplicate IDs")
    return values


class RootCauseHypothesis(BaseModel):
    """One candidate-specific explanatory hypothesis returned by an LLM."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hypothesis_id: str = Field(min_length=1)
    candidate_event_id: str = Field(min_length=1)
    root_cause: str = Field(min_length=1, max_length=500)
    explanation: str = Field(min_length=1, max_length=4000)
    cited_event_ids: tuple[str, ...] = Field(min_length=1, max_length=100)
    supporting_event_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    contradicting_event_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=100)
    # This is a qualitative, model-reported uncertainty label, not calibrated confidence.
    uncertainty: Literal["low", "moderate", "high"] = "high"

    @field_validator("hypothesis_id", "candidate_event_id")
    @classmethod
    def validate_identifiers(cls, value: str, info) -> str:
        return _identifier(value, info.field_name)

    @field_validator("root_cause", "explanation")
    @classmethod
    def validate_text(cls, value: str, info) -> str:
        if not value.strip():
            raise ValueError(f"{info.field_name} must not be blank")
        return value.strip()

    @field_validator("cited_event_ids", "supporting_event_ids", "contradicting_event_ids")
    @classmethod
    def validate_event_id_lists(cls, values: tuple[str, ...], info) -> tuple[str, ...]:
        for value in values:
            _identifier(value, info.field_name)
        return _unique_ids(values, info.field_name)

    @model_validator(mode="after")
    def validate_citations(self) -> "RootCauseHypothesis":
        cited = set(self.cited_event_ids)
        supporting = set(self.supporting_event_ids)
        contradicting = set(self.contradicting_event_ids)
        if not supporting.issubset(cited):
            raise ValueError("supporting_event_ids must be included in cited_event_ids")
        if not contradicting.issubset(cited):
            raise ValueError("contradicting_event_ids must be included in cited_event_ids")
        if supporting.intersection(contradicting):
            raise ValueError("an event cannot be both supporting and contradicting")
        if not supporting and not contradicting:
            raise ValueError("a hypothesis must classify at least one evidence event")
        return self


class HypothesisResponse(BaseModel):
    """Top-level structured response for one incident evidence package."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    incident_id: str = Field(min_length=1)
    status: Literal["generated", "insufficient_evidence"]
    hypotheses: tuple[RootCauseHypothesis, ...] = Field(default_factory=tuple, max_length=50)
    message: str | None = Field(default=None, max_length=1000)

    @field_validator("incident_id")
    @classmethod
    def validate_incident_id(cls, value: str) -> str:
        return _identifier(value, "incident_id")

    @model_validator(mode="after")
    def validate_response_state(self) -> "HypothesisResponse":
        ids = [item.hypothesis_id for item in self.hypotheses]
        if len(ids) != len(set(ids)):
            raise ValueError("hypothesis_id values must be unique")
        if self.status == "generated" and not self.hypotheses:
            raise ValueError("generated status requires at least one hypothesis")
        if self.status == "insufficient_evidence" and self.hypotheses:
            raise ValueError("insufficient_evidence status must not contain hypotheses")
        if self.message is not None and not self.message.strip():
            raise ValueError("message must not be blank when supplied")
        return self
