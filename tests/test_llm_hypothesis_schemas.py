from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.llm.schemas import HypothesisResponse, RootCauseHypothesis


def valid_hypothesis(**overrides):
    values = {
        "hypothesis_id": "H-001",
        "candidate_event_id": "E-ROOT",
        "root_cause": "Database connection pool exhaustion",
        "explanation": "The database event is supported by an upstream dependency failure.",
        "cited_event_ids": ("E-ROOT", "E-SUPPORT", "E-CONTRA"),
        "supporting_event_ids": ("E-SUPPORT",),
        "contradicting_event_ids": ("E-CONTRA",),
        "uncertainty": "moderate",
    }
    values.update(overrides)
    return RootCauseHypothesis.model_validate(values)


def test_hypothesis_schema_accepts_candidate_relative_support_and_contradiction():
    result = valid_hypothesis()
    assert result.candidate_event_id == "E-ROOT"
    assert result.supporting_event_ids == ("E-SUPPORT",)
    assert result.contradicting_event_ids == ("E-CONTRA",)


def test_hypothesis_schema_rejects_duplicate_or_padded_event_ids():
    with pytest.raises(ValidationError, match="duplicate IDs"):
        valid_hypothesis(cited_event_ids=("E-ROOT", "E-ROOT"))
    with pytest.raises(ValidationError, match="surrounding whitespace"):
        valid_hypothesis(cited_event_ids=(" E-SUPPORT",))


def test_hypothesis_schema_rejects_support_not_in_citations():
    with pytest.raises(ValidationError, match="included in cited_event_ids"):
        valid_hypothesis(cited_event_ids=("E-ROOT",), supporting_event_ids=("E-SUPPORT",))


def test_hypothesis_schema_rejects_same_event_as_support_and_contradiction():
    with pytest.raises(ValidationError, match="both supporting and contradicting"):
        valid_hypothesis(
            cited_event_ids=("E-ROOT", "E-SUPPORT"),
            supporting_event_ids=("E-SUPPORT",),
            contradicting_event_ids=("E-SUPPORT",),
        )


def test_hypothesis_requires_at_least_one_classified_evidence_event():
    with pytest.raises(ValidationError, match="must classify at least one evidence event"):
        valid_hypothesis(
            cited_event_ids=("E-ROOT",),
            supporting_event_ids=(),
            contradicting_event_ids=(),
        )


def test_response_requires_hypotheses_for_generated_status():
    with pytest.raises(ValidationError, match="at least one hypothesis"):
        HypothesisResponse(incident_id="INC-1", status="generated", hypotheses=())


def test_insufficient_evidence_response_must_not_contain_hypotheses():
    hypothesis = valid_hypothesis()
    with pytest.raises(ValidationError, match="must not contain hypotheses"):
        HypothesisResponse(
            incident_id="INC-1", status="insufficient_evidence", hypotheses=(hypothesis,)
        )


def test_response_rejects_duplicate_hypothesis_ids():
    first = valid_hypothesis()
    second = valid_hypothesis(candidate_event_id="E-ROOT-2")
    with pytest.raises(ValidationError, match="hypothesis_id values must be unique"):
        HypothesisResponse(
            incident_id="INC-1", status="generated", hypotheses=(first, second)
        )
