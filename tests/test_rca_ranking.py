from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.evidence import (
    EvidenceBuilder,
    EvidenceLink,
    EvidenceType,
    EventStore,
)
from src.llm.schemas import HypothesisResponse
from src.rca import RankingWeights, rank_hypotheses
from src.verification import EvidenceVerifier


def _store() -> EventStore:
    return EventStore(
        [
            {
                "event_id": "candidate",
                "timestamp_iso": "2026-11-01T10:00:00+00:00",
                "severity": "ERROR",
                "service": "api",
                "message": "API request failed",
            },
            {
                "event_id": "support",
                "timestamp_iso": "2026-11-01T10:00:01+00:00",
                "severity": "ERROR",
                "service": "database",
                "message": "Database connection pool exhausted",
            },
            {
                "event_id": "counter",
                "timestamp_iso": "2026-11-01T10:00:02+00:00",
                "severity": "INFO",
                "service": "database",
                "message": "Database health probe succeeded",
            },
        ]
    )


def _build_case(*, include_support: bool = True, include_counter: bool = False):
    store = _store()
    links = []
    if include_support:
        links.append(
            EvidenceLink(
                source_event_id="candidate",
                target_event_id="support",
                candidate_event_id="candidate",
                evidence_type=EvidenceType.TEMPORAL,
                polarity="supporting",
                score=0.9,
                relation="precedes",
                metadata={"time_delta_seconds": 1.0},
            )
        )
    if include_counter:
        links.append(
            EvidenceLink(
                source_event_id="candidate",
                target_event_id="counter",
                candidate_event_id="candidate",
                evidence_type=EvidenceType.TEMPORAL,
                polarity="contradicting",
                score=0.6,
                relation="counterevidence",
                metadata={"time_delta_seconds": 2.0},
            )
        )
    package = EvidenceBuilder(store).build_package(
        "INC-1",
        ["candidate"],
        links,
        severity_scores={"candidate": 0.8},
    )
    cited = ["candidate"]
    supporting = []
    contradicting = []
    if include_support:
        cited.append("support")
        supporting.append("support")
    if include_counter and not include_support:
        cited.append("counter")
        contradicting.append("counter")
    # When support is present, counterevidence is intentionally left unacknowledged
    # for the partial-support test case.
    response = HypothesisResponse.model_validate(
        {
            "incident_id": "INC-1",
            "status": "generated",
            "hypotheses": [
                {
                    "hypothesis_id": "H-1",
                    "candidate_event_id": "candidate",
                    "root_cause": "Database connection pool exhaustion",
                    "explanation": "The database event precedes the API failure.",
                    "cited_event_ids": cited,
                    "supporting_event_ids": supporting,
                    "contradicting_event_ids": contradicting,
                    "uncertainty": "moderate",
                }
            ],
        }
    )
    report = EvidenceVerifier(store).verify(package, response)
    return package, response, report


def test_ranks_supported_hypothesis_with_explainable_score_components():
    package, response, report = _build_case()
    result = rank_hypotheses(package, response, report)

    assert result.status == "ranked"
    assert len(result.ranked_hypotheses) == 1
    ranked = result.ranked_hypotheses[0]
    assert ranked.rank == 1
    assert ranked.verification_status == "supported"
    assert ranked.eligible_for_recommendation is True
    assert ranked.feature_scores["temporal"] == pytest.approx(0.9)
    assert ranked.feature_scores["severity"] == pytest.approx(0.8)
    assert ranked.feature_scores["verification"] == 1.0
    assert sum(ranked.normalized_weights.values()) == pytest.approx(1.0)
    assert ranked.heuristic_score == pytest.approx(ranked.base_weighted_score)
    assert ranked.semantic_content_verified is False
    assert ranked.causal_truth_verified is False


def test_verified_counterevidence_reduces_partial_hypothesis_score():
    package, response, report = _build_case(include_counter=True)
    result = rank_hypotheses(package, response, report)
    ranked = result.ranked_hypotheses[0]

    assert ranked.verification_status == "partially_supported"
    assert ranked.contradiction_strength == pytest.approx(0.6)
    assert ranked.contradiction_penalty == pytest.approx(0.15)
    assert ranked.contradicting_relationship_count == 1
    assert ranked.eligible_for_recommendation is True
    assert "verified_counterevidence_penalty_applied" in ranked.ranking_notes


def test_missing_features_are_removed_and_remaining_weights_renormalized():
    package, response, report = _build_case()
    no_severity_package = EvidenceBuilder(_store()).build_package(
        "INC-1",
        ["candidate"],
        [
            EvidenceLink(
                source_event_id="candidate",
                target_event_id="support",
                candidate_event_id="candidate",
                evidence_type=EvidenceType.TEMPORAL,
                polarity="supporting",
                score=0.75,
                relation="precedes",
                metadata={"time_delta_seconds": 1.0},
            )
        ],
    )
    no_severity_report = EvidenceVerifier(_store()).verify(no_severity_package, response)
    result = rank_hypotheses(no_severity_package, response, no_severity_report)
    ranked = result.ranked_hypotheses[0]

    assert ranked.feature_scores["semantic"] is None
    assert ranked.feature_scores["dependency"] is None
    assert ranked.feature_scores["severity"] is None
    assert set(ranked.normalized_weights) == {"temporal", "verification"}
    assert sum(ranked.normalized_weights.values()) == pytest.approx(1.0)
    assert "missing_features_removed_and_active_weights_renormalized" in ranked.ranking_notes


def test_semantic_relationship_marked_unverifiable_does_not_add_semantic_score():
    store = _store()
    link = EvidenceLink(
        source_event_id="candidate",
        target_event_id="support",
        candidate_event_id="candidate",
        evidence_type=EvidenceType.SEMANTIC,
        polarity="supporting",
        score=0.99,
        relation="semantic_similarity",
        metadata={"similarity": 0.99},
    )
    package = EvidenceBuilder(store).build_package("INC-1", ["candidate"], [link])
    response = HypothesisResponse.model_validate(
        {
            "incident_id": "INC-1",
            "status": "generated",
            "hypotheses": [
                {
                    "hypothesis_id": "H-SEM",
                    "candidate_event_id": "candidate",
                    "root_cause": "Related semantic event",
                    "explanation": "The messages appear similar.",
                    "cited_event_ids": ["candidate", "support"],
                    "supporting_event_ids": ["support"],
                    "contradicting_event_ids": [],
                }
            ],
        }
    )
    report = EvidenceVerifier(store).verify(package, response)
    ranked = rank_hypotheses(package, response, report).ranked_hypotheses[0]

    assert ranked.unverifiable_relationship_count == 1
    assert ranked.feature_scores["semantic"] is None
    assert ranked.supporting_relationship_count == 0
    assert ranked.eligible_for_recommendation is False
    assert "unverifiable_relationships_excluded" in ranked.ranking_notes


def test_rejected_hypothesis_is_retained_but_never_recommended():
    package, response, _ = _build_case()
    altered = HypothesisResponse.model_validate(
        {
            "incident_id": "INC-1",
            "status": "generated",
            "hypotheses": [
                {
                    **response.hypotheses[0].model_dump(mode="json"),
                    "cited_event_ids": ["candidate", "support", "unknown"],
                }
            ],
        }
    )
    report = EvidenceVerifier(_store()).verify(package, altered)
    ranked = rank_hypotheses(package, altered, report).ranked_hypotheses[0]

    assert ranked.verification_status == "rejected"
    assert ranked.heuristic_score == 0.0
    assert ranked.eligible_for_recommendation is False


def test_ranking_rejects_mismatched_incident_ids():
    package, response, report = _build_case()
    mismatched = report.model_copy(update={"incident_id": "OTHER"})
    with pytest.raises(ValueError, match="incident_id must match"):
        rank_hypotheses(package, response, mismatched)


def test_ranking_rejects_missing_verification_hypothesis():
    package, response, report = _build_case()
    incomplete = report.model_copy(update={"hypotheses": ()})
    with pytest.raises(ValueError, match="hypothesis IDs do not match"):
        rank_hypotheses(package, response, incomplete)


def test_insufficient_evidence_returns_empty_ranking():
    store = _store()
    package = EvidenceBuilder(store).build_package("INC-1", ["candidate"], [])
    response = HypothesisResponse.model_validate(
        {
            "incident_id": "INC-1",
            "status": "insufficient_evidence",
            "hypotheses": [],
            "message": "No defensible hypothesis could be generated.",
        }
    )
    report = EvidenceVerifier(store).verify(package, response)
    result = rank_hypotheses(package, response, report)

    assert result.status == "insufficient_evidence"
    assert result.ranked_hypotheses == ()



def test_uncited_supporting_records_do_not_boost_hypothesis_score():
    store = _store()
    extra_support = {
        "event_id": "extra-support",
        "timestamp_iso": "2026-11-01T10:00:03+00:00",
        "severity": "ERROR",
        "service": "database",
        "message": "Additional database issue",
    }
    store = EventStore([*[
        {
            "event_id": event_id,
            "timestamp_iso": store.require(event_id).timestamp_iso,
            "severity": store.require(event_id).severity,
            "service": store.require(event_id).service,
            "message": store.require(event_id).message,
        }
        for event_id in ("candidate", "support", "counter")
    ], extra_support])
    links = [
        EvidenceLink(
            source_event_id="candidate",
            target_event_id="support",
            candidate_event_id="candidate",
            evidence_type=EvidenceType.TEMPORAL,
            polarity="supporting",
            score=0.9,
            relation="cited_support",
            metadata={"time_delta_seconds": 1.0},
        ),
        EvidenceLink(
            source_event_id="candidate",
            target_event_id="extra-support",
            candidate_event_id="candidate",
            evidence_type=EvidenceType.TEMPORAL,
            polarity="supporting",
            score=0.1,
            relation="uncited_support",
            metadata={"time_delta_seconds": 3.0},
        ),
    ]
    package = EvidenceBuilder(store).build_package("INC-1", ["candidate"], links)
    response = HypothesisResponse.model_validate(
        {
            "incident_id": "INC-1",
            "status": "generated",
            "hypotheses": [
                {
                    "hypothesis_id": "H-CITED-ONLY",
                    "candidate_event_id": "candidate",
                    "root_cause": "Database issue",
                    "explanation": "The cited database event supports the candidate.",
                    "cited_event_ids": ["candidate", "support"],
                    "supporting_event_ids": ["support"],
                    "contradicting_event_ids": [],
                }
            ],
        }
    )
    report = EvidenceVerifier(store).verify(package, response)
    ranked = rank_hypotheses(package, response, report).ranked_hypotheses[0]

    assert ranked.feature_scores["temporal"] == pytest.approx(0.9)
    assert ranked.supporting_relationship_count == 1

def test_invalid_all_zero_feature_weights_are_rejected():
    with pytest.raises(ValidationError, match="at least one feature weight"):
        RankingWeights(
            temporal=0.0,
            semantic=0.0,
            dependency=0.0,
            severity=0.0,
            verification=0.0,
        )



def test_ranks_multiple_candidates_by_score_with_deterministic_order():
    records = []
    links = []
    for candidate_id, support_id, second, score in (
        ("candidate-a", "support-a", 0, 0.9),
        ("candidate-b", "support-b", 2, 0.4),
    ):
        records.extend(
            [
                {
                    "event_id": candidate_id,
                    "timestamp_iso": f"2026-11-01T10:00:0{second}+00:00",
                    "severity": "ERROR",
                    "service": "api",
                    "message": f"Failure for {candidate_id}",
                },
                {
                    "event_id": support_id,
                    "timestamp_iso": f"2026-11-01T10:00:0{second + 1}+00:00",
                    "severity": "ERROR",
                    "service": "database",
                    "message": f"Supporting event for {candidate_id}",
                },
            ]
        )
        links.append(
            EvidenceLink(
                source_event_id=candidate_id,
                target_event_id=support_id,
                candidate_event_id=candidate_id,
                evidence_type=EvidenceType.TEMPORAL,
                polarity="supporting",
                score=score,
                relation="precedes",
                metadata={"time_delta_seconds": 1.0},
            )
        )
    store = EventStore(records)
    package = EvidenceBuilder(store).build_package(
        "INC-MULTI",
        ["candidate-a", "candidate-b"],
        links,
        severity_scores={"candidate-a": 0.9, "candidate-b": 0.3},
    )
    response = HypothesisResponse.model_validate(
        {
            "incident_id": "INC-MULTI",
            "status": "generated",
            "hypotheses": [
                {
                    "hypothesis_id": "H-B",
                    "candidate_event_id": "candidate-b",
                    "root_cause": "Cause B",
                    "explanation": "B has supporting evidence.",
                    "cited_event_ids": ["candidate-b", "support-b"],
                    "supporting_event_ids": ["support-b"],
                },
                {
                    "hypothesis_id": "H-A",
                    "candidate_event_id": "candidate-a",
                    "root_cause": "Cause A",
                    "explanation": "A has stronger supporting evidence.",
                    "cited_event_ids": ["candidate-a", "support-a"],
                    "supporting_event_ids": ["support-a"],
                },
            ],
        }
    )
    verification = EvidenceVerifier(store).verify(package, response)
    ranked = rank_hypotheses(package, response, verification).ranked_hypotheses

    assert [item.candidate_event_id for item in ranked] == ["candidate-a", "candidate-b"]
    assert ranked[0].heuristic_score > ranked[1].heuristic_score


def test_contradicted_hypothesis_is_retained_with_zero_score():
    package, _, _ = _build_case(include_support=False, include_counter=True)
    contradiction_only = HypothesisResponse.model_validate(
        {
            "incident_id": "INC-1",
            "status": "generated",
            "hypotheses": [
                {
                    "hypothesis_id": "H-CONTRADICTED",
                    "candidate_event_id": "candidate",
                    "root_cause": "Counterevent as cause",
                    "explanation": "Only the counterevidence is cited.",
                    "cited_event_ids": ["candidate", "counter"],
                    "supporting_event_ids": [],
                    "contradicting_event_ids": ["counter"],
                }
            ],
        }
    )
    report = EvidenceVerifier(_store()).verify(package, contradiction_only)
    ranked = rank_hypotheses(package, contradiction_only, report).ranked_hypotheses[0]

    assert ranked.verification_status == "contradicted"
    assert ranked.heuristic_score == 0.0
    assert ranked.eligible_for_recommendation is False

def test_equal_scores_use_stable_candidate_and_hypothesis_tie_breaking():
    package, response, report = _build_case()
    second_hypothesis = response.hypotheses[0].model_copy(
        update={"hypothesis_id": "H-0"}
    )
    two_hypotheses = response.model_copy(
        update={"hypotheses": (response.hypotheses[0], second_hypothesis)}
    )
    second_verification = report.hypotheses[0].model_copy(
        update={"hypothesis_id": "H-0"}
    )
    two_verifications = report.model_copy(
        update={"hypotheses": (report.hypotheses[0], second_verification)}
    )

    result = rank_hypotheses(package, two_hypotheses, two_verifications)
    assert [item.hypothesis_id for item in result.ranked_hypotheses] == ["H-0", "H-1"]
    assert [item.rank for item in result.ranked_hypotheses] == [1, 2]
