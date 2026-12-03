from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from examples.demo_evidence_package import build_demo_package
from src.evidence import (
    CandidateEvidence,
    EvidenceBuilder,
    EvidenceItem,
    EvidenceLink,
    EvidencePackage,
    EvidenceType,
    EventSnapshot,
    EventStore,
)
from src.llm.schemas import HypothesisResponse
from src.verification import EvidenceVerifier, verify_hypotheses


def _event(event_id, second, *, service="api", timestamp=True, offset="+00:00"):
    ts = f"2026-10-11T10:00:{second:02d}{offset}" if timestamp else None
    return SimpleNamespace(
        event_id=event_id,
        timestamp_iso=ts,
        severity="ERROR",
        service=service,
        message=f"message-{event_id}",
        template=f"template-{event_id}",
        source_file="incident.log",
        line_number=second + 1,
    )


def _base(*, support=True, contradiction=False, support_type=EvidenceType.TEMPORAL,
          support_metadata=None, support_source="candidate", no_timestamp=False):
    candidate_ts = not no_timestamp
    events = [
        _event("candidate", 0, service="database", timestamp=candidate_ts),
        _event("support", 1, service="checkout"),
        _event("counter", 2, service="worker"),
    ]
    store = EventStore(events)
    links = []
    if support:
        source, target = ("candidate", "support") if support_source == "candidate" else ("support", "candidate")
        links.append(
            EvidenceLink(
                source_event_id=source,
                target_event_id=target,
                candidate_event_id="candidate",
                evidence_type=support_type,
                polarity="supporting",
                score=0.9,
                relation="test_relation",
                metadata=support_metadata or {},
            )
        )
    if contradiction:
        links.append(
            EvidenceLink(
                source_event_id="candidate",
                target_event_id="counter",
                candidate_event_id="candidate",
                evidence_type=EvidenceType.TEMPORAL,
                polarity="contradicting",
                score=0.7,
                relation="temporal_precedence",
                metadata={"time_delta_seconds": 2.0},
            )
        )
    package = EvidenceBuilder(store).build_package("INC-1", ["candidate"], links)
    return package, store


def _response(package, *, cited=("candidate", "support"), supporting=("support",),
              contradicting=(), candidate="candidate", incident="INC-1"):
    return HypothesisResponse.model_validate(
        {
            "incident_id": incident,
            "status": "generated",
            "hypotheses": [
                {
                    "hypothesis_id": "H-1",
                    "candidate_event_id": candidate,
                    "root_cause": "Database connection pool exhaustion",
                    "explanation": "The database event precedes the related checkout failure.",
                    "cited_event_ids": list(cited),
                    "supporting_event_ids": list(supporting),
                    "contradicting_event_ids": list(contradicting),
                    "uncertainty": "moderate",
                }
            ],
        }
    )


def test_verifies_supporting_temporal_relationship_and_explicitly_limits_claim_scope():
    package, store = _base()
    report = verify_hypotheses(package, _response(package), store)
    result = report.hypotheses[0]
    assert report.status == "verified"
    assert result.status == "supported"
    assert result.valid_cited_event_ids == ("candidate", "support")
    assert result.relationship_assessments[0].status == "valid"
    assert result.semantic_content_verified is False
    assert result.causal_truth_verified is False
    assert report.semantic_claims_verified is False
    assert result.text_claims[0].citation_scope == "hypothesis_level"


def test_unaddressed_counterevidence_prevents_supported_status():
    package, store = _base(contradiction=True)
    report = EvidenceVerifier(store).verify(package, _response(package),)
    result = report.hypotheses[0]
    assert result.status == "partially_supported"
    assert result.unaddressed_contradiction_event_ids == ("counter",)
    assert any(issue.code == "unaddressed_contradiction" for issue in result.issues)


def test_acknowledged_counterevidence_is_preserved_as_partial_support():
    package, store = _base(contradiction=True)
    response = _response(
        package,
        cited=("candidate", "support", "counter"),
        supporting=("support",),
        contradicting=("counter",),
    )
    report = EvidenceVerifier(store).verify(package, response)
    assert report.hypotheses[0].status == "partially_supported"
    assert report.hypotheses[0].contradicting_event_ids == ("counter",)


def test_contradiction_only_hypothesis_is_not_misreported_as_supported():
    package, store = _base(support=False, contradiction=True)
    response = _response(
        package,
        cited=("candidate", "counter"),
        supporting=(),
        contradicting=("counter",),
    )
    result = EvidenceVerifier(store).verify(package, response).hypotheses[0]
    assert result.status == "contradicted"


def test_rejects_citation_unknown_to_store_or_candidate_evidence():
    package, store = _base()
    response = _response(package, cited=("candidate", "support", "not-in-package"))
    result = EvidenceVerifier(store).verify(package, response).hypotheses[0]
    assert result.status == "rejected"
    assert result.invalid_cited_event_ids == ("not-in-package",)
    assert any(issue.code == "unsupported_citation" for issue in result.issues)


def test_rejects_wrong_polarity_classification():
    package, store = _base()
    response = _response(package, cited=("candidate", "support"), supporting=(), contradicting=("support",))
    result = EvidenceVerifier(store).verify(package, response).hypotheses[0]
    assert result.status == "rejected"
    assert any(issue.code == "contradiction_polarity_mismatch" for issue in result.issues)


def test_rejects_temporal_edge_whose_direction_disagrees_with_timestamps():
    package, store = _base(support_source="related")
    response = _response(package)
    result = EvidenceVerifier(store).verify(package, response).hypotheses[0]
    assert result.status == "rejected"
    assert any(issue.code == "temporal_direction_mismatch" for issue in result.issues)


def test_rejects_temporal_delta_that_disagrees_with_event_timestamps():
    package, store = _base(support_metadata={"time_delta_seconds": 99.0})
    result = EvidenceVerifier(store).verify(package, _response(package)).hypotheses[0]
    assert result.status == "rejected"
    assert any(issue.code == "temporal_delta_mismatch" for issue in result.issues)


def test_temporal_evidence_without_timestamp_is_unverifiable_not_valid():
    package, store = _base(no_timestamp=True)
    result = EvidenceVerifier(store).verify(package, _response(package)).hypotheses[0]
    assert result.status == "partially_supported"
    assert result.relationship_assessments[0].status == "unverifiable"
    assert any(issue.code == "temporal_timestamp_unavailable" for issue in result.issues)


def test_event_store_rejects_naive_temporal_timestamps_before_verification():
    # EventSnapshot is the canonical ingestion boundary and requires an explicit
    # UTC offset. The verifier must never receive a store containing naive times.
    events = [
        _event("candidate", 0, timestamp=True, offset=""),
        _event("support", 1, timestamp=True, offset=""),
    ]
    with pytest.raises(ValidationError, match="UTC offset"):
        EventStore(events)


def test_dependency_relationship_checks_service_direction_metadata():
    metadata = {
        "source_service": "checkout",
        "dependency_service": "database",
        "dependency_direction": "source_service_depends_on_target_service",
        "graph_relationship": "service_dependency",
    }
    package, store = _base(support_type=EvidenceType.DEPENDENCY, support_source="related", support_metadata=metadata)
    response = _response(package)
    result = EvidenceVerifier(store).verify(package, response).hypotheses[0]
    # The edge is intentionally support -> candidate: metadata says the related
    # checkout service depends on the candidate database service.
    assert result.relationship_assessments[0].status == "valid"


def test_rejects_dependency_metadata_with_wrong_service_direction():
    metadata = {
        "source_service": "database",
        "dependency_service": "checkout",
        "dependency_direction": "source_service_depends_on_target_service",
    }
    package, store = _base(support_type=EvidenceType.DEPENDENCY, support_source="related", support_metadata=metadata)
    result = EvidenceVerifier(store).verify(package, _response(package)).hypotheses[0]
    assert result.status == "rejected"
    assert any(issue.code == "dependency_source_service_mismatch" for issue in result.issues)


def test_dependency_without_direction_provenance_is_unverifiable():
    package, store = _base(support_type=EvidenceType.DEPENDENCY, support_source="related")
    result = EvidenceVerifier(store).verify(package, _response(package)).hypotheses[0]
    assert result.status == "partially_supported"
    assert result.relationship_assessments[0].status == "unverifiable"


def test_semantic_relationship_is_never_claimed_as_recomputed():
    package, store = _base(support_type=EvidenceType.SEMANTIC)
    result = EvidenceVerifier(store).verify(package, _response(package)).hypotheses[0]
    assert result.status == "partially_supported"
    assert result.relationship_assessments[0].status == "unverifiable"
    assert "semantic_relationship_not_recomputed" in result.relationship_assessments[0].issue_codes


def test_rejects_candidate_not_present_in_package():
    package, store = _base()
    response = _response(package, candidate="support")
    result = EvidenceVerifier(store).verify(package, response).hypotheses[0]
    assert result.status == "rejected"
    assert any(issue.code == "candidate_not_in_package" for issue in result.issues)


def test_rejects_candidate_snapshot_that_differs_from_canonical_event_store():
    package, store = _base()
    changed_store = EventStore([
        _event("candidate", 0, service="database"),
        _event("support", 1, service="checkout"),
        _event("counter", 2, service="worker"),
    ])
    # Preserve IDs/timestamps but change candidate message, simulating a stale package.
    changed_store = EventStore([
        SimpleNamespace(
            event_id="candidate", timestamp_iso="2026-10-11T10:00:00+00:00",
            severity="ERROR", service="database", message="changed message",
            template="template-candidate", source_file="incident.log", line_number=1,
        ),
        _event("support", 1, service="checkout"),
        _event("counter", 2, service="worker"),
    ])
    result = EvidenceVerifier(changed_store).verify(package, _response(package)).hypotheses[0]
    assert result.status == "rejected"
    assert any(issue.code == "candidate_snapshot_mismatch" for issue in result.issues)


def test_incident_id_mismatch_returns_rejected_report():
    package, store = _base()
    report = EvidenceVerifier(store).verify(package, _response(package, incident="OTHER"))
    assert report.status == "rejected"
    assert any(issue.code == "incident_id_mismatch" for issue in report.issues)


def test_explicit_insufficient_evidence_is_preserved():
    package, store = _base()
    response = HypothesisResponse(incident_id="INC-1", status="insufficient_evidence", hypotheses=())
    report = EvidenceVerifier(store).verify(package, response)
    assert report.status == "insufficient_evidence"
    assert report.summary.hypotheses_evaluated == 0


def test_verification_report_is_deterministic():
    package, store = _base(contradiction=True)
    response = _response(
        package,
        cited=("candidate", "support", "counter"),
        supporting=("support",),
        contradicting=("counter",),
    )
    verifier = EvidenceVerifier(store)
    assert verifier.verify(package, response).model_dump_json() == verifier.verify(package, response).model_dump_json()


def test_verifier_rejects_wrong_input_types():
    with pytest.raises(TypeError, match="event_store must"):
        EvidenceVerifier(object())  # type: ignore[arg-type]
    package, store = _base()
    with pytest.raises(TypeError, match="package must"):
        EvidenceVerifier(store).verify({}, _response(package))  # type: ignore[arg-type]


def test_event_store_rejects_mixed_timezone_awareness_at_ingestion():
    # Aware and naive values cannot coexist in the canonical store: the naive
    # timestamp is rejected by EventSnapshot validation before graph/evidence work.
    events = [
        _event("candidate", 0, timestamp=True, offset="+00:00"),
        _event("support", 1, timestamp=True, offset=""),
    ]
    with pytest.raises(ValidationError, match="UTC offset"):
        EventStore(events)


def test_oversized_temporal_delta_metadata_is_rejected_safely():
    package, store = _base(support_metadata={"time_delta_seconds": 10**1000})
    result = EvidenceVerifier(store).verify(package, _response(package)).hypotheses[0]
    assert result.status == "rejected"
    assert any(issue.code == "invalid_temporal_delta_metadata" for issue in result.issues)


def test_invalid_unreferenced_relationship_is_reported_as_warning_not_false_rejection():
    events = [
        _event("candidate", 0, service="database"),
        _event("support", 1, service="checkout"),
        _event("bad-but-unreferenced", 2, service="worker"),
    ]
    store = EventStore(events)
    links = [
        EvidenceLink(
            source_event_id="candidate", target_event_id="support",
            candidate_event_id="candidate", evidence_type=EvidenceType.TEMPORAL,
            polarity="supporting", score=0.9, relation="precedes",
            metadata={"time_delta_seconds": 1.0},
        ),
        EvidenceLink(
            source_event_id="bad-but-unreferenced", target_event_id="candidate",
            candidate_event_id="candidate", evidence_type=EvidenceType.TEMPORAL,
            polarity="supporting", score=0.5, relation="precedes",
            metadata={"time_delta_seconds": 999.0},
        ),
    ]
    package = EvidenceBuilder(store).build_package("INC-1", ["candidate"], links)
    response = _response(package, cited=("candidate", "support"), supporting=("support",))
    result = EvidenceVerifier(store).verify(package, response).hypotheses[0]
    assert result.status == "supported"
    assert any(issue.code == "temporal_delta_mismatch" and issue.severity == "warning" for issue in result.issues)


def test_rejects_evidence_reference_to_event_missing_from_event_store():
    candidate_snapshot = EventSnapshot(
        event_id="candidate", timestamp_iso="2026-10-11T10:00:00+00:00",
        severity="ERROR", service="database", message="database failed",
    )
    missing = EvidenceItem(
        candidate_event_id="candidate", event_id="missing",
        source_event_id="candidate", target_event_id="missing",
        evidence_type=EvidenceType.SEMANTIC, polarity="supporting", score=0.8,
        relation="similar_template",
    )
    candidate = CandidateEvidence(
        candidate_event_id="candidate", candidate=candidate_snapshot,
        supporting_events=("missing",), contradicting_events=(), evidence_items=(missing,),
        semantic_score=0.8,
    )
    package = EvidencePackage(incident_id="INC-1", candidates=(candidate,))
    store = EventStore([_event("candidate", 0, service="database")])
    response = _response(package, cited=("candidate", "missing"), supporting=("missing",))
    result = EvidenceVerifier(store).verify(package, response).hypotheses[0]
    assert result.status == "rejected"
    assert "missing" in result.invalid_cited_event_ids
    assert any(issue.code == "unknown_event_reference" for issue in result.issues)
