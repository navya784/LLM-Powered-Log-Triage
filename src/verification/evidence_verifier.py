"""Deterministic validation of LLM hypothesis references against incident evidence.

This module verifies event identity, candidate scope, evidence polarity and the
structural consistency of selected temporal/dependency relationships. It does
not judge whether unrestricted natural-language claims are semantically true,
nor does it establish causality.
"""
from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.evidence import EvidencePackage, EventStore, EvidenceType
from src.evidence.schemas import CandidateEvidence, EvidenceItem
from src.llm.schemas import HypothesisResponse, RootCauseHypothesis

VERIFIER_VERSION = "member3-evidence-verifier-v1"


class VerificationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    severity: Literal["info", "warning", "error"]
    message: str
    event_ids: tuple[str, ...] = Field(default_factory=tuple)


class RelationshipAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: str
    source_event_id: str
    target_event_id: str
    evidence_type: Literal["temporal", "semantic", "dependency"]
    polarity: Literal["supporting", "contradicting"]
    status: Literal["valid", "unverifiable", "invalid"]
    checks: tuple[str, ...] = Field(default_factory=tuple)
    issue_codes: tuple[str, ...] = Field(default_factory=tuple)


class TextClaimReferenceAssessment(BaseModel):
    """Reference-level status for a text field, not semantic fact checking."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    field_name: Literal["root_cause", "explanation"]
    text: str
    citation_scope: Literal["hypothesis_level"] = "hypothesis_level"
    reference_status: Literal[
        "supported", "partially_supported", "contradicted", "insufficient_evidence", "rejected"
    ]
    semantic_content_verified: Literal[False] = False


class HypothesisVerification(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    hypothesis_id: str
    candidate_event_id: str
    status: Literal[
        "supported", "partially_supported", "contradicted", "insufficient_evidence", "rejected"
    ]
    cited_event_ids: tuple[str, ...]
    valid_cited_event_ids: tuple[str, ...]
    invalid_cited_event_ids: tuple[str, ...]
    supporting_event_ids: tuple[str, ...]
    contradicting_event_ids: tuple[str, ...]
    unaddressed_contradiction_event_ids: tuple[str, ...]
    relationship_assessments: tuple[RelationshipAssessment, ...]
    text_claims: tuple[TextClaimReferenceAssessment, ...]
    issues: tuple[VerificationIssue, ...]
    semantic_content_verified: Literal[False] = False
    causal_truth_verified: Literal[False] = False


class EvidenceVerificationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    hypotheses_evaluated: int = Field(ge=0)
    supported: int = Field(ge=0)
    partially_supported: int = Field(ge=0)
    contradicted: int = Field(ge=0)
    insufficient_evidence: int = Field(ge=0)
    rejected: int = Field(ge=0)


class EvidenceVerificationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = 1
    verifier_version: str = VERIFIER_VERSION
    incident_id: str
    status: Literal["verified", "partially_verified", "contradicted", "insufficient_evidence", "rejected"]
    summary: EvidenceVerificationSummary
    hypotheses: tuple[HypothesisVerification, ...] = Field(default_factory=tuple)
    issues: tuple[VerificationIssue, ...] = Field(default_factory=tuple)
    semantic_claims_verified: Literal[False] = False
    causal_truth_verified: Literal[False] = False
    scope_note: str = (
        "This report validates event references, candidate scope, evidence polarity, and selected "
        "temporal/dependency metadata. It does not semantically fact-check free-text explanations "
        "or prove causality. Semantic evidence links remain unverifiable without their original "
        "embedding/model provenance and independent recomputation."
    )


def _parse_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError):
        return None


def _same_snapshot(left: Any, right: Any) -> bool:
    return left.model_dump(mode="json") == right.model_dump(mode="json")


def _assessment_for_item(
    item: EvidenceItem,
    candidate_id: str,
    event_store: EventStore,
) -> RelationshipAssessment:
    checks: list[str] = []
    issue_codes: list[str] = []
    invalid = False
    unverifiable = False

    source = event_store.get(item.source_event_id)
    target = event_store.get(item.target_event_id)
    related = event_store.get(item.event_id)
    candidate = event_store.get(candidate_id)

    missing_ids = [
        event_id
        for event_id, event in (
            (item.source_event_id, source),
            (item.target_event_id, target),
            (item.event_id, related),
            (candidate_id, candidate),
        )
        if event is None
    ]
    if missing_ids:
        invalid = True
        issue_codes.append("unknown_event_reference")
        checks.append("one_or_more_event_ids_are_absent_from_event_store")
    else:
        checks.append("candidate_and_relationship_event_ids_exist")

    if item.candidate_event_id != candidate_id:
        invalid = True
        issue_codes.append("candidate_scope_mismatch")
        checks.append("evidence_item_candidate_scope_matches_hypothesis")

    if source is not None and target is not None and related is not None:
        if item.event_id not in {item.source_event_id, item.target_event_id}:
            invalid = True
            issue_codes.append("relationship_endpoint_mismatch")
        elif item.event_id == candidate_id:
            invalid = True
            issue_codes.append("related_event_is_candidate")
        else:
            checks.append("related_event_is_the_non_candidate_endpoint")

    if item.evidence_type == EvidenceType.TEMPORAL and source is not None and target is not None:
        source_ts = _parse_timestamp(source.timestamp_iso)
        target_ts = _parse_timestamp(target.timestamp_iso)
        if source_ts is None or target_ts is None:
            unverifiable = True
            issue_codes.append("temporal_timestamp_unavailable")
            checks.append("temporal_direction_cannot_be_checked_without_both_timestamps")
        elif (source_ts.utcoffset() is None) != (target_ts.utcoffset() is None):
            invalid = True
            issue_codes.append("temporal_timezone_awareness_mismatch")
            checks.append("source_and_target_timezone_awareness_must_match")
        elif source_ts.utcoffset() is None and target_ts.utcoffset() is None:
            unverifiable = True
            issue_codes.append("temporal_timezone_missing")
            checks.append("naive_timestamps_do_not_establish_a_timezone_safe_order")
        elif source_ts > target_ts:
            invalid = True
            issue_codes.append("temporal_direction_mismatch")
            checks.append("source_timestamp_must_not_be_later_than_target_timestamp")
        else:
            checks.append("temporal_edge_direction_matches_event_timestamps")

        delta = item.metadata.get("time_delta_seconds")
        if delta is not None and source_ts is not None and target_ts is not None:
            same_awareness = (source_ts.utcoffset() is None) == (target_ts.utcoffset() is None)
            if not same_awareness:
                # The timezone-awareness mismatch was already reported above.
                # Avoid subtracting incomparable datetimes here.
                checks.append("recorded_time_delta_not_checked_due_to_timezone_mismatch")
            elif isinstance(delta, bool) or not isinstance(delta, (int, float)):
                invalid = True
                issue_codes.append("invalid_temporal_delta_metadata")
            else:
                try:
                    numeric_delta = float(delta)
                except (OverflowError, TypeError, ValueError):
                    numeric_delta = math.inf
                if not math.isfinite(numeric_delta):
                    invalid = True
                    issue_codes.append("invalid_temporal_delta_metadata")
                else:
                    actual_delta = (target_ts - source_ts).total_seconds()
                    if not math.isclose(numeric_delta, actual_delta, rel_tol=1e-6, abs_tol=1e-6):
                        invalid = True
                        issue_codes.append("temporal_delta_mismatch")
                    checks.append("recorded_time_delta_matches_event_timestamps")

    elif item.evidence_type == EvidenceType.DEPENDENCY and source is not None and target is not None:
        source_service = source.service
        target_service = target.service
        if not source_service or not target_service:
            unverifiable = True
            issue_codes.append("dependency_service_unavailable")
            checks.append("dependency_service_direction_cannot_be_checked")
        elif source_service == target_service:
            invalid = True
            issue_codes.append("dependency_same_service")
            checks.append("dependency_endpoints_must_represent_distinct_services")
        else:
            checks.append("dependency_endpoints_represent_distinct_services")

        metadata_source = item.metadata.get("source_service")
        metadata_target = item.metadata.get("dependency_service")
        metadata_direction = item.metadata.get("dependency_direction")
        if metadata_source is not None and metadata_source != source_service:
            invalid = True
            issue_codes.append("dependency_source_service_mismatch")
        if metadata_target is not None and metadata_target != target_service:
            invalid = True
            issue_codes.append("dependency_target_service_mismatch")
        if metadata_direction is not None:
            expected_direction = "source_service_depends_on_target_service"
            if metadata_direction != expected_direction:
                invalid = True
                issue_codes.append("dependency_direction_metadata_invalid")
            else:
                checks.append("dependency_direction_metadata_matches_contract")
        else:
            unverifiable = True
            issue_codes.append("dependency_direction_unavailable")
            checks.append("dependency_graph_direction_not_independently_available")

    elif item.evidence_type == EvidenceType.SEMANTIC:
        # Event identity is checked above, but similarity cannot be recomputed from
        # the evidence package alone; model/version/embedding artifacts are needed.
        unverifiable = True
        issue_codes.append("semantic_relationship_not_recomputed")
        checks.append("semantic_similarity_requires_original_embedding_provenance")

    if invalid:
        status: Literal["valid", "unverifiable", "invalid"] = "invalid"
    elif unverifiable:
        status = "unverifiable"
    else:
        status = "valid"

    return RelationshipAssessment(
        event_id=item.event_id,
        source_event_id=item.source_event_id,
        target_event_id=item.target_event_id,
        evidence_type=item.evidence_type.value,
        polarity=item.polarity,
        status=status,
        checks=tuple(checks),
        issue_codes=tuple(dict.fromkeys(issue_codes)),
    )


class EvidenceVerifier:
    """Verify hypotheses against an immutable package and canonical EventStore."""

    def __init__(self, event_store: EventStore) -> None:
        if not isinstance(event_store, EventStore):
            raise TypeError("event_store must be an EventStore")
        self.event_store = event_store

    def verify(
        self,
        package: EvidencePackage,
        response: HypothesisResponse,
    ) -> EvidenceVerificationReport:
        if not isinstance(package, EvidencePackage):
            raise TypeError("package must be an EvidencePackage")
        if not isinstance(response, HypothesisResponse):
            raise TypeError("response must be a HypothesisResponse")

        if response.incident_id != package.incident_id:
            report_issues = [
                VerificationIssue(
                    code="incident_id_mismatch",
                    severity="error",
                    message="Hypothesis response incident_id does not match the evidence package.",
                )
            ]
            return self._report(package.incident_id, "rejected", (), report_issues)

        if response.status == "insufficient_evidence":
            return self._report(package.incident_id, "insufficient_evidence", (), [])

        package_candidates = {item.candidate_event_id: item for item in package.candidates}
        results = tuple(
            self._verify_hypothesis(hypothesis, package_candidates)
            for hypothesis in response.hypotheses
        )
        if any(item.status == "rejected" for item in results):
            status = "rejected"
        elif any(item.status == "contradicted" for item in results) and not any(
            item.status in {"supported", "partially_supported"} for item in results
        ):
            status = "contradicted"
        elif results and all(item.status == "supported" for item in results):
            status = "verified"
        elif results:
            status = "partially_verified"
        else:
            status = "insufficient_evidence"
        return self._report(package.incident_id, status, results, [])

    def _verify_hypothesis(
        self,
        hypothesis: RootCauseHypothesis,
        package_candidates: dict[str, CandidateEvidence],
    ) -> HypothesisVerification:
        issues: list[VerificationIssue] = []
        candidate = package_candidates.get(hypothesis.candidate_event_id)
        if candidate is None:
            issues.append(
                VerificationIssue(
                    code="candidate_not_in_package",
                    severity="error",
                    message="Hypothesis candidate is not present in this incident's evidence package.",
                    event_ids=(hypothesis.candidate_event_id,),
                )
            )
            return self._hypothesis_result(hypothesis, "rejected", (), (), (), issues)

        candidate_snapshot = self.event_store.get(hypothesis.candidate_event_id)
        if candidate_snapshot is None:
            issues.append(
                VerificationIssue(
                    code="candidate_not_in_event_store",
                    severity="error",
                    message="Hypothesis candidate is absent from the canonical EventStore.",
                    event_ids=(hypothesis.candidate_event_id,),
                )
            )
        elif not _same_snapshot(candidate.candidate, candidate_snapshot):
            issues.append(
                VerificationIssue(
                    code="candidate_snapshot_mismatch",
                    severity="error",
                    message="Candidate snapshot differs from the canonical EventStore record.",
                    event_ids=(hypothesis.candidate_event_id,),
                )
            )

        relationship_assessments = tuple(
            _assessment_for_item(item, hypothesis.candidate_event_id, self.event_store)
            for item in candidate.evidence_items
        )
        assessment_by_event: dict[str, list[RelationshipAssessment]] = {}
        for assessment in relationship_assessments:
            assessment_by_event.setdefault(assessment.event_id, []).append(assessment)
            relied_on = (
                assessment.event_id in hypothesis.cited_event_ids
                or assessment.event_id in hypothesis.supporting_event_ids
                or assessment.event_id in hypothesis.contradicting_event_ids
            )
            for code in assessment.issue_codes:
                issues.append(
                    VerificationIssue(
                        code=code,
                        severity="error" if assessment.status == "invalid" and relied_on else "warning",
                        message=f"Evidence relationship for event {assessment.event_id!r}: {code}.",
                        event_ids=(hypothesis.candidate_event_id, assessment.event_id),
                    )
                )

        allowed_related_ids = set(assessment_by_event)
        candidate_id = hypothesis.candidate_event_id
        invalid_cited: set[str] = set()
        valid_cited: set[str] = set()
        for event_id in hypothesis.cited_event_ids:
            if event_id == candidate_id and candidate_id in self.event_store:
                valid_cited.add(event_id)
            elif event_id not in self.event_store or event_id not in allowed_related_ids:
                invalid_cited.add(event_id)
                issues.append(
                    VerificationIssue(
                        code="unsupported_citation",
                        severity="error",
                        message=(
                            f"Cited event {event_id!r} is not a known event linked to this "
                            "candidate in the supplied evidence package."
                        ),
                        event_ids=(candidate_id, event_id),
                    )
                )
            else:
                assessments = assessment_by_event[event_id]
                if any(item.status == "invalid" for item in assessments):
                    invalid_cited.add(event_id)
                else:
                    valid_cited.add(event_id)

        available_support = {
            item.event_id for item in candidate.evidence_items if item.polarity == "supporting"
        }
        available_contradiction = {
            item.event_id for item in candidate.evidence_items if item.polarity == "contradicting"
        }
        hypothesis_support = set(hypothesis.supporting_event_ids)
        hypothesis_contradiction = set(hypothesis.contradicting_event_ids)

        invalid_classifications: set[str] = set()
        for event_id in hypothesis_support - available_support:
            invalid_classifications.add(event_id)
            issues.append(
                VerificationIssue(
                    code="support_polarity_mismatch",
                    severity="error",
                    message=f"Event {event_id!r} is not marked supporting for this candidate.",
                    event_ids=(candidate_id, event_id),
                )
            )
        for event_id in hypothesis_contradiction - available_contradiction:
            invalid_classifications.add(event_id)
            issues.append(
                VerificationIssue(
                    code="contradiction_polarity_mismatch",
                    severity="error",
                    message=f"Event {event_id!r} is not marked contradicting for this candidate.",
                    event_ids=(candidate_id, event_id),
                )
            )

        invalid_relationship_ids = {
            assessment.event_id
            for assessment in relationship_assessments
            if assessment.status == "invalid"
        }
        # Invalid relationship records are reported, but they must not be counted
        # as usable support or counterevidence in the hypothesis status.
        usable_support = available_support - invalid_relationship_ids
        usable_contradiction = available_contradiction - invalid_relationship_ids
        conflict_ids = usable_support.intersection(usable_contradiction)
        for event_id in sorted(conflict_ids):
            issues.append(
                VerificationIssue(
                    code="conflicting_evidence_polarity",
                    severity="warning",
                    message=(
                        f"Event {event_id!r} has both supporting and contradicting evidence "
                        "records for this candidate; the conflict is preserved."
                    ),
                    event_ids=(candidate_id, event_id),
                )
            )

        unaddressed_contradictions = usable_contradiction - hypothesis_contradiction
        for event_id in sorted(unaddressed_contradictions):
            issues.append(
                VerificationIssue(
                    code="unaddressed_contradiction",
                    severity="warning",
                    message=f"Contradicting evidence event {event_id!r} was not acknowledged by the hypothesis.",
                    event_ids=(candidate_id, event_id),
                )
            )

        unverifiable_relationship_ids = {
            assessment.event_id
            for assessment in relationship_assessments
            if assessment.status == "unverifiable"
        }
        invalid_cited.update(hypothesis_support.intersection(invalid_relationship_ids))
        invalid_cited.update(hypothesis_contradiction.intersection(invalid_relationship_ids))
        valid_cited.difference_update(invalid_cited)

        has_valid_support = bool(
            (hypothesis_support - invalid_classifications - invalid_relationship_ids)
            & valid_cited
        )
        has_valid_contradiction = bool(
            (hypothesis_contradiction - invalid_classifications - invalid_relationship_ids)
            & valid_cited
        )
        cited_unverifiable = (hypothesis_support | hypothesis_contradiction) & unverifiable_relationship_ids

        if invalid_cited or invalid_classifications or any(
            issue.severity == "error" for issue in issues
        ):
            status = "rejected"
        elif has_valid_support and (
            has_valid_contradiction
            or unaddressed_contradictions
            or conflict_ids
            or cited_unverifiable
        ):
            status = "partially_supported"
        elif has_valid_support:
            status = "supported"
        elif has_valid_contradiction:
            status = "contradicted"
        else:
            status = "insufficient_evidence"

        return self._hypothesis_result(
            hypothesis,
            status,
            relationship_assessments,
            tuple(sorted(valid_cited)),
            tuple(sorted(invalid_cited)),
            issues,
            unaddressed_contradiction_ids=tuple(sorted(unaddressed_contradictions)),
        )

    @staticmethod
    def _hypothesis_result(
        hypothesis: RootCauseHypothesis,
        status: str,
        assessments: tuple[RelationshipAssessment, ...],
        valid_cited: tuple[str, ...],
        invalid_cited: tuple[str, ...],
        issues: list[VerificationIssue],
        *,
        unaddressed_contradiction_ids: tuple[str, ...] = (),
    ) -> HypothesisVerification:
        text_claims = (
            TextClaimReferenceAssessment(
                field_name="root_cause",
                text=hypothesis.root_cause,
                reference_status=status,
            ),
            TextClaimReferenceAssessment(
                field_name="explanation",
                text=hypothesis.explanation,
                reference_status=status,
            ),
        )
        return HypothesisVerification(
            hypothesis_id=hypothesis.hypothesis_id,
            candidate_event_id=hypothesis.candidate_event_id,
            status=status,  # type: ignore[arg-type]
            cited_event_ids=hypothesis.cited_event_ids,
            valid_cited_event_ids=valid_cited,
            invalid_cited_event_ids=invalid_cited,
            supporting_event_ids=hypothesis.supporting_event_ids,
            contradicting_event_ids=hypothesis.contradicting_event_ids,
            unaddressed_contradiction_event_ids=unaddressed_contradiction_ids,
            relationship_assessments=assessments,
            text_claims=text_claims,
            issues=tuple(issues),
        )

    @staticmethod
    def _report(
        incident_id: str,
        status: str,
        hypotheses: tuple[HypothesisVerification, ...],
        issues: list[VerificationIssue],
    ) -> EvidenceVerificationReport:
        counts = {
            "supported": sum(item.status == "supported" for item in hypotheses),
            "partially_supported": sum(item.status == "partially_supported" for item in hypotheses),
            "contradicted": sum(item.status == "contradicted" for item in hypotheses),
            "insufficient_evidence": sum(item.status == "insufficient_evidence" for item in hypotheses),
            "rejected": sum(item.status == "rejected" for item in hypotheses),
        }
        return EvidenceVerificationReport(
            incident_id=incident_id,
            status=status,  # type: ignore[arg-type]
            summary=EvidenceVerificationSummary(
                hypotheses_evaluated=len(hypotheses),
                **counts,
            ),
            hypotheses=hypotheses,
            issues=tuple(issues),
        )


def verify_hypotheses(
    package: EvidencePackage,
    response: HypothesisResponse,
    event_store: EventStore,
) -> EvidenceVerificationReport:
    """Convenience function for a one-shot verification run."""
    return EvidenceVerifier(event_store).verify(package, response)
