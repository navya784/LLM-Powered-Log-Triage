"""Deterministic, explainable ranking of verified RCA hypotheses.

Scores are heuristic ranking aids, not probabilities, calibrated confidence, or
proof of causality. Only relationships marked ``valid`` by the evidence verifier
contribute to evidence-type scores or contradiction penalties.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.evidence import EvidencePackage, EvidenceType
from src.evidence.schemas import CandidateEvidence, EvidenceItem
from src.llm.schemas import HypothesisResponse
from src.verification import EvidenceVerificationReport, HypothesisVerification

RANKER_VERSION = "member3-rca-ranker-v1"

# This is a transparent policy mapping, not a learned or empirically calibrated
# probability. It deliberately keeps rejected/contradicted hypotheses at zero.
VERIFICATION_SCORES: dict[str, float] = {
    "supported": 1.0,
    "partially_supported": 0.65,
    "insufficient_evidence": 0.0,
    "contradicted": 0.0,
    "rejected": 0.0,
}


class RankingWeights(BaseModel):
    """Non-negative feature weights; active weights are renormalized per item."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    temporal: float = Field(default=0.20, strict=True, ge=0.0, le=1.0, allow_inf_nan=False)
    semantic: float = Field(default=0.15, strict=True, ge=0.0, le=1.0, allow_inf_nan=False)
    dependency: float = Field(default=0.20, strict=True, ge=0.0, le=1.0, allow_inf_nan=False)
    severity: float = Field(default=0.10, strict=True, ge=0.0, le=1.0, allow_inf_nan=False)
    verification: float = Field(default=0.35, strict=True, ge=0.0, le=1.0, allow_inf_nan=False)
    contradiction_penalty_weight: float = Field(
        default=0.25, strict=True, ge=0.0, le=1.0, allow_inf_nan=False
    )

    @model_validator(mode="after")
    def require_positive_feature_weight(self) -> "RankingWeights":
        if sum(
            getattr(self, name)
            for name in ("temporal", "semantic", "dependency", "severity", "verification")
        ) <= 0:
            raise ValueError("at least one feature weight must be greater than zero")
        return self

    def feature_weight_map(self) -> dict[str, float]:
        return {
            "temporal": self.temporal,
            "semantic": self.semantic,
            "dependency": self.dependency,
            "severity": self.severity,
            "verification": self.verification,
        }


class RankedHypothesis(BaseModel):
    """One hypothesis with score decomposition and explicit eligibility."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rank: int = Field(ge=1)
    hypothesis_id: str
    candidate_event_id: str
    root_cause: str
    verification_status: Literal[
        "supported", "partially_supported", "contradicted", "insufficient_evidence", "rejected"
    ]
    heuristic_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    base_weighted_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    feature_scores: dict[str, float | None]
    normalized_weights: dict[str, float]
    contradiction_strength: float | None = Field(default=None, ge=0.0, le=1.0)
    contradiction_penalty: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    verification_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    evidence_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    supporting_relationship_count: int = Field(ge=0)
    contradicting_relationship_count: int = Field(ge=0)
    unverifiable_relationship_count: int = Field(ge=0)
    invalid_relationship_count: int = Field(ge=0)
    unassessed_relationship_count: int = Field(ge=0)
    uncited_supporting_relationship_count: int = Field(ge=0)
    valid_cited_event_count: int = Field(ge=0)
    eligible_for_recommendation: bool
    ranking_notes: tuple[str, ...] = Field(default_factory=tuple)
    semantic_content_verified: Literal[False] = False
    causal_truth_verified: Literal[False] = False


class RCARankingResult(BaseModel):
    """Incident-level ranked hypotheses with reproducibility metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = 1
    ranker_version: str = RANKER_VERSION
    incident_id: str
    status: Literal["ranked", "insufficient_evidence"]
    weights: RankingWeights
    ranked_hypotheses: tuple[RankedHypothesis, ...] = Field(default_factory=tuple)
    scope_note: str = (
        "heuristic_score is a deterministic ranking aid, not a probability or calibrated confidence. "
        "Only relationships marked valid by the evidence verifier contribute to evidence features. "
        "The ranking does not semantically verify free-text claims or prove causality."
    )


def _relationship_key(
    item: EvidenceItem,
) -> tuple[str, str, str, str, str]:
    return (
        item.event_id,
        item.source_event_id,
        item.target_event_id,
        item.evidence_type.value,
        item.polarity,
    )


def _verification_index(
    report: EvidenceVerificationReport,
) -> dict[str, HypothesisVerification]:
    indexed: dict[str, HypothesisVerification] = {}
    for item in report.hypotheses:
        if item.hypothesis_id in indexed:
            raise ValueError(f"verification report has duplicate hypothesis_id {item.hypothesis_id!r}")
        indexed[item.hypothesis_id] = item
    return indexed


def _assessment_status_index(
    verification: HypothesisVerification,
) -> dict[tuple[str, str, str, str, str], str]:
    indexed: dict[tuple[str, str, str, str, str], str] = {}
    for item in verification.relationship_assessments:
        key = (
            item.event_id,
            item.source_event_id,
            item.target_event_id,
            item.evidence_type,
            item.polarity,
        )
        previous = indexed.get(key)
        if previous is not None and previous != item.status:
            raise ValueError("verification report has conflicting statuses for one relationship")
        indexed[key] = item.status
    return indexed


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _rank_one(
    candidate: CandidateEvidence,
    hypothesis,
    verification: HypothesisVerification,
    weights: RankingWeights,
) -> dict:
    assessment_status = _assessment_status_index(verification)
    feature_values: dict[str, list[float]] = defaultdict(list)
    supporting_count = 0
    contradicting_count = 0
    unverifiable_count = 0
    cited_ids = set(verification.valid_cited_event_ids)
    classified_support_ids = set(verification.supporting_event_ids)
    invalid_count = 0
    unassessed_count = 0
    uncited_support_count = 0
    assessed_count = 0

    for item in candidate.evidence_items:
        status = assessment_status.get(_relationship_key(item))
        if status is None:
            # Missing verification records are not silently trusted.
            unassessed_count += 1
            continue
        assessed_count += 1
        if status == "unverifiable":
            unverifiable_count += 1
            continue
        if status == "invalid":
            invalid_count += 1
            continue
        if status != "valid":
            raise ValueError(f"unknown relationship assessment status: {status!r}")

        if item.polarity == "supporting":
            # A hypothesis earns support only from valid evidence it actually cited.
            # Other supporting records in the package remain available to audit but
            # must not improve this hypothesis score silently.
            if item.event_id in cited_ids and item.event_id in classified_support_ids:
                supporting_count += 1
                feature_values[item.evidence_type.value].append(float(item.score))
            else:
                uncited_support_count += 1
        else:
            # Valid counterevidence is penalized even when the LLM failed to cite it;
            # omission is not a way to avoid contradictory evidence.
            contradicting_count += 1

    feature_scores: dict[str, float | None] = {
        "temporal": _mean(feature_values[EvidenceType.TEMPORAL.value]),
        "semantic": _mean(feature_values[EvidenceType.SEMANTIC.value]),
        "dependency": _mean(feature_values[EvidenceType.DEPENDENCY.value]),
        "severity": (
            float(candidate.severity_score) if candidate.severity_score is not None else None
        ),
        "verification": VERIFICATION_SCORES[verification.status],
    }

    contradiction_scores = [
        float(item.score)
        for item in candidate.evidence_items
        if item.polarity == "contradicting"
        and assessment_status.get(_relationship_key(item)) == "valid"
    ]
    contradiction_strength = _mean(contradiction_scores)

    configured_weights = weights.feature_weight_map()
    active_weights = {
        name: weight
        for name, weight in configured_weights.items()
        if weight > 0 and feature_scores[name] is not None
    }
    active_total = sum(active_weights.values())
    normalized_weights = (
        {name: value / active_total for name, value in active_weights.items()}
        if active_total > 0
        else {}
    )
    base_score = sum(
        float(feature_scores[name]) * normalized_weights[name]
        for name in normalized_weights
    ) if normalized_weights else 0.0

    contradiction_penalty = (
        weights.contradiction_penalty_weight * contradiction_strength
        if contradiction_strength is not None
        else 0.0
    )
    adjusted_score = max(0.0, min(1.0, base_score - contradiction_penalty))
    # A rejected or contradicted hypothesis is retained for auditability but
    # cannot receive a positive recommendation score.
    if verification.status in {"rejected", "contradicted", "insufficient_evidence"}:
        final_score = 0.0
    else:
        final_score = adjusted_score

    total_relationships = len(candidate.evidence_items)
    coverage = assessed_count / total_relationships if total_relationships else None
    notes: list[str] = []
    if unverifiable_count:
        notes.append("unverifiable_relationships_excluded")
    if invalid_count:
        notes.append("invalid_relationships_excluded")
    if unassessed_count:
        notes.append("unassessed_relationships_excluded")
    if uncited_support_count:
        notes.append("uncited_or_unclassified_supporting_relationships_excluded")
    if contradiction_strength is not None:
        notes.append("verified_counterevidence_penalty_applied")
    if len(active_weights) < sum(value > 0 for value in configured_weights.values()):
        notes.append("missing_features_removed_and_active_weights_renormalized")
    if verification.status == "partially_supported":
        notes.append("partial_verification_status_retained")
    if not normalized_weights:
        notes.append("no_scored_features_available")

    return {
        "hypothesis_id": hypothesis.hypothesis_id,
        "candidate_event_id": hypothesis.candidate_event_id,
        "root_cause": hypothesis.root_cause,
        "verification_status": verification.status,
        "heuristic_score": round(final_score, 8),
        "base_weighted_score": round(base_score, 8),
        "feature_scores": feature_scores,
        "normalized_weights": {key: round(value, 8) for key, value in normalized_weights.items()},
        "contradiction_strength": (
            round(contradiction_strength, 8) if contradiction_strength is not None else None
        ),
        "contradiction_penalty": round(contradiction_penalty, 8),
        "verification_score": VERIFICATION_SCORES[verification.status],
        "evidence_coverage": round(coverage, 8) if coverage is not None else None,
        "supporting_relationship_count": supporting_count,
        "contradicting_relationship_count": contradicting_count,
        "unverifiable_relationship_count": unverifiable_count,
        "invalid_relationship_count": invalid_count,
        "unassessed_relationship_count": unassessed_count,
        "uncited_supporting_relationship_count": uncited_support_count,
        "valid_cited_event_count": len(verification.valid_cited_event_ids),
        "eligible_for_recommendation": verification.status in {"supported", "partially_supported"}
        and supporting_count > 0,
        "ranking_notes": tuple(notes),
    }


def rank_hypotheses(
    package: EvidencePackage,
    response: HypothesisResponse,
    verification_report: EvidenceVerificationReport,
    *,
    weights: RankingWeights | None = None,
) -> RCARankingResult:
    """Rank candidate-specific hypotheses using verified evidence only.

    Missing feature values are excluded and the remaining configured weights are
    renormalized for that hypothesis. Semantic evidence is therefore omitted when
    the verifier cannot independently validate its embedding provenance.
    """
    if not isinstance(package, EvidencePackage):
        raise TypeError("package must be an EvidencePackage")
    if not isinstance(response, HypothesisResponse):
        raise TypeError("response must be a HypothesisResponse")
    if not isinstance(verification_report, EvidenceVerificationReport):
        raise TypeError("verification_report must be an EvidenceVerificationReport")
    selected_weights = weights or RankingWeights()

    if not (
        package.incident_id == response.incident_id == verification_report.incident_id
    ):
        raise ValueError("package, hypothesis response and verification report incident_id must match")

    if response.status == "insufficient_evidence":
        if verification_report.hypotheses:
            raise ValueError("insufficient-evidence response must not have verified hypotheses")
        return RCARankingResult(
            incident_id=package.incident_id,
            status="insufficient_evidence",
            weights=selected_weights,
            ranked_hypotheses=(),
        )

    verification_by_id = _verification_index(verification_report)
    response_by_id = {item.hypothesis_id: item for item in response.hypotheses}
    if set(verification_by_id) != set(response_by_id):
        missing = sorted(set(response_by_id) - set(verification_by_id))
        extra = sorted(set(verification_by_id) - set(response_by_id))
        raise ValueError(
            f"verification report hypothesis IDs do not match response (missing={missing}, extra={extra})"
        )

    candidates_by_id = {item.candidate_event_id: item for item in package.candidates}
    ranked: list[dict] = []
    for hypothesis in response.hypotheses:
        candidate = candidates_by_id.get(hypothesis.candidate_event_id)
        if candidate is None:
            raise ValueError(
                f"hypothesis candidate {hypothesis.candidate_event_id!r} is absent from evidence package"
            )
        verification = verification_by_id[hypothesis.hypothesis_id]
        if verification.candidate_event_id != hypothesis.candidate_event_id:
            raise ValueError(
                f"verification candidate does not match hypothesis {hypothesis.hypothesis_id!r}"
            )
        ranked.append(_rank_one(candidate, hypothesis, verification, selected_weights))

    ranked.sort(
        key=lambda item: (
            not item["eligible_for_recommendation"],
            -item["heuristic_score"],
            item["candidate_event_id"],
            item["hypothesis_id"],
        )
    )
    ranked_models = tuple(
        RankedHypothesis(rank=index, **item)
        for index, item in enumerate(ranked, start=1)
    )
    return RCARankingResult(
        incident_id=package.incident_id,
        status="ranked" if ranked_models else "insufficient_evidence",
        weights=selected_weights,
        ranked_hypotheses=ranked_models,
    )
