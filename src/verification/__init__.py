"""Deterministic evidence and citation verification for generated RCA hypotheses."""

from .evidence_verifier import (
    VERIFIER_VERSION,
    EvidenceVerificationReport,
    EvidenceVerificationSummary,
    EvidenceVerifier,
    HypothesisVerification,
    RelationshipAssessment,
    TextClaimReferenceAssessment,
    VerificationIssue,
    verify_hypotheses,
)

__all__ = [
    "VERIFIER_VERSION",
    "EvidenceVerificationReport",
    "EvidenceVerificationSummary",
    "EvidenceVerifier",
    "HypothesisVerification",
    "RelationshipAssessment",
    "TextClaimReferenceAssessment",
    "VerificationIssue",
    "verify_hypotheses",
]
