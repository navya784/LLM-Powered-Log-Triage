"""Deterministic non-LLM RCA baselines and pending LLM baseline specifications.

Operational baselines in this module implement ``evaluation.pipeline_adapter.TriageAdapter``
so they can be evaluated fairly against the same ``IncidentCase`` inputs and
``EvaluationResult`` schema.

The research-protocol LLM baselines (B1 Direct LLM, B2 Semantic-Only LLM,
B3 Evidence-Grounded LLM) remain BLOCKED until Member 3 completes ``src/llm/``,
``src/evidence/verifier.py``, ``src/ranking/rca_ranker.py``, and
``src/pipeline/incident_pipeline.py``. They are documented here as explicit
pending specifications and must not be faked.
"""
from __future__ import annotations

import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from evaluation.schemas import IncidentCase, IncidentPrediction, ModelConfigSnapshot
from src.log_intelligence import IngestConfig, ingest_lines

_SEVERITY_WEIGHTS: dict[str, float] = {
    "FATAL": 4.0,
    "CRITICAL": 4.0,
    "ERROR": 3.0,
    "WARN": 1.0,
    "WARNING": 1.0,
}

_FAULT_KEYWORDS: tuple[str, ...] = (
    "timeout",
    "timed out",
    "exhausted",
    "failed",
    "refused",
    "unauthorized",
    "401",
    "503",
    "crash",
    "invalid",
    "reset",
    "overload",
    "eviction",
)


class MajorityServiceBaseline:
    """Naive baseline ranking candidate services by training-split root-cause frequency."""

    def __init__(
        self,
        train_cases: Sequence[IncidentCase] = (),
        *,
        method_name: str = "baseline_majority_service",
    ) -> None:
        self._method_name = method_name
        self._counts: Counter[str] = Counter(
            case.root_cause_service for case in train_cases
        )

    def config_snapshot(self) -> ModelConfigSnapshot:
        return ModelConfigSnapshot(
            method_name=self._method_name,
            provider="deterministic_baseline",
            model_name="majority_service",
            model_version="1.0",
            extra_params={"n_train_cases": sum(self._counts.values())},
        )

    def run_case(self, case: IncidentCase) -> IncidentPrediction:
        t0 = time.perf_counter()
        ranked = sorted(
            case.candidate_services,
            key=lambda svc: (-self._counts.get(svc, 0), case.candidate_services.index(svc)),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return IncidentPrediction(
            case_id=case.case_id,
            status="ok",
            ranked_services=ranked,
            cited_event_ids=[],
            explanation="Ranked by training-split root-cause service frequency.",
            latency_ms=round(elapsed_ms, 4),
            raw_output={"service_frequencies": {s: self._counts.get(s, 0) for s in ranked}},
        )


class FirstErrorTimestampBaseline:
    """Deterministic baseline ranking services by earliest ERROR/WARN event timestamp."""

    def __init__(self, *, method_name: str = "baseline_first_error_timestamp") -> None:
        self._method_name = method_name

    def config_snapshot(self) -> ModelConfigSnapshot:
        return ModelConfigSnapshot(
            method_name=self._method_name,
            provider="deterministic_baseline",
            model_name="first_error_timestamp",
            model_version="1.0",
        )

    def run_case(self, case: IncidentCase) -> IncidentPrediction:
        t0 = time.perf_counter()
        ingest = ingest_lines(case.log_lines, source_name=case.case_id, config=IngestConfig())
        candidate_set = set(case.candidate_services)

        earliest_error: dict[str, tuple[str, int, str]] = {}
        earliest_warn: dict[str, tuple[str, int, str]] = {}
        for idx, event in enumerate(ingest.events):
            svc = event.service
            if svc not in candidate_set:
                continue
            ts = event.timestamp_iso or f"~{idx:08d}"
            sev = (event.severity or "").upper()
            if sev in {"ERROR", "CRITICAL", "FATAL"} and svc not in earliest_error:
                earliest_error[svc] = (ts, idx, event.event_id)
            elif sev in {"WARN", "WARNING"} and svc not in earliest_warn:
                earliest_warn[svc] = (ts, idx, event.event_id)

        def _sort_key(svc: str) -> tuple[int, str, int, int]:
            if svc in earliest_error:
                ts, idx, _ = earliest_error[svc]
                return (0, ts, idx, case.candidate_services.index(svc))
            if svc in earliest_warn:
                ts, idx, _ = earliest_warn[svc]
                return (1, ts, idx, case.candidate_services.index(svc))
            return (2, "", 0, case.candidate_services.index(svc))

        ranked = sorted(case.candidate_services, key=_sort_key)
        cited = [
            earliest_error[svc][2]
            for svc in ranked
            if svc in earliest_error
        ][:2]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return IncidentPrediction(
            case_id=case.case_id,
            status="ok",
            ranked_services=ranked,
            cited_event_ids=cited,
            explanation="Ranked by earliest parsed ERROR/WARN timestamp per candidate service.",
            latency_ms=round(elapsed_ms, 4),
            raw_output={
                "n_parsed_events": len(ingest.events),
                "n_parse_failures": len(ingest.failures),
            },
        )


class KeywordSeverityHeuristicBaseline:
    """Deterministic heuristic scoring candidate services by severity and fault keywords."""

    def __init__(
        self,
        *,
        method_name: str = "baseline_keyword_severity",
        use_severity: bool = True,
        use_keywords: bool = True,
    ) -> None:
        if not use_severity and not use_keywords:
            raise ValueError("at least one of use_severity or use_keywords must be True")
        self._method_name = method_name
        self._use_severity = use_severity
        self._use_keywords = use_keywords

    def config_snapshot(self) -> ModelConfigSnapshot:
        return ModelConfigSnapshot(
            method_name=self._method_name,
            provider="deterministic_baseline",
            model_name="keyword_severity_heuristic",
            model_version="1.0",
            extra_params={
                "use_severity": self._use_severity,
                "use_keywords": self._use_keywords,
                "n_keywords": len(_FAULT_KEYWORDS) if self._use_keywords else 0,
            },
        )

    def run_case(self, case: IncidentCase) -> IncidentPrediction:
        t0 = time.perf_counter()
        ingest = ingest_lines(case.log_lines, source_name=case.case_id, config=IngestConfig())
        scores: dict[str, float] = {svc: 0.0 for svc in case.candidate_services}
        first_seen: dict[str, int] = {}
        top_events: dict[str, list[str]] = {svc: [] for svc in case.candidate_services}

        for idx, event in enumerate(ingest.events):
            svc = event.service
            if svc not in scores:
                continue
            sev = (event.severity or "").upper()
            sev_score = _SEVERITY_WEIGHTS.get(sev, 0.0) if self._use_severity else 0.0
            msg_lower = event.message.lower()
            kw_hits = sum(1 for kw in _FAULT_KEYWORDS if kw in msg_lower) if self._use_keywords else 0
            event_score = sev_score + (1.5 * kw_hits)
            if event_score > 0:
                scores[svc] += event_score
                first_seen.setdefault(svc, idx)
                top_events[svc].append(event.event_id)

        ranked = sorted(
            case.candidate_services,
            key=lambda svc: (
                -scores[svc],
                first_seen.get(svc, 10**9),
                case.candidate_services.index(svc),
            ),
        )
        cited = top_events[ranked[0]][:3] if ranked else []
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return IncidentPrediction(
            case_id=case.case_id,
            status="ok",
            ranked_services=ranked,
            cited_event_ids=cited,
            explanation=(
                f"Ranked by deterministic heuristic "
                f"(use_severity={self._use_severity}, use_keywords={self._use_keywords})."
            ),
            latency_ms=round(elapsed_ms, 4),
            raw_output={"scores": scores},
        )


@dataclass(frozen=True)
class PendingRCABaselineSpec:
    """Metadata describing an unimplemented future LLM RCA baseline and its blockers."""

    baseline_id: str
    display_name: str
    description: str
    status: str
    required_modules: tuple[str, ...]


PENDING_RCA_BASELINES: dict[str, PendingRCABaselineSpec] = {
    "B1_direct_llm": PendingRCABaselineSpec(
        baseline_id="B1_direct_llm",
        display_name="Baseline B1 — Direct LLM",
        description="Raw/preprocessed incident logs passed directly to an LLM for ranked RCA.",
        status="blocked",
        required_modules=(
            "src/llm/client.py",
            "src/llm/prompts.py",
            "src/llm/schemas.py",
            "src/pipeline/incident_pipeline.py",
        ),
    ),
    "B2_semantic_only_llm": PendingRCABaselineSpec(
        baseline_id="B2_semantic_only_llm",
        display_name="Baseline B2 — Semantic-Only LLM",
        description="Structured events and semantic clusters without temporal/dependency graph evidence.",
        status="blocked",
        required_modules=(
            "src/llm/client.py",
            "src/llm/prompts.py",
            "src/llm/schemas.py",
            "src/pipeline/incident_pipeline.py",
        ),
    ),
    "B3_evidence_grounded_llm": PendingRCABaselineSpec(
        baseline_id="B3_evidence_grounded_llm",
        display_name="Baseline B3 — Evidence-Grounded LLM",
        description="Full evidence package + LLM hypothesis generation + verification + RCA ranking.",
        status="blocked",
        required_modules=(
            "src/llm/client.py",
            "src/llm/prompts.py",
            "src/llm/schemas.py",
            "src/evidence/verifier.py",
            "src/ranking/rca_ranker.py",
            "src/pipeline/incident_pipeline.py",
        ),
    ),
}


def build_pending_rca_baseline(baseline_id: str) -> Any:
    """Explicitly refuse to instantiate blocked LLM baselines."""
    spec = PENDING_RCA_BASELINES.get(baseline_id)
    if spec is None:
        raise ValueError(f"unknown pending baseline: {baseline_id!r}")
    raise NotImplementedError(
        f"{spec.display_name} is blocked pending teammate modules: {', '.join(spec.required_modules)}"
    )
