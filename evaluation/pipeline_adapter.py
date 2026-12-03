"""Thin evaluation adapters decoupling evaluation from unfinished pipeline modules.

Currently implemented in core repo:
- ``src.log_intelligence``: raw-line ingestion, parsing, template extraction, clustering.

Not yet implemented in core repo (blocked on teammates):
- ``src.llm`` (LLM hypothesis generation)
- ``src.evidence.verifier`` (evidence verification)
- ``src.ranking.rca_ranker`` (RCA ranking)
- ``src.pipeline.incident_pipeline`` (end-to-end incident triage entry point)

``MockTriageAdapter`` provides a deterministic offline adapter for Phase 1
contract verification. Do NOT report mock adapter outputs as real system results.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Protocol

from evaluation.metrics import latency_summary_ms, ranked_root_cause_metrics
from evaluation.schemas import (
    DatasetMetadata,
    EvaluationResult,
    EvaluationSummary,
    IncidentCase,
    IncidentPrediction,
    ModelConfigSnapshot,
    RCADatasetFixture,
)
from src.log_intelligence import IngestConfig, ingest_lines


class TriageAdapter(Protocol):
    """Minimal contract any baseline or system adapter must satisfy."""

    def config_snapshot(self) -> ModelConfigSnapshot:
        """Return model/method configuration metadata for manifest capture."""
        ...

    def run_case(self, case: IncidentCase) -> IncidentPrediction:
        """Execute triage on a single IncidentCase and return an IncidentPrediction."""
        ...


class MockTriageAdapter:
    """Deterministic offline mock adapter for Phase 1 schema/harness verification.

    Uses ``src.log_intelligence.ingest_lines`` to verify real ingestion compatibility
    and ranks candidate services deterministically in input order (or by error
    frequency if parsed), without calling any external LLM.
    """

    def __init__(self, *, method_name: str = "mock_phase1_adapter", seed: int = 0) -> None:
        self._method_name = method_name
        self._seed = seed

    def config_snapshot(self) -> ModelConfigSnapshot:
        return ModelConfigSnapshot(
            method_name=self._method_name,
            provider="offline_mock",
            model_name="deterministic_mock",
            model_version="1.0",
            seed=self._seed,
            extra_params={"note": "Phase 1 contract verification mock; not an LLM or RCA baseline."},
        )

    def run_case(self, case: IncidentCase) -> IncidentPrediction:
        t0 = time.perf_counter()
        ingest = ingest_lines(case.log_lines, source_name=case.case_id, config=IngestConfig())
        error_counts: dict[str, int] = {svc: 0 for svc in case.candidate_services}
        for event in ingest.events:
            if event.service in error_counts and event.severity in {"ERROR", "CRITICAL", "FATAL"}:
                error_counts[event.service] += 1

        ranked = sorted(
            case.candidate_services,
            key=lambda svc: (-error_counts[svc], case.candidate_services.index(svc)),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return IncidentPrediction(
            case_id=case.case_id,
            status="ok",
            ranked_services=ranked,
            cited_event_ids=[ev.event_id for ev in ingest.events[:2]],
            explanation="Deterministic Phase 1 mock ranking by parsed ERROR count.",
            latency_ms=round(elapsed_ms, 4),
            raw_output={
                "n_parsed_events": len(ingest.events),
                "n_parse_failures": len(ingest.failures),
                "error_counts": error_counts,
            },
        )


def evaluate_fixture_with_adapter(
    fixture: RCADatasetFixture,
    adapter: TriageAdapter,
    *,
    run_id: str,
    dataset_sha256: str | None = None,
) -> EvaluationResult:
    """Run an adapter over all cases in a validated fixture and build an EvaluationResult."""
    predictions: list[IncidentPrediction] = []
    ranked_preds: list[list[str]] = []
    truths: list[str] = []
    latencies: list[float] = []

    for case in fixture.cases:
        pred = adapter.run_case(case)
        predictions.append(pred)
        latencies.append(pred.latency_ms)
        truths.append(case.root_cause_service)
        ranked_preds.append(pred.ranked_services if pred.status == "ok" else [])

    n_total = len(predictions)
    n_failed = sum(1 for p in predictions if p.status != "ok")
    n_succeeded = n_total - n_failed
    rca_metrics = ranked_root_cause_metrics(ranked_preds, truths, ks=(1, 3)) if n_total else None

    summary = EvaluationSummary(
        n_incidents=n_total,
        n_succeeded=n_succeeded,
        n_failed=n_failed,
        structured_output_failure_rate=(n_failed / n_total) if n_total else None,
        top_1_accuracy=rca_metrics["top_1_accuracy"] if rca_metrics else None,
        top_3_accuracy=rca_metrics["top_k_accuracy"]["3"] if rca_metrics else None,
        mean_reciprocal_rank=rca_metrics["mean_reciprocal_rank"] if rca_metrics else None,
        latency_ms=latency_summary_ms(latencies),
    )

    notes = []
    if fixture.is_synthetic:
        notes.append("SYNTHETIC FIXTURE ONLY: Do not report these metrics as real-world RCA evidence.")

    split = fixture.cases[0].split if len({c.split for c in fixture.cases}) == 1 else "smoke"
    return EvaluationResult(
        run_id=run_id,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        n_repeats=1,
        dataset=DatasetMetadata(
            dataset_name=fixture.dataset_name,
            dataset_version=fixture.dataset_version,
            source=fixture.source,
            split=split,
            is_synthetic=fixture.is_synthetic,
            n_cases=n_total,
            dataset_sha256=dataset_sha256,
        ),
        model_config_snapshot=adapter.config_snapshot(),
        summary=summary,
        predictions=predictions,
        notes=notes,
    )
