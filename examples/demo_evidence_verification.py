"""Run a deterministic Part 2 → Part 3 evidence verification demonstration.

Run from the repository root::

    python -m examples.demo_evidence_verification

The example uses authored synthetic incident data and a fake LLM response. It
makes no API call and is not a measured RCA accuracy result.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from examples.demo_evidence_package import TIMES, build_demo_package
from src.evidence import EventStore
from src.llm import HypothesisGenerator, LLMCompletion
from src.verification import EvidenceVerifier


_IDS = {
    "db_error": "evt_0000000000000001",
    "health_probe": "evt_0000000000000002",
    "checkout_timeout": "evt_0000000000000003",
    "payment_failure": "evt_0000000000000004",
}
_DETAILS = {
    "db_error": ("database", "ERROR", "connection pool exhausted"),
    "health_probe": ("database", "INFO", "database health probe succeeded"),
    "checkout_timeout": ("checkout", "ERROR", "checkout request timed out"),
    "payment_failure": ("payment", "ERROR", "payment failed after checkout timeout"),
}


def _build_event_store() -> EventStore:
    records = []
    for line_number, name in enumerate(TIMES, start=1):
        service, severity, message = _DETAILS[name]
        records.append(
            {
                "event_id": _IDS[name],
                "timestamp_iso": TIMES[name],
                "severity": severity,
                "service": service,
                "message": message,
                "template": message,
                "source_file": "synthetic_incident.log",
                "line_number": line_number,
            }
        )
    return EventStore(records)


class _DeterministicDemoClient:
    """LLMClient-shaped deterministic fake used for offline demonstration."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.payload = dict(payload)

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_format: Mapping[str, Any],
        temperature: float = 0.0,
    ) -> LLMCompletion:
        del messages, response_format, temperature
        return LLMCompletion(
            content=json.dumps(self.payload),
            model="deterministic-demo-client",
        )


def build_demo_results() -> dict[str, Any]:
    package = build_demo_package()
    database_candidate = next(
        item for item in package.candidates if item.candidate.service == "database"
    )
    support_id = database_candidate.supporting_events[0]
    contradiction_id = database_candidate.contradicting_events[0]
    payload = {
        "incident_id": package.incident_id,
        "status": "generated",
        "hypotheses": [
            {
                "hypothesis_id": "H-DATABASE-DEMO-001",
                "candidate_event_id": database_candidate.candidate_event_id,
                "root_cause": "Intermittent database connection-pool exhaustion",
                "explanation": (
                    "A dependency relationship links the checkout service to the database. "
                    "The database error has counterevidence from a successful health probe."
                ),
                "cited_event_ids": [
                    database_candidate.candidate_event_id,
                    support_id,
                    contradiction_id,
                ],
                "supporting_event_ids": [support_id],
                "contradicting_event_ids": [contradiction_id],
                "uncertainty": "moderate",
            }
        ],
        "message": "Synthetic demonstration hypothesis; not a measured RCA result.",
    }
    generation = HypothesisGenerator(_DeterministicDemoClient(payload)).generate(package)
    verification = EvidenceVerifier(_build_event_store()).verify(
        package, generation.response
    )
    return {
        "notice": (
            "SYNTHETIC DEMO ONLY. The event descriptions and evidence polarities are "
            "authored examples, not real incident labels or measured model performance."
        ),
        "incident_id": package.incident_id,
        "generation_metadata": {
            "prompt_version": generation.metadata.prompt_version,
            "model": generation.metadata.model,
            "attempts": generation.metadata.attempts,
            "elapsed_ms": generation.metadata.elapsed_ms,
            "prompt_tokens": generation.metadata.prompt_tokens,
            "completion_tokens": generation.metadata.completion_tokens,
        },
        "hypothesis_response": generation.response.model_dump(mode="json"),
        "verification_report": verification.model_dump(mode="json"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/demo/evidence_verification.json"),
        help="Output JSON path (default: outputs/demo/evidence_verification.json)",
    )
    args = parser.parse_args()
    result = build_demo_results()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report = result["verification_report"]
    print(f"Wrote evidence verification report: {args.output}")
    print(f"Overall verification status: {report['status']}")
    print(f"Hypotheses evaluated: {report['summary']['hypotheses_evaluated']}")
    print("DEMO ONLY: semantic claim truth and causality are not established.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
