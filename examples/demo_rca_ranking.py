"""Demonstrate verification-aware RCA ranking on authored synthetic evidence.

Run from the repository root::

    python -m examples.demo_rca_ranking

This is an offline illustration, not a measured RCA result. The scores and
polarities come from the synthetic evidence fixture and default heuristic policy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from examples.demo_evidence_package import TIMES, build_demo_package
from src.evidence import EventStore
from src.llm.schemas import HypothesisResponse
from src.rca import rank_hypotheses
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


def _event_store() -> EventStore:
    records = []
    for line_number, key in enumerate(TIMES, start=1):
        service, severity, message = _DETAILS[key]
        records.append(
            {
                "event_id": _IDS[key],
                "timestamp_iso": TIMES[key],
                "severity": severity,
                "service": service,
                "message": message,
                "template": message,
                "source_file": "synthetic_incident.log",
                "line_number": line_number,
            }
        )
    return EventStore(records)


def build_demo_ranking() -> dict:
    package = build_demo_package()
    database_candidate = next(
        item for item in package.candidates if item.candidate.service == "database"
    )
    support_id = database_candidate.supporting_events[0]
    contradiction_id = database_candidate.contradicting_events[0]
    response = HypothesisResponse.model_validate(
        {
            "incident_id": package.incident_id,
            "status": "generated",
            "hypotheses": [
                {
                    "hypothesis_id": "H-DATABASE-DEMO-001",
                    "candidate_event_id": database_candidate.candidate_event_id,
                    "root_cause": "Intermittent database connection-pool exhaustion",
                    "explanation": (
                        "A dependency relationship links checkout to the database; "
                        "a successful health probe is counterevidence."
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
        }
    )
    verification = EvidenceVerifier(_event_store()).verify(package, response)
    ranking = rank_hypotheses(package, response, verification)
    return {
        "notice": (
            "SYNTHETIC DEMO ONLY. Event descriptions and evidence annotations are "
            "authored examples, not real incident labels or measured RCA performance."
        ),
        "hypothesis_response": response.model_dump(mode="json"),
        "verification_report": verification.model_dump(mode="json"),
        "ranking_result": ranking.model_dump(mode="json"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/demo/rca_ranking.json"),
        help="Output JSON path (default: outputs/demo/rca_ranking.json)",
    )
    args = parser.parse_args()
    result = build_demo_ranking()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    ranking = result["ranking_result"]
    print(f"Wrote RCA ranking: {args.output}")
    print(f"Ranking status: {ranking['status']}")
    for item in ranking["ranked_hypotheses"]:
        print(
            f"#{item['rank']} candidate={item['candidate_event_id']} "
            f"score={item['heuristic_score']:.4f} "
            f"verification={item['verification_status']} "
            f"eligible={item['eligible_for_recommendation']}"
        )
    print("DEMO ONLY: heuristic scores are not probabilities and do not prove causality.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
