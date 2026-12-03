"""Run the complete incident pipeline using a deterministic mock LLM.

This synthetic scenario demonstrates wiring only. It is not a research result.
Run from the repository root:

    python -m examples.demo_end_to_end_incident
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.log_intelligence import make_event_id
from src.pipeline import run_incident_pipeline


def build_demo_plan(log_path: Path) -> dict:
    lines = log_path.read_text(encoding="utf-8").splitlines()
    source_name = log_path.name
    database_event = make_event_id(source_name, 1, lines[0])
    checkout_event = make_event_id(source_name, 2, lines[1])
    return {
        "incident_id": "demo-database-checkout-incident",
        "source_name": source_name,
        "candidate_event_ids": [database_event],
        "max_gap_seconds": 60,
        "max_propagation_hops": 3,
        "dependency_edges": [["checkout", "database"]],
        "temporal_annotations": [
            {
                "source_event_id": database_event,
                "target_event_id": checkout_event,
                "candidate_event_id": database_event,
                "polarity": "supporting",
                "score": 0.85,
                "reason": "Synthetic demo annotation: the database event precedes the checkout symptom.",
            }
        ],
        "dependency_annotations": [
            {
                "source_event_id": checkout_event,
                "target_event_id": database_event,
                "candidate_event_id": database_event,
                "polarity": "supporting",
                "score": 0.9,
                "reason": "Synthetic demo annotation: checkout is configured to depend on database.",
            }
        ],
        "manual_evidence_links": [],
        "severity_scores": {},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("examples/fixtures/part5_demo_incident.log"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/part5_demo"),
    )
    args = parser.parse_args()
    plan = build_demo_plan(args.input)
    result = run_incident_pipeline(args.input, plan, args.out, llm_mode="mock")
    summary = result["summary"]
    print(f"Incident: {summary['incident_id']}")
    print(f"Events: {summary['n_events']} | candidates: {summary['n_candidates']}")
    print(f"Hypotheses: {summary['n_hypotheses']} ({summary['hypothesis_status']})")
    print(f"Verification: {summary['verification_status']} | ranking: {summary['ranking_status']}")
    if summary["top_ranked_hypothesis"]:
        top = summary["top_ranked_hypothesis"]
        print(
            f"Top candidate: {top['candidate_event_id']} "
            f"score={top['heuristic_score']:.4f} "
            f"eligible={top['eligible_for_recommendation']}"
        )
    print(f"Artifacts: {args.out.resolve()}")
    print("DEMO ONLY: the mock LLM is deterministic test scaffolding, not model output or research evidence.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
