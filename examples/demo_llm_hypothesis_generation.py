"""Offline demonstration of the Member 3 hypothesis-generation interface.

This uses a deterministic fake LLM response. It demonstrates the schema,
context and evidence-reference checks without making a provider API call.
"""

from __future__ import annotations

import json

from examples.demo_evidence_package import build_demo_package
from src.llm import HypothesisGenerator, LLMCompletion, LLMUsage


class DemoLLMClient:
    """Return a fixed synthetic hypothesis in the provider-neutral client shape."""

    def complete(self, *, messages, response_format, temperature=0.0) -> LLMCompletion:
        del messages, response_format, temperature
        package = build_demo_package()
        database = next(item for item in package.candidates if item.candidate.service == "database")
        supporting_id = database.supporting_events[0]
        contradicting_id = database.contradicting_events[0]
        payload = {
            "incident_id": package.incident_id,
            "status": "generated",
            "hypotheses": [
                {
                    "hypothesis_id": "DEMO-HYPOTHESIS-001",
                    "candidate_event_id": database.candidate_event_id,
                    "root_cause": "Intermittent database connection pool exhaustion",
                    "explanation": (
                        "The candidate has supporting dependency evidence. The successful "
                        "health probe remains counterevidence, so the explanation is provisional."
                    ),
                    "cited_event_ids": [
                        database.candidate_event_id,
                        supporting_id,
                        contradicting_id,
                    ],
                    "supporting_event_ids": [supporting_id],
                    "contradicting_event_ids": [contradicting_id],
                    "uncertainty": "moderate",
                }
            ],
            "message": "Synthetic fixture response; not a real model prediction.",
        }
        return LLMCompletion(
            content=json.dumps(payload),
            model="deterministic-demo-client",
            usage=LLMUsage(),
        )


def main() -> None:
    package = build_demo_package()
    result = HypothesisGenerator(DemoLLMClient()).generate(package)
    print(result.response.model_dump_json(indent=2))
    print("\nGeneration metadata:")
    print(json.dumps(result.metadata.__dict__, indent=2))
    print("\nNOTE: This is a deterministic synthetic demo, not an LLM evaluation result.")


if __name__ == "__main__":
    main()
