from __future__ import annotations

import json

import pytest

from examples.demo_evidence_package import build_demo_package
from src.llm import (
    ContextTooLargeError,
    HypothesisGenerationError,
    HypothesisGenerator,
    LLMCompletion,
    LLMUsage,
    build_bounded_evidence_context,
    build_hypothesis_messages,
)


class FakeLLMClient:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def complete(self, *, messages, response_format, temperature=0.0):
        self.calls.append(
            {
                "messages": list(messages),
                "response_format": dict(response_format),
                "temperature": temperature,
            }
        )
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return output


def valid_response(package=None):
    package = package or build_demo_package()
    database_candidate = next(
        item for item in package.candidates if item.candidate.service == "database"
    )
    support_id = database_candidate.supporting_events[0]
    contradiction_id = database_candidate.contradicting_events[0]
    return {
        "incident_id": package.incident_id,
        "status": "generated",
        "hypotheses": [
            {
                "hypothesis_id": "H-DATABASE-001",
                "candidate_event_id": database_candidate.candidate_event_id,
                "root_cause": "Intermittent database connection pool exhaustion",
                "explanation": (
                    "The database pool-exhaustion event has supporting dependency evidence. "
                    "A later successful health probe is retained as counterevidence."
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
        "message": "One candidate has sufficient evidence for a provisional hypothesis.",
    }


def test_generator_returns_validated_hypotheses_and_usage_metadata():
    package = build_demo_package()
    client = FakeLLMClient(
        [
            LLMCompletion(
                content=json.dumps(valid_response(package)),
                model="fake-model-v1",
                usage=LLMUsage(prompt_tokens=500, completion_tokens=120),
            )
        ]
    )

    result = HypothesisGenerator(client).generate(package)

    assert result.response.status == "generated"
    assert result.response.hypotheses[0].candidate_event_id == "evt_0000000000000001"
    assert result.metadata.model == "fake-model-v1"
    assert result.metadata.prompt_version == "member3-hypothesis-v2"
    assert result.metadata.attempts == 1
    assert result.metadata.prompt_tokens == 500
    assert result.metadata.completion_tokens == 120
    assert client.calls[0]["response_format"] == {"type": "json_object"}
    assert client.calls[0]["temperature"] == 0.0


def test_generator_retries_invalid_json_then_accepts_valid_response():
    package = build_demo_package()
    client = FakeLLMClient(
        [
            LLMCompletion(content="not-json", model="fake", usage=LLMUsage(10, 5)),
            LLMCompletion(
                content=json.dumps(valid_response(package)),
                model="fake",
                usage=LLMUsage(12, 6),
            ),
        ]
    )

    result = HypothesisGenerator(client, max_attempts=2).generate(package)

    assert result.metadata.attempts == 2
    assert result.metadata.prompt_tokens == 22
    assert result.metadata.completion_tokens == 11
    assert len(client.calls) == 2
    assert "failed validation" in client.calls[1]["messages"][-1]["content"]


def test_generator_rejects_unknown_event_ids_and_retries():
    package = build_demo_package()
    invalid = valid_response(package)
    invalid["hypotheses"][0]["cited_event_ids"].append("INVENTED-EVENT")
    client = FakeLLMClient(
        [
            LLMCompletion(content=json.dumps(invalid), model="fake"),
            LLMCompletion(content=json.dumps(invalid), model="fake"),
        ]
    )

    with pytest.raises(HypothesisGenerationError, match="after 2 attempt") as exc_info:
        HypothesisGenerator(client, max_attempts=2).generate(package)

    assert exc_info.value.attempts == 2
    assert "absent from bounded context" in exc_info.value.last_error


def test_generator_rejects_reclassification_of_contradicting_evidence():
    package = build_demo_package()
    invalid = valid_response(package)
    invalid["hypotheses"][0]["supporting_event_ids"] = [
        invalid["hypotheses"][0]["contradicting_event_ids"][0]
    ]
    invalid["hypotheses"][0]["contradicting_event_ids"] = []
    client = FakeLLMClient([LLMCompletion(content=json.dumps(invalid), model="fake")])

    with pytest.raises(HypothesisGenerationError) as exc_info:
        HypothesisGenerator(client, max_attempts=1).generate(package)
    assert "reclassifies or invents supporting" in exc_info.value.last_error


def test_generator_accepts_explicit_insufficient_evidence_response():
    package = build_demo_package()
    response = {
        "incident_id": package.incident_id,
        "status": "insufficient_evidence",
        "hypotheses": [],
        "message": "The current evidence is not enough to distinguish candidates.",
    }
    client = FakeLLMClient([LLMCompletion(content=json.dumps(response), model="fake")])

    result = HypothesisGenerator(client).generate(package)
    assert result.response.status == "insufficient_evidence"
    assert result.response.hypotheses == ()


def test_context_is_bounded_and_records_omitted_items():
    package = build_demo_package()
    context = build_bounded_evidence_context(
        package,
        max_context_chars=18_000,
        max_candidates=1,
        max_evidence_items_per_candidate=1,
    )

    assert len(context.json_text) <= 18_000
    assert len(context.included_candidate_ids) == 1
    assert context.omitted_candidate_count == 1
    assert context.omitted_evidence_item_count >= 1
    assert context.truncated is True
    # A bounded context must disclose truncation instead of implying absence.
    assert "Omitted records are not evidence of absence" in context.json_text


def test_context_preserves_both_polarities_when_limit_allows_two_items():
    package = build_demo_package()
    context = build_bounded_evidence_context(
        package,
        max_candidates=1,
        max_evidence_items_per_candidate=2,
    )
    first_candidate = json.loads(context.json_text)["candidates"][0]
    polarities = {item["polarity"] for item in first_candidate["evidence_items"]}
    assert polarities == {"supporting", "contradicting"}


def test_context_rejects_single_oversized_candidate_instead_of_silently_truncating():
    from types import SimpleNamespace
    from src.evidence import EventStore, EvidenceBuilder

    huge_event = SimpleNamespace(
        event_id="E-HUGE",
        timestamp_iso="2026-10-08T10:00:00+00:00",
        severity="ERROR",
        service="api",
        message="x" * 4000,
        template="oversized event",
        source_file="incident.log",
        line_number=1,
    )
    store = EventStore([huge_event])
    package = EvidenceBuilder(store).build_package("INC-HUGE", ["E-HUGE"], [])
    with pytest.raises(ContextTooLargeError, match="single candidate snapshot"):
        build_bounded_evidence_context(package, max_context_chars=512)


def test_provider_exception_is_retried_with_a_bounded_attempt_count():
    package = build_demo_package()
    client = FakeLLMClient([TimeoutError("network timeout"), TimeoutError("still offline")])
    with pytest.raises(HypothesisGenerationError) as exc_info:
        HypothesisGenerator(client, max_attempts=2).generate(package)
    assert exc_info.value.attempts == 2
    assert "network timeout" not in exc_info.value.last_error
    assert "still offline" in exc_info.value.last_error


def test_generator_validates_incident_id_matches_package():
    package = build_demo_package()
    invalid = valid_response(package)
    invalid["incident_id"] = "OTHER-INCIDENT"
    client = FakeLLMClient([LLMCompletion(content=json.dumps(invalid), model="fake")])
    with pytest.raises(HypothesisGenerationError) as exc_info:
        HypothesisGenerator(client, max_attempts=1).generate(package)
    assert "incident_id does not match" in exc_info.value.last_error


def test_generator_does_not_accept_ids_omitted_from_bounded_prompt_context():
    package = build_demo_package()
    invalid = valid_response(package)
    # Keep only one evidence item in the prompt. The contradicting item is present
    # in the complete package but omitted from the actual bounded model context.
    client = FakeLLMClient(
        [LLMCompletion(content=json.dumps(invalid), model="fake")]
    )
    with pytest.raises(HypothesisGenerationError) as exc_info:
        HypothesisGenerator(
            client, max_attempts=1, max_evidence_items_per_candidate=1
        ).generate(package)
    assert "absent from bounded context" in exc_info.value.last_error


def test_prompt_context_omits_redundant_fields_but_preserves_evidence_polarity():
    package = build_demo_package()
    context = build_bounded_evidence_context(package, max_context_chars=100_000)
    payload = json.loads(context.json_text)

    assert len(payload["candidates"]) == len(package.candidates)
    for source_candidate, prompt_candidate in zip(package.candidates, payload["candidates"]):
        assert prompt_candidate["candidate_event_id"] == source_candidate.candidate_event_id
        assert "event_id" not in prompt_candidate["candidate"]
        assert "supporting_events" not in prompt_candidate
        assert "contradicting_events" not in prompt_candidate
        assert len(prompt_candidate["evidence_items"]) == len(source_candidate.evidence_items)

        source_by_event = {item.event_id: item for item in source_candidate.evidence_items}
        for prompt_item in prompt_candidate["evidence_items"]:
            assert "candidate_event_id" not in prompt_item
            source_item = source_by_event[prompt_item["event_id"]]
            assert prompt_item["polarity"] == source_item.polarity
            assert prompt_item["score"] == source_item.score
            assert prompt_item["source_event_id"] == source_item.source_event_id
            assert prompt_item["target_event_id"] == source_item.target_event_id
            assert prompt_item["relation"] == source_item.relation


def test_compacted_context_stays_within_character_budget_and_keeps_polarities():
    package = build_demo_package()
    context = build_bounded_evidence_context(package, max_context_chars=5120)
    payload = json.loads(context.json_text)

    assert len(context.json_text) <= 5120
    assert context.included_evidence_item_count == sum(
        len(candidate["evidence_items"]) for candidate in payload["candidates"]
    )
    for candidate in payload["candidates"]:
        polarities = {item["polarity"] for item in candidate["evidence_items"]}
        # When the package has both polarities, the selector does not silently
        # discard all counterevidence while any supporting evidence remains.
        source_candidate = next(
            item for item in package.candidates
            if item.candidate_event_id == candidate["candidate_event_id"]
        )
        source_polarities = {item.polarity for item in source_candidate.evidence_items}
        if len(candidate["evidence_items"]) >= 2 and len(source_polarities) == 2:
            assert polarities == {"supporting", "contradicting"}



def test_top_evidence_selection_matches_legacy_order_and_polarity_balance():
    from src.llm.hypothesis_generation import _select_evidence_items

    package = build_demo_package()
    items = package.candidates[0].evidence_items
    limit = 4
    supporting = sorted(
        (item for item in items if item.polarity == "supporting"),
        key=lambda item: (-item.score, item.evidence_type.value, item.event_id),
    )
    contradicting = sorted(
        (item for item in items if item.polarity == "contradicting"),
        key=lambda item: (-item.score, item.evidence_type.value, item.event_id),
    )
    expected = []
    left_supporting, left_contradicting = list(supporting), list(contradicting)
    while len(expected) < limit and (left_supporting or left_contradicting):
        for pool in (left_supporting, left_contradicting):
            if pool and len(expected) < limit:
                expected.append(pool.pop(0))

    assert _select_evidence_items(items, limit) == expected


def test_bounded_context_candidate_pruning_keeps_exact_character_limit():
    from types import SimpleNamespace
    from src.evidence import EvidenceBuilder, EventStore

    events = [
        SimpleNamespace(
            event_id=f"CANDIDATE-{index}",
            timestamp_iso="2026-12-05T10:00:00+00:00",
            severity="ERROR",
            service=f"service-{index}",
            message=f"Candidate {index} " + ("x" * 140),
            template="candidate template",
            source_file="incident.log",
            line_number=index + 1,
        )
        for index in range(3)
    ]
    package = EvidenceBuilder(EventStore(events)).build_package(
        "INCIDENT-LARGE-SNAPSHOTS", [event.event_id for event in events], []
    )

    # A single candidate snapshot (including its full message) is larger than
    # 700 characters. Keep the budget above that minimum so the test exercises
    # candidate pruning rather than expecting essential evidence to be truncated.
    context = build_bounded_evidence_context(package, max_context_chars=800)
    payload = json.loads(context.json_text)

    assert len(context.json_text) <= 800
    assert len(context.included_candidate_ids) == 1
    assert context.omitted_candidate_count == 2
    assert payload["omitted_candidate_count"] == 2


def test_hypothesis_response_schema_serialization_is_cached():
    from src.llm import hypothesis_generation

    context = build_bounded_evidence_context(build_demo_package())
    hypothesis_generation._hypothesis_schema_json.cache_clear()

    first = build_hypothesis_messages(context)
    second = build_hypothesis_messages(context)

    assert first == second
    cache_info = hypothesis_generation._hypothesis_schema_json.cache_info()
    assert cache_info.misses == 1
    assert cache_info.hits == 1
