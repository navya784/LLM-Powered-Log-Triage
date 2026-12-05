from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.retrieval import HybridEventRetriever


def event(
    event_id: str,
    message: str,
    *,
    service: str = "checkoutservice",
    severity: str = "ERROR",
    template: str | None = None,
    timestamp_iso: str | None = "2026-12-05T10:00:00+00:00",
) -> dict:
    return {
        "event_id": event_id,
        "timestamp_iso": timestamp_iso,
        "severity": severity,
        "service": service,
        "message": message,
        "template": template,
        "source_file": "sanitized.log",
        "line_number": 1,
    }


class FixedSemanticEncoder:
    """Deterministic fake encoder; tests fusion without downloading a model."""

    name = "fixed-test-encoder"

    def encode(self, texts):
        vectors = []
        for text in texts:
            lowered = text.lower()
            if (
                "processor saturation" in lowered
                or "engine overheating" in lowered
                or "database socket refused" in lowered
            ):
                vectors.append([1.0, 0.0, 0.0])
            elif "database connection refused" in lowered:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return np.asarray(vectors, dtype=np.float64)


def test_lexical_retrieval_returns_exact_match_and_source_metadata():
    retriever = HybridEventRetriever(
        [
            event("evt-1", "checkoutservice CPU saturation detected"),
            event("evt-2", "currency conversion completed", service="currencyservice", severity="INFO"),
            event("evt-3", "Redis connection refused", service="redis"),
        ]
    )

    hits = retriever.search("checkoutservice CPU saturation", top_k=2)

    assert hits
    assert hits[0].event.event_id == "evt-1"
    assert hits[0].lexical_score is not None and hits[0].lexical_score > 0
    assert hits[0].retrieval_sources == ("lexical",)
    assert hits[0].event.service == "checkoutservice"
    assert retriever.get_event("evt-1").message == "checkoutservice CPU saturation detected"
    assert retriever.stats.lexical_index_ready is True
    assert retriever.stats.semantic_index_ready is False


def test_filters_are_exact_and_do_not_change_indexed_event_ids():
    retriever = HybridEventRetriever(
        [
            event("evt-1", "connection refused", service="redis", severity="ERROR"),
            event("evt-2", "connection refused", service="checkoutservice", severity="WARN"),
        ]
    )

    hits = retriever.search("connection refused", services={"redis"}, severities={"ERROR"})

    assert [hit.event.event_id for hit in hits] == ["evt-1"]
    assert retriever.event_ids() == ("evt-1", "evt-2")


def test_hybrid_rrf_returns_union_and_exposes_channel_ranks():
    retriever = HybridEventRetriever(
        [
            event("evt-engine", "engine overheating reported", service="checkoutservice"),
            event("evt-db", "database connection refused", service="checkoutservice"),
        ],
        semantic_encoder=FixedSemanticEncoder(),
    )

    hits = retriever.search("database socket refused", top_k=2)
    by_id = {hit.event.event_id: hit for hit in hits}

    # Lexical retrieval finds the database record; semantic retrieval also
    # finds the engine record for the synonymous test query in the fake space.
    assert set(by_id) == {"evt-engine", "evt-db"}
    assert "lexical" in by_id["evt-db"].retrieval_sources
    assert "semantic" in by_id["evt-engine"].retrieval_sources
    assert by_id["evt-db"].lexical_rank == 1
    assert by_id["evt-engine"].semantic_rank is not None
    assert retriever.stats.semantic_index_ready is True
    assert retriever.stats.semantic_dimensions == 3


def test_semantic_only_retrieval_works_when_lexical_channel_disabled():
    retriever = HybridEventRetriever(
        [event("evt-engine", "engine overheating reported")],
        semantic_encoder=FixedSemanticEncoder(),
    )

    hits = retriever.search("processor saturation", lexical_weight=0, semantic_weight=1)

    assert len(hits) == 1
    assert hits[0].event.event_id == "evt-engine"
    assert hits[0].retrieval_sources == ("semantic",)
    assert hits[0].lexical_rank is None


def test_empty_query_and_empty_index_return_no_hits():
    retriever = HybridEventRetriever([event("evt-1", "database connection refused")])
    assert retriever.search("   ") == []
    assert HybridEventRetriever([]).search("database connection refused") == []


def test_unknown_terms_return_no_lexical_hits():
    retriever = HybridEventRetriever([event("evt-1", "database connection refused")])
    assert retriever.search("unrelated spacecraft anomaly") == []


def test_duplicate_event_ids_are_rejected():
    with pytest.raises(ValueError, match="Duplicate event_id"):
        HybridEventRetriever([event("evt-1", "first"), event("evt-1", "second")])


def test_invalid_search_arguments_are_rejected():
    retriever = HybridEventRetriever([event("evt-1", "database connection refused")])
    with pytest.raises(TypeError, match="query must be a string"):
        retriever.search(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_k"):
        retriever.search("database", top_k=0)
    with pytest.raises(ValueError, match="services must be an iterable"):
        retriever.search("database", services="redis")
    with pytest.raises(ValueError, match="at least one retrieval weight"):
        retriever.search("database", lexical_weight=0, semantic_weight=0)


def test_bad_semantic_encoder_shape_is_rejected():
    def bad_encoder(texts):
        return np.asarray([1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="2D matrix"):
        HybridEventRetriever([event("evt-1", "test")], semantic_encoder=bad_encoder)


def test_bad_semantic_encoder_dimensions_are_rejected_on_query():
    class ChangingEncoder:
        def encode(self, texts):
            is_corpus = bool(texts) and texts[0].startswith("service ")
            return np.ones((len(texts), 3 if is_corpus else 2))

    retriever = HybridEventRetriever(
        [event("evt-1", "database connection refused")],
        semantic_encoder=ChangingEncoder(),
    )
    with pytest.raises(ValueError, match="dimension does not match"):
        retriever.search("database connection refused")


def test_from_jsonl_uses_canonical_event_store_validation(tmp_path: Path):
    path = tmp_path / "events.jsonl"
    records = [
        event("evt-1", "database connection refused"),
        event("evt-2", "currency conversion completed", service="currencyservice"),
    ]
    path.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")

    retriever = HybridEventRetriever.from_jsonl(path)

    assert len(retriever.event_ids()) == 2
    assert retriever.search("database connection refused")[0].event.event_id == "evt-1"


def test_no_semantic_dependency_is_loaded_by_default():
    retriever = HybridEventRetriever([event("evt-1", "database connection refused")])
    assert retriever.stats.semantic_encoder_name is None
    assert retriever.search("database connection refused")[0].semantic_score is None


def test_empty_vocabulary_is_a_valid_lexical_only_index():
    retriever = HybridEventRetriever(
        [event("evt-1", "", service=None, severity=None)]
    )
    assert retriever.stats.lexical_index_ready is False
    assert retriever.search("database timeout") == []


def test_zero_semantic_vectors_are_not_returned_as_relevant_hits():
    class ZeroEncoder:
        def encode(self, texts):
            return np.zeros((len(texts), 4), dtype=np.float64)

    retriever = HybridEventRetriever(
        [event("evt-1", "message without a semantic vector")],
        semantic_encoder=ZeroEncoder(),
    )
    assert retriever.search("query without a semantic vector", lexical_weight=0) == []


class CountingSemanticEncoder:
    name = "counting-test-encoder-v1"

    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(tuple(texts))
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "database" in lowered or "connection" in lowered:
                vectors.append([1.0, 0.0, 0.0])
            elif "currency" in lowered:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return np.asarray(vectors, dtype=np.float64)


def test_semantic_index_cache_reuses_corpus_embeddings(tmp_path: Path):
    events_path = tmp_path / "events.jsonl"
    records = [
        event("evt-1", "database connection refused"),
        event("evt-2", "currency conversion completed", service="currencyservice"),
    ]
    events_path.write_text(
        "".join(json.dumps(item) + "\n" for item in records), encoding="utf-8"
    )
    cache_dir = tmp_path / "cache"

    first_encoder = CountingSemanticEncoder()
    first = HybridEventRetriever.from_jsonl(
        events_path,
        semantic_encoder=first_encoder,
        semantic_cache_dir=cache_dir,
    )

    assert first.semantic_cache_status == "miss"
    assert len(first_encoder.calls) == 1  # corpus vectors encoded once
    first_hits = first.search("database connection refused", top_k=2)
    assert len(first_encoder.calls) == 2  # one additional query encoding

    second_encoder = CountingSemanticEncoder()
    second = HybridEventRetriever.from_jsonl(
        events_path,
        semantic_encoder=second_encoder,
        semantic_cache_dir=cache_dir,
    )

    assert second.semantic_cache_status == "hit"
    assert second_encoder.calls == []  # corpus embeddings loaded from disk
    second_hits = second.search("database connection refused", top_k=2)
    assert len(second_encoder.calls) == 1  # query is still encoded normally
    assert [hit.event.event_id for hit in second_hits] == [
        hit.event.event_id for hit in first_hits
    ]
    assert [hit.retrieval_score for hit in second_hits] == [
        hit.retrieval_score for hit in first_hits
    ]


def test_semantic_index_cache_invalidates_when_event_text_changes(tmp_path: Path):
    events_path = tmp_path / "events.jsonl"
    cache_dir = tmp_path / "cache"

    def write_events(message: str) -> None:
        events_path.write_text(
            json.dumps(event("evt-1", message)) + "\n", encoding="utf-8"
        )

    write_events("database connection refused")
    first_encoder = CountingSemanticEncoder()
    first = HybridEventRetriever.from_jsonl(
        events_path,
        semantic_encoder=first_encoder,
        semantic_cache_dir=cache_dir,
    )
    assert first.semantic_cache_status == "miss"

    write_events("database connection recovered")
    second_encoder = CountingSemanticEncoder()
    second = HybridEventRetriever.from_jsonl(
        events_path,
        semantic_encoder=second_encoder,
        semantic_cache_dir=cache_dir,
    )

    assert second.semantic_cache_status == "miss"
    assert len(second_encoder.calls) == 1
    assert second.stats.semantic_index_ready is True


def test_corrupt_semantic_cache_is_rebuilt(tmp_path: Path):
    events_path = tmp_path / "events.jsonl"
    cache_dir = tmp_path / "cache"
    events_path.write_text(
        json.dumps(event("evt-1", "database connection refused")) + "\n",
        encoding="utf-8",
    )

    first = HybridEventRetriever.from_jsonl(
        events_path,
        semantic_encoder=CountingSemanticEncoder(),
        semantic_cache_dir=cache_dir,
    )
    assert first.semantic_cache_status == "miss"

    matrix_path = next(cache_dir.glob("semantic-*.npy"))
    matrix_path.write_bytes(b"corrupt-cache")

    second_encoder = CountingSemanticEncoder()
    second = HybridEventRetriever.from_jsonl(
        events_path,
        semantic_encoder=second_encoder,
        semantic_cache_dir=cache_dir,
    )

    assert second.semantic_cache_status == "miss"
    assert len(second_encoder.calls) == 1
    assert second.stats.semantic_index_ready is True


def test_time_bounds_filter_events_inclusively_and_keep_original_ids():
    retriever = HybridEventRetriever(
        [
            event("evt-before", "ads retrieval failed", timestamp_iso="2024-02-21T00:31:49Z"),
            event("evt-start", "ads retrieval failed", timestamp_iso="2024-02-21T00:31:50+00:00"),
            event("evt-middle", "ads retrieval failed request error", timestamp_iso="2024-02-21T00:31:56+00:00"),
            event("evt-end", "ads retrieval failed request error", timestamp_iso="2024-02-21T00:32:10+00:00"),
            event("evt-after", "ads retrieval failed", timestamp_iso="2024-02-21T00:32:11+00:00"),
        ]
    )

    hits = retriever.search(
        "ads retrieval failed",
        top_k=10,
        start_time="2024-02-21T00:31:50Z",
        end_time="2024-02-21T00:32:10+00:00",
    )

    hit_ids = {hit.event.event_id for hit in hits}
    assert "evt-start" in hit_ids
    assert "evt-middle" in hit_ids
    assert "evt-end" in hit_ids
    assert "evt-before" not in hit_ids
    assert "evt-after" not in hit_ids


def test_time_filter_excludes_events_without_timestamps():
    retriever = HybridEventRetriever(
        [
            event("evt-timed", "ads retrieval failed", timestamp_iso="2024-02-21T00:31:56Z"),
            event("evt-untimed", "ads retrieval failed", timestamp_iso=None),
        ]
    )

    hits = retriever.search(
        "ads retrieval failed", start_time="2024-02-21T00:31:00Z"
    )
    assert [hit.event.event_id for hit in hits] == ["evt-timed"]


def test_time_bounds_reject_naive_or_invalid_values():
    retriever = HybridEventRetriever([event("evt-1", "ads retrieval failed")])
    with pytest.raises(ValueError, match="timezone-aware"):
        retriever.search("ads retrieval failed", start_time="2024-02-21T00:31:00")
    with pytest.raises(ValueError, match="timezone-aware"):
        retriever.search("ads retrieval failed", end_time="not-a-time")
    with pytest.raises(TypeError, match="start_time"):
        retriever.search("ads retrieval failed", start_time=123)  # type: ignore[arg-type]


def test_time_bounds_reject_start_after_end():
    retriever = HybridEventRetriever([event("evt-1", "ads retrieval failed")])
    with pytest.raises(ValueError, match="start_time must be less than or equal to end_time"):
        retriever.search(
            "ads retrieval failed",
            start_time="2024-02-21T00:32:00Z",
            end_time="2024-02-21T00:31:00Z",
        )


def test_duplicate_hit_grouping_preserves_every_event_id_and_uses_best_ranked_representative():
    from src.retrieval import group_duplicate_hits

    retriever = HybridEventRetriever(
        [
            event("evt-error-1", "request error", timestamp_iso="2024-02-21T00:31:57Z"),
            event("evt-error-2", "  REQUEST   ERROR ", timestamp_iso="2024-02-21T00:31:58Z"),
            event("evt-error-3", "request error", timestamp_iso="2024-02-21T00:31:59Z"),
            event("evt-cart", "adding to cart", timestamp_iso="2024-02-21T00:31:58Z"),
        ]
    )
    hits = retriever.search("request error", top_k=10)
    groups = group_duplicate_hits(hits, window_seconds=2.0)

    error_group = next(group for group in groups if group.representative.event.message.lower().strip() == "request error")
    assert error_group.occurrence_count == 3
    assert set(error_group.event_ids) == {"evt-error-1", "evt-error-2", "evt-error-3"}
    assert error_group.representative.event.event_id == hits[0].event.event_id
    assert error_group.first_seen == "2024-02-21T00:31:57+00:00"
    assert error_group.last_seen == "2024-02-21T00:31:59+00:00"

    flattened_ids = [event_id for group in groups for event_id in group.event_ids]
    assert sorted(flattened_ids) == sorted(hit.event.event_id for hit in hits)
    assert len(flattened_ids) == len(set(flattened_ids))


def test_duplicate_hit_grouping_keeps_services_separate():
    from src.retrieval import group_duplicate_hits

    retriever = HybridEventRetriever(
        [
            event("evt-front", "request error", service="frontend", timestamp_iso="2024-02-21T00:31:57Z"),
            event("evt-checkout", "request error", service="checkoutservice", timestamp_iso="2024-02-21T00:31:58Z"),
        ]
    )
    hits = retriever.search("request error", top_k=10)
    groups = group_duplicate_hits(hits, window_seconds=2.0)

    assert len(groups) == 2
    assert {group.representative.event.service for group in groups} == {
        "frontend",
        "checkoutservice",
    }


def test_duplicate_hit_grouping_splits_events_outside_anchor_window():
    from src.retrieval import group_duplicate_hits

    retriever = HybridEventRetriever(
        [
            event("evt-1", "request error", timestamp_iso="2024-02-21T00:31:57Z"),
            event("evt-2", "request error", timestamp_iso="2024-02-21T00:31:59Z"),
            event("evt-3", "request error", timestamp_iso="2024-02-21T00:32:00Z"),
        ]
    )
    hits = retriever.search("request error", top_k=10)
    groups = group_duplicate_hits(hits, window_seconds=2.0)

    sizes = sorted(group.occurrence_count for group in groups)
    assert sizes == [1, 2]
    assert {event_id for group in groups for event_id in group.event_ids} == {
        "evt-1",
        "evt-2",
        "evt-3",
    }


def test_duplicate_hit_grouping_does_not_group_missing_timestamps():
    from src.retrieval import group_duplicate_hits

    retriever = HybridEventRetriever(
        [
            event("evt-1", "request error", timestamp_iso=None),
            event("evt-2", "request error", timestamp_iso=None),
        ]
    )
    hits = retriever.search("request error", top_k=10)
    groups = group_duplicate_hits(hits)

    assert len(groups) == 2
    assert all(group.occurrence_count == 1 for group in groups)
    assert all(group.first_seen is None and group.last_seen is None for group in groups)


def test_duplicate_hit_grouping_rejects_invalid_window():
    from src.retrieval import group_duplicate_hits

    with pytest.raises(ValueError, match="finite non-negative"):
        group_duplicate_hits([], window_seconds=-1)
    with pytest.raises(ValueError, match="finite non-negative"):
        group_duplicate_hits([], window_seconds=float("nan"))


def test_top_k_per_service_limits_each_service_after_global_relevance_ranking():
    retriever = HybridEventRetriever(
        [
            event("front-1", "database connection timeout", service="frontend"),
            event("front-2", "database connection timeout", service="frontend"),
            event("checkout-1", "database connection timeout", service="checkoutservice"),
            event("checkout-2", "database connection timeout", service="checkoutservice"),
        ]
    )

    hits = retriever.search(
        "database connection timeout",
        top_k=4,
        top_k_per_service=1,
    )

    services = [hit.event.service for hit in hits]
    assert len(hits) == 2
    assert services.count("frontend") == 1
    assert services.count("checkoutservice") == 1


def test_top_k_per_service_validates_positive_integer():
    retriever = HybridEventRetriever([event("evt-1", "connection timeout")])
    with pytest.raises(ValueError, match="top_k_per_service must be a positive integer"):
        retriever.search("connection timeout", top_k_per_service=0)
    with pytest.raises(ValueError, match="top_k_per_service must be a positive integer"):
        retriever.search("connection timeout", top_k_per_service=True)
