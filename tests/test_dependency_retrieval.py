from __future__ import annotations

from src.retrieval import (
    HybridEventRetriever,
    ServiceDependencyIndex,
    dependency_expansion_to_dict,
    retrieve_dependency_context,
)


def event(event_id: str, message: str, service: str) -> dict:
    return {
        "event_id": event_id,
        "timestamp_iso": "2024-02-21T00:31:56+00:00",
        "severity": "ERROR",
        "service": service,
        "message": message,
        "source_file": "sanitized.jsonl",
        "line_number": 1,
    }


def graph_payload() -> dict:
    # Matches _graph_payload output from incident_runner. Its `source` field
    # contains provenance when canonical consumer/provider fields are present.
    return {
        "directed": True,
        "nodes": [
            {"id": "frontendservice"},
            {"id": "checkoutservice"},
            {"id": "currencyservice"},
            {"id": "paymentservice"},
        ],
        "edges": [
            {
                "source": "configured_dependency_map",
                "target": "checkoutservice",
                "consumer": "frontendservice",
                "provider": "checkoutservice",
                "confidence": 0.9,
                "observation_count": 3,
                "dependency_direction": "consumer_to_provider",
                "metadata": {"review_status": "configured"},
            },
            {
                "source": "configured_dependency_map",
                "target": "currencyservice",
                "consumer": "checkoutservice",
                "provider": "currencyservice",
                "confidence": 0.8,
                "observation_count": 2,
                "dependency_direction": "consumer_to_provider",
                "metadata": {},
            },
            {
                "source": "manual_annotation",
                "target": "paymentservice",
                "consumer": "checkoutservice",
                "provider": "paymentservice",
                "confidence": 0.4,
                "observation_count": 0,
                "dependency_direction": "consumer_to_provider",
                "metadata": {},
            },
        ],
    }


def build_retriever() -> HybridEventRetriever:
    return HybridEventRetriever(
        [
            event("seed-1", "frontend request error", "frontendservice"),
            event("checkout-1", "checkout database connection timeout", "checkoutservice"),
            event("checkout-2", "checkout payment timeout", "checkoutservice"),
            event("currency-1", "currency database connection timeout", "currencyservice"),
            event("payment-1", "payment connection timeout", "paymentservice"),
            event("unrelated-1", "checkout database connection timeout", "unrelatedservice"),
        ]
    )


def test_dependency_index_reads_pipeline_graph_payload_and_provenance():
    index = ServiceDependencyIndex.from_payload(graph_payload())

    assert index.nodes == {
        "frontendservice", "checkoutservice", "currencyservice", "paymentservice"
    }
    assert index.edges[0].consumer == "frontendservice"
    assert index.edges[0].provider == "checkoutservice"
    assert index.edges[0].provenance_source == "configured_dependency_map"
    assert index.edges[0].confidence == 0.9
    assert index.edges[0].metadata["review_status"] == "configured"


def test_provider_expansion_retrieves_related_services_without_changing_base_hits():
    retriever = build_retriever()
    base_hits = retriever.search("frontend request error", top_k=1)
    original_score = base_hits[0].retrieval_score
    index = ServiceDependencyIndex.from_payload(graph_payload())

    result = retrieve_dependency_context(
        retriever,
        "database connection timeout",
        base_hits,
        index,
        direction="providers",
        max_hops=2,
        top_k_per_service=1,
    )

    assert result.seed_services == ("frontendservice",)
    assert result.matched_seed_services == ("frontendservice",)
    assert result.unmatched_seed_services == ()
    assert {item.service for item in result.expanded_services} == {
        "checkoutservice", "currencyservice", "paymentservice"
    }
    assert {item.hit.event.service for item in result.hits} == {
        "checkoutservice", "currencyservice", "paymentservice"
    }
    assert len(result.hits) == 3
    checkout_hit = next(item for item in result.hits if item.hit.event.service == "checkoutservice")
    assert checkout_hit.paths[0].service_path == ("frontendservice", "checkoutservice")
    assert checkout_hit.hit.event.event_id == "checkout-1"
    assert base_hits[0].retrieval_score == original_score


def test_consumer_direction_traverses_dependency_in_reverse():
    retriever = build_retriever()
    seed = retriever.search("currency database timeout", services={"currencyservice"}, top_k=1)
    index = ServiceDependencyIndex.from_payload(graph_payload())

    result = retrieve_dependency_context(
        retriever,
        "checkout database timeout",
        seed,
        index,
        direction="consumers",
        max_hops=1,
        top_k_per_service=2,
    )

    assert result.seed_services == ("currencyservice",)
    assert [item.service for item in result.expanded_services] == ["checkoutservice"]
    assert result.expanded_services[0].paths[0].edges[0].traversal == "provider_to_consumer"


def test_both_direction_is_deterministic_and_avoids_cycles():
    payload = graph_payload()
    payload["edges"].append(
        {
            "source": "configured_dependency_map",
            "target": "checkoutservice",
            "consumer": "paymentservice",
            "provider": "checkoutservice",
            "confidence": 1.0,
            "observation_count": 1,
            "dependency_direction": "consumer_to_provider",
            "metadata": {},
        }
    )
    index = ServiceDependencyIndex.from_payload(payload)
    _, matched, unmatched, expanded, omitted = index.expand(
        ["checkoutservice"], direction="both", max_hops=3
    )

    services = [item.service for item in expanded]
    assert matched == ("checkoutservice",)
    assert unmatched == ()
    assert services == ["currencyservice", "frontendservice", "paymentservice"]
    assert "checkoutservice" not in services
    assert omitted == 0


def test_unmatched_seed_service_does_not_infer_frontend_alias():
    index = ServiceDependencyIndex.from_payload(graph_payload())

    # This is the known RCAEval naming mismatch: logs can say `frontend`,
    # while a configured dependency plan says `frontendservice`. No alias is inferred.
    frontend_log = HybridEventRetriever(
        [event("frontend-log", "frontend request error", "frontend")]
    )
    frontend_seed = frontend_log.search("frontend request error", top_k=1)
    result = retrieve_dependency_context(
        frontend_log,
        "checkout timeout",
        frontend_seed,
        index,
    )

    assert result.seed_services == ("frontend",)
    assert result.matched_seed_services == ()
    assert result.unmatched_seed_services == ("frontend",)
    assert result.expanded_services == ()
    assert result.hits == ()


def test_minimum_edge_confidence_filters_configured_paths():
    index = ServiceDependencyIndex.from_payload(graph_payload())
    _, _, _, expanded, _ = index.expand(
        ["checkoutservice"], direction="providers", max_hops=1, min_edge_confidence=0.5
    )
    assert [item.service for item in expanded] == ["currencyservice"]


def test_expansion_respects_max_services_and_reports_omissions():
    index = ServiceDependencyIndex.from_payload(graph_payload())
    _, _, _, expanded, omitted = index.expand(
        ["frontendservice"], direction="providers", max_hops=2, max_services=1
    )
    assert len(expanded) == 1
    assert omitted == 2


def test_graph_expansion_applies_time_filter_and_per_service_limit():
    retriever = build_retriever()
    seed = retriever.search("frontend request error", top_k=1)
    index = ServiceDependencyIndex.from_payload(graph_payload())

    result = retrieve_dependency_context(
        retriever,
        "database connection timeout",
        seed,
        index,
        direction="providers",
        max_hops=2,
        top_k_per_service=1,
        start_time="2024-02-21T00:31:00Z",
        end_time="2024-02-21T00:32:00Z",
    )

    counts = {}
    for item in result.hits:
        counts[item.hit.event.service] = counts.get(item.hit.event.service, 0) + 1
    assert counts == {"checkoutservice": 1, "currencyservice": 1, "paymentservice": 1}


def test_serialized_expansion_keeps_paths_separate_from_relevance_scores():
    retriever = build_retriever()
    seed = retriever.search("frontend request error", top_k=1)
    index = ServiceDependencyIndex.from_payload(graph_payload())
    result = retrieve_dependency_context(
        retriever, "database timeout", seed, index, max_hops=1
    )
    payload = dependency_expansion_to_dict(result)

    assert payload["enabled"] is True
    assert payload["matched_seed_services"] == ["frontendservice"]
    assert payload["expanded_hit_count"] == 2
    assert payload["hits"][0]["dependency_paths"][0]["edges"][0]["provenance_source"] == "configured_dependency_map"
    assert "proof of causality" in payload["interpretation_note"]


def test_dependency_index_rejects_invalid_direction_and_confidence():
    payload = graph_payload()
    payload["edges"][0]["dependency_direction"] = "provider_to_consumer"
    try:
        ServiceDependencyIndex.from_payload(payload)
    except ValueError as exc:
        assert "unsupported direction" in str(exc)
    else:
        raise AssertionError("unsupported dependency direction should be rejected")

    payload = graph_payload()
    payload["edges"][0]["confidence"] = 1.5
    try:
        ServiceDependencyIndex.from_payload(payload)
    except ValueError as exc:
        assert "between 0 and 1" in str(exc)
    else:
        raise AssertionError("invalid confidence should be rejected")


def test_search_events_cli_emits_separate_graph_expansion_payload(tmp_path, monkeypatch, capsys):
    import json
    import sys

    from scripts import search_events

    events_path = tmp_path / "events.jsonl"
    events_path.write_text(
        "\n".join(
            [
                json.dumps(event("front-1", "frontend request failed", "frontend")),
                json.dumps(event("checkout-1", "frontend request failed; checkout database timeout", "checkoutservice")),
            ]
        ) + "\n",
        encoding="utf-8",
    )
    graph_path = tmp_path / "dependency_graph.json"
    graph_path.write_text(
        json.dumps(
            {
                "directed": True,
                "nodes": [{"id": "frontend"}, {"id": "checkoutservice"}],
                "edges": [
                    {
                        "source": "configured_dependency_map",
                        "target": "checkoutservice",
                        "consumer": "frontend",
                        "provider": "checkoutservice",
                        "confidence": 1.0,
                        "observation_count": 0,
                        "dependency_direction": "consumer_to_provider",
                        "metadata": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "search_events",
            "--events", str(events_path),
            "--query", "frontend request failed",
            "--dependency-graph", str(graph_path),
            "--top-k", "1",
            "--graph-top-k-per-service", "1",
            "--graph-seed-top-k", "1",
        ],
    )

    assert search_events.main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["hits"][0]["event_id"] == "front-1"
    assert payload["graph_expansion"]["matched_seed_services"] == ["frontend"]
    assert payload["graph_expansion"]["hits"][0]["event_id"] == "checkout-1"
    assert payload["graph_expansion"]["hits"][0]["dependency_paths"][0]["service_path"] == [
        "frontend", "checkoutservice"
    ]


def rcaeval_dependency_payload() -> dict:
    return {
        "schema_version": 1,
        "direction_convention": "consumer_service -> dependency_service",
        "source": "RCAEval trace parentSpanID relationships",
        "n_unique_service_dependencies": 3,
        "n_unresolved_parent_spans": 0,
        "n_same_service_parent_child_pairs": 0,
        "edges": [
            {
                "consumer_service": "frontendservice",
                "dependency_service": "checkoutservice",
                "direction": "caller_depends_on_callee",
                "relationship": "trace_parent_child_call",
                "call_count": 311,
                "example_trace_ids": ["trace-a"],
                "example_parent_span_ids": ["parent-a"],
                "example_child_span_ids": ["child-a"],
            },
            {
                "consumer_service": "frontendservice",
                "dependency_service": "currencyservice",
                "direction": "caller_depends_on_callee",
                "relationship": "trace_parent_child_call",
                "call_count": 21689,
                "example_trace_ids": ["trace-b"],
                "example_parent_span_ids": ["parent-b"],
                "example_child_span_ids": ["child-b"],
            },
            {
                "consumer_service": "checkoutservice",
                "dependency_service": "paymentservice",
                "direction": "caller_depends_on_callee",
                "relationship": "trace_parent_child_call",
                "call_count": 310,
                "example_trace_ids": ["trace-c"],
                "example_parent_span_ids": ["parent-c"],
                "example_child_span_ids": ["child-c"],
            },
        ],
    }


def test_dependency_index_reads_native_rcaeval_trace_dependency_artifact():
    index = ServiceDependencyIndex.from_payload(rcaeval_dependency_payload())

    assert index.nodes == {
        "frontendservice", "checkoutservice", "currencyservice", "paymentservice"
    }
    assert len(index.edges) == 3
    frontend_checkout = next(
        edge for edge in index.edges
        if edge.consumer == "frontendservice" and edge.provider == "checkoutservice"
    )
    assert frontend_checkout.provenance_source == "RCAEval trace parentSpanID relationships"
    assert frontend_checkout.observation_count == 311
    assert frontend_checkout.confidence is None  # The adapter does not supply confidence.
    assert frontend_checkout.metadata["relationship"] == "trace_parent_child_call"
    assert frontend_checkout.metadata["example_trace_ids"] == ["trace-a"]


def test_rcaeval_trace_graph_expands_frontend_with_explicit_alias_only():
    retriever = HybridEventRetriever(
        [
            event("front-1", "failed to retrieve ads", "frontend"),
            event("checkout-1", "checkout request timeout", "checkoutservice"),
            event("currency-1", "currency conversion timeout", "currencyservice"),
            event("payment-1", "payment authorization timeout", "paymentservice"),
            event("ads-1", "adservice request unavailable", "adservice"),
        ]
    )
    seed = retriever.search("failed to retrieve ads", services={"frontend"}, top_k=1)
    index = ServiceDependencyIndex.from_payload(rcaeval_dependency_payload())

    no_alias = retrieve_dependency_context(
        retriever, "timeout", seed, index, direction="providers", max_hops=2
    )
    assert no_alias.unmatched_seed_services == ("frontend",)
    assert no_alias.expanded_services == ()

    expanded = retrieve_dependency_context(
        retriever,
        "timeout",
        seed,
        index,
        direction="providers",
        max_hops=2,
        service_aliases={"frontend": "frontendservice"},
    )
    assert expanded.seed_services == ("frontend",)
    assert expanded.matched_seed_services == ("frontend",)
    assert expanded.unmatched_seed_services == ()
    assert expanded.seed_aliases_applied == {"frontend": "frontendservice"}
    assert {item.service for item in expanded.expanded_services} == {
        "checkoutservice", "currencyservice", "paymentservice"
    }
    assert "adservice" not in {item.service for item in expanded.expanded_services}

    checkout = next(item for item in expanded.hits if item.hit.event.service == "checkoutservice")
    edge = checkout.paths[0].edges[0]
    assert edge.provenance_source == "RCAEval trace parentSpanID relationships"
    assert edge.observation_count == 311
    assert edge.confidence is None


def test_unknown_trace_confidence_is_not_fabricated_or_filtered_by_threshold():
    index = ServiceDependencyIndex.from_payload(rcaeval_dependency_payload())
    _, matched, unmatched, expanded, _ = index.expand(
        ["frontendservice"], direction="providers", max_hops=1, min_edge_confidence=0.99
    )
    assert matched == ("frontendservice",)
    assert unmatched == ()
    assert {item.service for item in expanded} == {"checkoutservice", "currencyservice"}
    assert all(path.edges[0].confidence is None for item in expanded for path in item.paths)


def test_rcaeval_dependency_loader_rejects_unsupported_direction_and_bad_call_count():
    payload = rcaeval_dependency_payload()
    payload["direction_convention"] = "dependency_service -> consumer_service"
    try:
        ServiceDependencyIndex.from_payload(payload)
    except ValueError as exc:
        assert "direction_convention" in str(exc)
    else:
        raise AssertionError("unsupported RCAEval direction convention should be rejected")

    payload = rcaeval_dependency_payload()
    payload["edges"][0]["call_count"] = -1
    try:
        ServiceDependencyIndex.from_payload(payload)
    except ValueError as exc:
        assert "call_count" in str(exc)
    else:
        raise AssertionError("negative call count should be rejected")


def test_explicit_service_alias_requires_existing_target_and_no_chains():
    retriever = HybridEventRetriever([event("front-1", "frontend error", "frontend")])
    seed = retriever.search("frontend error", top_k=1)
    index = ServiceDependencyIndex.from_payload(rcaeval_dependency_payload())

    for aliases, expected in [
        ({"frontend": "missingservice"}, "not present"),
        ({"frontend": "checkoutservice", "checkoutservice": "currencyservice"}, "chains"),
    ]:
        try:
            retrieve_dependency_context(
                retriever, "timeout", seed, index, service_aliases=aliases
            )
        except ValueError as exc:
            assert expected in str(exc)
        else:
            raise AssertionError("invalid service aliases should be rejected")


def test_expansion_json_reports_explicit_alias_and_trace_provenance():
    retriever = HybridEventRetriever(
        [
            event("front-1", "frontend issue", "frontend"),
            event("checkout-1", "checkout timeout", "checkoutservice"),
        ]
    )
    seed = retriever.search("frontend issue", top_k=1)
    index = ServiceDependencyIndex.from_payload(rcaeval_dependency_payload())
    result = retrieve_dependency_context(
        retriever,
        "checkout timeout",
        seed,
        index,
        max_hops=1,
        service_aliases={"frontend": "frontendservice"},
    )
    payload = dependency_expansion_to_dict(result)

    assert payload["seed_aliases_applied"] == {"frontend": "frontendservice"}
    assert payload["graph_provenance_sources"] == ["RCAEval trace parentSpanID relationships"]
    assert payload["matched_seed_services"] == ["frontend"]
    checkout = next(item for item in payload["expanded_services"] if item["service"] == "checkoutservice")
    edge = checkout["paths"][0]["edges"][0]
    assert edge["provenance_source"] == "RCAEval trace parentSpanID relationships"
    assert edge["observation_count"] == 311
    assert edge["confidence"] is None
    assert edge["metadata"]["example_trace_ids"] == ["trace-a"]
    assert "not root cause" in payload["interpretation_note"]


def test_search_events_cli_loads_rcaeval_artifact_and_explicit_alias(tmp_path, monkeypatch, capsys):
    import json
    import sys

    from scripts import search_events

    events_path = tmp_path / "events.jsonl"
    events_path.write_text(
        "\n".join(
            [
                json.dumps(event("front-1", "failed to retrieve ads", "frontend")),
                json.dumps(event("checkout-1", "failed to retrieve ads; checkout database timeout", "checkoutservice")),
            ]
        ) + "\n",
        encoding="utf-8",
    )
    graph_path = tmp_path / "service_dependencies.json"
    graph_path.write_text(json.dumps(rcaeval_dependency_payload()), encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "search_events",
            "--events", str(events_path),
            "--query", "failed to retrieve ads",
            "--dependency-graph", str(graph_path),
            "--service-alias", "frontend=frontendservice",
            "--graph-max-hops", "1",
            "--top-k", "1",
            "--graph-top-k-per-service", "1",
            "--graph-seed-top-k", "1",
        ],
    )

    assert search_events.main() == 0
    payload = json.loads(capsys.readouterr().out)
    expansion = payload["graph_expansion"]
    assert expansion["seed_aliases_applied"] == {"frontend": "frontendservice"}
    assert expansion["matched_seed_services"] == ["frontend"]
    assert expansion["hits"][0]["service"] == "checkoutservice"
    edge = expansion["hits"][0]["dependency_paths"][0]["edges"][0]
    assert edge["provenance_source"] == "RCAEval trace parentSpanID relationships"
    assert edge["observation_count"] == 311


def test_error_only_graph_filter_keeps_explicit_error_indicators_without_rescoring():
    events = [
        event("seed", "checkout database symptom", "frontendservice"),
        event("checkout-error", "checkout database connection timeout", "checkoutservice"),
        event("checkout-routine", "checkout database query completed", "checkoutservice"),
    ]
    events[2]["severity"] = "INFO"
    retriever = HybridEventRetriever(events)
    seed_hits = retriever.search("checkout database symptom", services={"frontendservice"}, top_k=1)
    index = ServiceDependencyIndex.from_payload(
        {
            "directed": True,
            "nodes": [{"id": "frontendservice"}, {"id": "checkoutservice"}],
            "edges": [
                {
                    "consumer": "frontendservice",
                    "provider": "checkoutservice",
                    "source": "test_trace",
                    "confidence": None,
                    "observation_count": 3,
                    "dependency_direction": "consumer_to_provider",
                    "metadata": {},
                }
            ],
        }
    )
    result = retrieve_dependency_context(
        retriever,
        "checkout database",
        seed_hits,
        index,
        max_hops=1,
        top_k_per_service=5,
    )

    before_scores = {item.hit.event.event_id: item.hit.retrieval_score for item in result.hits}
    payload = dependency_expansion_to_dict(result, error_only=True)

    assert payload["expanded_hit_count"] == 2
    assert payload["error_indicator_hit_count"] == 1
    assert payload["filtered_out_hit_count"] == 1
    assert [item["event_id"] for item in payload["hits"]] == ["checkout-error"]
    assert payload["hits"][0]["error_indicator"]["matched"] is True
    assert "message:timeout" in payload["hits"][0]["error_indicator"]["indicators"]
    assert before_scores == {item.hit.event.event_id: item.hit.retrieval_score for item in result.hits}
    assert "heuristic" in payload["result_controls"]["policy"]


def test_graph_duplicate_collapse_preserves_members_and_merged_paths():
    events = [
        event("seed", "checkout database symptom", "frontendservice"),
        event("checkout-copy-a", "checkout database connection timeout", "checkoutservice"),
        event("checkout-copy-b", "checkout database connection timeout", "checkoutservice"),
    ]
    retriever = HybridEventRetriever(events)
    seed_hits = retriever.search("checkout database symptom", services={"frontendservice"}, top_k=1)
    index = ServiceDependencyIndex.from_payload(
        {
            "directed": True,
            "nodes": [{"id": "frontendservice"}, {"id": "checkoutservice"}],
            "edges": [
                {
                    "consumer": "frontendservice",
                    "provider": "checkoutservice",
                    "source": "test_trace",
                    "confidence": None,
                    "observation_count": 3,
                    "dependency_direction": "consumer_to_provider",
                    "metadata": {},
                }
            ],
        }
    )
    result = retrieve_dependency_context(
        retriever,
        "checkout database connection timeout",
        seed_hits,
        index,
        max_hops=1,
        top_k_per_service=5,
    )
    payload = dependency_expansion_to_dict(
        result,
        collapse_duplicates=True,
        duplicate_window_seconds=2.0,
    )

    assert payload["expanded_hit_count"] == 2
    assert payload["displayed_hit_count"] == 1
    group = payload["hits"][0]
    assert group["occurrence_count"] == 2
    assert set(group["member_event_ids"]) == {"checkout-copy-a", "checkout-copy-b"}
    assert len(group["members"]) == 2
    assert group["dependency_paths"][0]["service_path"] == [
        "frontendservice", "checkoutservice"
    ]
    assert "occurrence_count does not boost relevance" in group["group_score_policy"]


def test_graph_top_k_caps_display_rows_and_reports_omitted_count():
    events = [
        event("seed", "checkout database symptom", "frontendservice"),
        event("checkout-a", "checkout database timeout one", "checkoutservice"),
        event("checkout-b", "checkout database timeout two", "checkoutservice"),
        event("checkout-c", "checkout database timeout three", "checkoutservice"),
    ]
    retriever = HybridEventRetriever(events)
    seed_hits = retriever.search("checkout database symptom", services={"frontendservice"}, top_k=1)
    index = ServiceDependencyIndex.from_payload(
        {
            "directed": True,
            "nodes": [{"id": "frontendservice"}, {"id": "checkoutservice"}],
            "edges": [
                {
                    "consumer": "frontendservice",
                    "provider": "checkoutservice",
                    "source": "test_trace",
                    "confidence": None,
                    "observation_count": 3,
                    "dependency_direction": "consumer_to_provider",
                    "metadata": {},
                }
            ],
        }
    )
    result = retrieve_dependency_context(
        retriever,
        "checkout database timeout",
        seed_hits,
        index,
        max_hops=1,
        top_k_per_service=5,
    )
    payload = dependency_expansion_to_dict(result, max_hits=1)

    assert payload["expanded_hit_count"] == 3
    assert payload["displayed_hit_count"] == 1
    assert payload["omitted_display_row_count_by_cap"] == 2
    assert payload["result_controls"]["max_hits"] == 1


def test_cli_graph_error_filter_and_duplicate_controls_are_wired(tmp_path, monkeypatch, capsys):
    import json
    import sys

    from scripts import search_events

    events_path = tmp_path / "events.jsonl"
    rows = [
        event("seed", "checkout database symptom", "frontendservice"),
        event("checkout-error", "checkout database connection timeout", "checkoutservice"),
        event("checkout-routine", "checkout database query completed", "checkoutservice"),
    ]
    rows[2]["severity"] = "INFO"
    events_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    graph_path = tmp_path / "dependency_graph.json"
    graph_path.write_text(
        json.dumps(
            {
                "directed": True,
                "nodes": [{"id": "frontendservice"}, {"id": "checkoutservice"}],
                "edges": [
                    {
                        "source": "test_trace",
                        "target": "checkoutservice",
                        "consumer": "frontendservice",
                        "provider": "checkoutservice",
                        "confidence": None,
                        "observation_count": 3,
                        "dependency_direction": "consumer_to_provider",
                        "metadata": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "search_events",
            "--events", str(events_path),
            "--query", "checkout database symptom",
            "--service", "frontendservice",
            "--dependency-graph", str(graph_path),
            "--top-k", "1",
            "--graph-seed-top-k", "1",
            "--graph-top-k-per-service", "5",
            "--graph-top-k", "5",
            "--graph-error-only",
            "--collapse-graph-duplicates",
        ],
    )

    assert search_events.main() == 0
    payload = json.loads(capsys.readouterr().out)
    expansion = payload["graph_expansion"]
    assert expansion["expanded_hit_count"] == 2
    assert expansion["filtered_out_hit_count"] == 1
    assert [item["event_id"] for item in expansion["hits"]] == ["checkout-error"]
    assert expansion["result_controls"]["error_only"] is True
    assert expansion["result_controls"]["collapse_duplicates"] is True
