"""Exercise the real Member 1 -> Member 3 -> Member 2 -> Member 3 contract.

Skip only if the upstream modules are absent. Import errors from present modules
are not caught, so broken integration is visible in CI.
"""
from __future__ import annotations

import importlib.util

import pytest

if (
    importlib.util.find_spec("src.log_intelligence") is None
    or importlib.util.find_spec("src.graphs") is None
    or importlib.util.find_spec("src.graphs.temporal_graph") is None
    or importlib.util.find_spec("src.graphs.dependency_graph") is None
):
    pytest.skip(
        "Member 1 log intelligence or Member 2 graph modules are not present",
        allow_module_level=True,
    )

from src.evidence import (
    EventStore,
    EvidenceBuilder,
    dependency_links_from_graphs,
    temporal_graph_records_from_store,
    temporal_links_from_graph,
)
from src.graphs.dependency_graph import ServiceDependencyGraph
from src.graphs.temporal_graph import TemporalEventGraph
from src.log_intelligence import LogEvent


def test_member1_logevent_record_flows_through_member2_graphs_and_member3_evidence():
    database_event = LogEvent(
        event_id="evt_0000000000000001",
        timestamp_iso="2026-10-08T10:00:00+00:00",
        severity="ERROR",
        service="database",
        message="connection pool exhausted",
        source_file="database.log",
        line_number=17,
        raw="2026-10-08T10:00:00Z ERROR database connection pool exhausted",
        parser="generic_iso",
    )
    checkout_event = LogEvent(
        event_id="evt_0000000000000002",
        timestamp_iso="2026-10-08T10:00:01+00:00",
        severity="ERROR",
        service="checkout",
        message="checkout request timed out",
        source_file="checkout.log",
        line_number=23,
        raw="2026-10-08T10:00:01Z ERROR checkout request timed out",
        parser="generic_iso",
    )

    # Use Member 1's actual JSON-ready record method, not hand-written graph dicts.
    store = EventStore([database_event.to_record(), checkout_event.to_record()])
    graph_records = temporal_graph_records_from_store(store)

    assert [record["event_id"] for record in graph_records] == [
        database_event.event_id,
        checkout_event.event_id,
    ]
    assert graph_records[0]["timestamp"] == database_event.timestamp_iso
    assert graph_records[0]["level"] == database_event.severity

    temporal = TemporalEventGraph(max_gap_seconds=30).build(graph_records)
    dependencies = ServiceDependencyGraph().build([("checkout", "database")])

    temporal_links = temporal_links_from_graph(
        temporal,
        [
            {
                "source_event_id": database_event.event_id,
                "target_event_id": checkout_event.event_id,
                "candidate_event_id": checkout_event.event_id,
                "polarity": "supporting",
                "score": 0.9,
                "reason": "The database event precedes the checkout symptom.",
            }
        ],
    )
    dependency_links = dependency_links_from_graphs(
        temporal,
        dependencies,
        [
            {
                # Deliberately reverse the input order; adapter must follow the
                # service graph's consumer -> provider direction.
                "source_event_id": database_event.event_id,
                "target_event_id": checkout_event.event_id,
                "candidate_event_id": checkout_event.event_id,
                "polarity": "supporting",
                "score": 0.9,
                "reason": "Checkout depends on the database service.",
            }
        ],
    )

    assert temporal.has_edge(database_event.event_id, checkout_event.event_id)
    assert temporal_links[0].source_event_id == database_event.event_id
    assert temporal_links[0].target_event_id == checkout_event.event_id
    assert dependency_links[0].source_event_id == checkout_event.event_id
    assert dependency_links[0].target_event_id == database_event.event_id
    assert dependency_links[0].metadata["source_service"] == "checkout"
    assert dependency_links[0].metadata["dependency_service"] == "database"

    # Complete the path into Member 3's validated, candidate-relative package.
    package = EvidenceBuilder(store).build_package(
        "integration-incident",
        [checkout_event.event_id],
        [*temporal_links, *dependency_links],
    )
    candidate = package.candidates[0]
    assert package.incident_id == "integration-incident"
    assert candidate.candidate_event_id == checkout_event.event_id
    assert set(candidate.supporting_events) == {database_event.event_id}
    assert len(candidate.evidence_items) == 2
    assert {item.evidence_type.value for item in candidate.evidence_items} == {
        "temporal",
        "dependency",
    }
    assert len(store) == temporal.number_of_nodes() == 2
