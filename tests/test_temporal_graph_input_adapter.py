from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.evidence import EventStore, temporal_graph_records_from_store


def test_temporal_graph_records_map_canonical_fields_without_losing_identity() -> None:
    store = EventStore(
        [
            {
                "event_id": "evt_db",
                "timestamp_iso": "2026-10-08T10:00:00+00:00",
                "severity": "ERROR",
                "service": "database",
                "message": "connection pool exhausted",
                "template": "connection pool exhausted",
                "source_file": "database.log",
                "line_number": 7,
            }
        ]
    )

    [record] = temporal_graph_records_from_store(store)

    assert record["event_id"] == "evt_db"
    assert record["timestamp"] == "2026-10-08T10:00:00+00:00"
    assert record["timestamp_iso"] == record["timestamp"]
    assert record["severity"] == "ERROR"
    assert record["level"] == "ERROR"
    assert record["service"] == "database"
    assert record["message"] == "connection pool exhausted"
    assert record["source_file"] == "database.log"
    assert record["line_number"] == 7


def test_temporal_graph_records_reject_event_without_timestamp() -> None:
    store = EventStore([{"event_id": "evt_missing", "message": "no timestamp"}])

    with pytest.raises(ValueError, match="requires a timestamp"):
        temporal_graph_records_from_store(store)


def test_event_store_rejects_timestamp_without_utc_offset() -> None:
    with pytest.raises(ValidationError, match="UTC offset"):
        EventStore(
            [
                {
                    "event_id": "evt_naive",
                    "timestamp_iso": "2026-10-08T10:00:00",
                    "message": "timezone is ambiguous",
                }
            ]
        )


def test_event_store_rejects_invalid_iso_timestamp_before_graph_adaptation() -> None:
    # EventStore validates ISO-8601 syntax before the graph adapter is called.
    with pytest.raises(ValidationError, match="timestamp_iso"):
        EventStore(
            [
                {
                    "event_id": "evt_invalid",
                    "timestamp_iso": "not-a-timestamp",
                    "message": "invalid timestamp",
                }
            ]
        )


def test_temporal_graph_records_require_event_store() -> None:
    with pytest.raises(TypeError, match="EventStore"):
        temporal_graph_records_from_store([])  # type: ignore[arg-type]
