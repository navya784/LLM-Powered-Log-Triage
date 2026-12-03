"""Convert canonical evidence events into the temporal-graph input contract.

Member 1's canonical event schema uses ``timestamp_iso`` and ``severity``.
Member 2's ``TemporalEventGraph`` currently expects ``timestamp`` and reads
``level`` as a display/feature attribute. This adapter is the explicit boundary
between those contracts; it does not infer timestamps or alter event identity.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from .event_store import EventStore


def temporal_graph_records_from_store(store: EventStore) -> list[dict[str, Any]]:
    """Create Member 2-compatible records from a validated :class:`EventStore`.

    The returned records preserve canonical IDs and timestamp strings. The
    ``timestamp`` alias is supplied for ``TemporalEventGraph`` and ``level`` is
    mapped from Member 1's canonical ``severity`` field. Both names are retained
    so downstream code can use the canonical and graph-specific vocabulary.

    Events without an ISO-8601 timestamp carrying an explicit UTC offset are
    rejected. A temporal graph cannot safely order such events, and silently
    dropping them would change the incident's event set.
    """
    if not isinstance(store, EventStore):
        raise TypeError("store must be an EventStore")

    records: list[dict[str, Any]] = []
    for event_id in store.ids():
        event = store.require(event_id)
        timestamp_iso = event.timestamp_iso
        if not isinstance(timestamp_iso, str) or not timestamp_iso.strip():
            raise ValueError(
                f"Event {event_id!r} has no timestamp_iso; temporal graph input "
                "requires a timestamp for every event"
            )

        try:
            parsed_timestamp = datetime.fromisoformat(
                timestamp_iso.replace("Z", "+00:00")
            )
        except ValueError as exc:
            raise ValueError(
                f"Event {event_id!r} has invalid timestamp_iso {timestamp_iso!r}"
            ) from exc

        if parsed_timestamp.tzinfo is None or parsed_timestamp.utcoffset() is None:
            raise ValueError(
                f"Event {event_id!r} timestamp_iso must include a UTC offset"
            )

        records.append(
            {
                "event_id": event.event_id,
                "timestamp": timestamp_iso,
                "timestamp_iso": timestamp_iso,
                "severity": event.severity,
                "level": event.severity,
                "service": event.service,
                "message": event.message,
                "template": event.template,
                "source_file": event.source_file,
                "line_number": event.line_number,
            }
        )

    return records
