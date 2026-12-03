# Member 3 event-to-graph integration contract

## Purpose

This document records the Member 3-owned boundary between Member 1's canonical
log events and Member 2's temporal graph input. It is based on the integration
snapshot used for this change; confirm that the same field names are present in
the latest integrated branch before merging.

## Field mapping

| Canonical Member 1 / EventStore field | Temporal graph field | Rule |
|---|---|---|
| `event_id` | `event_id` | Preserve exactly; never create a replacement ID in this adapter. |
| `timestamp_iso` | `timestamp` | Preserve the ISO string; require a parseable timezone-aware timestamp. |
| `timestamp_iso` | `timestamp_iso` | Retain the canonical field for traceability. |
| `severity` | `severity` and `level` | Preserve canonical severity and provide `level` for the current graph node contract. |
| `service` | `service` | Preserve the service name for dependency mapping. |
| `message` | `message` | Preserve the canonical message. |
| `template`, `source_file`, `line_number` | same names | Carry through for compatible consumers, even if the current graph builder does not store all of them as node attributes. |

## Runtime boundary

Use `EventStore` to validate and index canonical event records, then call:

```python
from src.evidence import EventStore, temporal_graph_records_from_store
from src.graphs.temporal_graph import TemporalEventGraph

store = EventStore(event.to_record() for event in log_events)
graph_records = temporal_graph_records_from_store(store)
temporal_graph = TemporalEventGraph(max_gap_seconds=30).build(graph_records)
```

The chosen `max_gap_seconds` is an example only. Set it using incident characteristics
and evaluate sensitivity; the adapter does not choose or infer the incident window.

## Fail-fast behavior

- Missing timestamps are rejected rather than silently omitted from the graph.
- Invalid ISO timestamps are rejected with the event ID in the error.
- Naive timestamps are rejected because their ordering is timezone-ambiguous.
- Event IDs and input order are preserved by the adapter; Member 2 performs graph ordering.
- `severity` is copied to `level`; no new severity inference is performed.

## Ownership

Member 3 owns this conversion boundary and its tests. Member 1 owns the canonical
`LogEvent` schema. Member 2 owns graph construction, edge semantics and temporal
window policy. Any change to these contracts should be coordinated and reflected
in this document and the cross-member integration test.
