# Temporal filtering for local event retrieval

The event retriever supports optional inclusive time bounds to restrict the
searchable event set before lexical/semantic ranking. This is a search filter,
not a causal inference rule.

## CLI

```powershell
python -m scripts.search_events `
  --events path/to/events.jsonl `
  --query "failed to retrieve ads" `
  --service frontend `
  --start-time "2024-02-21T00:31:50Z" `
  --end-time "2024-02-21T00:32:10Z" `
  --top-k 10
```

`--start-time` and `--end-time` accept timezone-aware ISO-8601 values. Both
bounds are inclusive. A supplied bound excludes events without a valid
timezone-aware `timestamp_iso`, because their temporal membership cannot be
established. Start must be less than or equal to end.

The JSON output records the supplied filters and includes a note explaining
that exclusion by time window is not evidence that an event did not occur.

## Python API

```python
hits = retriever.search(
    "failed to retrieve ads",
    services={"frontend"},
    start_time="2024-02-21T00:31:50Z",
    end_time="2024-02-21T00:32:10Z",
    top_k=10,
)
```

Time filters are optional. Omitting them preserves the previous search behavior.
Service/severity filtering and temporal filtering are applied before ranking.
Lexical and semantic scores, RRF weights, and evidence polarity are unchanged.

## Interpretation and limitations

- Time bounds are chosen by the caller and should be justified by the incident
  investigation protocol (for example, a documented symptom window).
- A time window can improve retrieval precision by excluding distant events,
  but it can also exclude delayed effects or earlier precursors if chosen too
  narrowly. Run sensitivity checks with wider windows.
- Retrieval scores are relevance signals only. They are not evidence polarity,
  causal confidence, calibrated probabilities, or proof of root cause.
- Every returned item retains its original event ID and source metadata.
- Filtering does not delete or modify the indexed source events.
- This feature does not change the evidence builder or automatically label
  retrieved events as supporting or contradicting.


## Exact duplicate-message grouping

For noisy windows, the CLI can group exact repeated messages for display without
deleting or rewriting the source events. Grouping requires the same exact
service, severity, and whitespace-normalized/case-folded message, and timestamps
within the configured interval from the first group member. Missing or invalid
timestamps remain separate records.

```powershell
python -m scripts.search_events `
  --events path/to/events.jsonl `
  --query "failed to retrieve ads" `
  --service frontend `
  --start-time "2024-02-21T00:31:50Z" `
  --end-time "2024-02-21T00:32:13Z" `
  --semantic-model "sentence-transformers/all-MiniLM-L6-v2" `
  --collapse-duplicates `
  --duplicate-window-seconds 2 `
  --candidate-pool-size 100 `
  --top-k 10
```

When grouping is enabled, `top_k` is the number of groups returned. Each result
contains a representative event and a `members` array with every member event's
original ID, timestamp, source location, retrieval score, and channel ranks. The
representative is the highest-ranked member; occurrence count does not boost its
score. The output reports any lower-ranked groups omitted after the top-k cut.

This is presentation-level aggregation, not evidence deletion, causal grouping,
or an automatic supporting/contradicting label. Do not replace the canonical
event store or evidence package with grouped records. Use the original member
event IDs when constructing evidence.

Grouping is intentionally conservative: near-duplicates with different messages
are not merged, and events without valid timestamps are never grouped. The
window size is caller-controlled and should be sensitivity-tested on independent
annotated incidents before it becomes a default in the production evidence path.
