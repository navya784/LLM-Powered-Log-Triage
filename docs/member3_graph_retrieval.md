# Member 3 — Graph-guided retrieval

## Purpose

Graph-guided retrieval expands a lexical/semantic search into services related
through an explicitly supplied service-dependency graph. It is an optional
retrieval-context operation; it does not modify the primary retrieval ranking,
EvidenceBuilder input, evidence polarity, or RCA ranking.

The dependency graph uses the project's direction convention:

```text
consumer -> provider
```

By default, retrieval follows outgoing edges from services found in the primary
retrieval results to discover their providers. Reverse traversal to consumers
and bidirectional traversal are explicit options.

## CLI example

```powershell
python -m scripts.search_events `
  --events artifacts/my-run/ingestion/events.jsonl `
  --query "checkout request timeout" `
  --semantic-model sentence-transformers/all-MiniLM-L6-v2 `
  --dependency-graph artifacts/my-run/dependency_graph.json `
  --graph-direction providers `
  --graph-max-hops 2 `
  --graph-seed-top-k 5 `
  --graph-top-k-per-service 3 `
  --graph-top-k 10 `
  --collapse-graph-duplicates `
  --top-k 10
```

The loader accepts either the incident runner's serialized `dependency_graph.json`
or the RCAEval adapter's `service_dependencies.json`. For the RCAEval adapter
artifact, edge endpoints are read from `consumer_service` and
`dependency_service`; the top-level source and each edge's `call_count`,
relationship, and example trace/span IDs are retained as provenance metadata.

For RCAEval Incident 001, log events use `frontend` while trace dependencies use
`frontendservice`. The mapping must be explicit:

```powershell
  --dependency-graph data/rcaeval_prepared/incident_001_redacted_v3_verified/service_dependencies.json `
  --service-alias frontend=frontendservice `
```

Do not add an AdService alias unless an independently supported mapping exists.

Useful options:

- `--dependency-graph`: incident pipeline `dependency_graph.json` or RCAEval adapter `service_dependencies.json`.
- `--service-alias LOG_SERVICE=GRAPH_SERVICE`: explicit seed-name mapping; repeat for multiple mappings. Alias targets must exist in the graph. Alias chains are rejected.
- `--graph-direction`: `providers` (default), `consumers`, or `both`.
- `--graph-max-hops`: maximum number of dependency edges to traverse.
- `--graph-seed-top-k`: number of top primary hits used to identify seed services.
- `--graph-top-k-per-service`: per-related-service result cap.
- `--graph-min-confidence`: optional minimum supplied edge confidence; default `0.0`. Edges with unknown confidence (`null`) remain eligible because the source provides no confidence value to compare.
- `--graph-max-services`: maximum number of related services expanded.
- `--graph-top-k`: maximum number of graph-expanded display rows after filtering
  and optional duplicate grouping (default: 10). The primary `hits` list is not
  affected.
- `--collapse-graph-duplicates`: optionally group exact repeated messages by
  service, severity, and normalized message within the configured time window.
  Original event IDs and dependency paths remain attached to each group.
- `--graph-duplicate-window-seconds`: duplicate grouping window (default: 2.0).
- `--graph-error-only`: optional heuristic filter that retains graph-expanded
  events with an error-like severity (`ERROR`, `FATAL`, etc.) or conservative
  message indicators such as `failed`, `timeout`, `exception`, `unavailable`,
  or `connection reset`. It is a surface-text filter, not a verified failure
  label; use ordinary context mode when potentially relevant events may not
  contain these terms.

## Output contract

The CLI keeps two result sections separate:

- `hits`: the original lexical/semantic ranking.
- `graph_expansion.hits`: same-query retrieval results from dependency-related
  services, annotated with dependency paths and edge provenance.

Graph-expanded hits retain their ordinary lexical/semantic scores. The graph
path is metadata and does not add a relevance bonus. Per-service limits are
applied in one retrieval pass so a semantic query embedding is computed once
for the expanded service set. A global `--graph-top-k` cap controls context
volume after retrieval; it does not alter the primary ranking. Optional error-
only filtering is heuristic, and optional duplicate grouping preserves every
member event ID and merges dependency paths. Duplicate frequency never boosts
relevance or causal confidence.

`matched_seed_services` and `unmatched_seed_services` are reported separately.
`seed_aliases_applied` lists only explicit mappings actually used. Without an
explicit mapping, service names are exact-match only and no aliases are inferred
or normalized. Event records and their original service names are never changed.

## RCAEval naming caution

The Incident 001 log stream uses service name `frontend`, while the prepared
trace dependency artifact uses `frontendservice`. They remain distinct unless
an explicit `--service-alias frontend=frontendservice` mapping is supplied after
human review. The output retains the original seed name and reports the mapping
under `seed_aliases_applied`. `adservice` is present in logs but is not present
in the supplied trace dependency edges; it remains unmatched and must not be
invented as a dependency.

## Interpretation and limitations

- Trace-derived edges describe observed parent-child service relationships in
the prepared trace window. They do not prove that a particular error was caused
  by the dependency or establish root cause.
- RCAEval `call_count` is retained as `observation_count`. It is not a confidence
  score or calibrated probability.
- The RCAEval adapter does not supply an edge-confidence value. Such edges retain
  `confidence: null`; a fabricated confidence value is not inserted. The
  confidence threshold applies only when a source actually supplies confidence.
- Configured graph files retain their supplied confidence and observation values.
- Retrieval relevance scores are not causal confidence or evidence polarity.
- Graph-expanded events are returned as additional context, not automatically
  classified as supporting or contradicting evidence.
- Time and severity filters are passed through to graph-expanded retrieval.
- A service with no matching same-query records can appear in
  `expanded_services` without producing a hit.
- Graph traversal is bounded by hop and service limits to avoid unbounded
  context expansion.

This phase does not yet wire graph-expanded hits into the LLM prompt or
EvidenceBuilder. That integration should be separately evaluated with
independently annotated incidents and must preserve all source event IDs.
