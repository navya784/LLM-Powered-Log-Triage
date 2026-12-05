# Graph Retrieval Quality Controls (Phase 5)

## Purpose

This incremental patch improves the manageability and precision controls of
trace-aware graph-expanded retrieval without changing the primary hybrid
retrieval ranking or treating dependency counts as relevance weights.

## Files to replace

- `src/retrieval/dependency_expansion.py`
- `scripts/search_events.py`
- `tests/test_dependency_retrieval.py`
- `docs/member3_graph_retrieval.md`

The patch assumes the previously merged trace-aware graph retrieval changes are
already present, including `ServiceDependencyIndex`, `group_duplicate_hits`,
and explicit `--service-alias` support.

## Changes

1. **Global graph-result cap**
   - Adds `--graph-top-k` (default 10).
   - Caps graph-expanded display rows after optional filtering/grouping.
   - Reports raw candidate count, displayed row count, and rows omitted by the cap.
   - Does not alter the primary `hits` list or retrieval scores.

2. **Error-indicator annotations and optional filter**
   - Every graph hit receives a transparent `error_indicator` object based on
     severity labels and conservative message patterns (e.g. error, failed,
     exception, timeout, unavailable, refused, fatal, panic, crash, connection
     reset, deadline exceeded).
   - Adds opt-in `--graph-error-only`.
   - The filter is heuristic surface-text triage, not a verified failure label.
     It can miss failures expressed in other terms and can match negated or
     contextual phrases. Ordinary context mode remains the default.
   - No relevance score is modified by the indicator.

3. **Graph-result duplicate grouping**
   - Adds `--collapse-graph-duplicates` and
     `--graph-duplicate-window-seconds` (default 2 seconds).
   - Uses the existing exact-message grouping policy (service + severity +
     normalized message + time window).
   - Retains member event IDs and member payloads, and merges dependency paths
     without duplicates.
   - Frequency does not boost relevance or causal confidence.

4. **Preserved semantics**
   - Trace call counts remain provenance metadata only.
   - Graph-expanded hits remain separate from primary retrieval hits.
   - Dependency paths do not establish root cause or evidence polarity.

## CLI example

```powershell
python -m scripts.search_events `
  --events artifacts/rcaeval-pilot-1/abstention-incident-001/cases/incident_001/ingestion/events.jsonl `
  --query "failed to retrieve ads" `
  --service frontend `
  --semantic-model sentence-transformers/all-MiniLM-L6-v2 `
  --start-time 2024-02-21T00:31:50Z `
  --end-time 2024-02-21T00:32:13Z `
  --dependency-graph data/rcaeval_prepared/incident_001_redacted_v3_verified/service_dependencies.json `
  --service-alias frontend=frontendservice `
  --graph-direction providers `
  --graph-max-hops 2 `
  --graph-seed-top-k 5 `
  --graph-top-k-per-service 5 `
  --graph-top-k 10 `
  --graph-error-only `
  --collapse-graph-duplicates `
  --top-k 10
```

Use `--graph-error-only` only when the goal is to inspect explicit error-like
records. For broader dependency context, omit it. The filter does not establish
causality.

## Validation performed in patch workspace

- Focused retrieval tests: **50 passed**.
- Python compile check: passed.
- Non-dashboard project tests: **466 passed, 1 skipped**.
- Full snapshot test collection could not complete because `streamlit` was not
  installed in the patch workspace (`tests/test_phase5_dashboard.py`). The
  current user's local full suite had previously passed 487 tests before this
  incremental patch; this patch still needs to be tested in that exact local
  checkout before committing.

Tests include opt-in error-only filtering, graph-result cap accounting,
duplicate grouping/provenance preservation, and CLI wiring. They are synthetic
unit tests, not an RCAEval root-cause accuracy evaluation.
