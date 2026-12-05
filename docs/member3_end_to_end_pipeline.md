# Member 3 — End-to-end incident pipeline

## Purpose

`src.pipeline.incident_runner` connects the existing Member 1 ingestion pipeline,
Member 2 temporal/dependency graphs, Member 3 evidence package, LLM hypothesis
generator, evidence verifier and RCA ranker. It writes inspectable, hashed
artifacts for one incident run. The output directory must be new or empty;
this prevents stale files from earlier runs being included in the current
artifact hash manifest. The output directory must not be a parent directory
containing the input log.

## Important boundary: annotations are explicit

The runner does **not** infer evidence polarity from graph direction or temporal
precedence. The incident plan must explicitly identify:

- incident ID and an explicit `candidate_event_ids` list (which may be empty only
  when independent review supports abstaining from candidate selection);
- service dependencies using `(consumer_service, provider_service)` pairs;
- temporal and dependency evidence annotations, each with source, target,
candidate, polarity, score and reason;
- optional manual evidence links (for example, semantic links with provenance);
- optional severity scores for selected candidate events.

A graph edge by itself is not an evidence claim. An annotation is checked against
the graph before it becomes an `EvidenceLink`. Candidate IDs must already exist
in the ingested event set. Event IDs are deterministic only for the same source
name, line number and raw line content.

### Explicit abstention when no candidate is defensible

An incident plan may contain `"candidate_event_ids": []` when independent review
finds no defensible candidate. The field itself remains required: omitting it is
not equivalent to an intentional abstention. Empty-candidate plans must not carry
candidate-scoped temporal/dependency/manual annotations or candidate severity
scores. Service dependency edges may remain as structural context.

For an empty candidate plan, the runner still performs ingestion, graph and
timeline construction and writes the normal audit artifacts. It emits
`insufficient_evidence` hypothesis, verification and ranking statuses, records
`llm_invoked: false`, and does not construct an LLM client or call a provider.
This is a valid abstention outcome, not a failed run and not a root-cause label.
Do not create an empty plan merely to avoid an inconvenient model result; use it
only when the independently documented review supports abstaining.

## Files produced

- `ingestion/`: Member 1's events, parse failures, templates, clusters and run manifest.
- `temporal_graph.json` and `dependency_graph.json`: directed graph nodes and edges.
- `propagation_paths.json`: dependency-compatible temporal paths and derived features.
- `temporal_features.json` and `dependency_features.json`.
- `evidence_package.json`: candidate-scoped evidence.
- `hypothesis_response.json`: structured hypotheses and generation metadata.
- `verification_report.json`: relationship and citation verification.
- `rca_ranking.json`: deterministic heuristic ranking with score breakdown.
- `incident_timeline.json`: timezone-aware ordered events and temporal links.
- `pipeline_summary.json` and `run_manifest.json`: status, inputs and artifact hashes.

## Quick-start demo

```powershell
python -m examples.demo_end_to_end_incident
```

The demo uses a deterministic mock LLM and authored synthetic annotations. Its
outputs are integration fixtures, **not** LLM results, causal ground truth or
research performance measurements. The default output directory is
`outputs/part5_demo`; use a new `--out` path for subsequent runs rather than
reusing a populated directory (for example, `--out outputs/part5_demo_second`).

## Run on an incident

1. Ingest the same file with a stable source name and inspect
   `ingestion/events.jsonl` to identify event IDs.
2. Write an incident-plan JSON object using the schema represented in
   `examples/demo_end_to_end_incident.py`.
3. Run offline first:

```powershell
python -m src.pipeline.incident_runner `
  --input data/incident.log `
  --plan plans/incident.json `
  --out outputs/incident_run `
  --llm mock
```

4. Only after reviewing the offline outputs, configure `OPENAI_API_KEY` and use
   the optional provider adapter:

```powershell
python -m src.pipeline.incident_runner `
  --input data/incident.log `
  --plan plans/incident.json `
  --out outputs/incident_run_openai `
  --llm openai `
  --model gpt-4o-mini
```

Never write API keys into the incident plan or repository. The provider adapter
records model/prompt/usage metadata where available; unknown token usage remains
`null` rather than being invented.

## Important limitations

- All events must have valid timezone-aware timestamps for the current temporal
graph/timeline contract. The runner fails explicitly instead of silently dropping
untimed events.
- Candidate selection and evidence polarity are analyst-supplied plan inputs.
- The dependency graph uses `consumer -> provider` edges.
- Temporal order does not establish causality.
- Semantic similarity cannot be independently re-computed from the evidence
package alone; provenance must be supplied and the verifier may classify it as
unverifiable.
- Mock mode is for offline integration tests and demonstrations only.
- RCA scores are heuristic ranking aids, not probabilities or calibrated
confidence.
- A complete pipeline run does not replace the separate benchmark, baseline,
ablations, robustness, latency and cost experiments owned by Member 4.
