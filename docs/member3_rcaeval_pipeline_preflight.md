# Member 3 — RCAEval to Member 1 ingestion preflight

## Purpose

This step verifies that the normalized RCAEval log JSONL can be ingested by Member 1's existing parser without changing event IDs. It creates a blinded review bundle needed before a researcher writes an `IncidentPlan`.

## Prerequisite

First prepare the selected RCAEval case using the earlier adapter:

```powershell
python scripts/prepare_rcaeval_pilot.py `
  --case-dir data/rcaeval_pilot/incident_001 `
  --out data/rcaeval_prepared/incident_001 `
  --incident-id incident_001 `
  --before-seconds 600 `
  --after-seconds 600
```

## Run preflight

```powershell
python scripts/prepare_rcaeval_pipeline_review.py `
  --prepared-dir data/rcaeval_prepared/incident_001 `
  --out data/rcaeval_pipeline_review/incident_001
```

The script verifies all adapter artifact hashes, re-ingests the normalized JSONL with `IngestConfig(parser="jsonl")`, and passes exactly the `pipeline_source_name` recorded by the adapter. It compares the new event IDs against `event_catalog.jsonl` in order. A mismatch is fatal because the end-to-end runner must use the same event IDs as the review and evidence annotations.

## Output

- `canonical_events.jsonl`: exact Member 1 canonical event records.
- `event_review.jsonl`: reviewable event details and seconds relative to injection.
- `event_review_sample.jsonl`: bounded sample per service, selected only by temporal proximity for human inspection.
- `service_review.json`: per-service event/template counts and examples.
- `trace_dependency_review.json`: caller-to-callee edges derived from trace parent-child spans.
- `incident_plan.template.json`: incomplete plan template with dependency edges copied from trace metadata.
- `ingestion_report.json`: parser accounting and event-ID parity report.
- `preflight_manifest.json`: hashes and limitations.

## Manual action required

The incident-plan template deliberately has an empty `candidate_event_ids` list and empty evidence annotations. A researcher must inspect `event_review.jsonl` and `service_review.json` without opening the ground-truth annotation file. Add candidate IDs and explicit temporal/dependency/manual evidence annotations only when the evidence review supports them; document polarity and rationale. Do not infer event-level causality merely from timestamps or trace parent-child structure.

The plan must retain an explicit `candidate_event_ids` field. If independent review finds no defensible causal candidate, leave it as an empty list (`[]`). The incident runner treats this as a deliberate abstention: it still builds the run artifacts, records `insufficient_evidence`, and skips LLM invocation. Do not add an arbitrary event merely to satisfy a non-empty candidate requirement. When candidates are selected, the normal reviewed-evidence workflow applies. `source_name` must remain exactly as written by the adapter, otherwise event IDs will not match.

## Ground truth protection

This preflight does not read `data/ground_truth/incident_001.json`. The LLM input and review outputs do not include `root_cause_service`, `fault`, or the original case name. The ground-truth file is reserved for a separate evaluation script after predictions are generated.

## Limitations

- This stage verifies ingestion and data contracts; it does not run LLM inference or claim RCA accuracy.
- The event review sample is not a root-cause ranking.
- Service activity counts and trace dependencies are context, not causal proof.
- Event-level evaluation is only valid where independently annotated event-level truth exists; otherwise evaluate at service level.
