# RCAEval privacy-safe candidate review

## Purpose

This step prepares the selected RCAEval RE2-OB incident for human-reviewed, label-blind candidate selection. It does **not** infer a root cause, assign evidence polarity, or execute the LLM.

It also hardens the RCAEval adapter so sensitive payment/contact fields are redacted **before** template extraction and event-ID generation.

## Why this is required for the current pilot

The supplied blind profile contained:

- log `service=frontend`, while trace spans use `service=frontendservice`;
- 177-ish keyword-style hits dominated in the displayed sample by `frontend` messages such as `request error` around +155 to +157 seconds (these are symptom/review signals, not root-cause evidence);
- no source severity field, so severity remains missing;
- trace duration values are retained in source units, not interpreted as milliseconds;
- template text included an email address and a `credit_card_number` field with visible trailing digits.

The output also showed minute bins through +2 after injection even though the requested window extends to +10 minutes. The new utility computes exact first/last observed event/span offsets so this can be checked rather than assumed. Empty time bins do not prove collection was inactive.

## Privacy change

`redact_log_message()` masks payment card numbers, CVV/CVC, expiry fields, email fields and addresses, credentials, and UUIDs. It runs before template extraction and event-ID creation. The original Parquet files are not changed.

**Important:** because redaction changes normalized log bytes, event IDs will change. Regenerate adapter output and Member 1 preflight review in new output directories. Do not reuse the old candidate/event IDs.

## Step A — Regenerate privacy-redacted telemetry

Use new output folders; preserve the original outputs for audit comparison.

```powershell
python -m scripts.prepare_rcaeval_pilot `
  --case-dir data/rcaeval_pilot/incident_001 `
  --out data/rcaeval_prepared/incident_001_redacted `
  --incident-id incident_001 `
  --before-seconds 600 `
  --after-seconds 600
```

The manifest now records `sensitive_values_redacted_from_log_messages` counts. Inspect it and verify that the new `normalized_logs.jsonl` and `event_catalog.jsonl` contain no raw email or payment-card values.

## Step B — Re-run Member 1 ingestion preflight

```powershell
python -m scripts.prepare_rcaeval_pipeline_review `
  --prepared-dir data/rcaeval_prepared/incident_001_redacted `
  --out data/rcaeval_pipeline_review/incident_001_redacted
```

Check that `event_ids_match_adapter_catalog` is `true` and `parse_failures` is zero.

## Step C — Build label-blind candidate review

The profiler output from the original unredacted version is still useful for inspection, but rerun it against the redacted review output to keep identifiers and messages aligned:

```powershell
python -m scripts.profile_rcaeval_incident `
  --event-review data/rcaeval_pipeline_review/incident_001_redacted/event_review.jsonl `
  --traces-parquet data/rcaeval_pilot/incident_001/traces.parquet `
  --inject-time 1708475361 `
  --window-seconds 600 `
  --out data/rcaeval_analysis/incident_001_redacted
```

Then build a candidate-review bundle:

```powershell
python -m scripts.build_rcaeval_candidate_review `
  --prepared-dir data/rcaeval_prepared/incident_001_redacted `
  --pipeline-review-dir data/rcaeval_pipeline_review/incident_001_redacted `
  --analysis-dir data/rcaeval_analysis/incident_001_redacted `
  --out data/rcaeval_candidate_review/incident_001_redacted
```

## Outputs

- `candidate_event_review.jsonl` — keyword hits and events nearest injection, with `causal_status=not_assessed`;
- `long_duration_trace_review.jsonl` — longest spans per service, raw duration values and no unit assumption;
- `service_name_alignment.json` — exact name matches, unmatched services, and proposed aliases that are **not** applied;
- `observed_time_coverage.json` — actual min/max event/span offsets from injection;
- `incident_plan.template.json` — dependency edges from observed trace parent/child links, but no candidate IDs or polarity annotations;
- `candidate_review_manifest.json` — source hashes and blind-processing scope.

## Service-name alignment policy

The utility may propose `frontend` ↔ `frontendservice` because the names share a base form. This is only a candidate alias. It is not applied automatically. A researcher must confirm whether those names identify the same component before correlating log events with spans. Other log-only or trace-only service names remain unmatched.

## Candidate and evidence policy

1. Review candidates from `candidate_event_review.jsonl` manually.
2. Select candidate **event IDs** only after examining the event and trace context.
3. Do not treat keyword matches, template counts, duration ranks, or temporal proximity as causal evidence.
4. Add temporal/dependency/manual evidence annotations only when a concrete relationship is inspectable and its direction is documented.
5. Do not load `data/ground_truth/incident_001.json` during candidate selection or prompt construction.
6. The `incident_plan.template.json` is intentionally incomplete and is not directly runnable until candidate IDs and explicit evidence annotations are entered.

## Tests

```powershell
python -m pytest -q tests/test_rcaeval_privacy.py tests/test_rcaeval_candidate_review.py
python -m pytest -q tests/test_rcaeval_adapter.py tests/test_rcaeval_pipeline.py
python -m compileall -q src/datasets scripts tests
```

## Research limitations

- Log and trace service names are not assumed identical.
- Trace duration units and status-code semantics are not inferred.
- Missing severity is not fabricated.
- This step creates a review queue, not an RCA prediction or benchmark score.
