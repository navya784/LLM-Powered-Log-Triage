# RCAEval RE2-OB pilot adapter

## Observed source schema

The selected pilot (`re2ob_checkoutservice_cpu_2`) was inspected locally and has:

- `logs.parquet`: `timestamp`, `container_name`, `message`;
- `traces.parquet`: `time`, `traceID`, `spanID`, `serviceName`, `methodName`, `operationName`, `parentSpanID`, `startTimeMillis`, `startTime`, `duration`, `statusCode`;
- `inject_time.txt`: integer Unix timestamp in seconds.

This adapter uses `timestamp` as Unix seconds and `startTimeMillis` as Unix milliseconds. Both are converted to timezone-aware UTC ISO-8601 strings. `duration` is retained as a raw source value; its unit is not inferred.

## Privacy preprocessing

Before template extraction, event-ID generation and downstream LLM processing, messages are redacted for:

- payment card number fields;
- CVV/CVC and payment expiry fields;
- email fields and direct email addresses;
- authorization/access/refresh tokens, passwords and secrets;
- UUID-like identifiers.

The original Parquet files are never modified. Redaction counts are recorded in `adapter_manifest.json` under `counts.sensitive_values_redacted_from_log_messages`.

**Event IDs change when message content is redacted.** Always regenerate the prepared artifacts and Member 1 preflight outputs into new directories after updating this adapter. Do not reuse candidate IDs from the pre-redaction event catalog.

## Prepare the pilot

Use fresh output directories:

```powershell
python -m scripts.prepare_rcaeval_pilot `
  --case-dir data/rcaeval_pilot/incident_001 `
  --out data/rcaeval_prepared/incident_001_redacted `
  --incident-id incident_001 `
  --before-seconds 600 `
  --after-seconds 600
```

## Outputs

- `normalized_logs.jsonl`: input accepted by Member 1's `JsonLinesParser`;
- `event_catalog.jsonl`: redacted message, event IDs, source positions, UTC timestamps and templates;
- `normalized_traces.jsonl`: trace spans with normalized timestamps;
- `service_dependencies.json`: caller-to-callee edges from parent/child spans;
- `service_activity_summary.json`: descriptive pre/post-injection counts;
- `conversion_failures.json`: rows that could not be normalized;
- `adapter_manifest.json`: source schema, time window, redaction counts, limitations and SHA-256 hashes.

## Stable event IDs and pipeline handoff

The `pipeline_source_name` in `adapter_manifest.json` is part of the event-ID contract. When re-ingesting `normalized_logs.jsonl`, pass that exact source name and use the `jsonl` parser. Event IDs are calculated from the exact normalized JSONL bytes, the 1-based line number and the source name.

## Ground-truth separation

The adapter reads only logs, traces and `inject_time.txt`. It does not load `data/ground_truth/incident_001.json` or any RCA label. Keep the ground-truth file outside the pipeline input and LLM context. Evaluation code may read it only after predictions are saved.

## Interpretation limits

- The parent span's service is treated as the caller and the child span's service as the callee. The edge direction is `caller_service -> callee_service`.
- A trace parent/child relationship is not proof that the caller caused the incident.
- Service activity counts and template frequencies are descriptive only.
- The RE2-OB log records do not provide a severity field. Do not fabricate severity values.
- Trace `statusCode` is retained as a raw value; status semantics are not inferred by this adapter.
- Trace duration is retained as a raw value because this adapter does not assume its unit.
- `root_cause_service` is service-level ground truth; it does not create event-level root-cause ground truth.
