# Canonical LogEvent contract - schema_version 1.0

Produced by Member 1 (`events.jsonl`, one JSON object per line, UTF-8, sorted keys).
Consumed by Member 2 (temporal/dependency graphs), Member 3 (EventStore/evidence), Member 4 (evaluation).

| Field | Type | Meaning / rules |
|---|---|---|
| `schema_version` | str | `MAJOR.MINOR`. Minor = optional fields only; consumers ignore unknown keys. Major mismatch is rejected. |
| `event_id` | str | `evt_` + 16 hex. SHA-256 of (dataset, source_file, line_number, raw text). **Stable across reruns**; unique per physical record. |
| `dataset` / `source_file` | str | Dataset name; input file base name. |
| `line_number` / `end_line` | int | 1-based first/last physical line (differ for multi-line events). |
| `timestamp_iso` | str \| null | **Always canonical UTC, validated by `LogEvent.validate()`**: `YYYY-MM-DDTHH:MM:SS.ffffffZ`, or `null`. **Member 2: read this field, not `timestamp`.** |
| `timestamp_status` | enum | `ok` (tz in source), `assumed_tz` (naive; configured tz applied), `naive_unknown`, `missing`, `missing_year`, `invalid`, `out_of_range`. Only `ok`/`assumed_tz` have a non-null `timestamp_iso`. (`naive_rejected` never appears in events - those lines go to `parse_failures.jsonl`.) |
| `level` | enum | `DEBUG INFO WARNING ERROR CRITICAL UNKNOWN`. Original text kept in `extra.level_raw` if unrecognised. |
| `service` | str | Never empty; `"unknown"` when absent. (HDFS: component; BGL: component; syslog: process.) |
| `message` | str | Non-empty. Multi-line events joined with `\n`. |
| `template`, `template_id` | str | Masked message (`<NUM> <IP> <BLK> ...`) and `tpl_` + 12 hex. |
| `trace_id`, `request_id` | str \| null | Extracted from `trace=`/`trace_id=`/`request_id=` style tokens or JSON keys. |
| `duplicate_of` | str \| null | `event_id` of the first identical (timestamp, service, level, message) event. Null if unique or if the timestamp is unknown. |
| `raw` | str | Original text (for dashboard / traceability). |
| `extra` | object | Dataset-specific: HDFS `block_id`,`pid`; BGL `node`,`bgl_label`,`is_alert`; JSON extra keys; `level_raw`. |

## Privacy
Every line is redacted before parsing (`redaction.enabled`, default true): `message`, `raw`, `extra`, templates, event IDs and failure records only contain redacted text (`[REDACTED:<kind>]`). Multi-line PEM keys, quoted/compound credentials and JSON values are covered; a post-write scan fails the run closed (exit 3) if anything redactable remains. Heuristic - see `docs/FIXES_FROM_CODE_REVIEW.md` for limits. The source log file stays the only place unredacted data exists.

## Policies (never silent)
* **Naive timestamps**: `parsing.naive_timestamp_policy` = `assume_tz` (default; status `assumed_tz`, run warning, tz in manifest) | `unknown` (`timestamp_iso=null`) | `reject` (line -> parse failure).
* **Missing timestamp**: event kept, `timestamp_iso=null`, `timestamp_status=missing|invalid|out_of_range`. Member 2 must handle `null` explicitly.
* **Missing message**: parse failure (`missing_message`). Missing service/level: defaults + counters in `parse_report.json`.
* **Unparseable lines**: never merged silently. Only indented lines / stack-trace markers extend the previous event; everything else non-matching is `no_match` in `parse_failures.jsonl`.
* **Duplicates**: `keep_flagged` (default) | `drop` | `off`.

## Other artifacts
`cluster_assignments.jsonl` `{event_id, template_id, cluster_id}` (cluster `-1` = noise, DBSCAN only) - joins to events by `event_id`.
`templates.json`, `clusters.json`, `template_embeddings.npy` (+`embedding_meta.json` row order), `evaluation.json`, `splits.json`, `parse_report.json`, `parse_failures.jsonl`, `dataset_card.md`, `manifest.json` (hashes, config, versions, commit SHA).

## Consuming from Member 2 / 3
```python
from log_intel.pipeline import read_jsonl
from log_intel.schema import LogEvent
events = [LogEvent.from_record(r) for r in read_jsonl("runs/x/events.jsonl")]   # validates
rec = events[0].to_record()          # plain dict with 'timestamp_iso'
```
CI gate for the other members: `log-intel validate runs/x/events.jsonl` (exit code 1 on any invalid record).
