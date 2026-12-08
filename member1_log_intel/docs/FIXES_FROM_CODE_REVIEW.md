# Fixes for "Member 1 - Log Intelligence & Data: Code Review Report" (08 Dec 2026)

Each finding has a regression test in `tests/test_review_fixes.py`.

| ID | Finding | Fix | Test class |
|---|---|---|---|
| B01 | Labels joined on line number only across files | Labels join on `event_id`, or `(source_file, line)` via `labels.file_column`. Line-only labels are **rejected** with >1 input file (config load + `attach_labels`). Conflicting duplicate label keys raise `LabelError`. | `TestB01LabelJoin` |
| B02 | Evaluation ran in-sample before the split | New split-first protocol (`heldout.py`): embedder + clustering fitted on **train templates only**; unseen templates assigned inductively to the nearest train centroid or scored as `novel:*`; optional threshold tuning on **validation**; **test** scored once. Report has `train_in_sample` / `validation` / `test`; the old full-corpus numbers are kept only under `exploratory_full_corpus_in_sample` with a warning. Without splits, `evaluation.json` is labelled `full_corpus_in_sample` and the manifest warns. | `TestB02HeldOut` |
| B03 | Stale artifacts survived reused output dirs | All known artifact names are deleted at run start (only those names - other files are never touched). | `TestB03StaleArtifacts` |
| B04 | Status computed before later warnings | Status computed once, from the final warning state, immediately before the manifest is written. | `TestB04Status` |
| B05 | NaN ratios accepted / zero window crashed | Strict validation in config **and** in `split_events`: exactly 3 finite non-negative ratios summing to 1, positive int `window_seconds`/`line_block` (bools rejected), mode/key validated at load, plus finite checks on clustering numbers and seed. | `TestB05NumericValidation` |
| B06 | Incomplete schema validation | Field-by-field type/range checks for every contract field, bool rejected for ints, `schema_version` validated before splitting, canonical UTC timestamp format enforced, non-object records rejected - always `SchemaError`. | `TestB06SchemaTypes` |
| CLI | `validate` crashed on bad JSON/unreadable file | Per-line JSON errors, undecodable/unreadable files reported with line numbers; exit code 1. | `TestB06SchemaTypes.test_cli_validate...` |
| R01 | Fixture incident had no shared trace id | All scripted incident events share `inc-0001`; recorded in `synthetic_incident.json`; asserted in a test. | `TestR01FixtureTraceIds` |
| R02 | Fallback embedder fixed to defaults | `embedding.fallback_params`; effective params recorded in `embedding_meta.json`/manifest. | `TestR02FallbackParams` |
| R03 | No redaction before persistence | `redaction.py`: every line is redacted **before parsing** (emails, JWT, bearer/basic tokens, AWS keys, URL credentials, `password=`/`token=`/`api_key=` style values, private keys; optional IPs; custom regexes). Enabled by default; disabling raises a manifest warning. Event IDs hash the redacted text. Best-effort heuristics - review samples before sharing artifacts. | `TestR03Redaction` |
| R04 | Whole file loaded into memory | Parser is streaming (iterator in, only a 50-line sample buffered for auto-detect; no `read()/splitlines()` copy). **Limitation:** events and artifacts are still held in memory/written at the end, so memory is O(#events), not constant. | `TestR04Streaming` |
| R05 | No real-dataset evidence | Not a code change: rerun `configs/hdfs.yaml` / `bgl.yaml` with this version (see README). Label meaning (template IDs, not root-cause) is stated in the dataset card and reports. | - |

Also added: pairwise false-merge / false-split counts and rates in every grouping report; stage timings in the manifest (peak memory is explicitly "not measured"); zero-norm embeddings no longer crash clustering (they become singletons / DBSCAN noise); TF-IDF now accepts single-letter tokens.

## Behaviour changes to know about
* `evaluation.json` layout changed when `splits.enabled` (see above). Old runs must be regenerated.
* `timestamp_iso` must be canonical `YYYY-MM-DDTHH:MM:SS.ffffffZ` (the parser always produced this).
* Multi-file runs with labels need `labels.file_column` or `labels.event_id_column`.
* Redaction is on by default, so values that look like secrets/emails appear as `[REDACTED:...]`.
