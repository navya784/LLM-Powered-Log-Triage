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


---
# Second review - commit 8198557 (all five findings)

| # | Finding | Fix | Tests (`tests/test_second_review.py`) |
|---|---|---|---|
| 1 | Multi-line PEM key body could survive | Redaction is **stateful per input file** (`RedactionStream`): the BEGIN line becomes `[REDACTED:private_key]`, every body line is dropped, the END line is dropped (text after END is kept); same-line blocks and JSON-escaped `\n` blocks handled; an unterminated BEGIN stops after 500 lines. All PEM kinds (RSA/EC/OPENSSH/ENCRYPTED/PGP/plain). Body lines count as blank lines, so line numbers stay correct. | `TestPEM` (sentinel scanned in events, failures and **every** pipeline artifact) |
| 2 | Quoted / compound credentials leaked | Rewritten key/value rule: key = any identifier *containing* a credential word (`client_secret`, `refresh_token`, `AWS_SECRET_ACCESS_KEY`, `x-api-key`, ...); quoted values replaced as **complete** strings (spaces, escaped quotes); `{..}`/`[..]` values replaced as balanced blocks; `Authorization` = scheme+token; `Cookie` = rest of line; JSON-lines are redacted on the **decoded structure** (escape blind spot closed) and values under credential keys are replaced whatever their type; JSON stays valid. `redaction.allow_keys` for false positives. | `TestCredentials` (positive, negative, JSON/key=value/single/double quotes, 300-case fuzz) |
| 3 | Held-out `status` could be `ok` with no test metrics | Top-level status derives from the **test** split: `ok`, `tuning_skipped`, `empty_test_split`, `too_few_test_labels`, `no_train_events`; the pipeline adds a manifest warning when it is not `ok`. | `TestHeldoutStatus` |
| 4 | DBSCAN used centroid distance vs eps | Algorithm-compatible inductive assignment (`InductiveClusterer`): **DBSCAN** = nearest train *core sample* within `eps`; **agglomerative** = linkage distance (average/complete/single) to each cluster vs the threshold; **k-means** = nearest centroid. Rule is recorded in `evaluation.json.clustering.inductive_rule`. | `TestDbscanAssignment` (chain/non-spherical, multi-density, noise, all-noise, end-to-end) |
| 5 | Full-corpus artifacts could be mistaken for test predictions | Every full-corpus artifact carries `fit_scope: full_corpus_in_sample` (+ `valid_for_test_reporting: false`); new `heldout_assignments.jsonl` (per event: split, group, `train_fit`/`seen_template`/`inductive`/`novel`, `fit_scope: heldout_train_only`); `evaluation.json.artifact_guide` lists which files are valid; test ARI is reproducible from the exported assignments. See `docs/ARTIFACTS.md`. | `TestArtifactScope` |

## Defence in depth added so the *next* leak is caught automatically
* **Fail-closed leak scan**: after every artifact is written the pipeline re-scans them. Redaction must be idempotent; any value the redactor would still change is a leak -> the offending artifacts are **deleted**, status `failed_redaction_check`, **exit code 3**, recorded in `manifest.redaction_check`. (`TestLeakScan` simulates a bypassed redactor and asserts nothing leaks.)
* Redaction patterns that match their own placeholder are rejected at load time.
* `tests/test_invariants.py`: pipeline invariants over 3 seeds x 3 clustering methods (unique IDs, one assignment per event, manifest hashes verify, contract validation, held-out status honesty, byte-identical reruns) and property tests (redaction idempotence on 3000 random strings, JSON stays valid).
* `log-intel report <run_dir>` prints the evidence summary (commit, input hashes, split, tuned threshold, test table, warnings) for reviews/PRs.
* `ci/member1-tests.yml`: Linux + Windows, Python 3.10/3.12, full tests + synthetic smoke run (copy to `.github/workflows/`).
* `scripts/run_benchmarks.ps1`: regenerates HDFS/BGL runs, validates, verifies, writes `REPORT.md`.

## Remaining limits (stated, not hidden)
Redaction is heuristic: unquoted credential values containing spaces only lose their first token; secrets with no recognisable key or shape are not found; credential-looking keys over-redact (use `allow_keys`). Events are held in memory. Peak memory is not measured. HDFS/BGL numbers must be regenerated with this version. No software can promise zero bugs - the point of the scan, invariants and CI is that a regression fails loudly instead of silently.
