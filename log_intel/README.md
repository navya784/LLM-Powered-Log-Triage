# log-intel - Member 1: Log Intelligence & Data

Raw logs -> parsed/normalised `LogEvent` records -> templates -> embeddings -> semantic clusters,
with failure reports, ground-truth evaluation, splits and a hash-verified run manifest.

```bash
pip install -e ".[dev]"            # add ".[embeddings]" for sentence-transformers
log-intel make-sample --out data/synthetic            # synthetic fixture (tests/demos only)
log-intel run --config configs/synthetic.yaml         # full pipeline
log-intel validate runs/synthetic/events.jsonl        # contract check (use in other members' CI)
log-intel verify runs/synthetic/manifest.json         # artifact hashes
pytest -q                                              # 157 tests (python -m unittest discover -s tests also works)
```

## Real datasets (download yourself; record license/citation in the dataset card)
loghub (https://github.com/logpai/loghub) `HDFS_2k` and `BGL_2k` -> put in `data/`, then
`log-intel run --config configs/hdfs.yaml` / `bgl.yaml`. Verify the column names of the
`*_structured.csv` files match `labels.label_column/line_column` (loghub: `LineId`, `EventId`).
Labels are template IDs, i.e. a proxy for semantic grouping.

## Layout
`schema` contract - `timeutil` timestamps - `parsers` hdfs/bgl/iso/syslog/jsonl/auto + multiline + failures -
`templates` masking - `embeddings` tfidf_svd | sentence_transformer (+fallback) - `clustering` agglomerative/dbscan/kmeans -
`evaluation` ARI/NMI/homogeneity/... - `splits` leak-free group/chronological - `manifest` provenance - `pipeline`/`cli`.

## Reproducibility
Same input + config + seed => byte-identical artifacts (only `created_at_utc` and platform string in the manifest differ).
`run_id` = hash of config (minus output dir) + input hashes. Embedding fallbacks are recorded, never silent.
Docs: `docs/ARTIFACTS.md` (which file is valid for what), `docs/EVENT_CONTRACT.md`, `docs/REVIEW1_CHECKLIST.md`, `docs/FIXES_FROM_CODE_REVIEW.md`.

## Evaluation protocol (important)
With `splits.enabled: true` and labels, `evaluation.json` is **held-out** (fit on train, tune on validation, report test).
Without splits it is labelled `full_corpus_in_sample`. Multi-file runs need `labels.file_column` or `labels.event_id_column`.
Redaction of secrets/PII runs before parsing and is on by default.

## Useful commands
```
log-intel report runs/hdfs_2k                 # Markdown evidence summary for reviews / PRs
log-intel validate runs/hdfs_2k/events.jsonl  # contract check
log-intel verify runs/hdfs_2k/manifest.json   # artifact hashes
.\scripts\run_benchmarks.ps1                   # HDFS + BGL, validate, verify, REPORT.md (PowerShell)
```
Exit codes: 0 ok, 1 error, 2 empty input, 3 **redaction check failed** (artifacts deleted).
CI: copy `ci/member1-tests.yml` to `.github/workflows/` at the repo root.

## Repo placement
This folder is self-contained (`conftest.py` makes `pytest` work from here). Needs `numpy scikit-learn pyyaml tzdata`.
