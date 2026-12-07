# log-intel - Member 1: Log Intelligence & Data

Raw logs -> parsed/normalised `LogEvent` records -> templates -> embeddings -> semantic clusters,
with failure reports, ground-truth evaluation, splits and a hash-verified run manifest.

```bash
pip install -e ".[dev]"            # add ".[embeddings]" for sentence-transformers
log-intel make-sample --out data/synthetic            # synthetic fixture (tests/demos only)
log-intel run --config configs/synthetic.yaml         # full pipeline
log-intel validate runs/synthetic/events.jsonl        # contract check (use in other members' CI)
log-intel verify runs/synthetic/manifest.json         # artifact hashes
pytest -q                                              # 71 tests (python -m unittest discover -s tests also works)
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
Docs: `docs/EVENT_CONTRACT.md`, `docs/REVIEW1_CHECKLIST.md`.
