# Member 1 - Review 1 checklist -> evidence

| Required item | Where / how to show it |
|---|---|
| Finalize canonical LogEvent schema + interface contract | `src/log_intel/schema.py`, `docs/EVENT_CONTRACT.md`; `log-intel validate` |
| Ingestion, parsing, normalization, event extraction on a dataset | `log-intel run --config configs/hdfs.yaml` (or `bgl.yaml`) |
| Embeddings + semantic clustering, reproducible config | YAML + seed, `embedding_meta.json`, `clusters.json`; rerun-determinism test |
| Machine-readable artifacts | `events.jsonl`, `cluster_assignments.jsonl`, `clusters.json`, `templates.json`, `manifest.json` (+ `log-intel verify`) |
| Tests: parse failures, missing fields, timestamps, event IDs | `tests/` (157 tests) incl. `test_review_fixes.py` |
| Small evaluation of semantic grouping with ground truth | `evaluation.json` - **split-first held-out** protocol (train/validation/test) |

## How the evaluation is computed (after code review)
1. Events are split (group-based, leak-free) into train / validation / test.
2. Embedding vocabulary and clustering are fitted on **train templates only**; labels are never used for fitting.
3. Unseen templates are assigned to the nearest train cluster (or scored as `novel`).
4. Optional threshold tuning on **validation** (ARI); **test** is scored once.
5. `train_in_sample` is reported for reference only; `exploratory_full_corpus_in_sample` is the old transductive number and is labelled "NOT held-out".
Report `test` for the review, and say how much of it was seen text (`seen_template_event_fraction`).

## What was measured here (SYNTHETIC fixture only, seed 42, TF-IDF+SVD, agglomerative cosine, threshold chosen on validation = 0.3)
| split | events | classes | groups | ARI | NMI | homogeneity | completeness | false-merge rate | false-split rate |
|---|---|---|---|---|---|---|---|---|---|
| validation | 120 | 7 | 13 | 0.591 | 0.823 | 0.946 | 0.729 | 0.131 | 0.499 |
| **test** | 120 | 7 | 13 | **0.685** | 0.852 | 0.972 | 0.758 | 0.040 | 0.426 |
| test, template-identity baseline | 120 | 7 | 23 | 0.479 | 0.789 | 1.000 | 0.652 | 0.000 | 0.651 |

Test events are 95.8% seen templates, so this mostly measures grouping of already-seen paraphrases.
**These are synthetic, scripted data: they validate the pipeline, not real-world performance.**
HDFS/BGL numbers must be produced by rerunning the configs with this version - none are claimed here.
(Earlier in-sample HDFS_2k numbers, ARI ~0.999, were from the previous protocol and must not be quoted as held-out.)

## Do NOT claim
* That good semantic clustering identifies root causes (it only groups similar message text).
* That synthetic results reflect real systems; that any threshold is final (it is chosen on validation of one small fixture).
* HDFS/BGL `EventId` labels are template IDs, not root-cause or anomaly labels.

## Known limitations
Masking-based templates (no Drain); lexical embeddings by default (sentence-transformers backend implemented, not run in CI); splits are by event group so templates repeat across splits; time-window splits don't remove boundary adjacency; redaction is heuristic; pipeline holds events in memory (parser itself streams); peak memory not measured; DST-ambiguous local times not disambiguated.
