# Which artifact is valid for what

| File | Fit scope | Use for | NOT for |
|---|---|---|---|
| `events.jsonl` | - (parsing only) | the canonical event stream (Members 2/3) | - |
| `parse_failures.jsonl`, `parse_report.json` | - | data-quality accounting | - |
| `cluster_assignments.jsonl` | `full_corpus_in_sample` (has a `split` column) | exploratory grouping, downstream reasoning over *all* events | **test-set predictions / held-out claims** |
| `clusters.json`, `templates.json` (`cluster_id`), `template_embeddings.npy`, `embedding_meta.json` | `full_corpus_in_sample` | browsing clusters, representative templates | **held-out claims** |
| `splits.json` | - | which events are train / validation / test | - |
| **`heldout_assignments.jsonl`** | `heldout_train_only` | per-event held-out predictions (`train_fit` / `seen_template` / `inductive` / `novel` / `unassigned`) | - |
| **`evaluation.json`** (`test` block) | `heldout_train_only` | **the numbers to report** | the `exploratory_full_corpus_in_sample` and `train_in_sample` blocks |
| `manifest.json` | - | provenance: commit, input hashes, config, artifact hashes, redaction check | - |

Without `splits.enabled`, `evaluation.json` has protocol `full_corpus_in_sample` and must not be described as held-out.
