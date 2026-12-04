# Phase 3 — Experiment Runner, Manifests, and Ablations

**Owner:** Member 4 — Evaluation & System
**Date:** 2026-12-03
**Manifest Schema Version:** `1.0.0`

---

## 1. Experiment Runner Architecture
- `experiments/run_experiments.py` remains preserved for raw-log ingestion/clustering runs (`run_manifest.json` + `experiment_manifest.json`).
- `experiments/rca_experiment_runner.py` adds configuration-driven, isolated RCA baseline runs, RCA heuristic ablations, and `PipelineConfig` clustering ablations:
  - Loads and validates incident fixtures via `evaluation/dataset_loader.py` (`load_rca_fixture`).
  - Executes baselines/ablations via `evaluation/pipeline_adapter.py` (`TriageAdapter` + `evaluate_fixture_with_adapter`) or `src.log_intelligence.run_pipeline`.
  - Computes RCA, reliability, and efficiency metrics using Phase 2 functions in `evaluation/metrics.py` (`rca_evaluation_metrics`, `efficiency_summary`).
  - Persists deterministic JSON/JSONL artifacts, SHA-256 checksums, and a versioned `manifest.json` per run.

## 2. CLI Usage & Working Examples

```bash
# List available and blocked baselines
python -m experiments.rca_experiment_runner --list-baselines

# List supported and pending ablations
python -m experiments.rca_experiment_runner --list-ablations

# Run a single RCA baseline on the synthetic fixture
python -m experiments.rca_experiment_runner \
  --baseline keyword_severity \
  --dataset data/synthetic_rca_fixture.json \
  --seed 0

# Run all implemented RCA baselines
python -m experiments.rca_experiment_runner \
  --suite \
  --dataset data/synthetic_rca_fixture.json \
  --seed 0

# Run RCA heuristic ablations or pipeline clustering ablations
python -m experiments.rca_experiment_runner \
  --ablation rca_ablate_no_keywords \
  --dataset data/synthetic_rca_fixture.json

python -m experiments.rca_experiment_runner \
  --ablation pipeline_ablate_raw_message \
  --dataset data/synthetic_review1_incident.log

# Verify an experiment directory
python -m experiments.rca_experiment_runner --verify artifacts/experiments/<experiment_id>

# Reproduce a run from its saved config.json
python -m experiments.rca_experiment_runner --reproduce artifacts/experiments/<experiment_id>/config.json
```

## 3. Available & Blocked Baselines
- **Operational RCA Baselines:** `majority_service`, `first_error_timestamp`, `keyword_severity`.
- **Operational Clustering Baselines (`src/log_intelligence.py::evaluate_events`):** `template_identity`, `single_cluster`, `shuffled_assignments` (seed-controlled).
- **Blocked LLM Baselines:** `B1_direct_llm`, `B2_semantic_only_llm`, `B3_evidence_grounded_llm` — explicitly rejected (`NotImplementedError` / CLI exit `2`) pending Member 3's `src/llm/` (`client.py`, `prompts.py`, `schemas.py`), `src/evidence/verifier.py`, `src/ranking/rca_ranker.py`, and `src/pipeline/incident_pipeline.py`.

## 4. Dataset Selection & Validation
- RCA runs validate datasets through `load_rca_fixture`, recording `dataset_name`, `dataset_version`, `is_synthetic`, `n_cases`, `split_counts`, `root_cause_service_counts`, and `dataset_sha256`.
- `data/synthetic_rca_fixture.json` and `data/synthetic_review1_incident.log` are strictly synthetic/demo-only.

## 5. Manifest Schema & Artifact Directory Structure
Each run creates an isolated, non-overwriting directory `artifacts/experiments/<experiment_id>/`:
- `config.json` — `ExperimentConfig` (`experiment_name`, `run_kind`, `target_name`, `dataset_path`, `split`, `seed`, `ks`, `labels_path`, `extra_params`).
- `manifest.json` — `manifest_schema_version = "1.0.0"`, `experiment_id`, `run_kind`, `status` (`completed` | `partial_failure` | `failed`), `dataset`, `baseline_or_ablation`, `config`, `random_seed`, `started_at_utc`, `finished_at_utc`, `environment`, `git_commit` (`null` with `git_unavailable_note` when no `.git` directory exists), `input_artifacts`, `output_artifacts`, `checksums`, `evaluation_summary`, `error`.
- `predictions.jsonl` — Raw per-case `IncidentPrediction` records.
- `evaluation.json` — Full `EvaluationResult` (Phase 1/2 schema).
- `summary.json` — Aggregated `rca_metrics` and `efficiency_metrics` (or pipeline ablation summary).
- `environment.json` — Safe Python, OS, and package version metadata (no secrets/env vars).
- `checksums.json` — Relative-path SHA-256 checksums for all artifacts.
- `run.log` — Execution log.

## 6. Checksum Verification & Reproduction
- `verify_experiment_dir(path)` checks `manifest.json` and `checksums.json`, rejects path traversal, and verifies every SHA-256 digest.
- `reproduce_experiment(config_path)` reloads `config.json` into `ExperimentConfig` and executes into a fresh unique directory without overwriting prior runs.

## 7. Ablation Methodology
Baseline comparisons (different methods) are kept strictly separate from controlled single-variable ablations:
- **Implemented RCA Heuristic Ablations:**
  - `rca_full_heuristic` (reference: `use_severity=True, use_keywords=True`)
  - `rca_ablate_no_keywords` (`use_keywords=False`)
  - `rca_ablate_no_severity` (`use_severity=False`)
- **Implemented Pipeline Clustering Ablations (`PipelineConfig`):**
  - `pipeline_default` (`text_field="template"`, `tfidf_svd`, `agglomerative`)
  - `pipeline_ablate_raw_message` (`text_field="message"`)
  - `pipeline_ablate_dbscan` (`clustering.algorithm="dbscan"`)
  - `pipeline_ablate_kmeans` (`clustering.algorithm="kmeans"`, `n_clusters=4`)
  - `pipeline_ablate_sentence_transformer` (`embedding.backend="sentence_transformer"`, fails cleanly if package/weights unavailable)
- **Pending LLM Ablations:** `llm_ablate_no_semantic`, `llm_ablate_no_temporal`, `llm_ablate_no_dependency`, `llm_ablate_no_verification` (blocked on Member 3).

## 8. Failure Handling & Metrics Integration
- Failures during dataset loading, pipeline execution, or per-case prediction are recorded in `manifest.json` (`status="failed"` or `"partial_failure"`) with `error` details; failed predictions remain in RCA denominators.
- All RCA/efficiency metrics delegate directly to `evaluation/metrics.py` without duplication.

## 9. Test Commands & Known Limitations
```bash
python -m compileall -q src tests examples evaluation experiments
python -m pytest tests/test_phase3_experiment_runner_and_ablations.py -v
python -m pytest -q
```
- **Limitations:** Python 3.14.3 locally vs Python 3.12 in CI; no `.git` directory in extracted archive (`git_commit` recorded as `null`); synthetic fixtures only.
- **Remaining Dependencies for Phase 4:** Controlled robustness test suite (malformed/empty/noisy/duplicate/encoding edge cases) and latency/token/cost instrumentation tests.
