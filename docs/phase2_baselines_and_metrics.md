# Phase 2 — Baselines and Metrics

**Owner:** Member 4 — Evaluation & System
**Date:** 2026-12-03
**Protocol Reference:** `docs/research_protocol.md` (v1.0) & `docs/phase1_audit_and_protocol.md` (v1.1)

---

## 1. Metrics Implemented (`evaluation/metrics.py`)

### 1.1 Clustering Metrics (`clustering_quality`)
- **Primary:** Adjusted Rand Index (`adjusted_rand_index`) — adjusted for chance.
- **Secondary:** Normalized Mutual Information (`normalized_mutual_info`), `homogeneity`, `completeness`, `v_measure`, `purity`.
- **Noise Handling:** Noise points (`noise_label="noise"`) are treated as singleton clusters for ARI/NMI/purity, and `noise_coverage` (`n_non_noise / n_events`) + `purity_excluding_noise` are reported separately so high noise fractions cannot hide behind conditional purity.
- **Input Requirements & Undefined Behavior:** Equal-length sequences of non-blank strings. Empty inputs (`n_events == 0`) return `None` for all scores. All-noise partitions return `purity_excluding_noise = None`.
- **Scope Rule:** Only report when independent semantic ground-truth labels exist; never conflate synthetic or clustering-derived labels with real benchmark truth.

### 1.2 RCA & Reliability Metrics (`ranked_root_cause_metrics`, `rca_evaluation_metrics`)
- **Top-1 Accuracy:** Fraction of incidents where `ranked_services[0]` matches any accepted gold root cause.
- **Top-k Accuracy & Recall@k:** Fraction of incidents with at least one gold cause in the top `k` unique ranked candidates (`Recall@k` = fraction of gold causes retrieved; matches `Top-k` for single-label incidents).
- **Mean Reciprocal Rank (MRR):** Mean of `1 / rank` of the first correct candidate; misses, empty rankings, and failed/missing predictions contribute `0.0`.
- **Reliability & Failure Accounting:** `rca_evaluation_metrics` aligns predictions to `IncidentCase` by `case_id` and separately tracks `n_succeeded`, `n_wrong_top1` (`status == "ok"` but wrong top-1), `n_failed`, `n_invalid_output`, `n_timeout`, `n_error`, `n_missing`, `failed_prediction_rate`, `invalid_prediction_rate`, and `schema_failure_rate`.
- **Invalid Citation Rate:** `n_invalid_citations / n_citations_total` when `known_event_ids_by_case` is supplied and `n_citations_total > 0`; otherwise `None`.
- **Denominator & Zero-Division Policy:** Failed/invalid/missing predictions are **never** dropped from the denominator. Empty incident sets (`n_incidents == 0`) return `None`.

### 1.3 Multiclass Classification Metrics (`classification_metrics`)
- Computes `accuracy`, `balanced_accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, `weighted_f1`, `per_class` (`support`, `predicted_count`, `precision`, `recall`, `f1`), and `confusion_matrix`.
- **Zero-Division Policy:** `precision = None` when `tp + fp == 0`; `recall = None` when `tp + fn == 0`; `f1 = None` when either precision or recall is `None` (and `0.0` when both are `0.0`). Macro averages average only over defined classes and report `n_classes_undefined_f1`.

### 1.4 Evidence Integrity Metrics (`evidence_package_integrity`, `event_reference_integrity`)
- Measures `schema_valid_package_rate`, `package_store_reference_rate`, `valid_event_reference_rate`, `missing_reference_rate` (`n_invalid_references / n_references`), and `duplicate_relationship_rate`.
- **Limitation:** Structural schema validity and event-ID resolution do **not** measure evidential relevance, causal correctness, or attribution accuracy.

### 1.5 Efficiency Telemetry (`latency_summary_ms`, `efficiency_summary`)
- Summarizes `end_to_end_latency_ms` (mean, median, nearest-rank p95, min, max), optional `stage_latencies_ms`, `n_llm_calls`, `retry_count`, `error_count`, token counts (`input_tokens_total`, `output_tokens_total`, `total_tokens_total`), and `estimated_cost_usd_total`.
- **Measurement Discipline:** Never fabricates unavailable telemetry (`None` when absent). Distinguishes `n_measured_token_records` from `n_estimated_token_records` and records `pricing_sources`.

---

## 2. Baselines

### 2.1 Implemented Clustering Baselines (`src/log_intelligence.py::evaluate_events`)
- `template_identity`: clusters events by extracted template ID.
- `single_cluster`: assigns all events to `"all"`.
- `shuffled_assignments`: deterministically shuffles cluster assignments using `random.Random(seed)`.

### 2.2 Implemented Deterministic RCA Baselines (`evaluation/baselines.py`)
All implement `evaluation.pipeline_adapter.TriageAdapter` and run on identical `IncidentCase` inputs:
- `MajorityServiceBaseline`: ranks `candidate_services` by `train`-split root-cause frequency (tie-break: candidate order).
- `FirstErrorTimestampBaseline`: parses `log_lines` via `src.log_intelligence.ingest_lines` and ranks candidate services by earliest `ERROR`/`CRITICAL`/`FATAL` (then `WARN`) timestamp.
- `KeywordSeverityHeuristicBaseline`: scores candidate services by deterministic severity weights + fault-keyword matches.

### 2.3 Pending / Blocked LLM RCA Baselines (`evaluation/baselines.py::PENDING_RCA_BASELINES`)
- `B1_direct_llm`, `B2_semantic_only_llm`, `B3_evidence_grounded_llm` are explicitly **blocked** (`NotImplementedError` via `build_pending_rca_baseline`) pending Member 3's `src/llm/` (`client.py`, `prompts.py`, `schemas.py`), `src/evidence/verifier.py`, `src/ranking/rca_ranker.py`, and `src/pipeline/incident_pipeline.py`.
- `MockTriageAdapter` in `evaluation/pipeline_adapter.py` remains strictly test infrastructure.

---

## 3. Reproducibility & Verification Commands

```bash
python -m compileall -q src tests examples evaluation experiments
python -m pytest tests/test_evaluation_metrics.py tests/test_phase1_schema_and_loader.py tests/test_phase2_baselines_and_metrics.py tests/test_experiment_runner.py tests/test_verify_run_artifacts.py -v
python -m pytest -q
python -m experiments.verify_run_artifacts --run-dir artifacts/review1_synthetic_smoke
```

## 4. Remaining Dependencies for Phase 3
- Configuration-driven experiment runner for `TriageAdapter` baselines & ablations (`evaluation/` / `experiments/`), storing raw per-case outputs separately from aggregated summaries in unique non-overwriting run directories.
- Real benchmark dataset acquisition (LogHub Linux / RCAEval RE2) and Member 3's LLM/verifier/ranker modules for B1/B2/B3 execution.
