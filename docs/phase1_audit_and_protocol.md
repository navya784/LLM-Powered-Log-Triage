# Phase 1 Audit, Ground-Truth Review & Evaluation Protocol Addendum

**Owner:** Member 4 — Evaluation & System
**Date:** 2026-12-03
**Protocol Version:** 1.1 (extends `docs/research_protocol.md` v1.0)
**Status:** Phase 1 Complete (Offline Fixture & Adapter Verified; End-to-End LLM RCA Blocked on Pending Modules)

---

## 1. Repository & Pipeline Interface Audit

### 1.1 Environment & Git State
- **Workspace path:** `LLM-Powered-Log-Triage-main/` (extracted archive; no local `.git` directory inside this folder, so `git rev-parse HEAD` resolves to a parent directory rather than this project's own commit history).
- **Language / Runtime:** Python 3.14.3 locally (`requirements.txt` targets Python 3.10–3.12; `.github/workflows/pr-checks.yml` runs Python 3.12).
- **Existing Test Suite:** `python -m pytest -q` passes **255 passed, 1 skipped** (1 convergence warning in `test_kmeans_requires_k_and_caps_at_n`). `python -m compileall -q src tests examples evaluation experiments` exits `0`.

### 1.2 Actual Implemented Architecture & Entry Points

| Layer | Module(s) | Status | Actual Callable Interface / Contract |
|---|---|---|---|
| Ingestion, Parsing, Templates, Embeddings, Clustering | `src/log_intelligence.py` | **Implemented** | `run_pipeline(input_path, out_dir, config=PipelineConfig(), *, labels_path=None, label_line_column="line_number", label_column="event_id", source_name=None) -> dict` |
| In-Memory Ingestion & Clustering | `src/log_intelligence.py` | **Implemented** | `ingest_lines(lines, source_name, config=IngestConfig()) -> IngestResult`; `cluster_events(events, config=PipelineConfig()) -> tuple[list[str], dict, np.ndarray, list[str]]` |
| Temporal & Dependency Graphs | `src/graphs/temporal_graph.py`, `dependency_graph.py`, `propagation.py`, `features.py` | **Implemented** (Member 2) | `TemporalEventGraph`, `ServiceDependencyGraph`, `PropagationAnalyzer`, feature extractors |
| Canonical Event Store & Evidence Builder | `src/evidence/event_store.py`, `builder.py`, `graph_adapter.py`, `schemas.py` | **Implemented** (Member 3) | `EventStore`, `EvidenceBuilder.build_package(incident_id, candidate_event_ids, evidence_links) -> EvidencePackage` |
| Existing Evaluation & Verification | `evaluation/metrics.py`, `experiments/run_experiments.py`, `experiments/evaluate_evidence_package.py`, `experiments/verify_run_artifacts.py` | **Implemented** (Member 4) | Clustering metrics, `evidence_package_integrity`, `ranked_root_cause_metrics`, `latency_summary_ms`, SHA-256 manifest verification |
| LLM Hypothesis Generation | `src/llm/` | **Not Implemented** | Missing (`client.py`, `prompts.py`, `schemas.py` absent) |
| Evidence Verification | `src/evidence/verifier.py` | **Not Implemented** | Missing |
| Quantitative RCA Ranker | `src/ranking/rca_ranker.py` | **Not Implemented** | Missing |
| Incident Timeline Generator | `src/timeline/timeline_generator.py` | **Not Implemented** | Missing |
| Unified Incident Pipeline | `src/pipeline/incident_pipeline.py` | **Not Implemented** | Missing |
| Dashboard & Configs | `app/app.py`, `configs/*.yaml` | **Not Implemented** | Missing |

### 1.3 Pipeline Input/Output Contract (`src/log_intelligence.py`)
- **Inputs:** Raw text log file (`Path`), `PipelineConfig` (Pydantic `frozen=True`, `extra="forbid"`), optional CSV labels (`line_number`, `event_id`).
- **Outputs written to `out_dir`:** `events.jsonl` (`LogEvent` records), `parse_failures.jsonl` (`ParseFailure` records), `templates.json`, `template_embeddings.npy`, `clusters.json`, `event_clusters.jsonl`, optional `evaluation.json`, and `run_manifest.json` (with SHA-256 digests).
- **Limitation for RCA Evaluation:** `run_pipeline` stops at semantic clustering. It does not construct `EvidencePackage`s, invoke an LLM, verify hypotheses, or output ranked root-cause predictions.

---

## 2. Ground-Truth Audit Report

### 2.1 Inventory of Available Datasets in Repository
1. `data/synthetic_review1_incident.log` — **Synthetic smoke-test fixture** (10 raw log lines, 2026-10-11, services: `database`, `checkout`, `payment`, `api`). **No ground-truth semantic or RCA labels.**
2. `data/synthetic_evidence_events.jsonl` — **Synthetic evidence fixture** (4 JSONL events paired with `artifacts/review1_synthetic_evidence/evidence_package.json`). **No incident-level RCA benchmark labels.**
3. `data/synthetic_rca_fixture.json` — **Added in Phase 1** (4 synthetic incident cases with `root_cause_service`, `root_cause_event_id`, `fault_type`, and `split`). **Strictly synthetic/demo-only; never report as real benchmark evidence.**
4. **Public Benchmarks (Not Bundled):**
   - **LogHub Linux** (`25,567` lines, `2.25 MiB`): Unlabelled in main LogHub table; valid only for ingestion/parsing/artifact smoke tests, **not** for external clustering ARI/NMI or RCA accuracy.
   - **RCAEval RE2** (`270` microservice failure cases across Online Boutique, Sock Shop, Train Ticket): Candidate benchmark for incident-level RCA. Requires a reviewed conversion from `logs.csv` to `LogEvent`/incident cases, preserving `TraceId`/`SpanId` and case-level splits.

### 2.2 Ground-Truth Quality & Risk Assessment
- **Label Definitions:**
  - *Semantic grouping:* Independent semantic template/group ID per log line (`event_id` / `cluster_label`). Must **not** be circularly derived from the tested clustering/template algorithm.
  - *Incident RCA:* `root_cause_service` (primary target for service-level RCA) and optional `root_cause_event_id` (for event-level attribution). Anomaly/severity/first-timestamp labels are **not** valid root-cause labels.
- **Missing / Ambiguous / Conflicting Labels:** Current real datasets are absent from the repo; the synthetic fixture has 100% label coverage across 4 balanced synthetic fault types (`pool_exhaustion`, `timeout_cascade`, `auth_failure`, `config_error`) solely for pipeline/schema testing.
- **Class Imbalance:** Real microservice RCA benchmarks (e.g., RCAEval) exhibit service-level and fault-type imbalance; therefore **Macro-F1**, **Balanced Accuracy**, **MRR**, and **per-class/per-service metrics** must be reported alongside Top-1/Top-3 accuracy.
- **Data Leakage Risks:**
  - Splitting log lines from the *same* incident across train/dev/test leaks temporal and template context. **Rule:** All splits must be grouped strictly by `incident_id` / `case_id`.
  - Tuning prompts, thresholds, or ranking weights on the `test` split is prohibited.
- **Provenance & Permitted Use:** Synthetic fixtures are project-authored and safe for public CI. Public datasets (LogHub, RCAEval) require checksums, license verification, and PII/credential review before external LLM transmission.

---

## 3. Evaluation Protocol Addendum (v1.1)

This addendum resolves ambiguities in `docs/research_protocol.md` v1.0:

1. **Dataset & Split Definitions:**
   - Every evaluation dataset must declare `dataset_name`, `dataset_version`, `source`, `is_synthetic` (`bool`), and per-case `split` (`"train" | "dev" | "test" | "smoke"`).
   - Benchmark comparisons must evaluate all methods on the exact same held-out `test` (or `dev`) `case_id` list.
2. **Preprocessing Rules:**
   - All compared methods receive identical raw `log_lines` per `IncidentCase`. Any truncation (e.g., max tokens/lines for Direct LLM) must be recorded in `ModelConfigSnapshot` and `truncation_applied`.
3. **Invalid / Unparseable / Failed Outputs:**
   - Never silently drop failed or unparseable predictions.
   - Record `status`: `"ok" | "invalid_output" | "timeout" | "error"` and `error_message` on every `IncidentPrediction`.
   - Failed/invalid predictions count in the **denominator** for `top_1_accuracy`, `top_k_accuracy`, and `mean_reciprocal_rank` (contributing `0.0`), and are reported separately via `structured_output_failure_rate` and `error_rate`.
4. **Repeat Count & Random-Seed Policy:**
   - Deterministic methods (rule/heuristic baselines, TF-IDF/SVD with fixed seed): `n_repeats >= 1`, seed recorded.
   - Stochastic LLM methods: `n_repeats >= 3` recommended for benchmark claims (with per-repeat seeds recorded when provider supports `seed`), reporting mean/median and dispersion; single-run smoke tests must be labelled `n_repeats = 1`.
5. **Model & Prompt Configuration Capture:**
   - Every run must capture `provider`, `model_name`, `model_version`, `prompt_version`, `temperature`, `max_tokens`, `seed`, and `decoding_params`.
6. **Candidate-Space Normalization & Zero-Division Policy:**
   - Candidate predictions are normalized to canonical service/entity names (stripped, non-blank, deduplicated preserving rank order).
   - Undefined metric denominators (e.g., 0 incidents, 0 token records, or a class with 0 support/predictions) must return `null` (`None`) and never fabricate `0.0` or `1.0`.
7. **Versioned Result Schema:**
   - Defined in `evaluation/schemas.py` (`RESULT_SCHEMA_VERSION = "1.0.0"`), validated with Pydantic v2 (`extra="forbid"`).

---

## 4. Phase 2 Plan

1. Implement deterministic baselines in `evaluation/baselines.py` (Majority-Class/Service baseline, Keyword/Severity Heuristic baseline, and First-Error-Timestamp baseline) implementing `TriageAdapter`.
2. Extend `evaluation/metrics.py` (without duplicating existing functions) with classification metrics (`accuracy`, `balanced_accuracy`, `macro_f1`, `weighted_f1`, per-class precision/recall/F1, confusion matrix with explicit zero-division policy) and reliability rates (`structured_output_failure_rate`, `invalid_citation_rate`).
3. Add hand-calculated unit tests in `tests/test_phase2_baselines_and_metrics.py` verifying every baseline and metric on fixed inputs.
