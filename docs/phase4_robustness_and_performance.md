# Phase 4 — Robustness and Performance Evaluation

**Owner:** Member 4 — Evaluation & System
**Date:** 2026-12-03
**Bundle:** `artifacts/phase4/phase4_baseline_run/` (strictly synthetic/demo inputs; not real-world benchmark claims)

---

## 1. Robustness Evaluation Architecture (`evaluation/robustness.py`)
- Defines 15 deterministic scenarios (`RobustnessScenarioResult`, `RobustnessReport` schema `1.0.0`) across three categories:
  1. **Input quality (`rob_01`–`rob_10`):** empty input, whitespace-only, single line, >10k-char long line, malformed JSONL mixed with valid lines, partial JSONL, missing/invalid/unusual timestamps, missing service/unknown severity, Unicode/emoji/escaped text, multiline stack traces.
  2. **Duplicate & ordering (`rob_11`):** exact duplicates, equal timestamps across services, out-of-order timestamps, and deterministic `event_id` stability across repeat ingestion.
  3. **Failure handling (`rob_12`–`rob_15`):** `EmbeddingError` graceful degradation to `UNASSIGNED_CLUSTER_ID`, invalid `ClusteringConfig(algorithm="kmeans", n_clusters=None)` rejection, failed RCA prediction denominator accounting, directory collision rejection (`FileExistsError`), and SHA-256 tamper detection.
- Each scenario runs independently and compares actual counts/accounting/exceptions against explicit expected behavior.
- **Executed Run Result:** **15/15 scenarios passed** (`n_failed=0`, `n_error=0`).

## 2. Performance Measurement Methodology (`evaluation/performance.py`)
- **Runtime:** Uses `time.perf_counter()` to measure separable `ingest_ms` (`ingest_file`), `cluster_ms` (`cluster_events`), and `total_ms`.
- **Throughput:**
  - `events_per_second = n_events / (total_ms / 1000)`
  - `bytes_per_second = input_bytes / (total_ms / 1000)`
  - `parsing_events_per_second = n_events / (ingest_ms / 1000)`
  - Returns `None` when `n_events == 0` or duration is `<= 0`.
- **Memory:** Measured via `tracemalloc` (`before_kb`, `after_kb`, `delta_kb`, `peak_kb`). Explicitly labelled `python_tracemalloc` (**Python heap allocations only, not total OS process RSS**).
- **Repeated Measurements:** Separates `cold_start_ms` (run 0) from `warm_summary_ms` (runs 1..N-1) and reports `mean_ms`, `median_ms`, `min_ms`, `max_ms`, `std_ms`, and `p95_ms` with an explicit small-sample caveat when `n < 20`.

## 3. Observed Synthetic Results (`artifacts/phase4/phase4_baseline_run/`)

### 3.1 Repeated Benchmark (`data/synthetic_review1_incident.log`, 10 lines, 657 bytes, 5 repeats)
- **Cold start (`total_ms`):** `379.8239 ms` (`ingest=3.7113 ms`, `cluster=376.103 ms`), cold Python heap peak `3413.478 KB`.
- **Warm runs (`n=4`):** `total_ms` median `8.06925 ms` (mean `8.061725 ms`, min `7.7385 ms`, max `8.3699 ms`).
- **Caveat:** `n=5 < 20`, so nearest-rank `p95` equals `max_ms`.

### 3.2 Bounded Scale Benchmark (Generated Synthetic Project-Format Logs)

| Requested Events | Input Bytes | Total Time (ms) | Throughput (events/s) | Peak Python Heap (KB) |
|---:|---:|---:|---:|---:|
| 10 | 846 | 19.6647 | 508.525 | 139.372 |
| 100 | 8,550 | 56.6626 | 1,764.833 | 249.240 |
| 1,000 | 86,400 | 221.6289 | 4,512.047 | 2,360.552 |
| 5,000 | 434,400 | 943.6759 | 5,298.429 | 11,739.058 |

Scale tests are bounded by `max_events_cap = 10_000`; requests above the cap are explicitly recorded as `skipped`.

### 3.3 Seed & Configuration Sensitivity (50 Synthetic Events, 10 Templates)
- **Seed sensitivity (`seed=0..4`, `agglomerative` + `tfidf_svd`):** ARI remained constant at `0.877805` (`n_clusters=9`), while `shuffled_assignments` baseline ARI ranged from `-0.001995` to `0.037107`.
- **Configuration sensitivity (`seed=0`):**
  - `agglomerative_template`: `n_clusters=9`, ARI `0.877805`, NMI `0.968963`
  - `agglomerative_message`: `n_clusters=10`, ARI `1.0`, NMI `1.0`
  - `dbscan_template`: `n_clusters=9`, ARI `0.877805`, NMI `0.968963`
  - `kmeans_k10_template`: `n_clusters=10`, ARI `1.0`, NMI `1.0`

## 4. LLM Telemetry & Blockers
- `llm_telemetry_status`: `blocked_pending_member3_llm_pipeline` (`src/llm/`, `src/evidence/verifier.py`, `src/ranking/rca_ranker.py`, `src/pipeline/incident_pipeline.py` absent). No LLM latency, token counts, or API costs were fabricated.

## 5. Environment, Verification & Phase 5 Dependencies
- **Environment:** Python `3.14.3` on Windows (`AMD64`), `verify_experiment_dir` passed `7/7` SHA-256 hashes. CI targets Python `3.12`.
- **Reproduce:**
  ```bash
  python -m pytest tests/test_phase4_robustness_and_performance.py -v
  python -c "from evaluation.performance import save_phase4_bundle; save_phase4_bundle()"
  ```
- **Remaining Dependencies for Phase 5:** Streamlit evaluation dashboard (`app/` or `evaluation/dashboard.py`) reading saved Phase 1–4 JSON/JSONL artifacts without hard-coded demo values or external API keys.
