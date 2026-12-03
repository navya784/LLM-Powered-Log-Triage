# Phase 5 — Evaluation Dashboard and Visualizations

**Owner:** Member 4 — Evaluation & System
**Date:** 2026-12-03
**Framework:** Streamlit (`1.65.0` locally) + Plotly (`6.9.0` locally), matching `requirements.txt`

---

## 1. Dashboard Architecture
- **Data & Validation Layer (`evaluation/dashboard_data.py`):**
  - Discovers saved artifacts dynamically under a configured `artifact_root` (default `artifacts/`).
  - Enforces path containment (`_is_within`), validates `manifest_schema_version` (`1.0.0`), preserves `None` for missing metrics (never coercing to zero), and isolates corrupted/incomplete directories so one bad bundle never crashes the dashboard.
  - Reuses `verify_experiment_dir` and `verify_run_dir` for SHA-256 verification without duplicating checksum logic.
  - Inspects `src/llm/`, `src/evidence/verifier.py`, `src/ranking/rca_ranker.py`, and `src/pipeline/incident_pipeline.py` live to report LLM baseline availability.
- **UI Layer (`app/dashboard.py`):**
  - Separate from `app/app.py` (reserved for the main application UI).
  - Renders 8 sections dynamically from `DashboardSnapshot`: Overview, Baseline Comparison (RCA vs. Clustering separated), Ablation Study, Robustness Evaluation, Performance & Scalability (cold vs. warm, throughput, `tracemalloc` Python heap vs. events), Experiment History (with filters & JSON detail inspector), Artifact Integrity, and Dataset Provenance & LLM Availability.
  - Displays a prominent **SYNTHETIC / DEMO ONLY — NOT A REAL-WORLD BENCHMARK** banner whenever synthetic artifacts are present.

## 2. Launch & Test Commands

```bash
# Launch the evaluation dashboard locally (no API key required)
streamlit run app/dashboard.py

# Optional: point to a custom artifact directory
TRIAGE_ARTIFACT_ROOT=artifacts streamlit run app/dashboard.py

# Run compilation and Phase 5 tests (includes Streamlit AppTest smoke rendering)
python -m compileall -q src tests examples evaluation experiments app
python -m pytest tests/test_phase5_dashboard.py -v
python -m pytest -q
```

## 3. Known Limitations & Phase 6 Dependencies
- Local verification ran on Python `3.14.3` while CI targets Python `3.12`.
- All currently discovered artifacts (`review1_synthetic_smoke`, `phase3_smoke_*`, `phase4_baseline_run`) are synthetic.
- `B1_direct_llm`, `B2_semantic_only_llm`, and `B3_evidence_grounded_llm` remain blocked pending Member 3 modules.
- **Remaining Dependencies for Phase 6:** Integrated artifact validator CLI, final validation report, clean-checkout reproducibility guide, and fast deterministic PR CI smoke checks.
