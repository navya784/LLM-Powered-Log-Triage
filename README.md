# LLM-Powered Log Triage

A research framework for investigating root causes in distributed systems using structured log intelligence, temporal and service-dependency relationships, evidence-grounded reasoning, and reproducible evaluation.

The project focuses on evaluating whether structured, evidence-grounded reasoning can improve the reliability and efficiency of root-cause analysis (RCA). It is not presented as a system that automatically discovers a correct root cause in every incident.

## Project Overview

The project brings together the following areas:

- Log ingestion, normalization, parsing, and event extraction.
- Template extraction, TF-IDF/SVD representations, and semantic grouping.
- Temporal event graphs and service-dependency graphs.
- Evidence construction and validation.
- LLM-assisted hypothesis generation and RCA ranking (integration in progress).
- Offline evaluation, baselines, robustness experiments, and performance analysis.
- Artifact-driven visualization and experiment inspection.

## Repository Structure

The repository is organized around the following major areas:

```text
src/
  preprocessing/       # Log preprocessing and normalization
  graphs/              # Temporal and service-dependency graphs
  evidence/            # Evidence construction and validation schemas
  evaluation/          # Blind predictions, scoring, and experiment evaluation
  pipeline/            # Incident pipeline components

evaluation/            # Evaluation schemas, metrics, baselines, and adapters
experiments/            # Experiment and ablation runners
scripts/                # Verification and dataset-analysis utilities
tests/                  # Automated tests
app/                    # Streamlit applications and dashboards
data/                   # Local datasets (do not commit private/raw data)
artifacts/              # Generated run and analysis artifacts (usually local)
```

## Setup

### Requirements

- Python 3.10 or later.
- Git.
- A virtual environment is recommended.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Configuration

Create a local `.env` file only when a workflow requires an external model provider:

```env
LLM_API_KEY=your_api_key_here
LLM_MODEL=your_model_name
```

Never commit `.env`, API keys, or other credentials. Prefer offline tests and injected/fake model or pipeline clients when testing functionality that does not require a provider call.

## Usage

The repository contains component-level workflows and experiment entry points. Examples include:

Run the existing experiment runner:

```bash
python experiments/run_experiments.py
```

Launch the evaluation dashboard (if the local dependencies and required artifacts are available):

```bash
streamlit run app/dashboard.py
```

The unified incident pipeline and main application are still subject to integration; do not assume that every workflow is runnable end to end just because an individual component or test exists.

## Blind Prediction and Service-Level Scoring

This feature adds a label-separated evaluation path for service-level RCA predictions. It is additive to the existing evaluator: `src/evaluation/live_llm_experiment.py` and its event-level behavior are retained for backward compatibility.

### Service mapping

`run_incident_pipeline` writes an `incident_timeline.json` artifact. Each timeline event contains an `event_id` and a `service` value. The prediction stage uses this mapping to translate ranked event IDs and plan candidate event IDs into service names. Service names are deduplicated while preserving the order in which their first-ranked event appears.

Service matching during scoring is exact and case-sensitive. The scoring code does not silently normalize service names or merge aliases.

### Prediction stage: label-free specification

The prediction specification must contain only information available to the prediction stage. It must not contain benchmark labels, faulty-service names, ground-truth event IDs, or other evaluation-only fields.

Example `benchmarks/rcaeval/prediction_spec.json`:

```json
{
  "schema_version": 1,
  "experiment_id": "rcaeval-pilot-1",
  "dataset_name": "RCAEval",
  "dataset_version": "<record-the-dataset-version>",
  "dataset_split": "test",
  "cases": [
    {
      "case_id": "case-001",
      "log_path": "logs/case-001.log",
      "plan_path": "plans/case-001.json"
    }
  ]
}
```

Paths in the specification are resolved by the prediction implementation according to its configuration-loading rules. Record the dataset version and split used for each experiment.

The prediction bundle contains:

- `predictions.json`
- `prediction_manifest.json`

The manifest records hashes for produced artifacts and includes `ground_truth_accessed: false`. Hash verification detects unsignaled artifact changes, but a SHA-256 manifest is not a cryptographic signature against an actor who can rewrite both the artifact and its manifest.

Production execution must be explicitly opted into through `allow_live_api=True`. Tests should inject a fake `pipeline_runner`; the test suite for this patch uses a fake runner and makes no provider calls. The existing evaluator and its tests remain in place.

Example intentional production invocation from Python:

```python
from src.evaluation.blind_predictions import run_blind_predictions

run_blind_predictions(
    "benchmarks/rcaeval/prediction_spec.json",
    "artifacts/rcaeval-pilot-1/predictions",
    model="<explicit-model-id>",
    allow_live_api=True,
)
```

Do not place benchmark labels in the prediction specification or incident plans.

### Scoring stage: separate benchmark labels

Ground-truth labels must be stored separately from the prediction specification and must only be loaded after the prediction bundle has been generated and frozen.

Example `benchmarks/rcaeval/service_benchmark.json`:

```json
{
  "schema_version": 1,
  "benchmark_name": "RCAEval",
  "benchmark_version": "<record-the-dataset-version>",
  "benchmark_split": "test",
  "cases": [
    {
      "case_id": "case-001",
      "faulty_services": ["service-name-from-the-benchmark"],
      "ground_truth_source": "RCAEval service-level annotation"
    }
  ]
}
```

`ground_truth_candidate_event_ids` and `event_ground_truth_source` may be added only for cases with independently annotated event labels. Both fields must be supplied together.

Score only after the prediction bundle has been frozen:

```python
from src.evaluation.service_scoring import score_frozen_predictions

result = score_frozen_predictions(
    "artifacts/rcaeval-pilot-1/predictions/predictions.json",
    "benchmarks/rcaeval/service_benchmark.json",
    "artifacts/rcaeval-pilot-1/scoring",
)
print(result["summary"])
```

The scorer verifies prediction artifact hashes before reading benchmark labels and requires an exact match between prediction and benchmark case IDs. Failed or empty rankings remain misses in Top-k and MRR denominators.

### Metrics

- **Service Top-1 / Top-3 accuracy:** whether any annotated faulty service appears among the first one or three unique ranked service names.
- **Service MRR:** reciprocal rank of the first predicted faulty service, averaged over all benchmark cases.
- **Faulty-service candidate coverage:** whether at least one annotated faulty service appears in the service set mapped from the incident plan's `candidate_event_ids`.
- **Event ranking metrics:** calculated only for cases with both independent event labels and a documented event annotation source; otherwise omitted.

### Evaluation integrity

The prediction and scoring stages must remain separate. Do not expose ground-truth labels to the prediction stage, select candidate evidence using ground-truth labels, or alter predictions after labels have been opened. Preserve prediction artifacts and their manifest before scoring.

## Testing

Run the focused blind service-evaluation tests:

```bash
python -m pytest -q tests/test_blind_service_evaluation.py
```

Run the complete test suite:

```bash
python -m pytest -q
```

The blind-prediction tests inject a fake pipeline runner and do not make provider calls. A passing unit-test suite does not, by itself, demonstrate that a production prediction specification is configured or that a full benchmark experiment has completed.

### Running the RCAEval prediction preflight

The repository includes `scripts/smoke_blind_predictions.py`. Run it from the repository root to validate the label-free spec and locally prepared incident plan; the default mode makes no provider calls. A live prediction run requires the explicit `--allow-live-api` flag. See [`benchmarks/rcaeval/README.md`](benchmarks/rcaeval/README.md) for the required local files and workflow.


## RCAEval Data Verification and Analysis

The repository includes utilities for verifying prepared RCAEval inputs and investigating incident logs and traces. For example:

```powershell
python scripts/verify_rcaeval_event_ids.py
```

The verifier checks event-ID parity and service-mapping parity between the prepared event catalog and the ingestion parser. Incident-analysis scripts are provided under `scripts/` for examining log failure windows, frontend error context, and trace timing.

Use only prepared, approved, and appropriately redacted data for public demonstrations. Do not commit raw benchmark files, private data, or ground-truth files unless the repository's data licensing and evaluation protocol explicitly permit it.

## Research Reproducibility

Every experiment should record:

```text
Dataset version
Dataset split
Random seed
Embedding model
LLM/model version
Prompt version
Ranking configuration
Temperature
Number of LLM calls
Token usage
Runtime
Hardware
Software environment
```

Store experiment results as machine-readable files when appropriate:

```text
results/
+-- baseline_results.csv
+-- ablation_results.csv
+-- robustness_results.csv
+-- cost_results.csv
```

## Security and Privacy

Logs can contain sensitive operational information. Never commit:

- Production logs.
- API keys or passwords.
- Authentication tokens or session cookies.
- Personal identifiers.
- Private infrastructure information.
- Unredacted datasets or benchmark ground truth that should remain local.

Recommended `.gitignore` entries include:

```gitignore
.env
.venv/
__pycache__/
*.pyc
data/raw/
results/private/
*.log
```

For public demonstrations, use synthetic or anonymized logs. If external LLM APIs are used, document whether log content is transmitted externally and ensure that such use is permitted by the dataset and privacy requirements.

## Team Structure

This is a four-member research project.

### Member 1 — Log Intelligence & Data

Responsible for:

- Dataset preparation.
- Log ingestion.
- Parsing.
- Event extraction.
- Embeddings.
- Semantic clustering.

### Member 2 — Temporal & Dependency Reasoning

Responsible for:

- Temporal event graph.
- Service dependency graph.
- Propagation analysis.
- Temporal and dependency features.

### Member 3 — LLM & Evidence Grounding

Responsible for:

- LLM integration.
- Prompt engineering.
- Structured output.
- Evidence builder.
- Evidence verification.
- Contradiction analysis.
- RCA ranking.

### Member 4 — Evaluation & System

Responsible for:

- Baselines.
- Evaluation framework.
- Metrics.
- Ablation experiments.
- Robustness experiments.
- Cost and latency analysis.
- Dashboard.
- Research visualizations.

All team members contribute to research methodology, experimentation, analysis, documentation, and the final paper.

## 10-Week Development Plan

| Week | Main milestone |
|---|---|
| 1 | Dataset, schema, research protocol |
| 2 | Parsing and event extraction |
| 3 | Embeddings and semantic grouping |
| 4 | Temporal and dependency graphs |
| 5 | Evidence builder |
| 6 | LLM hypothesis generation |
| 7 | Evidence verification and RCA ranking |
| 8 | Baselines and evaluation |
| 9 | Ablation and robustness experiments |
| 10 | Dashboard, results, paper, final integration |

## Development Roadmap

### Phase 1 — Foundation

- [ ] Improve parser.
- [ ] Define common log schema.
- [ ] Add ingestion.
- [ ] Add unit tests.

### Phase 2 — Event Intelligence

- [ ] Event extraction.
- [ ] Embeddings.
- [ ] Semantic clustering.

### Phase 3 — Structured Relationships

- [ ] Temporal event graph.
- [ ] Service dependency graph.

### Phase 4 — Evidence-Grounded LLM

- [ ] LLM client.
- [ ] Structured prompts.
- [ ] JSON schema.
- [ ] Hypothesis generation.
- [ ] Evidence citation.
- [ ] Evidence verification.

### Phase 5 — Ranking

- [ ] Evidence scoring.
- [ ] Contradiction penalty.
- [ ] Candidate ranking.

### Phase 6 — Interface

- [ ] Dashboard.
- [ ] Timeline.
- [ ] Evidence explorer.

### Phase 7 — Research Evaluation

- [ ] Dataset experiments.
- [ ] Baselines.
- [ ] Metrics.
- [ ] Ablation.
- [ ] Robustness.
- [ ] Cost and latency experiments.

### Phase 8 — Paper

- [ ] Literature review.
- [ ] Methodology.
- [ ] Experimental results.
- [ ] Error analysis.
- [ ] Limitations.
- [ ] Reproducibility package.

## Contributing

Contributions are welcome through pull requests.

### Workflow

```text
Fork / Clone
     |
     v
Create Feature Branch
     |
     v
Implement Change
     |
     v
Run Tests
     |
     v
Create Pull Request
     |
     v
CI Checks
     |
     v
Code Review
     |
     v
Merge into main
```

Recommended branch names:

```text
feature/log-parsing
feature/event-extraction
feature/semantic-grouping
feature/temporal-graph
feature/evidence-verification
feature/rca-ranking
feature/evaluation
feature/dashboard
```

### Before Opening a Pull Request

```bash
python -m pytest -q
```

Ensure that:

- Tests pass.
- No secrets are committed.
- New functionality has tests.
- Documentation is updated where required.
- Research claims are supported by actual results.

## Research Integrity

This project follows an experimental research methodology:

- Results are not predetermined.
- Metrics must be calculated from actual experiments.
- Failed experiments should not be hidden.
- Baselines should use comparable evaluation conditions.
- Ground-truth labels must come from documented sources or a clearly described annotation process.
- LLM-generated explanations must not automatically be treated as ground truth.
- Research claims must be supported by measured results.
- Illustrative scores must never be presented as experimental results.

## Current Status

> **Status: Partial Research Release — Core Ingestion, Graphs, Evidence Builder, and Evaluation/Dashboard components are available; end-to-end LLM RCA integration and benchmark execution remain in progress.**

### Currently Implemented

- Log ingestion, multi-format parsing, template extraction, TF-IDF/SVD embeddings, and semantic clustering (`src/log_intelligence.py`, `src/preprocessing/`).
- Temporal event graph, service dependency graph, and propagation features (`src/graphs/`).
- Canonical `EventStore`, `EvidenceBuilder`, graph adapter, and validated evidence schemas (`src/evidence/`).
- Evaluation and system components (`evaluation/`, `experiments/`, `app/dashboard.py`):
  - Versioned RCA schemas, dataset loader, and offline `TriageAdapter` (`evaluation/schemas.py`, `evaluation/dataset_loader.py`, `evaluation/pipeline_adapter.py`).
  - Clustering, RCA, classification, evidence-integrity, and efficiency metrics (`evaluation/metrics.py`).
  - Deterministic RCA baselines and blocked LLM baseline specifications (`evaluation/baselines.py`).
  - Reproducible experiment and ablation runner with SHA-256 verification (`experiments/run_experiments.py`, `experiments/rca_experiment_runner.py`, `experiments/verify_run_artifacts.py`).
  - Robustness and performance evaluation suite (`evaluation/robustness.py`, `evaluation/performance.py`).
  - Artifact-driven Streamlit and Plotly evaluation dashboard (`streamlit run app/dashboard.py`).
- Blind service-prediction and frozen-prediction scoring modules, with automated tests for the injected/fake pipeline-runner path (`src/evaluation/`).
- RCAEval event-ID and service-mapping parity verification utility (`scripts/verify_rcaeval_event_ids.py`).

### Remaining / Pending Integration

- [ ] Complete and validate the label-free prediction specification for the target benchmark run.
- [ ] Complete a successful end-to-end blind prediction run and freeze its artifacts before scoring.
- [ ] Complete independent benchmark-label preparation and post-freeze scoring.
- [ ] LLM integration, prompts, and structured output (`src/llm/`).
- [ ] Evidence verification (`src/evidence/verifier.py`).
- [ ] Quantitative RCA ranking (`src/ranking/rca_ranker.py`).
- [ ] Timeline generation (`src/timeline/timeline_generator.py`).
- [ ] Unified end-to-end incident pipeline (`src/pipeline/incident_pipeline.py`) and main app (`app/app.py`).
- [ ] Public benchmark acquisition and execution (LogHub Linux / RCAEval RE2), subject to dataset access and licensing.

> The repository does not claim LLM RCA performance until the pending integrations and real labelled benchmark runs have been completed and evaluated.

## Research Positioning

This project is positioned as:

> **A research framework for evaluating whether structured, evidence-grounded reasoning improves the reliability and efficiency of LLM-based root-cause analysis for distributed-system incidents.**

It is intentionally not positioned as:

> "An LLM that automatically finds the root cause."

The primary research contribution is the evidence-grounded RCA methodology and its experimental evaluation, while the dashboard serves as the demonstration and analysis interface.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

<p align="center">
  <b>Evidence • Reasoning • Verification • Reproducibility</b>
</p>
