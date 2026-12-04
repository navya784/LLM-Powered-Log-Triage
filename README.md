# Blind prediction + service-level scoring patch

This is an additive patch for the existing `LLM-Powered-Log-Triage` repository.
It leaves `src/evaluation/live_llm_experiment.py` and its existing event-level
behavior untouched for backwards compatibility.

## Files to add

- `src/evaluation/blind_predictions.py`
- `src/evaluation/service_scoring.py`
- `src/evaluation/prediction_artifacts.py`
- `tests/test_blind_service_evaluation.py`

## Why service mapping works

`run_incident_pipeline` writes `incident_timeline.json`. Each timeline event
contains both `event_id` and `service` (see `_build_timeline` in
`src/pipeline/incident_runner.py`). The prediction stage uses that artifact to
map ranked candidate event IDs and plan candidate event IDs to service names.
It deduplicates service names while preserving their first-ranked event order.

## Prediction stage

Create a label-free `prediction_spec.json`:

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

The schema forbids ground-truth fields. A production run must be explicitly
opted into by passing `allow_live_api=True`; until then, use a fake/injected
`pipeline_runner` in tests. The prediction bundle contains `predictions.json`
and `prediction_manifest.json`. The manifest hashes all produced artifacts and
records `ground_truth_accessed: false`.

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

Do not put benchmark labels in the prediction spec or case plans.

## Scoring stage

Create a separate benchmark-label file, e.g. `service_benchmark.json`:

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

Optionally add `ground_truth_candidate_event_ids` and
`event_ground_truth_source` only for cases with independently annotated event
labels. Both must be supplied together.

Score only after the prediction bundle is frozen:

```python
from src.evaluation.service_scoring import score_frozen_predictions

result = score_frozen_predictions(
    "artifacts/rcaeval-pilot-1/predictions/predictions.json",
    "benchmarks/rcaeval/service_benchmark.json",
    "artifacts/rcaeval-pilot-1/scoring",
)
print(result["summary"])
```

The scorer verifies prediction artifact hashes before reading benchmark labels.
It requires an exact match between prediction and benchmark case IDs. Failed or
empty rankings remain misses in Top-k/MRR denominators.

## Metrics and definitions

- Service Top-1 / Top-3 accuracy: whether any annotated faulty service appears
  in the first 1 / 3 unique ranked service names.
- Service MRR: reciprocal rank of the first predicted faulty service, averaged
  across all benchmark cases.
- Faulty-service candidate coverage: whether at least one annotated faulty
  service occurs in the service set mapped from the plan's `candidate_event_ids`.
- Event ranking metrics: calculated only over cases with both independent event
  labels and a documented event annotation source; omitted otherwise.

Service matching is exact and case-sensitive. The code does not silently
normalize names. The SHA-256 manifest makes accidental or unsignaled artifact
changes detectable, but is not a cryptographic signature against an actor who
can rewrite both artifacts and the manifest.

## Tests

Run from the repository root:

```bash
pytest -q tests/test_blind_service_evaluation.py
pytest -q
```

All tests in this patch inject a fake pipeline runner; they make no provider
calls. The pre-existing evaluator and its tests remain in place.
