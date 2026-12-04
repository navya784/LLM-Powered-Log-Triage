# RCAEval blind-prediction pilot

This folder contains the label-free prediction specification for the local RCAEval `incident_001` pilot.

## Local prerequisites

The prepared dataset and review materials are intentionally kept outside Git under `data/` (see `.gitignore`). The prediction spec points to these local files:

- `data/rcaeval_prepared/incident_001_redacted_v3_verified/normalized_logs.jsonl`
- `data/rcaeval_prepared/incident_001_redacted_v3_verified/adapter_manifest.json`
- `data/rcaeval_prepared/incident_001_redacted_v3_verified/event_catalog.jsonl`
- `data/rcaeval_candidate_review/incident_001_redacted_v3_verified/incident_plan.blind.json`

Create the plan as a separate reviewed copy of the generated template; do not overwrite the template:

```powershell
Copy-Item `
  .\data\rcaeval_candidate_review\incident_001_redacted_v3_verified\incident_plan.template.json `
  .\data\rcaeval_candidate_review\incident_001_redacted_v3_verified\incident_plan.blind.json
```

Before running, manually complete `candidate_event_ids` and only those evidence annotations that have been independently reviewed. The pipeline requires at least one candidate event ID. Do not add benchmark root-cause labels, faulty-service names, or event ground-truth labels to this plan. Preserve the `source_name` supplied by the adapter exactly; event IDs depend on it. Do not infer causal polarity from time proximity or trace parent-child relationships alone.

The current incident investigation has not established a confirmed root cause. Do not populate the plan with an assumed faulty service.

## Preflight (no provider calls)

From the repository root:

```powershell
python scripts/smoke_blind_predictions.py --help
python scripts/smoke_blind_predictions.py
```

The default command validates the prediction spec, local input paths, incident plan schema, adapter ground-truth flags, adapter hashes (when recorded), source-name parity, and candidate event IDs against the adjacent catalog. It does not call a model and does not create prediction artifacts.

## Intentional live prediction run

Only after the preflight passes and the incident plan has been reviewed:

```powershell
$env:OPENAI_API_KEY = "<set-your-key-without-committing-it>"
$env:LLM_MODEL = "<your-approved-model-id>"
python scripts/smoke_blind_predictions.py --allow-live-api
```

Alternatively, pass `--model <model-id>`. The script loads a local `.env` file when `python-dotenv` is available. Never paste API keys into source files, chat, or Git.

The default output directory is `artifacts/rcaeval-pilot-1/predictions` and must be absent or empty. Use `--out` to choose another empty directory. A live run creates `predictions.json`, `prediction_manifest.json`, and per-case pipeline artifacts. The command verifies the frozen bundle hashes before reporting success. Failed cases are retained in the bundle and the command exits non-zero; inspect them before scoring.

## After predictions are frozen

Do not inspect or modify the benchmark ground truth until the prediction bundle exists and its hashes verify. Only then create a separate service benchmark file under a controlled evaluation workflow and invoke the scorer. Do not put benchmark labels in this folder's prediction specification or local incident plan.
