# Member 3 — Live LLM Evaluation (Part 6)

## Purpose

This module runs the integrated incident pipeline with the real OpenAI adapter and evaluates the resulting RCA ranking against explicit, incident-level ground-truth candidate event IDs.

It is an evaluation harness, not a claim that a benchmark has already been run. The template spec must be populated with actual log files, incident plans and defensible ground truth before a live run.

## Prerequisites

- Parts 1–5 are applied to the same repository checkout.
- Python dependencies from `requirements.txt` are installed, including `openai`.
- `OPENAI_API_KEY` is set in the shell environment. Do not commit the key or place it in the JSON spec.
- The chosen model identifier is supplied explicitly.
- Every case has an incident plan with candidate IDs and explicit evidence polarity annotations.
- Ground-truth candidate IDs come from a documented annotation source, not from model output or generated evidence.

## Experiment specification

Copy `experiments/live_llm_pilot_template.json`, rename it, and replace every placeholder. Paths are resolved relative to the spec file's directory. Each case must provide:

- `case_id`: unique safe identifier.
- `log_path`: raw incident log file.
- `plan_path`: JSON `IncidentPlan` configuration for that log.
- `ground_truth_candidate_event_ids`: one or more annotated correct root-cause event IDs.
- `ground_truth_source`: where that label came from (incident report, benchmark annotation or documented expert review).

The experiment-level `dataset_source` and `dataset_license` fields should also be populated when known. Ground-truth provenance is mandatory because a metric without a traceable label source is not defensible research evidence.

The incident plan and ground truth are separate on purpose. Do not infer labels from LLM predictions. Use incident-level splits to avoid leakage.

## Dry run (no API call)

```powershell
python -m src.evaluation.live_llm_experiment --spec experiments/my_pilot.json --out outputs/my_pilot --model gpt-4o-mini --dry-run
```

## Live run

Set the API key in the current PowerShell session (paste your own key locally; do not share it in chat):

```powershell
$env:OPENAI_API_KEY = "YOUR_KEY"
```

Then run with a new/empty output directory:

```powershell
python -m src.evaluation.live_llm_experiment --spec experiments/my_pilot.json --out outputs/my_pilot --model gpt-4o-mini
```

To estimate token cost, supply both current input and output prices per one million tokens. The program intentionally does not hardcode provider pricing:

```powershell
python -m src.evaluation.live_llm_experiment --spec experiments/my_pilot.json --out outputs/my_pilot_priced --model gpt-4o-mini --input-cost-per-1m-tokens 0.XX --output-cost-per-1m-tokens 0.YY --currency USD
```

Replace `0.XX` and `0.YY` with rates checked from the provider's current pricing page for the exact model. Without both values, cost is reported as unknown, not zero.

## Metrics

- Candidate-pool ground-truth coverage (whether the annotated correct event was available to the ranker).
- Top-1 and Top-3 accuracy over ranked candidate event IDs.
- Mean Reciprocal Rank (MRR).
- Structured pipeline success rate.
- Hypothesis verification status counts.
- Relationship valid/unverifiable rates and citation validity rate.
- Unaddressed contradiction and unsupported-citation counts.
- Prompt/completion token totals when provider usage is returned.
- LLM generation and pipeline latency (mean, median and nearest-rank p95).
- Optional price-based token cost estimate when explicit rates are provided.

Failed pipeline cases remain in the RCA ranking denominator as misses. Usage is reported as missing when the provider does not return token counts. Do not interpret the verifier's reference checks as semantic fact checking or proof of causality.

## Outputs

The run writes:

- `case_results.jsonl`: one record per case, including failures.
- `evaluation_summary.json`: aggregate metrics and limitations.
- `evaluation_manifest.json`: spec hash, model, environment, optional price assumptions and artifact hashes.
- `cases/<case_id>/`: complete pipeline outputs and each case's own run manifest.

The output directory must be new or empty. The API key and provider exception details are never written to experiment artifacts.

## Research protocol cautions

1. Run only on incidents with defensible ground truth.
2. Keep the same incident cases, candidate definitions and evaluation rules across model/baseline comparisons.
3. Use separate runs/output folders per model and experiment condition.
4. Repeat stochastic model experiments where appropriate and report variability.
5. Report failed runs and missing usage; do not quietly drop them.
6. Compare against baselines and ablations before drawing research conclusions.
7. The deterministic mock is for tests/demo only and must never be entered as a live LLM result.

## OpenAI SDK compatibility note

The OpenAI Chat Completions adapter now sends `max_completion_tokens` rather than the deprecated `max_tokens` parameter. The current API reference documents `max_tokens` as deprecated and incompatible with o-series reasoning models; `max_completion_tokens` is the replacement. This is a request-parameter compatibility improvement, not a guarantee that every model supports every Chat Completions setting. Check the exact model's API support before a paid experiment.

References:
- [OpenAI Chat Completions API reference](https://developers.openai.com/api/reference/python/resources/chat/subresources/completions/methods/create)
- [OpenAI Python SDK parameter definitions](https://github.com/openai/openai-python/blob/main/src/openai/types/chat/completion_create_params.py)
