# Member 3 — LLM Hypothesis Generation (Part 2)

## Purpose

This module adds the first LLM-facing stage after the deterministic evidence
builder. It accepts a validated `EvidencePackage` and asks a configured LLM to
produce structured, candidate-specific root-cause hypotheses. The output remains
hypothetical until the later evidence-verification stage checks every claim.

## Files

- `src/llm/schemas.py`: strict Pydantic contracts for hypotheses and responses.
- `src/llm/client.py`: provider-neutral protocol, normalized result/usage types,
  and an optional OpenAI Chat Completions adapter.
- `src/llm/hypothesis_generation.py`: prompt version, bounded evidence-context
  selection, prompt construction, retry policy, parsing and evidence-ID checks.
- `tests/test_llm_hypothesis_schemas.py`: schema constraints.
- `tests/test_llm_hypothesis_generation.py`: offline generator/context tests.
- `tests/test_openai_llm_client.py`: OpenAI adapter tests with a fake SDK response.

## Contract

Input: `src.evidence.schemas.EvidencePackage`.

Output: `HypothesisGenerationResult`, containing:

- `response.incident_id`;
- `response.status` (`generated` or `insufficient_evidence`);
- candidate-specific `hypotheses` with a concise root-cause statement,
  explanation, cited event IDs, supporting IDs, contradicting IDs and a
  qualitative uncertainty label;
- metadata containing prompt version, provider model name, bounded attempt
  count, elapsed time, token counts when reported, and context truncation counts.

The schema rejects duplicate IDs, blank identifiers, uncategorized hypotheses,
contradiction/support overlap, and malformed response states. The generator then
checks citations against the exact evidence IDs included in the bounded prompt.
The model cannot introduce IDs that were not shown in its context or flip the
polarity assigned by the deterministic evidence builder.

## Context limits

`build_bounded_evidence_context()` defaults to at most 20 candidates, 16 evidence
items per candidate and 18,000 JSON characters. Supporting and contradicting
items are selected in score order with alternating polarity where possible.
When evidence is omitted, the prompt records the omitted counts and explicitly
states that omission is not evidence of absence. Candidate snapshots are never
silently clipped; an oversized single candidate raises `ContextTooLargeError`.

These are character/item bounds, not exact tokenizer-token limits. A later
provider-specific token estimator should be added before making strict context
window or cost claims.

## Provider setup

The OpenAI adapter is optional and reads `OPENAI_API_KEY` from the environment by
default. Example:

```python
from examples.demo_evidence_package import build_demo_package
from src.llm import HypothesisGenerator, OpenAIChatClient

client = OpenAIChatClient(model="gpt-4o-mini")
result = HypothesisGenerator(client).generate(build_demo_package())
print(result.response.model_dump_json(indent=2))
print(result.metadata)
```

Do not commit API keys. No live API request is made by the unit tests. For CI,
use a deterministic fake implementation of `LLMClient` so tests remain offline,
repeatable and free of API cost.

## Important limitations

- A successful structured response is not proof that the proposed root cause is
  true. The deterministic verifier and RCA ranker are later project stages.
- `uncertainty` is a qualitative self-assessment from the model, not calibrated
  confidence.
- Evidence polarity is inherited from the upstream evidence package; the LLM
  cannot reverse it. The model may still omit relevant evidence, which must be
  measured in the later evaluation stage.
- Character limits do not guarantee a provider token budget. Record and inspect
  actual provider token usage when available.
- The OpenAI adapter was tested with a fake SDK response. Live provider behavior,
  latency, cost and model quality have not been measured in this part.

## Local verification

```bash
python -m pytest -q tests/test_llm_hypothesis_schemas.py tests/test_llm_hypothesis_generation.py tests/test_openai_llm_client.py
python -m compileall -q src/llm tests
```

## Offline demonstration

Run the deterministic mock-backed example without an API key:

```bash
python -m examples.demo_llm_hypothesis_generation
```

The output is explicitly labelled as synthetic and must not be reported as a
real LLM prediction or model-performance result.
