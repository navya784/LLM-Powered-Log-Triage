# Member 3 — Evidence verification and contradiction analysis

**Module:** `src/verification/`
**Version:** `member3-evidence-verifier-v1`
**Depends on:** `src/evidence/` (Part 1) and `src/llm/` (Part 2)

## Purpose

Part 3 validates generated hypothesis references against the canonical
`EventStore` and the candidate-scoped `EvidencePackage`. It is deterministic and
does not make an LLM call.

It checks:

- The incident and candidate belong to the supplied evidence package.
- The candidate snapshot agrees with the canonical event-store record.
- Every cited related event exists and has an evidence relationship to that
  candidate in the package.
- The hypothesis does not reclassify supporting evidence as contradicting, or
  contradicting evidence as supporting.
- Temporal relationship direction and any recorded `time_delta_seconds` agree
  with the event timestamps when the timestamps permit a safe comparison.
- Dependency service metadata agrees with the source and target event services
  and uses the documented `source_service_depends_on_target_service` direction.
- Contradicting evidence is surfaced when the hypothesis does not acknowledge it.
- Semantic relationships remain explicitly `unverifiable` unless their original
  embedding/model provenance is available and similarity is independently recomputed.

## Public API

```python
from src.verification import EvidenceVerifier, verify_hypotheses

report = verify_hypotheses(
    package=evidence_package,
    response=hypothesis_generation_result.response,
    event_store=event_store,
)

payload = report.model_dump(mode="json")
```

Or instantiate `EvidenceVerifier(event_store)` and call `.verify(package,
response)` for repeated verification runs.

## Hypothesis statuses

| Status | Meaning |
|---|---|
| `supported` | At least one cited supporting relationship is structurally valid; no cited contradiction, unaddressed counterevidence, or unverifiable cited relationship was found. |
| `partially_supported` | Supporting evidence exists, but counterevidence, conflicts or unverifiable cited relationships remain. |
| `contradicted` | The only valid classified evidence cited for the candidate is contradicting. |
| `insufficient_evidence` | No usable supporting or contradicting relationship is available. |
| `rejected` | Candidate/citation references or relied-upon relationship checks fail validation. |

A reference that points to a known event but has no evidence relationship to the
specific candidate is rejected. Evidence polarity is always interpreted relative
to `candidate_event_id`, never inferred from source/target order.

## Relationship verification details

### Temporal

Temporal graph edges are expected to be chronological (`source` at or before
`target`). If both endpoints carry timezone-aware ISO-8601 timestamps, the
verifier checks direction. When `time_delta_seconds` exists, it is compared with
the observed timestamp difference using a small numeric tolerance. Missing
timestamps or naive timestamps are not silently accepted as verified; they are
reported as unverifiable. Mixed timezone-awareness or reversed direction is
invalid.

### Dependency

If dependency metadata is available, `source_service` must match the source
endpoint's service, `dependency_service` must match the target endpoint's
service, and `dependency_direction` must be
`source_service_depends_on_target_service`. If these fields are absent, the
relationship is unverifiable because the verifier does not receive the original
service dependency graph. The verifier cannot prove that an asserted edge exists
in a graph it was not given.

### Semantic

Event existence and candidate scope are checked, but semantic similarity itself
is not recalculated. A semantic item is marked unverifiable because the original
embedding model, preprocessing, vector artifact and similarity calculation may
not be available inside this verification boundary.

## Important research limitation

`root_cause` and `explanation` are free-text fields. Part 2 provides hypothesis-
level event citations rather than sentence/claim-to-citation mappings. Part 3
therefore validates the references for the whole hypothesis and exposes that
scope in `text_claims[].citation_scope`. It deliberately sets
`semantic_content_verified=false` and `causal_truth_verified=false`. A
` supported` status means reference/evidence checks passed under the stated
rules; it is **not** a proof that the natural-language explanation is factually
correct or that the candidate caused the incident.

## Demo and tests

Run the deterministic offline demo:

```bash
python -m examples.demo_evidence_verification
```

Run focused tests:

```bash
python -m pytest -q tests/test_evidence_verifier.py
```

The demo uses synthetic, manually authored evidence polarities. It is a software
integration example, not benchmark data or a measured RCA result.
