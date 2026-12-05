# RCAEval Incident 001 — Investigation Closeout

## 1. Objective

Investigate the frontend symptom `failed to retrieve ads` using
hybrid log retrieval, trace-derived service dependencies, temporal
filtering, and graph-guided retrieval.

## 2. Trace-derived dependency graph

- 9 observed cross-service dependency edges.
- Source: RCAEval trace parentSpanID relationships.
- 215 unresolved parent spans.
- 84,353 same-service parent-child pairs.
- Explicit retrieval alias: frontend -> frontendservice.
- AdService remains unmatched because no AdService dependency
  appears in the available trace-derived graph.

Dependency relationships establish service-call structure,
not root-cause evidence.

## 3. Retrieval experiments

The trace-aware retrieval implementation successfully:
- Loaded the original RCAEval dependency artifact.
- Preserved trace provenance and observed call counts.
- Supported explicit service aliases.
- Expanded provider relationships up to two hops.
- Kept graph-expanded results separate from primary rankings.
- Applied temporal filters and duplicate grouping.

### Error-only retrieval

| Candidate pool per service | Candidates examined | Error matches |
|---|---:|---:|
| 10 | 34 | 0 |
| 50 | 77 | 0 |

All candidates were filtered out by the configured error heuristic.

### Broader dependent-service inspection

The selected time window was
2024-02-21 00:31:50–00:32:13 UTC.

| Service | Events scanned | Keyword matches |
|---|---:|---:|
| checkoutservice | 20 | 0 |
| currencyservice | 285 | 0 |
| emailservice | 6 | 0 |
| paymentservice | 12 | 0 |
| productcatalogservice | 0 | 0 |
| recommendationservice | 62 | 0 |
| Total | 385 | 0 |

These results describe matches against the inspection heuristic,
not proof that the services experienced no failures.

## 4. AdService investigation

The broader AdService inspection identified:
- 409 incoming ad-request log records during the 00:31 minute.
- Last recorded incoming requests at 00:31:56 UTC.
- No explicit error messages in the inspected AdService records.
- Two shutdown messages at 00:32:13 UTC.

The frontend recorded `failed to retrieve ads` at 00:31:56,
followed by `request error` messages from 00:31:57.

This temporal alignment makes AdService worth investigating,
but incoming request logs do not prove successful responses.
No request-level correlation, response status, latency or
explicit AdService exception was available.

## 5. Incident conclusion

**Root cause: undetermined from available telemetry.**

AdService is a plausible area for further investigation,
not a confirmed faulty service.

The shutdown records are consistent with teardown, but do not
establish the cause of the earlier frontend failure.

No unsupported dependency edges or service aliases were added.

## 6. Evaluation limitations

- The error-only filter is heuristic.
- Graph candidate limits can exclude lower-ranked events.
- Trace relationships do not prove causality.
- Retrieval relevance scores are not causal confidence.
- The deterministic abstention baseline is not an actual
  LLM root-cause prediction or model accuracy measurement.
- Incident 001 has known ground truth and must not be treated
  as a blind evaluation case for future tuned predictions.

## 7. Final validation

Record the actual full-suite test result and commit hash
in the pull request after running the closeout checks.
