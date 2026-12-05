# Member 3 — Pipeline artifact serialization optimization

## Change

The incident runner writes large JSON artifacts using a deterministic,
pretty-printed format. `temporal_graph.json` and `incident_timeline.json` can each
contain tens of megabytes for RCAEval incidents. The previous writer used
`json.dumps`, which serialized the entire object to one Python string before
writing the file.

The runner now uses the already-declared `orjson` dependency for these two large,
internally validated artifacts. It retains two-space indentation, sorted keys,
UTF-8 output, a trailing newline, and atomic temporary-file replacement.

For other artifacts, `_write_json` validates nested floating-point values and
rejects NaN/Infinity, preserving the previous `allow_nan=False` contract. The
large graph and timeline fast paths skip this extra Python traversal because:

- temporal edge deltas are validated when the temporal graph is constructed;
- node timestamps are converted to ISO strings by the graph payload normalizer;
- timeline values come from validated event snapshots; and
- the temporal edges in the timeline were already validated by graph creation.

If new numeric fields are added to either fast-path payload, their validation
must be added at the source or the fast-path policy must be revisited.

Large Python integers outside orjson's 64-bit range fall back to the standard
library encoder.

## Synthetic microbenchmark

Run on the target machine to measure its own serialization speed:

```powershell
python -m scripts.benchmark_json_artifact_writer --events 50000 --repeats 5
```

The script creates synthetic timeline records only. It does not read RCAEval,
ground truth, local incident plans, or call an LLM. It compares the old
standard-library writer with the same orjson fast path used by the runner and
requires the output files to be byte-identical.

A development-container run with 50,000 synthetic event records produced a
17,179,316-byte JSON file. On Python 3.13.5 with orjson 3.11.9, five repeats gave
median serialization times of 829.311 ms for `json.dumps` and 31.580 ms for the
optimized orjson writer (approximately 26.3x faster in this serializer-only
microbenchmark). Both output files were byte-identical. Peak Python heap reported
by `tracemalloc` was similar (32.77 MB vs 32.01 MB); this change is a
serialization-time optimization, not a memory-reduction claim.

These figures are environment-specific and are not an end-to-end RCA pipeline
speedup. Repeat the benchmark on the project's supported Python 3.10–3.12
Windows environment before reporting a platform-specific result.

## Validation

- `python -m pytest -q tests/test_incident_pipeline.py`: 15 passed.
- `python -m pytest -q --ignore=tests/test_phase5_dashboard.py`: 434 passed,
  1 skipped in the isolated development container.
- `python -m compileall -q src tests scripts`: passed.
- The dashboard test module was excluded because Streamlit is not installed in
  the isolated development container. Run the complete suite in the project
  virtual environment where Streamlit is installed.

## Scope and non-goals

This optimization changes serialization implementation only. It does not change
temporal graph construction, candidate selection, evidence polarity, LLM prompts,
verification rules, RCA scores, or prediction semantics. It does not inspect or
use benchmark ground-truth labels.
