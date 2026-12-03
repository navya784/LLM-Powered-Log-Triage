# RCAEval trace timestamp unit correction

## Finding

The RCAEval source column `startTimeMillis` contains Unix epoch milliseconds. The adapter helper `_epoch_millis_to_iso` correctly used milliseconds to derive the UTC ISO timestamp, but returned the converted **seconds** value. That seconds value was then stored in a field named `start_time_epoch_millis`. The candidate-review code correctly divided that field by 1000, causing a second conversion and producing offsets around -1.7 billion seconds.

## Fix

- `_epoch_millis_to_iso` now returns the original finite epoch-millisecond value together with the UTC ISO timestamp.
- `start_time_epoch_millis` therefore contains true milliseconds.
- Adapter manifest version is bumped to `rcaeval-adapter-v2`.
- Tests assert the exact millisecond value and correct ISO timestamp.
- The candidate-review regression fixture represents 1,755,000 ms = 1,755 seconds, which is +155 seconds relative to its 1,600-second injection timestamp.

## Important

Existing `incident_001_redacted` prepared traces were generated with the incorrect unit and must not be used for time-coverage conclusions. Re-run preparation into a **new output directory**, then rerun pipeline review, profiling and candidate review into new directories. Do not overwrite the previous artifacts; preserve them for audit.

## Expected range

For the selected inclusive ±600-second window, trace offsets relative to injection should fall between -600 and +600 seconds, subject to the actual observations. This is an invariant to check, not an assertion that traces exist at every point in the window.
