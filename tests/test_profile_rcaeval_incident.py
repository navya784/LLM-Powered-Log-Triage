from __future__ import annotations

import json

import pandas as pd
import pytest

from scripts.profile_rcaeval_incident import build_log_profile, build_trace_profile_from_frame


def _event(event_id: str, service: str, offset: float, message: str, severity=None):
    return {
        "event_id": event_id,
        "service": service,
        "seconds_from_injection": offset,
        "timestamp_iso": "2024-02-21T00:29:21+00:00",
        "template": message,
        "message": message,
        "severity": severity,
    }


def test_log_profile_counts_before_and_after_without_inference():
    rows = [
        _event("e1", "frontend", -10, "request started"),
        _event("e2", "frontend", 5, "request error"),
        _event("e3", "checkout", 20, "request failed", "ERROR"),
    ]
    profile, shortlist = build_log_profile(rows, window_seconds=60)
    assert profile["n_events_in_window"] == 3
    assert profile["n_events_before_injection"] == 1
    assert profile["n_events_at_or_after_injection"] == 2
    assert profile["n_keyword_matched_events"] == 2
    assert profile["severity_values"]["<missing>"] == 2
    assert {row["event_id"] for row in shortlist} == {"e2", "e3"}
    assert "No ground-truth labels are read by this profiler." in profile["limitations"]


def test_log_profile_excludes_events_outside_window():
    rows = [_event("e1", "api", 61, "timeout")]
    profile, shortlist = build_log_profile(rows, window_seconds=60)
    assert profile["n_events_in_window"] == 0
    assert shortlist == []


def test_log_profile_rejects_duplicate_event_ids():
    rows = [
        _event("same", "api", 0, "one"),
        _event("same", "api", 1, "two"),
    ]
    with pytest.raises(ValueError, match="Duplicate event_id"):
        build_log_profile(rows, window_seconds=60)


def test_log_profile_rejects_invalid_offset():
    row = _event("e1", "api", float("nan"), "error")
    with pytest.raises(ValueError, match="invalid seconds_from_injection"):
        build_log_profile([row], window_seconds=60)


def test_trace_profile_aggregates_raw_status_and_duration_units():
    df = pd.DataFrame(
        {
            "startTimeMillis": [100000, 101000, 200000],
            "serviceName": ["frontend", "checkout", "outside"],
            "duration": [100, 200, 300],
            "statusCode": [0, 2, 0],
        }
    )
    result = build_trace_profile_from_frame(df, inject_time_epoch_seconds=100, window_seconds=2)
    assert result["input_rows"] == 3
    assert result["spans_in_window"] == 2
    checkout = next(row for row in result["services"] if row["service"] == "checkout")
    assert checkout["status_code_values"] == {"2": 1}
    assert checkout["duration_p50_source_units"] == 200.0
    assert "not_assumed" in checkout["duration_unit"]


def test_trace_profile_rejects_missing_required_columns():
    frame = pd.DataFrame({"serviceName": ["api"]})
    with pytest.raises(ValueError, match="missing columns"):
        build_trace_profile_from_frame(frame, inject_time_epoch_seconds=100, window_seconds=60)
