
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

PREPARED = (
    ROOT
    / "data/rcaeval_prepared/incident_001_redacted_v3_verified"
)

MANIFEST_PATH = PREPARED / "adapter_manifest.json"
TRACE_PATH = PREPARED / "normalized_traces.jsonl"

OUTPUT = ROOT / "artifacts/rcaeval_trace_window_review"

WINDOW_BEFORE_SECONDS = 145
WINDOW_AFTER_SECONDS = 180


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected JSON object at line {line_number}"
                )

            yield record


def main() -> None:
    if not MANIFEST_PATH.is_file() or not TRACE_PATH.is_file():
        raise FileNotFoundError("RCAEval prepared inputs are missing.")

    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    window = manifest["window"]

    injection_epoch = (
        float(window["start_epoch_seconds"])
        + float(window["before_seconds"])
    )

    start_epoch = injection_epoch + WINDOW_BEFORE_SECONDS
    end_epoch = injection_epoch + WINDOW_AFTER_SECONDS

    start_ms = start_epoch * 1000
    end_ms = end_epoch * 1000

    # --------------------------------------------------
    # PASS 1: Find traces with spans starting in window.
    # --------------------------------------------------

    candidate_trace_ids: set[str] = set()
    hit_counts: Counter[str] = Counter()
    hit_services: Counter[str] = Counter()
    invalid_timestamp_count = 0
    total_trace_records = 0

    for record in read_jsonl(TRACE_PATH):
        total_trace_records += 1

        trace_id = record.get("trace_id")
        timestamp = record.get("start_time_epoch_millis")

        if not isinstance(trace_id, str) or not trace_id:
            continue

        if (
            isinstance(timestamp, bool)
            or not isinstance(timestamp, (int, float))
        ):
            invalid_timestamp_count += 1
            continue

        if start_ms <= timestamp <= end_ms:
            candidate_trace_ids.add(trace_id)
            hit_counts[trace_id] += 1
            hit_services[str(record.get("service") or "unknown")] += 1

    print("\n===== TRACE WINDOW DISCOVERY =====")
    print("Total trace records:", total_trace_records)
    print("Unique matching traces:", len(candidate_trace_ids))
    print("Spans starting in target window:", sum(hit_counts.values()))
    print("Invalid timestamps:", invalid_timestamp_count)

    if not candidate_trace_ids:
        raise RuntimeError(
            "No spans found in the target window. "
            "Check the adapter timestamp metadata."
        )

    # --------------------------------------------------
    # PASS 2: Retrieve every span belonging to each
    # matching trace, including earlier parent spans.
    # --------------------------------------------------

    all_spans: list[dict[str, Any]] = []
    trace_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for record in read_jsonl(TRACE_PATH):
        trace_id = record.get("trace_id")

        if trace_id not in candidate_trace_ids:
            continue

        timestamp = record.get("start_time_epoch_millis")

        if (
            isinstance(timestamp, bool)
            or not isinstance(timestamp, (int, float))
        ):
            relative_seconds = None
            utc_time = None
            in_window = False
        else:
            relative_seconds = timestamp / 1000 - injection_epoch
            utc_time = datetime.fromtimestamp(
                timestamp / 1000,
                tz=timezone.utc,
            ).isoformat()

            in_window = start_ms <= timestamp <= end_ms

        row = {
            "trace_id": trace_id,
            "span_id": record.get("span_id"),
            "parent_span_id": record.get("parent_span_id"),
            "service": record.get("service"),
            "operation": record.get("operation"),
            "method": record.get("method"),
            "start_time_utc": utc_time,
            "seconds_from_injection": relative_seconds,
            "duration_raw": record.get("duration_raw"),
            "status_code": record.get("status_code"),
            "starts_in_target_window": in_window,
        }

        all_spans.append(row)
        trace_groups[trace_id].append(row)

    # --------------------------------------------------
    # CREATE OUTPUTS
    # --------------------------------------------------

    OUTPUT.mkdir(parents=True, exist_ok=True)

    if any(OUTPUT.iterdir()):
        raise FileExistsError(
            f"Output directory must be empty: {OUTPUT}"
        )

    all_spans.sort(
        key=lambda row: (
            row["trace_id"],
            row["seconds_from_injection"]
            if row["seconds_from_injection"] is not None
            else float("-inf"),
        )
    )

    span_fields = [
        "trace_id",
        "span_id",
        "parent_span_id",
        "service",
        "operation",
        "method",
        "start_time_utc",
        "seconds_from_injection",
        "duration_raw",
        "status_code",
        "starts_in_target_window",
    ]

    with (OUTPUT / "trace_span_context.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=span_fields)
        writer.writeheader()
        writer.writerows(all_spans)

    summary_rows = []

    for trace_id, spans in sorted(trace_groups.items()):
        services = sorted({
            str(span["service"])
            for span in spans
            if span["service"]
        })

        summary_rows.append({
            "trace_id": trace_id,
            "total_spans": len(spans),
            "window_hit_spans": hit_counts[trace_id],
            "services": ";".join(services),
            "parent_span_count": sum(
                bool(span["parent_span_id"]) for span in spans
            ),
        })

    with (OUTPUT / "trace_group_summary.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "trace_id",
                "total_spans",
                "window_hit_spans",
                "services",
                "parent_span_count",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    result_manifest = {
        "analysis_version": "rcaeval-trace-window-review-v1",
        "incident_id": manifest["incident_id"],
        "ground_truth_accessed": False,
        "injection_epoch_seconds": injection_epoch,
        "injection_time_utc": datetime.fromtimestamp(
            injection_epoch, timezone.utc
        ).isoformat(),
        "window_relative_seconds": {
            "start": WINDOW_BEFORE_SECONDS,
            "end": WINDOW_AFTER_SECONDS,
        },
        "window_start_utc": datetime.fromtimestamp(
            start_epoch, timezone.utc
        ).isoformat(),
        "window_end_utc": datetime.fromtimestamp(
            end_epoch, timezone.utc
        ).isoformat(),
        "total_input_spans": total_trace_records,
        "matching_trace_count": len(candidate_trace_ids),
        "matching_window_span_count": sum(hit_counts.values()),
        "all_spans_in_matching_traces": len(all_spans),
        "invalid_timestamp_count": invalid_timestamp_count,
        "window_hits_by_service": dict(sorted(hit_services.items())),
        "input_sha256": sha256_file(TRACE_PATH),
        "outputs": [
            "trace_span_context.csv",
            "trace_group_summary.csv",
        ],
        "interpretation_note": (
            "Temporal and parent-child relationships are investigation "
            "context, not proof of causality. Raw durations and status "
            "codes are preserved without inferred units or semantics."
        ),
    }

    (OUTPUT / "trace_review_manifest.json").write_text(
        json.dumps(
            result_manifest,
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

    print("\n===== MATCHING SERVICES =====")

    for service, count in hit_services.most_common():
        print(f"{service}: {count}")

    print("\n===== OUTPUT =====")
    print("Matching traces:", len(candidate_trace_ids))
    print("All spans retrieved:", len(all_spans))
    print("Results:", OUTPUT)


if __name__ == "__main__":
    main()
