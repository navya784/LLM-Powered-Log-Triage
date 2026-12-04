
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]

PREPARED = (
    ROOT
    / "data/rcaeval_prepared/incident_001_redacted_v3_verified"
)

manifest = json.loads(
    (PREPARED / "adapter_manifest.json").read_text(encoding="utf-8")
)

injection = (
    manifest["window"]["start_epoch_seconds"]
    + manifest["window"]["before_seconds"]
)

target_start = 145
target_end = 180

spans = []
invalid = 0

with (PREPARED / "normalized_traces.jsonl").open(
    "r", encoding="utf-8"
) as handle:

    for line_number, line in enumerate(handle, start=1):
        if not line.strip():
            continue

        record = json.loads(line)
        timestamp = record.get("start_time_epoch_millis")

        if (
            isinstance(timestamp, bool)
            or not isinstance(timestamp, (int, float))
        ):
            invalid += 1
            continue

        relative = timestamp / 1000 - injection

        spans.append({
            "trace_id": record.get("trace_id"),
            "span_id": record.get("span_id"),
            "parent_span_id": record.get("parent_span_id"),
            "service": record.get("service"),
            "operation": record.get("operation"),
            "relative": relative,
            "status": record.get("status_code"),
            "duration": record.get("duration_raw"),
        })


print("\n===== DATASET TIME RANGE =====")
print("Total valid spans:", len(spans))
print("Invalid timestamps:", invalid)
print("Earliest:", round(min(s["relative"] for s in spans), 2))
print("Latest:", round(max(s["relative"] for s in spans), 2))

print("\n===== TIME-WINDOW COUNTS =====")

windows = [
    (-600, -300),
    (-300, -120),
    (-120, -60),
    (-60, 0),
    (0, 30),
    (30, 60),
    (60, 90),
    (90, 120),
    (120, 145),
    (145, 180),
    (180, 220),
    (220, 300),
    (300, 600),
]

for start, end in windows:
    matching = [
        s for s in spans
        if start <= s["relative"] < end
    ]

    print(f"{start:>5} to {end:>5}s: {len(matching):>6} spans")


print("\n===== NEAREST SPANS TO TARGET WINDOW =====")

def distance_to_window(span):
    value = span["relative"]

    if value < target_start:
        return target_start - value

    if value > target_end:
        return value - target_end

    return 0


nearest = sorted(
    spans,
    key=lambda s: distance_to_window(s)
)[:20]

for s in nearest:
    print(
        f"offset={s['relative']:+.2f}s | "
        f"service={s['service']} | "
        f"operation={s['operation']} | "
        f"status={s['status']} | "
        f"trace={s['trace_id']}"
    )


print("\n===== SERVICES NEAR TARGET =====")

nearby = [
    s for s in spans
    if 120 <= s["relative"] <= 220
]

services = {}

for s in nearby:
    services[s["service"]] = services.get(s["service"], 0) + 1

for service, count in sorted(
    services.items(),
    key=lambda item: item[1],
    reverse=True,
):
    print(f"{service}: {count}")

print("\nGround truth accessed: False")
