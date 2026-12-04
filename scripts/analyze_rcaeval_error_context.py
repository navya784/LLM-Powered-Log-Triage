
import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT
    / "artifacts/rcaeval_log_failure_window/failure_window_logs.csv"
)

OUTPUT = ROOT / "artifacts/rcaeval_error_context"

rows = []

with INPUT.open("r", encoding="utf-8-sig", newline="") as handle:
    for row in csv.DictReader(handle):
        row["epoch"] = int(float(row["timestamp_epoch_seconds"]))
        row["offset"] = float(row["seconds_from_injection"])
        rows.append(row)

errors = [
    row for row in rows
    if row["service"] == "frontend"
    and row["message"].strip().lower() == "request error"
]

if not errors:
    raise RuntimeError("No frontend request errors found.")

# Group frontend errors by exact second.
error_counts = Counter(row["epoch"] for row in errors)

print("\n===== FRONTEND ERROR TIMELINE =====")
for epoch, count in sorted(error_counts.items()):
    offset = next(
        row["offset"] for row in errors
        if row["epoch"] == epoch
    )
    print(f"+{offset:.0f}s | {count} frontend request errors")

# Examine all services within +/- 1 second of an error.
nearby = {}

for row in rows:
    distances = [
        abs(row["epoch"] - error_epoch)
        for error_epoch in error_counts
    ]

    distance = min(distances)

    if distance <= 1:
        source_line = row["source_line_number"]
        existing = nearby.get(source_line)

        if existing is None or distance < existing["nearest_error_gap_seconds"]:
            nearby[source_line] = {
                **row,
                "nearest_error_gap_seconds": distance,
            }

context_rows = list(nearby.values())

OUTPUT.mkdir(parents=True, exist_ok=True)

# Save detailed nearby records.
fields = [
    "source_line_number",
    "service",
    "seconds_from_injection",
    "timestamp_epoch_seconds",
    "nearest_error_gap_seconds",
    "message",
]

with (OUTPUT / "frontend_error_nearby_logs.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()

    for row in sorted(
        context_rows,
        key=lambda r: (r["epoch"], r["service"], r["source_line_number"]),
    ):
        writer.writerow({
        field: row.get(field)
        for field in fields
    })
# Summarize service activity near errors.
service_counts = Counter(
    row["service"] for row in context_rows
)

print("\n===== SERVICES NEAR FRONTEND ERRORS (+/- 1 SECOND) =====")

for service, count in service_counts.most_common():
    print(f"{service}: {count}")

print("\nNearby records:", len(context_rows))
print("Distinct error timestamps:", len(error_counts))
print("Frontend errors:", len(errors))
print("Output:", OUTPUT / "frontend_error_nearby_logs.csv")
print("Ground truth accessed: False")
