
import json
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = (
    ROOT
    / "data/rcaeval_prepared/incident_001_redacted_v3_verified"
)

manifest = json.loads(
    (DATA / "adapter_manifest.json").read_text(encoding="utf-8")
)

injection = (
    manifest["window"]["start_epoch_seconds"]
    + manifest["window"]["before_seconds"]
)

start = injection + 145
end = injection + 180

matched = []
service_counts = Counter()
message_counts = Counter()
total = 0

with (DATA / "normalized_logs.jsonl").open(
    "r", encoding="utf-8"
) as handle:

    for line_number, line in enumerate(handle, start=1):
        if not line.strip():
            continue

        total += 1
        record = json.loads(line)

        timestamp = record.get("source_timestamp_epoch_seconds")

        if not isinstance(timestamp, (int, float)):
            continue

        offset = timestamp - injection

        if start <= timestamp <= end:
            row = {
                "source_line_number": line_number,
                "service": record.get("service"),
                "seconds_from_injection": offset,
                "timestamp_epoch_seconds": timestamp,
                "message": record.get("message"),
            }

            matched.append(row)
            service_counts[str(row["service"])] += 1
            message_counts[str(row["message"])] += 1

print("\n===== LOG FAILURE WINDOW =====")
print("Total logs scanned:", total)
print("Matching logs:", len(matched))

print("\n===== SERVICES =====")
for service, count in service_counts.most_common():
    print(f"{service}: {count}")

print("\n===== MOST COMMON MESSAGES =====")
for message, count in message_counts.most_common(20):
    print(f"{count}x | {message}")

output = ROOT / "artifacts/rcaeval_log_failure_window"
output.mkdir(parents=True, exist_ok=True)

csv_path = output / "failure_window_logs.csv"

with csv_path.open(
    "w", encoding="utf-8-sig", newline=""
) as handle:

    fields = [
        "source_line_number",
        "service",
        "seconds_from_injection",
        "timestamp_epoch_seconds",
        "message",
    ]

    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(matched)

print("\nOutput:", csv_path)
print("Ground truth accessed: False")
