
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.log_intelligence import ingest_file, make_event_id

PREPARED = (
    PROJECT_ROOT
    / "data/rcaeval_prepared/incident_001_redacted_v3_verified"
)

manifest = json.loads(
    (PREPARED / "adapter_manifest.json").read_text(encoding="utf-8")
)

source_name = manifest["pipeline_source_name"]
logs_path = PREPARED / "normalized_logs.jsonl"
catalog_path = PREPARED / "event_catalog.jsonl"

# Step 1: Verify adapter-generated IDs and service names.
expected_ids = []
expected_services = []

with logs_path.open("r", encoding="utf-8") as logs, \
     catalog_path.open("r", encoding="utf-8") as catalog:

    line_number = 0

    while True:
        raw_line = logs.readline()
        catalog_line = catalog.readline()

        if not raw_line and not catalog_line:
            break

        line_number += 1

        if not raw_line or not catalog_line:
            raise RuntimeError(
                f"File length mismatch at line {line_number}"
            )

        raw = raw_line.rstrip("\r\n")
        record = json.loads(raw)
        catalog_record = json.loads(catalog_line)

        calculated_id = make_event_id(
            source_name,
            line_number,
            raw,
        )

        if calculated_id != catalog_record["event_id"]:
            raise RuntimeError(
                f"Adapter ID mismatch at line {line_number}"
            )

        if record.get("service") != catalog_record.get("service"):
            raise RuntimeError(
                f"Catalog service mismatch at line {line_number}"
            )

        expected_ids.append(catalog_record["event_id"])
        expected_services.append(catalog_record["service"])

print("Adapter event-ID verification passed.")
print("Catalog events:", len(expected_ids))

# Step 2: Run the actual existing ingestion parser.
result = ingest_file(
    logs_path,
    source_name=source_name,
)

actual_ids = [event.event_id for event in result.events]
actual_services = [event.service for event in result.events]

print("Parser:", result.parser)
print("Parsed events:", len(actual_ids))
print("Parse failures:", len(result.failures))

# Step 3: Compare event IDs.
if actual_ids != expected_ids:
    raise RuntimeError("Pipeline event IDs do not match the prepared catalog.")

print("Event-ID parity: PASSED")

# Step 4: Compare service names.
if actual_services != expected_services:
    mismatches = [
        (i + 1, expected_services[i], actual_services[i])
        for i in range(min(len(expected_services), len(actual_services)))
        if expected_services[i] != actual_services[i]
    ]

    raise RuntimeError(
        f"Service mapping mismatch. First mismatches: {mismatches[:5]}"
    )

print("Service mapping parity: PASSED")
print("Distinct services:", len(set(actual_services)))
