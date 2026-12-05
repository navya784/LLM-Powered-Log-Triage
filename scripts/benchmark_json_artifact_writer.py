"""Compare the standard-library and optimized JSON artifact writers.

This is a synthetic serializer microbenchmark. It does not run the RCA pipeline,
read benchmark labels, or call an LLM provider.

Example:
    python scripts/benchmark_json_artifact_writer.py --events 50000 --repeats 5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import tempfile
import time
import tracemalloc
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import orjson

from src.pipeline.incident_runner import _write_json


def build_synthetic_payload(event_count: int) -> dict[str, Any]:
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    events = []
    for index in range(event_count):
        timestamp = base + timedelta(milliseconds=index * 10)
        events.append(
            {
                "event_id": f"event-{index:06d}",
                "timestamp_iso": timestamp.isoformat(),
                "severity": "ERROR" if index % 5 == 0 else "INFO",
                "service": f"service-{index % 10}",
                "message": f"Synthetic incident event {index} with diagnostic details",
                "template": f"template-{index % 100}",
                "source_file": "synthetic-incident.log",
                "line_number": index + 1,
            }
        )
    return {"incident_timeline": events}


def write_stdlib(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8")
    # Write bytes explicitly so Windows does not translate LF to CRLF in
    # text mode. The pipeline writer also writes UTF-8 bytes with LF endings.
    with temporary.open("wb") as handle:
        handle.write(serialized)
        handle.write(b"\n")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def measure_writer(
    label: str,
    writer: Callable[[Path, dict[str, Any]], None],
    payload: dict[str, Any],
    repeats: int,
) -> dict[str, Any]:
    durations_ms: list[float] = []
    peak_memory_mb: list[float] = []
    sizes: list[int] = []
    hashes: list[str] = []

    with tempfile.TemporaryDirectory(prefix="json-writer-benchmark-") as temp_dir:
        for repeat in range(repeats):
            output = Path(temp_dir) / f"{label}-{repeat}.json"
            tracemalloc.start()
            started = time.perf_counter()
            writer(output, payload)
            durations_ms.append((time.perf_counter() - started) * 1000.0)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_memory_mb.append(peak / (1024.0 * 1024.0))
            sizes.append(output.stat().st_size)
            hashes.append(_sha256(output))

    if len(set(sizes)) != 1 or len(set(hashes)) != 1:
        raise RuntimeError(f"{label} produced non-deterministic outputs")

    return {
        "writer": label,
        "median_ms": round(statistics.median(durations_ms), 3),
        "samples_ms": [round(value, 3) for value in durations_ms],
        "median_peak_python_heap_mb": round(statistics.median(peak_memory_mb), 3),
        "output_bytes": sizes[0],
        "sha256": hashes[0],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=int, default=50_000)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.events < 1:
        parser.error("--events must be positive")
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    payload = build_synthetic_payload(args.events)
    standard = measure_writer("stdlib-json", write_stdlib, payload, args.repeats)
    optimized = measure_writer(
        "orjson-pipeline-writer",
        lambda path, value: _write_json(path, value, validate_finite=False),
        payload,
        args.repeats,
    )
    if standard["sha256"] != optimized["sha256"]:
        raise RuntimeError(
            "standard and optimized writer outputs differ: "
            f"stdlib_bytes={standard['output_bytes']} "
            f"orjson_bytes={optimized['output_bytes']} "
            f"stdlib_sha256={standard['sha256']} "
            f"orjson_sha256={optimized['sha256']}. "
            "The benchmark writes both outputs in binary mode to avoid OS newline translation."
        )

    report = {
        "benchmark": "synthetic-json-artifact-serialization",
        "synthetic_only": True,
        "llm_calls": 0,
        "ground_truth_read": False,
        "python_version": platform.python_version(),
        "orjson_version": orjson.__version__,
        "events": args.events,
        "repeats": args.repeats,
        "standard": standard,
        "optimized": optimized,
        "speedup": round(standard["median_ms"] / optimized["median_ms"], 3),
        "outputs_byte_identical": True,
        "interpretation": (
            "Serializer-only benchmark; results do not imply equivalent speedups "
            "for full RCA pipeline runs."
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
