from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.datasets.rcaeval_adapter import prepare_rcaeval_case


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Normalize one RCAEval telemetry case for LLM-Powered-Log-Triage."
    )
    parser.add_argument(
        "--case-dir",
        type=Path,
        default=Path("data/rcaeval_pilot/incident_001"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/rcaeval_prepared/incident_001"),
    )
    parser.add_argument("--incident-id", default="incident_001")
    parser.add_argument("--before-seconds", type=int, default=600)
    parser.add_argument("--after-seconds", type=int, default=600)
    args = parser.parse_args()

    result = prepare_rcaeval_case(
        args.case_dir,
        args.out,
        incident_id=args.incident_id,
        before_seconds=args.before_seconds,
        after_seconds=args.after_seconds,
    )
    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
