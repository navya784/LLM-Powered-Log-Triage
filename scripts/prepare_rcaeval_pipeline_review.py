from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.datasets.rcaeval_pipeline import prepare_rcaeval_pipeline_review


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Re-ingest prepared RCAEval logs with Member 1 and build a blinded review bundle."
    )
    parser.add_argument(
        "--prepared-dir",
        type=Path,
        default=Path("data/rcaeval_prepared/incident_001"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/rcaeval_pipeline_review/incident_001"),
    )
    parser.add_argument("--max-examples-per-service", type=int, default=12)
    parser.add_argument("--max-templates-per-service", type=int, default=10)
    args = parser.parse_args()
    result = prepare_rcaeval_pipeline_review(
        args.prepared_dir,
        args.out,
        max_examples_per_service=args.max_examples_per_service,
        max_templates_per_service=args.max_templates_per_service,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
