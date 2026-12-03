from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from src.datasets.rcaeval_candidate_review import build_rcaeval_candidate_review


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a ground-truth-blind RCAEval candidate review bundle.")
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--pipeline-review-dir", type=Path, required=True)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace-spans-per-service", type=int, default=10)
    args = parser.parse_args(argv)
    try:
        result = build_rcaeval_candidate_review(
            args.prepared_dir,
            args.pipeline_review_dir,
            args.analysis_dir,
            args.out,
            trace_spans_per_service=args.trace_spans_per_service,
        )
    except Exception as exc:
        print(f"candidate review failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
