"""Validate or intentionally run the ground-truth-blind RCA prediction stage.

Default behavior is preflight-only: no provider calls and no prediction artifacts.
A live model run requires the explicit --allow-live-api flag.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

# Make direct execution via `python scripts/smoke_blind_predictions.py` work.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pydantic import ValidationError

from src.evaluation.blind_predictions import (
    load_prediction_spec,
    run_blind_predictions,
    verify_prediction_bundle,
)
from src.pipeline.incident_runner import IncidentPlan

DEFAULT_SPEC = Path("benchmarks/rcaeval/prediction_spec.json")
DEFAULT_OUTPUT = Path("artifacts/rcaeval-pilot-1/predictions")


def _resolve_case_path(base_dir: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    return (base_dir / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()


def _read_json_object(path: Path, description: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {description} {path}: {type(exc).__name__}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{description} must contain a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_adapter_inputs(log_path: Path, plan: IncidentPlan, case_id: str) -> dict[str, Any] | None:
    """Validate adapter provenance and candidate IDs when RCAEval artifacts are present."""
    adapter_manifest_path = log_path.parent / "adapter_manifest.json"
    if not adapter_manifest_path.is_file():
        return None

    manifest = _read_json_object(adapter_manifest_path, "RCAEval adapter manifest")
    if manifest.get("ground_truth_loaded") is not False:
        raise ValueError(
            f"case {case_id}: adapter manifest must state ground_truth_loaded=false"
        )
    if manifest.get("root_cause_label_exposed_to_pipeline") is not False:
        raise ValueError(
            f"case {case_id}: adapter manifest must state root_cause_label_exposed_to_pipeline=false"
        )

    expected_source = manifest.get("pipeline_source_name")
    if not isinstance(expected_source, str) or not expected_source:
        raise ValueError(f"case {case_id}: adapter manifest has no pipeline_source_name")
    if plan.source_name != expected_source:
        raise ValueError(
            f"case {case_id}: plan.source_name must exactly match adapter pipeline_source_name; "
            f"expected {expected_source!r}, received {plan.source_name!r}. "
            "Event IDs depend on this source name."
        )

    artifact_records = manifest.get("artifacts", {})
    if isinstance(artifact_records, dict):
        for artifact_name in ("normalized_logs.jsonl", "event_catalog.jsonl"):
            entry = artifact_records.get(artifact_name)
            if not isinstance(entry, dict) or not isinstance(entry.get("sha256"), str):
                continue
            artifact_path = log_path.parent / artifact_name
            if artifact_path.is_file() and _sha256(artifact_path) != entry["sha256"]:
                raise ValueError(
                    f"case {case_id}: {artifact_name} does not match its adapter-manifest SHA-256"
                )

    catalog_path = log_path.parent / "event_catalog.jsonl"
    if catalog_path.is_file():
        wanted = set(plan.candidate_event_ids)
        found: set[str] = set()
        try:
            with catalog_path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        raise ValueError(f"blank event-catalog row at line {line_number}")
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"invalid event-catalog JSON at line {line_number}") from exc
                    if isinstance(record, dict) and isinstance(record.get("event_id"), str):
                        if record["event_id"] in wanted:
                            found.add(record["event_id"])
        except OSError as exc:
            raise ValueError(f"cannot read event catalog {catalog_path}: {exc}") from exc
        missing = sorted(wanted - found)
        if missing:
            raise ValueError(
                f"case {case_id}: candidate_event_ids not found in the adjacent event_catalog.jsonl: {missing}"
            )

    return manifest


def validate_prediction_inputs(spec_path: str | Path) -> dict[str, Any]:
    """Validate the label-free spec, case files, plans, and RCAEval provenance."""
    spec, base_dir, spec_sha256 = load_prediction_spec(spec_path)
    cases: list[dict[str, Any]] = []

    for case in spec.cases:
        log_path = _resolve_case_path(base_dir, case.log_path)
        plan_path = _resolve_case_path(base_dir, case.plan_path)
        if not log_path.is_file():
            raise FileNotFoundError(f"case {case.case_id}: log_path does not exist: {log_path}")
        if not plan_path.is_file():
            raise FileNotFoundError(f"case {case.case_id}: plan_path does not exist: {plan_path}")

        plan_payload = _read_json_object(plan_path, f"incident plan for case {case.case_id}")
        try:
            plan = IncidentPlan.model_validate(plan_payload)
        except ValidationError as exc:
            raise ValueError(f"case {case.case_id}: incident plan is not runnable: {exc}") from exc

        adapter_manifest = _verify_adapter_inputs(log_path, plan, case.case_id)
        cases.append(
            {
                "case_id": case.case_id,
                "log_path": log_path,
                "plan_path": plan_path,
                "candidate_count": len(plan.candidate_event_ids),
                "abstention_expected": not bool(plan.candidate_event_ids),
                "source_name": plan.source_name,
                "adapter_manifest": adapter_manifest,
            }
        )

    return {
        "spec": spec,
        "spec_sha256": spec_sha256,
        "case_results": cases,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Preflight the label-free RCA prediction inputs. By default this command "
            "does not call an LLM; add --allow-live-api to intentionally execute predictions."
        )
    )
    parser.add_argument(
        "--spec",
        type=Path,
        default=DEFAULT_SPEC,
        help=f"label-free prediction specification (default: {DEFAULT_SPEC.as_posix()})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"prediction bundle directory (default: {DEFAULT_OUTPUT.as_posix()})",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="explicit model ID for a live run (or set LLM_MODEL in the environment/.env)",
    )
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument(
        "--allow-live-api",
        action="store_true",
        help="execute live LLM predictions for candidate-bearing cases (requires model ID and API key)",
    )
    execution.add_argument(
        "--run-abstentions",
        action="store_true",
        help=(
            "create a frozen deterministic abstention bundle when every case has zero reviewed "
            "candidate event IDs; does not require a model or API key"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Honor a local .env file without overriding explicitly-set environment variables.
    try:
        from dotenv import load_dotenv

        load_dotenv(override=False)
    except ImportError:  # pragma: no cover - python-dotenv is a declared dependency
        pass

    try:
        report = validate_prediction_inputs(args.spec)
    except (FileNotFoundError, NotADirectoryError, ValueError, OSError) as exc:
        print(f"PREFLIGHT FAILED: {exc}", file=sys.stderr)
        return 2

    spec = report["spec"]
    cases = report["case_results"]
    has_candidate_cases = any(case["candidate_count"] > 0 for case in cases)
    print("Blind prediction preflight: PASSED")
    print(f"Experiment: {spec.experiment_id}")
    print(f"Dataset: {spec.dataset_name} | version: {spec.dataset_version} | split: {spec.dataset_split}")
    print(f"Specification SHA-256: {report['spec_sha256']}")
    for case in cases:
        adapter_note = "RCAEval adapter provenance verified" if case["adapter_manifest"] else "no adapter manifest detected"
        outcome_note = "abstention path" if case["abstention_expected"] else "candidate ranking path"
        print(
            f"- {case['case_id']}: candidate_events={case['candidate_count']} | "
            f"source_name={case['source_name']!r} | {adapter_note} | {outcome_note}"
        )

    if not args.allow_live_api and not args.run_abstentions:
        print("\nPRE-FLIGHT ONLY: no model call was made and no prediction bundle was written.")
        if has_candidate_cases:
            print("For an intentional live run with candidate events, use --allow-live-api.")
        else:
            print("All cases have zero candidates. Use --run-abstentions to write a deterministic, no-LLM prediction bundle.")
        return 0

    if args.run_abstentions and has_candidate_cases:
        print(
            "ABSTENTION RUN BLOCKED: --run-abstentions requires every case to have an empty "
            "candidate_event_ids list. Review the plan or use an intentional live run.",
            file=sys.stderr,
        )
        return 2
    if args.allow_live_api and not has_candidate_cases:
        print(
            "LIVE RUN NOT NEEDED: all cases have zero candidates. Use --run-abstentions instead; "
            "no provider call is required.",
            file=sys.stderr,
        )
        return 2

    output = args.out.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        print(
            f"RUN BLOCKED: output directory must be absent or empty: {output}",
            file=sys.stderr,
        )
        return 2

    model = None
    if args.allow_live_api:
        model = (args.model or os.getenv("LLM_MODEL") or "").strip() or None
        if not model:
            print("LIVE RUN BLOCKED: provide --model or set LLM_MODEL.", file=sys.stderr)
            return 2
        if not os.getenv("OPENAI_API_KEY"):
            print("LIVE RUN BLOCKED: set OPENAI_API_KEY in the environment or local .env file.", file=sys.stderr)
            return 2
        print("\nLIVE RUN ENABLED: this will call the configured model provider for candidate-bearing cases.")
    else:
        print("\nDETERMINISTIC ABSTENTION RUN: no candidates were selected; no LLM provider will be called.")
    print("Ground-truth labels are not read by the prediction stage.")

    try:
        run_blind_predictions(
            args.spec,
            output,
            model=model,
            allow_live_api=args.allow_live_api,
        )
        predictions_path = output / "predictions.json"
        frozen, _manifest, _manifest_sha256 = verify_prediction_bundle(predictions_path)
    except Exception as exc:
        print(f"PREDICTION RUN FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    successful = int(frozen.get("n_cases_successful", 0))
    failed = int(frozen.get("n_cases_failed", 0))
    abstained = int(frozen.get("n_cases_abstained", 0))
    print(f"Prediction bundle verified: {predictions_path}")
    print(f"Cases successful: {successful} | failed: {failed} | abstained: {abstained}")
    if failed:
        print("One or more cases failed; preserve the bundle for audit and inspect failures before scoring.", file=sys.stderr)
        return 2
    if args.run_abstentions and abstained != successful:
        print("ABSTENTION RUN FAILED: not every successful case recorded insufficient evidence.", file=sys.stderr)
        return 2
    print("Prediction artifacts are frozen. Do not modify them before scoring.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
