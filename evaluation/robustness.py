"""Structured robustness evaluation suite for log ingestion, clustering, and RCA harness.

All scenarios use deterministic synthetic inputs and explicitly compare actual
behavior against documented expected behavior. Passing a scenario means the
observed accounting/failure behavior matched expectations—not that real-world
production robustness is proven.
"""
from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evaluation.metrics import rca_evaluation_metrics
from evaluation.schemas import IncidentCase, IncidentPrediction, ModelConfigSnapshot
from experiments.rca_experiment_runner import (
    ExperimentConfig,
    run_rca_experiment,
    verify_experiment_dir,
)
from src.log_intelligence import (
    UNASSIGNED_CLUSTER_ID,
    ClusteringConfig,
    IngestConfig,
    PipelineConfig,
    cluster_events,
    ingest_lines,
    run_pipeline,
)

ROBUSTNESS_SCHEMA_VERSION = "1.0.0"
ScenarioStatus = Literal["passed", "failed", "error", "skipped"]


class RobustnessScenarioResult(BaseModel):
    """Machine-readable outcome for a single robustness scenario."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_id: str
    name: str
    category: Literal["input_quality", "duplicate_and_ordering", "failure_handling"]
    description: str
    input_characteristics: str
    expected_behavior: str
    actual_behavior: str
    status: ScenarioStatus
    n_input_records: int = Field(ge=0)
    n_processed_records: int = Field(ge=0)
    n_parse_failures: int | None = Field(default=None, ge=0)
    latency_ms: float = Field(ge=0.0)
    error_details: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class RobustnessReport(BaseModel):
    """Aggregated report across all executed robustness scenarios."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = ROBUSTNESS_SCHEMA_VERSION
    created_at_utc: str
    is_synthetic: bool = True
    n_scenarios: int = Field(ge=0)
    n_passed: int = Field(ge=0)
    n_failed: int = Field(ge=0)
    n_error: int = Field(ge=0)
    n_skipped: int = Field(ge=0)
    scenarios: list[RobustnessScenarioResult]


@dataclass(frozen=True)
class _ScenarioDef:
    scenario_id: str
    name: str
    category: Literal["input_quality", "duplicate_and_ordering", "failure_handling"]
    description: str
    input_characteristics: str
    expected_behavior: str
    runner: Callable[[], tuple[bool, str, int, int, int | None, dict[str, Any]]]


def _eval_ingest(lines: list[str], parser: str = "auto") -> tuple[int, int, int, bool]:
    res = ingest_lines(lines, source_name="robustness_synthetic", config=IngestConfig(parser=parser))
    return len(res.events), len(res.failures), res.blank_lines, res.accounting_ok()


def _build_scenarios() -> list[_ScenarioDef]:
    def sc_empty() -> tuple[bool, str, int, int, int | None, dict[str, Any]]:
        ev, fail, blank, ok = _eval_ingest([])
        passed = ok and ev == 0 and fail == 0 and blank == 0
        return passed, f"events={ev}, failures={fail}, accounting_ok={ok}", 0, ev, fail, {}

    def sc_whitespace() -> tuple[bool, str, int, int, int | None, dict[str, Any]]:
        lines = ["", "   ", "\t  "]
        ev, fail, blank, ok = _eval_ingest(lines)
        passed = ok and ev == 0 and fail == 0 and blank == 3
        return passed, f"events={ev}, blank={blank}, accounting_ok={ok}", len(lines), ev, fail, {}

    def sc_single_line() -> tuple[bool, str, int, int, int | None, dict[str, Any]]:
        lines = ["2026-10-11 10:00:00 [ERROR] database: Single line failure"]
        ev, fail, _, ok = _eval_ingest(lines)
        passed = ok and ev == 1 and fail == 0
        return passed, f"events={ev}, failures={fail}, accounting_ok={ok}", 1, ev, fail, {}

    def sc_long_line() -> tuple[bool, str, int, int, int | None, dict[str, Any]]:
        long_msg = "x" * 10_000
        lines = [f"2026-10-11 10:00:00 [ERROR] api: Long payload {long_msg}"]
        ev, fail, _, ok = _eval_ingest(lines)
        passed = ok and ev == 1 and fail == 0
        return passed, f"events={ev}, line_len={len(lines[0])}, accounting_ok={ok}", 1, ev, fail, {}

    def sc_malformed_json() -> tuple[bool, str, int, int, int | None, dict[str, Any]]:
        lines = [
            '{"timestamp":"2026-10-11T10:00:00Z","level":"ERROR","service":"api","message":"ok"}',
            '{"timestamp":"2026-10-11T10:00:01Z", broken json',
            '{"timestamp":"2026-10-11T10:00:02Z","level":"INFO","service":"db","message":"ok2"}',
        ]
        ev, fail, _, ok = _eval_ingest(lines, parser="jsonl")
        passed = ok and ev == 2 and fail == 1
        return passed, f"events={ev}, failures={fail}, accounting_ok={ok}", len(lines), ev, fail, {}

    def sc_partial_json() -> tuple[bool, str, int, int, int | None, dict[str, Any]]:
        lines = [
            '{"timestamp":"2026-10-11T10:00:00Z","message":"only ts and msg"}',
            '{"service":"cache"}',
        ]
        res = ingest_lines(lines, source_name="partial_json", config=IngestConfig(parser="jsonl"))
        passed = res.accounting_ok() and (len(res.events) + len(res.failures) == len(lines))
        return (
            passed,
            f"events={len(res.events)}, failures={len(res.failures)}, accounting_ok={res.accounting_ok()}",
            len(lines),
            len(res.events),
            len(res.failures),
            {},
        )

    def sc_missing_and_invalid_timestamps() -> tuple[bool, str, int, int, int | None, dict[str, Any]]:
        lines = [
            "2026-10-11 10:00:00 [ERROR] api: valid ts",
            "not-a-timestamp [ERROR] api: invalid ts",
            "2026/10/11 10:00:02Z [WARN] db: slash ts",
        ]
        res = ingest_lines(lines, source_name="ts_var", config=IngestConfig(parser="project"))
        passed = res.accounting_ok() and len(res.events) >= 1 and len(res.failures) >= 1
        return (
            passed,
            f"events={len(res.events)}, failures={len(res.failures)}",
            len(lines),
            len(res.events),
            len(res.failures),
            {},
        )

    def sc_missing_and_unknown_fields() -> tuple[bool, str, int, int, int | None, dict[str, Any]]:
        lines = [
            '{"timestamp":"2026-10-11T10:00:00Z","level":"TRACE_CUSTOM","message":"missing service and component"}',
            '{"timestamp":"2026-10-11T10:00:01Z","service":"mystery_svc","message":"missing severity"}',
        ]
        res = ingest_lines(lines, source_name="missing_fields", config=IngestConfig(parser="jsonl"))
        passed = res.accounting_ok() and len(res.events) == 2
        return (
            passed,
            f"events={len(res.events)}, severities={[e.severity for e in res.events]}",
            len(lines),
            len(res.events),
            len(res.failures),
            {},
        )

    def sc_unicode_and_special_chars() -> tuple[bool, str, int, int, int | None, dict[str, Any]]:
        lines = [
            "2026-10-11 10:00:00 [ERROR] auth: 用户认证失败 — token=***\\n\\t\"quoted\"",
            "2026-10-11 10:00:01 [WARN] api: Café latency spike 🚀",
        ]
        ev, fail, _, ok = _eval_ingest(lines)
        passed = ok and ev == 2 and fail == 0
        return passed, f"events={ev}, failures={fail}", len(lines), ev, fail, {}

    def sc_multiline_stacktrace() -> tuple[bool, str, int, int, int | None, dict[str, Any]]:
        lines = [
            "2026-10-11 10:00:00 [ERROR] payment: Unhandled exception",
            "Traceback (most recent call last):",
            "  at payment.charge(Card.java:42)",
            "Caused by: java.net.SocketTimeoutException",
            "2026-10-11 10:00:01 [INFO] payment: Recovered",
        ]
        res = ingest_lines(lines, source_name="stack", config=IngestConfig(parser="project"))
        passed = res.accounting_ok() and len(res.events) == 2 and res.continuation_lines == 3
        return (
            passed,
            f"events={len(res.events)}, continuations={res.continuation_lines}",
            len(lines),
            len(res.events),
            len(res.failures),
            {},
        )

    def sc_duplicates_and_ordering() -> tuple[bool, str, int, int, int | None, dict[str, Any]]:
        lines = [
            "2026-10-11 10:00:05 [ERROR] api: Request timeout",
            "2026-10-11 10:00:01 [ERROR] db: Connection pool exhausted",
            "2026-10-11 10:00:01 [ERROR] db: Connection pool exhausted",
            "2026-10-11 10:00:01 [WARN] cache: Eviction started",
        ]
        res1 = ingest_lines(lines, source_name="dup_order", config=IngestConfig(parser="project"))
        res2 = ingest_lines(lines, source_name="dup_order", config=IngestConfig(parser="project"))
        ids1 = [e.event_id for e in res1.events]
        ids2 = [e.event_id for e in res2.events]
        passed = (
            res1.accounting_ok()
            and len(res1.events) == 4
            and ids1 == ids2
            and len(set(ids1)) == 4
        )
        return (
            passed,
            f"events={len(res1.events)}, stable_unique_ids={ids1 == ids2 and len(set(ids1)) == 4}",
            len(lines),
            len(res1.events),
            len(res1.failures),
            {},
        )

    def sc_embedding_failure_graceful() -> tuple[bool, str, int, int, int | None, dict[str, Any]]:
        # Numeric/IP-only messages strip to empty vocabulary -> EmbeddingError -> UNASSIGNED_CLUSTER_ID
        lines = ["2026-10-11 10:00:00 [ERROR] api: 12345 67890"]
        res = ingest_lines(lines, source_name="emb_fail", config=IngestConfig(parser="project"))
        cids, doc, _, _ = cluster_events(res.events, PipelineConfig())
        passed = (
            cids == [UNASSIGNED_CLUSTER_ID]
            and str(doc.get("skipped", "")).startswith("embedding_failed")
            and doc["n_unassigned_events"] == 1
        )
        return (
            passed,
            f"cluster_ids={cids}, skipped={doc.get('skipped')}",
            len(lines),
            len(res.events),
            len(res.failures),
            {},
        )

    def sc_invalid_clustering_config() -> tuple[bool, str, int, int, int | None, dict[str, Any]]:
        try:
            ClusteringConfig(algorithm="kmeans", n_clusters=None)
            return False, "Expected ValidationError was not raised", 0, 0, None, {}
        except ValidationError as exc:
            return True, f"Rejected invalid kmeans config: {exc.error_count()} error(s)", 0, 0, None, {}

    def sc_rca_failed_prediction_denominator() -> tuple[bool, str, int, int, int | None, dict[str, Any]]:
        cases = [
            IncidentCase(
                case_id="rc1",
                split="smoke",
                root_cause_service="db",
                candidate_services=["db", "api"],
                log_lines=["2026-10-11 10:00:00 [ERROR] db: fail"],
            ),
            IncidentCase(
                case_id="rc2",
                split="smoke",
                root_cause_service="api",
                candidate_services=["db", "api"],
                log_lines=["2026-10-11 10:00:00 [ERROR] api: fail"],
            ),
        ]
        preds = [
            IncidentPrediction(case_id="rc1", status="ok", ranked_services=["db"], latency_ms=1.0),
            IncidentPrediction(case_id="rc2", status="error", ranked_services=[], latency_ms=1.0, error_message="boom"),
        ]
        m = rca_evaluation_metrics(preds, cases, ks=(1,))
        passed = m["n_incidents"] == 2 and m["n_failed"] == 1 and m["top_1_accuracy"] == 0.5
        return passed, f"n_failed={m['n_failed']}, top_1={m['top_1_accuracy']}", 2, 1, 1, {}

    def sc_runner_collision_and_tamper_detection() -> tuple[bool, str, int, int, int | None, dict[str, Any]]:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log_file = tmp_path / "sample.log"
            log_file.write_text("2026-10-11 10:00:00 [ERROR] db: fail\n", encoding="utf-8")
            out_pipe = tmp_path / "pipe"
            run_pipeline(log_file, out_pipe, PipelineConfig())

            # Test experiment directory collision & tamper detection
            fixture_path = tmp_path / "fix.json"
            fixture_path.write_text(
                json.dumps({
                    "schema_version": "1.0.0",
                    "dataset_name": "tmp",
                    "dataset_version": "1",
                    "source": "tmp",
                    "license": "tmp",
                    "is_synthetic": True,
                    "cases": [{
                        "case_id": "c1",
                        "split": "smoke",
                        "root_cause_service": "db",
                        "candidate_services": ["db", "api"],
                        "log_lines": ["2026-10-11 10:00:00 [ERROR] db: fail"],
                    }],
                }),
                encoding="utf-8",
            )
            cfg = ExperimentConfig(
                experiment_name="rob_coll",
                run_kind="baseline",
                target_name="first_error_timestamp",
                dataset_path=str(fixture_path),
            )
            exp_dir, _ = run_rca_experiment(cfg, out_root=tmp_path, experiment_id="exp_rob")
            collision_blocked = False
            try:
                run_rca_experiment(cfg, out_root=tmp_path, experiment_id="exp_rob")
            except FileExistsError:
                collision_blocked = True

            (exp_dir / "summary.json").write_text('{"tampered":true}\n', encoding="utf-8")
            tamper_detected = verify_experiment_dir(exp_dir)["ok"] is False
            passed = collision_blocked and tamper_detected
            return (
                passed,
                f"collision_blocked={collision_blocked}, tamper_detected={tamper_detected}",
                1,
                1,
                0,
                {},
            )

    return [
        _ScenarioDef(
            "rob_01_empty",
            "Empty log input",
            "input_quality",
            "Empty list of log lines.",
            "0 lines",
            "0 events, 0 failures, accounting_ok=True",
            sc_empty,
        ),
        _ScenarioDef(
            "rob_02_whitespace",
            "Whitespace-only input",
            "input_quality",
            "Lines containing spaces and tabs only.",
            "3 blank/whitespace lines",
            "0 events, 3 blank_lines, accounting_ok=True",
            sc_whitespace,
        ),
        _ScenarioDef(
            "rob_03_single_line",
            "Single-line log input",
            "input_quality",
            "Minimal 1-line valid project log.",
            "1 line",
            "1 event, 0 failures, accounting_ok=True",
            sc_single_line,
        ),
        _ScenarioDef(
            "rob_04_long_line",
            "Very long log message",
            "input_quality",
            "Single log line with >10,000 characters.",
            "1 line (~10,050 chars)",
            "1 event parsed without truncation error, accounting_ok=True",
            sc_long_line,
        ),
        _ScenarioDef(
            "rob_05_malformed_json",
            "Malformed JSONL mixed with valid lines",
            "input_quality",
            "2 valid JSONL lines and 1 broken JSON line.",
            "3 JSONL lines (1 malformed)",
            "2 valid events preserved, 1 parse failure recorded, accounting_ok=True",
            sc_malformed_json,
        ),
        _ScenarioDef(
            "rob_06_partial_json",
            "Partially valid JSONL records",
            "input_quality",
            "JSON objects missing service or message/timestamp.",
            "2 partial JSONL lines",
            "Accounted cleanly in events + failures without crashing",
            sc_partial_json,
        ),
        _ScenarioDef(
            "rob_07_timestamps",
            "Missing, invalid, and unusual timestamps",
            "input_quality",
            "Mix of ISO, invalid string, and slash-delimited timestamps.",
            "3 lines with timestamp anomalies",
            "Invalid timestamp recorded as failure; valid lines preserved",
            sc_missing_and_invalid_timestamps,
        ),
        _ScenarioDef(
            "rob_08_missing_fields",
            "Missing service/component and unknown severity",
            "input_quality",
            "JSONL events with unknown severity and missing service.",
            "2 JSONL lines",
            "Events parsed with null/preserved fields, accounting_ok=True",
            sc_missing_and_unknown_fields,
        ),
        _ScenarioDef(
            "rob_09_unicode",
            "Unicode, emoji, and escaped characters",
            "input_quality",
            "Non-ASCII CJK, accented characters, emoji, escaped quotes.",
            "2 lines",
            "2 events parsed cleanly, accounting_ok=True",
            sc_unicode_and_special_chars,
        ),
        _ScenarioDef(
            "rob_10_multiline_stacktrace",
            "Multiline Java/Python stack trace",
            "input_quality",
            "ERROR line followed by 3 continuation lines and 1 INFO line.",
            "5 lines (3 continuations)",
            "2 events, 3 continuation_lines, accounting_ok=True",
            sc_multiline_stacktrace,
        ),
        _ScenarioDef(
            "rob_11_duplicates_ordering",
            "Duplicates, equal timestamps, and out-of-order events",
            "duplicate_and_ordering",
            "Out-of-order and exact duplicate lines ingested twice.",
            "4 lines (2 identical, 3 sharing timestamp)",
            "All 4 events preserved with deterministic unique event IDs",
            sc_duplicates_and_ordering,
        ),
        _ScenarioDef(
            "rob_12_embedding_failure",
            "Embedding failure graceful degradation",
            "failure_handling",
            "Numeric-only message yielding empty TF-IDF vocabulary.",
            "1 line with numeric message",
            "EmbeddingError caught; event marked UNASSIGNED_CLUSTER_ID and skipped recorded",
            sc_embedding_failure_graceful,
        ),
        _ScenarioDef(
            "rob_13_invalid_cluster_cfg",
            "Invalid clustering configuration rejection",
            "failure_handling",
            "ClusteringConfig(algorithm='kmeans', n_clusters=None).",
            "Invalid Pydantic config",
            "Raises ValidationError explicitly",
            sc_invalid_clustering_config,
        ),
        _ScenarioDef(
            "rob_14_rca_failure_denom",
            "Failed RCA prediction denominator accounting",
            "failure_handling",
            "1 ok + 1 error prediction across 2 incidents.",
            "2 IncidentCases",
            "n_failed=1, top_1_accuracy=0.5 (failed case not dropped)",
            sc_rca_failed_prediction_denominator,
        ),
        _ScenarioDef(
            "rob_15_collision_tamper",
            "Directory collision and artifact tamper detection",
            "failure_handling",
            "Re-using experiment_id and modifying summary.json.",
            "1 experiment bundle",
            "FileExistsError on collision; verify_experiment_dir returns ok=False on tamper",
            sc_runner_collision_and_tamper_detection,
        ),
    ]


def run_robustness_suite() -> RobustnessReport:
    """Execute all robustness scenarios independently and return a RobustnessReport."""
    results: list[RobustnessScenarioResult] = []
    for sc in _build_scenarios():
        t0 = time.perf_counter()
        try:
            passed, actual_msg, n_in, n_proc, n_fail, extra = sc.runner()
            status: ScenarioStatus = "passed" if passed else "failed"
            err = None if passed else f"Actual behavior did not match expected: {actual_msg}"
        except Exception as exc:
            actual_msg = f"Unhandled exception: {type(exc).__name__}: {exc}"
            status = "error"
            n_in, n_proc, n_fail, extra = 0, 0, None, {}
            err = actual_msg
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        results.append(
            RobustnessScenarioResult(
                scenario_id=sc.scenario_id,
                name=sc.name,
                category=sc.category,
                description=sc.description,
                input_characteristics=sc.input_characteristics,
                expected_behavior=sc.expected_behavior,
                actual_behavior=actual_msg,
                status=status,
                n_input_records=n_in,
                n_processed_records=n_proc,
                n_parse_failures=n_fail,
                latency_ms=elapsed_ms,
                error_details=err,
                extra=extra,
            )
        )

    return RobustnessReport(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        n_scenarios=len(results),
        n_passed=sum(1 for r in results if r.status == "passed"),
        n_failed=sum(1 for r in results if r.status == "failed"),
        n_error=sum(1 for r in results if r.status == "error"),
        n_skipped=sum(1 for r in results if r.status == "skipped"),
        scenarios=results,
    )
