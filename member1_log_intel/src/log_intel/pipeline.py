"""End-to-end Member 1 pipeline: raw logs -> events -> templates -> embeddings -> clusters."""
from __future__ import annotations

import json
import os
import time
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np

from . import manifest as mf
from .clustering import cluster_embeddings, summarize_clusters
from .config import ConfigError, PipelineConfig
from .embeddings import EmbeddingError, make_embedder
from .evaluation import LabelError, attach_labels, evaluate_grouping, label_mode, load_labels
from .heldout import evaluate_split_first
from .redaction import Redactor
from .parsers import ParseConfig, mark_duplicates, parse_file
from .schema import SCHEMA_VERSION
from .splits import split_events
from .templates import build_template_table

EXIT_OK, EXIT_EMPTY, EXIT_REDACTION = 0, 2, 3

# Every file this pipeline can write. Removed at the start of each run so a reused output
# directory can never show artifacts from an earlier run (only these names are ever deleted).
KNOWN_ARTIFACTS = (
    "events.jsonl", "parse_failures.jsonl", "parse_report.json", "templates.json", "clusters.json",
    "cluster_assignments.jsonl", "heldout_assignments.jsonl", "template_embeddings.npy", "embedding_meta.json",
    "evaluation.json", "splits.json", "dataset_card.md", "manifest.json",
)


def _clean_known_artifacts(out: str) -> None:
    for name in KNOWN_ARTIFACTS:
        path = os.path.join(out, name)
        if os.path.isfile(path):
            os.remove(path)



def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(_dumps(r) + "\n")


def write_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, ensure_ascii=False, sort_keys=True, indent=2)
        fh.write("\n")


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _dataset_card(cfg: PipelineConfig, report: Dict[str, Any], inputs: List[Dict[str, Any]]) -> str:
    c = report["counts"]
    lines = [
        f"# Dataset card - {cfg.input.dataset}", "",
        "_Auto-generated numbers; fields marked **TODO** must be filled in by a human._", "",
        "| Field | Value |", "|---|---|",
        "| Source URL / citation | **TODO** |", "| License | **TODO** |",
        f"| Files | {', '.join(i['source_file'] for i in inputs)} |",
        f"| Format | {report['formats']} |",
        f"| Physical lines | {c['total_lines']} |", f"| Parsed events | {c['events']} |",
        f"| Parse failures | {c['parse_failures']} ({report['failure_rate']:.2%}) |",
        f"| Distinct templates | {c['templates']} |",
        f"| Timestamp statuses | {report['timestamp_status_counts']} |",
        f"| Naive timestamp policy | {cfg.parsing.naive_timestamp_policy} (tz={cfg.parsing.default_timezone}) |",
        "| Ground-truth labels | " + (f"{cfg.labels.path} (column {cfg.labels.label_column})" if cfg.labels.path else "none") + " |",
        "| Label meaning (anomaly vs root cause vs template id) | **TODO** |",
        "| Incident count / root-cause labels | **TODO** (0 unless the dataset really provides them) |",
        "| Splits | " + (f"{cfg.splits.mode}/{cfg.splits.key}, ratios {cfg.splits.ratios}, seed {cfg.seed}" if cfg.splits.enabled else "not generated") + " |",
        "", "## Known limitations", "- **TODO** (representativeness, label quality, synthetic vs real, time range).", "",
    ]
    return "\n".join(lines)


def run_pipeline(cfg: PipelineConfig, repo_dir: Optional[str] = None) -> Dict[str, Any]:
    cfg.validate()
    for p in cfg.input.paths:
        if not os.path.isfile(p):
            raise ConfigError(f"input file not found: {p}")
    base_names = [os.path.basename(p) for p in cfg.input.paths]
    if len(set(base_names)) != len(base_names):
        raise ConfigError("input files must have unique base names (they are used in event IDs)")
    out = cfg.output_dir
    os.makedirs(out, exist_ok=True)
    _clean_known_artifacts(out)
    timings: Dict[str, float] = {}
    t_start = time.perf_counter()

    redactor = (Redactor(cfg.redaction.redact_ips, cfg.redaction.extra_patterns, cfg.redaction.allow_keys)
                if cfg.redaction.enabled else None)
    pcfg = ParseConfig(dataset=cfg.input.dataset, fmt=cfg.input.format,
                       naive_policy=cfg.parsing.naive_timestamp_policy,
                       default_tz=cfg.parsing.default_timezone, year_hint=cfg.parsing.year_hint,
                       multiline=cfg.parsing.multiline, min_year=cfg.parsing.min_year,
                       max_year=cfg.parsing.max_year, max_line_length=cfg.parsing.max_line_length,
                       redactor=redactor)
    warnings: List[str] = []
    events, failures = [], []
    file_stats: Dict[str, Any] = {}
    inputs: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for path, name in zip(cfg.input.paths, base_names):
        inputs.append({"path": path, "source_file": name, "sha256": mf.sha256_file(path),
                       "bytes": os.path.getsize(path)})
        try:
            res = parse_file(path, name, pcfg, cfg.input.encoding)
        except Exception as exc:        # e.g. format undetected / empty input
            code = getattr(exc, "code", "parse_error")
            warnings.append(f"{name}: {code}: {exc}")
            file_stats[name] = {"error": code}
            continue
        events.extend(res.events)
        failures.extend(res.failures)
        file_stats[name] = res.stats

    timings["parse"] = time.perf_counter() - t0
    ids = [e.event_id for e in events]
    if len(ids) != len(set(ids)):
        raise RuntimeError("event_id collision detected")      # would break the contract

    events, n_dups = mark_duplicates(events, cfg.dedupe.policy)
    total_lines = sum(s.get("total_lines", 0) for s in file_stats.values())
    failure_rate = len(failures) / max(1, len(failures) + len(events) + (n_dups if cfg.dedupe.policy == "drop" else 0))
    if failure_rate > cfg.parsing.max_failure_rate:
        warnings.append(f"parse failure rate {failure_rate:.1%} exceeds max_failure_rate "
                        f"{cfg.parsing.max_failure_rate:.1%}")
    ts_counts = Counter(e.timestamp_status for e in events)
    lvl_counts = Counter(e.level for e in events)
    if ts_counts.get("assumed_tz"):
        warnings.append(f"{ts_counts['assumed_tz']} events had naive timestamps; "
                        f"assumed tz={cfg.parsing.default_timezone}")
    if any(k for k in ts_counts if k not in ("ok", "assumed_tz")):
        warnings.append("some events have no valid timestamp (see timestamp_status counts)")

    red_counts: Dict[str, int] = {}
    for st in file_stats.values():
        for k, v in st.items():
            if isinstance(k, str) and k.startswith("redaction:"):
                red_counts[k.split(":", 1)[1]] = red_counts.get(k.split(":", 1)[1], 0) + v
    if red_counts:
        warnings.append(f"redacted {sum(red_counts.values())} sensitive value(s) before persistence: {dict(sorted(red_counts.items()))}")
    if not cfg.redaction.enabled:
        warnings.append("redaction is DISABLED: message/raw/extra are persisted exactly as read")

    artifacts: List[str] = []

    def save_jsonl(name: str, rows):
        write_jsonl(os.path.join(out, name), rows); artifacts.append(name)

    def save_json(name: str, obj):
        write_json(os.path.join(out, name), obj); artifacts.append(name)

    save_jsonl("events.jsonl", [e.to_record() for e in events])
    save_jsonl("parse_failures.jsonl", [f.to_record() for f in failures])
    fail_codes = Counter(f.code for f in failures)
    formats = sorted({s.get("format") for s in file_stats.values() if s.get("format")})
    report = {
        "schema_version": SCHEMA_VERSION, "formats": formats, "per_file": file_stats,
        "counts": {"total_lines": total_lines, "events": len(events), "parse_failures": len(failures),
                   "duplicates": n_dups, "templates": 0},
        "failure_rate": failure_rate, "failure_codes": dict(sorted(fail_codes.items())),
        "timestamp_status_counts": dict(sorted(ts_counts.items())),
        "level_counts": dict(sorted(lvl_counts.items())),
        "duplicate_policy": cfg.dedupe.policy,
        "redaction": {"enabled": cfg.redaction.enabled, "redact_ips": cfg.redaction.redact_ips,
                      "counts": dict(sorted(red_counts.items()))},
    }

    emb_info: Dict[str, Any] = {}
    if not events:
        warnings.append("no events were produced; downstream stages skipped")
        for name in ("templates.json", "clusters.json"):
            save_json(name, [])
        save_jsonl("cluster_assignments.jsonl", [])
    else:
        table = build_template_table(events)
        report["counts"]["templates"] = len(table)
        texts = [r["template"] for r in table]
        t0 = time.perf_counter()
        requested = cfg.embedding.type
        used, fallback_used = requested, False
        try:
            emb = make_embedder(requested, cfg.embedding.params, cfg.seed)
            X = emb.fit_encode(texts)
        except EmbeddingError as exc:
            if not cfg.embedding.fallback:
                raise
            warnings.append(f"embedding '{requested}' failed ({exc}); fell back to '{cfg.embedding.fallback}'")
            used, fallback_used = cfg.embedding.fallback, True
            emb = make_embedder(used, cfg.embedding.fallback_params, cfg.seed)
            X = emb.fit_encode(texts)
        timings["embedding"] = time.perf_counter() - t0
        np.save(os.path.join(out, "template_embeddings.npy"), X, allow_pickle=False)
        artifacts.append("template_embeddings.npy")
        emb_info = {"requested": requested, "used": used, "fallback_used": fallback_used,
                    "fit_scope": "full_corpus_in_sample", "valid_for_test_reporting": False,
                    "config": emb.config(), "dimension": int(X.shape[1]), "n_templates": len(table),
                    "row_order_template_ids": [r["template_id"] for r in table]}
        save_json("embedding_meta.json", emb_info)

        t0 = time.perf_counter()
        labels = cluster_embeddings(X, cfg.clustering)
        timings["clustering"] = time.perf_counter() - t0
        for r, lab in zip(table, labels):
            r["cluster_id"] = int(lab)
            r["cluster_fit_scope"] = "full_corpus_in_sample"
        clusters = summarize_clusters(table, labels, X)
        save_json("templates.json", table)
        save_json("clusters.json", {"fit_scope": "full_corpus_in_sample", "valid_for_test_reporting": False,
                                    "config": cfg.clustering.to_dict(), "n_clusters":
                                    sum(1 for c in clusters if not c["is_noise"]),
                                    "n_noise_templates": next((c["n_templates"] for c in clusters if c["is_noise"]), 0),
                                    "n_singleton_clusters": sum(1 for c in clusters if c["is_singleton"]),
                                    "clusters": clusters})
        tmpl_cluster = {r["template_id"]: r["cluster_id"] for r in table}
        event_cluster = {e.event_id: tmpl_cluster[e.template_id] for e in events}
        sp = None
        if cfg.splits.enabled:
            sp = split_events(events, cfg.splits.mode, cfg.splits.key, cfg.splits.ratios, cfg.seed,
                              cfg.splits.window_seconds, cfg.splits.line_block)
            save_json("splits.json", sp)
            if sp["counts"].get("unassigned"):
                warnings.append(f"{sp['counts']['unassigned']} events could not be split (no timestamp)")

        save_jsonl("cluster_assignments.jsonl",
                   [{"event_id": e.event_id, "template_id": e.template_id,
                     "cluster_id": event_cluster[e.event_id], "fit_scope": "full_corpus_in_sample",
                     "split": (sp["assignments"][e.event_id] if sp else None)} for e in events])

        if cfg.labels.path:
            t0 = time.perf_counter()
            lab_map = load_labels(cfg.labels.path, cfg.labels.label_column, cfg.labels.line_column,
                                  cfg.labels.event_id_column, cfg.labels.file_column)
            mode = label_mode(cfg.labels.event_id_column, cfg.labels.file_column)
            ev_labels = attach_labels(events, lab_map, mode)
            if sp is not None:
                ev_report, ho_rows = evaluate_split_first(
                    events, ev_labels, sp, cfg.embedding.type, cfg.embedding.params, cfg.embedding.fallback,
                    cfg.embedding.fallback_params, cfg.clustering, cfg.seed, cfg.evaluation.tune_thresholds)
                ev_report["exploratory_full_corpus_in_sample"] = evaluate_grouping(events, event_cluster, ev_labels)
                ev_report["artifact_guide"] = {
                    "valid_for_test_reporting": ["evaluation.json (test block)", "heldout_assignments.jsonl"],
                    "NOT_valid_for_test_reporting": ["clusters.json", "templates.json", "cluster_assignments.jsonl",
                                                     "template_embeddings.npy (fit on the full corpus)"]}
                warnings.extend(ev_report.get("warnings", []))
                if ev_report["status"] != "ok":
                    warnings.append(f"held-out evaluation status is '{ev_report['status']}' - "
                                    "test metrics are missing or incomplete")
                save_jsonl("heldout_assignments.jsonl", ho_rows)
            else:
                ev_report = evaluate_grouping(events, event_cluster, ev_labels)
                warnings.append("labelled evaluation is IN-SAMPLE (no split configured); "
                                "enable splits for held-out validation/test metrics")
            ev_report["label_join"] = mode
            ev_report["labels_file"] = os.path.basename(cfg.labels.path)
            save_json("evaluation.json", ev_report)
            report["evaluation_status"] = ev_report.get("status")
            report["evaluation_protocol"] = ev_report["protocol"]
            timings["evaluation"] = time.perf_counter() - t0

    save_json("parse_report.json", report)
    card_path = "dataset_card.md"
    with open(os.path.join(out, card_path), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(_dataset_card(cfg, report, inputs))
    artifacts.append(card_path)

    # Fail-closed leak scan: redaction must be idempotent, so anything the redactor would still change
    # in a persisted text artifact is a leak. Offending artifacts are deleted, never published.
    redaction_check: Dict[str, Any] = {"performed": False}
    if redactor is not None:
        residual: Dict[str, int] = {}
        for name in list(artifacts):
            if name.endswith((".json", ".jsonl", ".md")):
                # log-derived artifacts get the strict scan; metadata (counters/ids) skips the numeric rule
                n_bad = redactor.scan_file(os.path.join(out, name),
                                           numeric=name in ("events.jsonl", "parse_failures.jsonl"))
                if n_bad:
                    residual[name] = n_bad
        redaction_check = {"performed": True, "passed": not residual, "residual_values_by_artifact": residual}
        for name in residual:
            os.remove(os.path.join(out, name))
            artifacts.remove(name)
        if residual:
            warnings.append(f"REDACTION CHECK FAILED: residual sensitive values found in {sorted(residual)}; "
                            "those artifacts were deleted. Fix the redaction rules and rerun.")

    # Status is computed ONCE, from the final warning state, immediately before serialisation.
    if redaction_check.get("passed") is False:
        status, exit_code = "failed_redaction_check", EXIT_REDACTION
    elif not events:
        status, exit_code = "empty_input", EXIT_EMPTY
    else:
        status, exit_code = ("ok_with_warnings" if warnings else "ok"), EXIT_OK
    timings["total"] = time.perf_counter() - t_start

    cfg_dict = cfg.to_dict()
    run_id = mf.sha256_bytes(_dumps({"config": {k: v for k, v in cfg_dict.items() if k != "output_dir"},
                                     "inputs": [i["sha256"] for i in inputs],
                                     "labels": mf.sha256_file(cfg.labels.path) if cfg.labels.path else None}
                                    ).encode())[:12]
    manifest = {
        "manifest_version": mf.MANIFEST_VERSION, "schema_version": SCHEMA_VERSION, "run_id": run_id,
        "created_at_utc": mf.utc_now(), "status": status, "warnings": warnings,
        "commit_sha": mf.git_sha(repo_dir or os.getcwd()), "config": cfg_dict,
        "inputs": inputs, "versions": mf.software_versions(), "counts": report["counts"],
        "embedding": emb_info, "redaction_check": redaction_check,
        "artifacts": mf.hash_artifacts(out, artifacts),
        "timings_seconds": {k: round(v, 4) for k, v in timings.items()},
        "peak_memory": "not measured",
        "nondeterministic_fields": ["created_at_utc", "versions.platform", "timings_seconds"],
    }
    write_json(os.path.join(out, "manifest.json"), manifest)
    manifest["exit_code"] = exit_code
    return manifest
