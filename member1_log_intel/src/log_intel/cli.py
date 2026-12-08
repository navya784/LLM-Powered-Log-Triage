"""Command line: run | make-sample | validate | verify | report."""
from __future__ import annotations

import argparse
import json
import sys

from .config import ConfigError, config_from_dict, load_config
from .pipeline import EXIT_OK, read_jsonl, run_pipeline
from .embeddings import EmbeddingError
from .evaluation import LabelError
from .schema import LogEvent, SchemaError


def _cmd_run(a: argparse.Namespace) -> int:
    try:
        if a.config:
            cfg = load_config(a.config, {
                "input.paths": a.input or None, "input.format": a.format, "input.dataset": a.dataset,
                "output_dir": a.out, "seed": a.seed, "labels.path": a.labels,
                "labels.label_column": a.label_column, "labels.line_column": a.line_column,
                "labels.file_column": a.file_column,
                "parsing.naive_timestamp_policy": a.naive_policy, "parsing.default_timezone": a.tz})
        else:
            if not a.input:
                raise ConfigError("provide --config or --input")
            data = {"input": {"paths": a.input, "format": a.format or "auto", "dataset": a.dataset or "dataset"},
                    "output_dir": a.out or "runs/latest", "seed": a.seed if a.seed is not None else 42}
            if a.labels:
                data["labels"] = {"path": a.labels, "label_column": a.label_column or "EventId",
                                  "line_column": a.line_column or "LineId", "file_column": a.file_column}
            if a.naive_policy or a.tz:
                data["parsing"] = {k: v for k, v in (("naive_timestamp_policy", a.naive_policy),
                                                     ("default_timezone", a.tz)) if v}
            cfg = config_from_dict(data)
        man = run_pipeline(cfg)
    except (ConfigError, LabelError, EmbeddingError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    c = man["counts"]
    print(f"status={man['status']} run_id={man['run_id']} events={c['events']} "
          f"failures={c['parse_failures']} templates={c['templates']} -> {cfg.output_dir}")
    for w in man["warnings"]:
        print(f"warning: {w}", file=sys.stderr)
    return man["exit_code"]


def _cmd_sample(a: argparse.Namespace) -> int:
    from .synthetic import generate
    paths = generate(a.out, n_normal=a.n, seed=a.seed)
    print(json.dumps(paths, indent=2))
    return EXIT_OK


def _cmd_validate(a: argparse.Namespace) -> int:
    """Validate events.jsonl. Never raises on bad input: reports line numbers, exit 1 if anything is wrong."""
    bad, ids = 0, set()
    try:
        with open(a.events, encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    bad += 1
                    print(f"line {n}: invalid JSON: {exc}", file=sys.stderr)
                    continue
                try:
                    ev = LogEvent.from_record(rec)
                    if ev.event_id in ids:
                        raise SchemaError(f"duplicate event_id {ev.event_id}")
                    ids.add(ev.event_id)
                except SchemaError as exc:
                    bad += 1
                    print(f"line {n}: {exc}", file=sys.stderr)
    except (OSError, UnicodeDecodeError) as exc:
        print(f"error: cannot read {a.events}: {exc}", file=sys.stderr)
        return 1
    print(f"validated {len(ids)} events, {bad} invalid")
    return 0 if bad == 0 else 1


def _cmd_verify(a: argparse.Namespace) -> int:
    from .manifest import verify_manifest
    res = verify_manifest(a.manifest)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="log-intel", description="Member 1: Log Intelligence & Data")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the full pipeline")
    r.add_argument("--config"); r.add_argument("--input", nargs="+"); r.add_argument("--format")
    r.add_argument("--dataset"); r.add_argument("--out"); r.add_argument("--seed", type=int)
    r.add_argument("--labels"); r.add_argument("--label-column", dest="label_column")
    r.add_argument("--line-column", dest="line_column")
    r.add_argument("--file-column", dest="file_column", help="labels CSV column with the source file name")
    r.add_argument("--naive-policy", dest="naive_policy", choices=["assume_tz", "unknown", "reject"])
    r.add_argument("--tz"); r.set_defaults(fn=_cmd_run)
    s = sub.add_parser("make-sample", help="generate the synthetic microservice fixture")
    s.add_argument("--out", default="data/synthetic"); s.add_argument("-n", type=int, default=400)
    s.add_argument("--seed", type=int, default=7); s.set_defaults(fn=_cmd_sample)
    v = sub.add_parser("validate", help="validate events.jsonl against the LogEvent contract")
    v.add_argument("events"); v.set_defaults(fn=_cmd_validate)
    m = sub.add_parser("verify", help="verify manifest artifact hashes")
    m.add_argument("manifest"); m.set_defaults(fn=_cmd_verify)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
