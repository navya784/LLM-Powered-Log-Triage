"""Validated YAML configuration."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Dict, List, Optional

import yaml

from .clustering import ClusterConfig
from .redaction import Redactor, RedactionError
from .splits import GROUP_KEYS, _check_ratios, check_positive_int
from .timeutil import NAIVE_POLICIES, resolve_tz


class ConfigError(ValueError):
    pass


@dataclass
class InputConfig:
    paths: List[str] = field(default_factory=list)
    format: str = "auto"
    dataset: str = "dataset"
    encoding: str = "utf-8"


@dataclass
class ParsingConfig:
    naive_timestamp_policy: str = "assume_tz"
    default_timezone: str = "UTC"
    year_hint: Optional[int] = None
    multiline: bool = True
    min_year: int = 1970
    max_year: int = 2100
    max_line_length: int = 100_000
    max_failure_rate: float = 0.2          # above this -> status ok_with_warnings


@dataclass
class DedupeConfig:
    policy: str = "keep_flagged"           # keep_flagged | drop | off


@dataclass
class EmbeddingConfig:
    type: str = "tfidf_svd"
    params: Dict[str, Any] = field(default_factory=dict)
    fallback: Optional[str] = "tfidf_svd"  # used if primary raises EmbeddingError; null = fail hard
    fallback_params: Dict[str, Any] = field(default_factory=dict)   # params for the fallback embedder


@dataclass
class LabelsConfig:
    path: Optional[str] = None
    label_column: str = "EventId"
    line_column: Optional[str] = "LineId"
    event_id_column: Optional[str] = None  # globally unique join (safest, required-or-file_column for >1 input file)
    file_column: Optional[str] = None      # CSV column holding the source file base name -> join on (file, line)


@dataclass
class SplitConfig:
    enabled: bool = False
    mode: str = "group"
    key: str = "time_window"
    ratios: List[float] = field(default_factory=lambda: [0.7, 0.15, 0.15])
    window_seconds: int = 300
    line_block: int = 1000


@dataclass
class EvaluationConfig:
    # Optional: choose clustering.distance_threshold on the VALIDATION split (agglomerative only),
    # then report TEST metrics once. Empty list => use clustering.distance_threshold as given.
    tune_thresholds: List[float] = field(default_factory=list)


@dataclass
class RedactionConfig:
    enabled: bool = True
    redact_ips: bool = False
    extra_patterns: List[Dict[str, str]] = field(default_factory=list)   # [{name: ..., regex: ...}]
    allow_keys: List[str] = field(default_factory=list)   # credential-looking keys that are NOT secret (e.g. token_count)


@dataclass
class PipelineConfig:
    output_dir: str = "runs/latest"
    seed: int = 42
    input: InputConfig = field(default_factory=InputConfig)
    parsing: ParsingConfig = field(default_factory=ParsingConfig)
    dedupe: DedupeConfig = field(default_factory=DedupeConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    clustering: ClusterConfig = field(default_factory=ClusterConfig)
    labels: LabelsConfig = field(default_factory=LabelsConfig)
    splits: SplitConfig = field(default_factory=SplitConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    redaction: RedactionConfig = field(default_factory=RedactionConfig)

    def validate(self) -> "PipelineConfig":
        if not self.input.paths:
            raise ConfigError("input.paths must list at least one file")
        if self.parsing.naive_timestamp_policy not in NAIVE_POLICIES:
            raise ConfigError(f"parsing.naive_timestamp_policy must be one of {NAIVE_POLICIES}")
        try:
            resolve_tz(self.parsing.default_timezone)
        except ValueError as exc:
            raise ConfigError(str(exc))
        if self.dedupe.policy not in ("keep_flagged", "drop", "off"):
            raise ConfigError("dedupe.policy must be keep_flagged|drop|off")
        mfr = self.parsing.max_failure_rate
        if isinstance(mfr, bool) or not isinstance(mfr, (int, float)) or not (0 <= mfr <= 1):
            raise ConfigError("parsing.max_failure_rate must be a number in [0,1]")
        if self.parsing.min_year >= self.parsing.max_year:
            raise ConfigError("parsing.min_year must be < max_year")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ConfigError("seed must be an integer")
        c = self.clustering
        for name in ("distance_threshold", "eps"):
            v = getattr(c, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ConfigError(f"clustering.{name} must be a finite number")
        try:
            c.validate()
        except ValueError as exc:
            raise ConfigError(str(exc))
        sp = self.splits
        if sp.mode not in ("group", "chronological"):
            raise ConfigError("splits.mode must be group|chronological")
        if sp.key not in GROUP_KEYS:
            raise ConfigError(f"splits.key must be one of {GROUP_KEYS}")
        try:
            _check_ratios(sp.ratios)
            check_positive_int("splits.window_seconds", sp.window_seconds)
            check_positive_int("splits.line_block", sp.line_block)
        except ValueError as exc:
            raise ConfigError(str(exc))
        tt = self.evaluation.tune_thresholds
        if tt:
            if not sp.enabled:
                raise ConfigError("evaluation.tune_thresholds requires splits.enabled: true")
            if c.method != "agglomerative" or c.n_clusters:
                raise ConfigError("threshold tuning is only supported for agglomerative clustering by threshold")
            if not all(not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in tt):
                raise ConfigError("evaluation.tune_thresholds must be positive finite numbers")
        lb = self.labels
        if lb.path and not lb.event_id_column and len(self.input.paths) > 1 and not lb.file_column:
            raise ConfigError("labels keyed by line number are ambiguous with multiple input files: "
                              "set labels.event_id_column or labels.file_column")
        try:
            if self.redaction.enabled:
                Redactor(self.redaction.redact_ips, self.redaction.extra_patterns, self.redaction.allow_keys)
        except RedactionError as exc:
            raise ConfigError(str(exc))
        return self

    def to_dict(self) -> Dict[str, Any]:
        def conv(o):
            if is_dataclass(o):
                return {f.name: conv(getattr(o, f.name)) for f in fields(o)}
            if isinstance(o, list):
                return [conv(x) for x in o]
            if isinstance(o, dict):
                return {k: conv(v) for k, v in o.items()}
            return o
        return conv(self)


def _build(cls, data: Dict[str, Any], path: str = ""):
    if not isinstance(data, dict):
        raise ConfigError(f"{path or 'config'} must be a mapping")
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ConfigError(f"unknown key(s) in {path or 'config'}: {sorted(unknown)}")
    kwargs = {}
    for k, v in data.items():
        default = getattr(cls(), k)
        if is_dataclass(default) and isinstance(v, dict):
            kwargs[k] = _build(type(default), v, f"{path}.{k}" if path else k)
        else:
            kwargs[k] = v
    return cls(**kwargs)


def config_from_dict(data: Dict[str, Any]) -> PipelineConfig:
    return _build(PipelineConfig, copy.deepcopy(data)).validate()


def load_config(path: str, overrides: Optional[Dict[str, Any]] = None) -> PipelineConfig:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    for dotted, val in (overrides or {}).items():
        if val is None:
            continue
        node = data
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = val
    return config_from_dict(data)
