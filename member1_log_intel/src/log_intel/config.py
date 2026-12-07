"""Validated YAML configuration."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Dict, List, Optional

import yaml

from .clustering import ClusterConfig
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


@dataclass
class LabelsConfig:
    path: Optional[str] = None
    label_column: str = "EventId"
    line_column: Optional[str] = "LineId"
    event_id_column: Optional[str] = None


@dataclass
class SplitConfig:
    enabled: bool = False
    mode: str = "group"
    key: str = "time_window"
    ratios: List[float] = field(default_factory=lambda: [0.7, 0.15, 0.15])
    window_seconds: int = 300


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
        if not (0 <= self.parsing.max_failure_rate <= 1):
            raise ConfigError("parsing.max_failure_rate must be in [0,1]")
        if self.parsing.min_year >= self.parsing.max_year:
            raise ConfigError("parsing.min_year must be < max_year")
        try:
            self.clustering.validate()
        except ValueError as exc:
            raise ConfigError(str(exc))
        if self.splits.enabled and abs(sum(self.splits.ratios) - 1) > 1e-6:
            raise ConfigError("splits.ratios must sum to 1")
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
