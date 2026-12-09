"""Leak-free train/validation/test splits.

group mode        events sharing a group key (block_id / trace_id / time window /
                  line block) always land in the same split; assignment is a
                  seeded hash of the key -> deterministic, order independent.
chronological     sorted by timestamp; first X% train, next val, rest test.
                  Events without timestamps are reported as 'unassigned'.
Note: time-window groups do not remove adjacency across window boundaries.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Any, Dict, List, Sequence, Tuple

from .schema import LogEvent
from .timeutil import iso_to_datetime

SPLIT_NAMES = ("train", "validation", "test")
GROUP_KEYS = ("block_id", "trace_id", "time_window", "line_block")


def _check_ratios(ratios: Sequence[float]) -> Tuple[float, float, float]:
    if (not isinstance(ratios, (list, tuple)) or len(ratios) != 3
            or any(isinstance(r, bool) or not isinstance(r, (int, float)) for r in ratios)):
        raise ValueError("ratios must be exactly three numbers")
    if any(not math.isfinite(r) or r < 0 for r in ratios):
        raise ValueError("ratios must be finite and non-negative")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("ratios must sum to 1")
    return tuple(float(r) for r in ratios)  # type: ignore[return-value]


def check_positive_int(name: str, v) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
        raise ValueError(f"{name} must be a positive integer, got {v!r}")
    return v


def _bucket(seed: int, key: str) -> float:
    h = hashlib.sha256(f"{seed}|{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def _pick(u: float, ratios: Tuple[float, float, float]) -> str:
    if u < ratios[0]:
        return "train"
    return "validation" if u < ratios[0] + ratios[1] else "test"


def group_key(ev: LogEvent, key: str, window_seconds: int = 300, line_block: int = 1000) -> str:
    if key == "block_id" and ev.extra.get("block_id"):
        return f"blk:{ev.extra['block_id']}"
    if key == "trace_id" and ev.trace_id:
        return f"trace:{ev.trace_id}"
    if ev.timestamp_iso and key in ("block_id", "trace_id", "time_window"):
        ts = int(iso_to_datetime(ev.timestamp_iso).timestamp())
        return f"win:{ts // window_seconds}"
    return f"{ev.source_file}:blk{(ev.line_number - 1) // line_block}"


def split_events(events: Sequence[LogEvent], mode: str = "group", key: str = "time_window",
                 ratios: Sequence[float] = (0.7, 0.15, 0.15), seed: int = 42,
                 window_seconds: int = 300, line_block: int = 1000) -> Dict[str, Any]:
    r = _check_ratios(ratios)
    check_positive_int("window_seconds", window_seconds)
    check_positive_int("line_block", line_block)
    if mode not in ("group", "chronological"):
        raise ValueError("mode must be group|chronological")
    if key not in GROUP_KEYS:
        raise ValueError(f"key must be one of {GROUP_KEYS}")
    assign: Dict[str, str] = {}
    if mode == "group":
        for ev in events:
            assign[ev.event_id] = _pick(_bucket(seed, group_key(ev, key, window_seconds, line_block)), r)
    else:
        timed = sorted((e for e in events if e.timestamp_iso),
                       key=lambda e: (iso_to_datetime(e.timestamp_iso), e.source_file, e.line_number))
        n = len(timed)
        c1, c2 = round(n * r[0]), round(n * (r[0] + r[1]))
        for i, ev in enumerate(timed):
            assign[ev.event_id] = "train" if i < c1 else ("validation" if i < c2 else "test")
        for ev in events:
            assign.setdefault(ev.event_id, "unassigned")
    counts = Counter(assign.values())
    return {"mode": mode, "key": key if mode == "group" else None, "ratios": list(r), "seed": seed,
            "window_seconds": window_seconds, "counts": dict(sorted(counts.items())),
            "assignments": assign}


def verify_no_group_leakage(events: Sequence[LogEvent], split: Dict[str, Any], key: str,
                            window_seconds: int = 300, line_block: int = 1000) -> List[str]:
    """Return group keys that appear in more than one split (empty list = no leakage)."""
    seen: Dict[str, set] = {}
    for ev in events:
        seen.setdefault(group_key(ev, key, window_seconds, line_block), set()).add(split["assignments"][ev.event_id])
    return sorted(g for g, s in seen.items() if len(s) > 1)
