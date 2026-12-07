"""Deterministic template extraction by masking variable tokens.

This is intentionally simple (no learned parser): variable-looking tokens are
replaced by typed placeholders, so identical masked text => identical template.
Limitation: it cannot generalise over free-text variables (e.g. hostnames
without digits). Template IDs are SHA-1 of the template text -> stable.
"""
from __future__ import annotations

import re
from collections import OrderedDict
from typing import Dict, Iterable, List

from .schema import make_template_id

MAX_TEMPLATE_INPUT = 4096

_MASKS = [
    ("<UUID>", re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")),
    ("<BLK>", re.compile(r"\bblk_-?\d+\b")),
    ("<NODE>", re.compile(r"\bR\d{2}-M\d-N[\w]+(?:-[A-Z]:[A-Z]\d+-[A-Z]\d+)?(?::[A-Z]\d+-[A-Z]\d+)?\b")),
    ("<IP>", re.compile(r"/?\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b")),
    ("<PATH>", re.compile(r"(?<![\w<>:])/(?:[\w.\-@%+=:]+/?)+")),
    ("<HEX>", re.compile(r"\b0x[0-9a-fA-F]+\b")),
    ("<ID>", re.compile(r"\b(?=[A-Za-z]*\d)(?=[A-Za-z\d]*[A-Za-z])[A-Za-z\d]{10,}\b")),
    ("<DUR>", re.compile(r"(?<![\w<])\d+(?:\.\d+)?\s?(?:ms|us|ns|sec|secs|seconds|s|min|h)\b")),
    ("<NUM>", re.compile(r"(?<![\w<])[-+]?\d+(?:\.\d+)?(?![\w>])")),
]
_WS = re.compile(r"\s+")


def extract_template(message: str) -> str:
    text = message[:MAX_TEMPLATE_INPUT]
    for tag, pat in _MASKS:
        text = pat.sub(tag, text)
    text = _WS.sub(" ", text).strip()
    return text if text else "<EMPTY>"


def template_id_for(message: str) -> str:
    return make_template_id(extract_template(message))


def build_template_table(events: Iterable) -> List[Dict]:
    """One row per distinct template, sorted by template_id (deterministic)."""
    table: "OrderedDict[str, Dict]" = OrderedDict()
    for ev in events:
        row = table.get(ev.template_id)
        if row is None:
            table[ev.template_id] = {
                "template_id": ev.template_id,
                "template": ev.template,
                "count": 1,
                "example_event_id": ev.event_id,
            }
        else:
            row["count"] += 1
    return sorted(table.values(), key=lambda r: r["template_id"])
