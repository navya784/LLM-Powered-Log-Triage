"""Evaluation of semantic grouping against ground-truth labels.

IMPORTANT: this measures *grouping agreement with the supplied labels* only.
It says nothing about root-cause identification.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from typing import Any, Dict, Optional, Sequence

from .schema import LogEvent


def load_labels(path: str, label_column: str, line_column: Optional[str] = "LineId",
                event_id_column: Optional[str] = None, encoding: str = "utf-8") -> Dict[Any, str]:
    """CSV -> {line_number|event_id: label}. Rows with empty labels are skipped."""
    out: Dict[Any, str] = {}
    with open(path, newline="", encoding=encoding) as fh:
        rd = csv.DictReader(fh)
        cols = rd.fieldnames or []
        key_col = event_id_column or line_column
        for c in (key_col, label_column):
            if c not in cols:
                raise ValueError(f"column {c!r} not in labels file (has {cols})")
        for row in rd:
            lab = (row[label_column] or "").strip()
            if not lab:
                continue
            key = row[key_col].strip()
            out[key if event_id_column else int(key)] = lab
    return out


def attach_labels(events: Sequence[LogEvent], labels: Dict[Any, str], by_event_id: bool = False) -> Dict[str, str]:
    """Return {event_id: label} for events that have a label."""
    res = {}
    for ev in events:
        lab = labels.get(ev.event_id if by_event_id else ev.line_number)
        if lab is not None:
            res[ev.event_id] = lab
    return res


def purity(pred: Sequence, true: Sequence) -> float:
    by_cluster = defaultdict(Counter)
    for p, t in zip(pred, true):
        by_cluster[p][t] += 1
    return sum(c.most_common(1)[0][1] for c in by_cluster.values()) / len(pred)


def grouping_metrics(pred: Sequence, true: Sequence) -> Dict[str, Optional[float]]:
    from sklearn import metrics as m
    n = len(pred)
    if n < 2 or len(set(true)) < 1:
        return {"adjusted_rand": None, "nmi": None, "homogeneity": None,
                "completeness": None, "v_measure": None, "purity": None}
    h, c, v = m.homogeneity_completeness_v_measure(true, pred)
    return {"adjusted_rand": float(m.adjusted_rand_score(true, pred)),
            "nmi": float(m.normalized_mutual_info_score(true, pred)),
            "homogeneity": float(h), "completeness": float(c), "v_measure": float(v),
            "purity": float(purity(pred, true))}


def evaluate_grouping(events: Sequence[LogEvent], event_cluster: Dict[str, int],
                      event_labels: Dict[str, str]) -> Dict[str, Any]:
    """Event-level metrics for (a) semantic clusters and (b) a template-identity baseline.

    Noise events (cluster -1) are kept and treated as ONE 'noise' group (stated policy).
    """
    ids = [e.event_id for e in events if e.event_id in event_labels]
    report: Dict[str, Any] = {
        "n_events_total": len(events),
        "n_events_labeled": len(ids),
        "label_coverage": (len(ids) / len(events)) if events else None,
        "noise_policy": "noise events are scored as a single group labelled -1",
        "note": "Measures agreement with supplied labels only; not evidence of root-cause ability.",
    }
    if not ids:
        report["status"] = "no_labeled_events"
        return report
    tmpl = {e.event_id: e.template_id for e in events}
    true = [event_labels[i] for i in ids]
    report["status"] = "ok"
    report["n_true_classes"] = len(set(true))
    report["semantic_clusters"] = {"n_predicted_groups": len({event_cluster[i] for i in ids}),
                                   **grouping_metrics([event_cluster[i] for i in ids], true)}
    report["template_identity_baseline"] = {"n_predicted_groups": len({tmpl[i] for i in ids}),
                                            **grouping_metrics([tmpl[i] for i in ids], true)}
    return report
