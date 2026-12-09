"""Evaluation of semantic grouping against ground-truth labels.

IMPORTANT: this measures *grouping agreement with the supplied labels* only.
It says nothing about root-cause identification.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from typing import Any, Dict, Optional, Sequence

from .schema import LogEvent


class LabelError(ValueError):
    pass


def load_labels(path: str, label_column: str, line_column: Optional[str] = "LineId",
                event_id_column: Optional[str] = None, file_column: Optional[str] = None,
                encoding: str = "utf-8") -> Dict[Any, str]:
    """CSV -> labels keyed by:
         event_id            if event_id_column is given (globally unique, safest)
         (source_file, line) if file_column is given
         line (int)          otherwise (only valid for single-file runs)
    Rows with empty labels are skipped. Conflicting duplicate keys raise LabelError."""
    out: Dict[Any, str] = {}
    with open(path, newline="", encoding=encoding) as fh:
        rd = csv.DictReader(fh)
        cols = rd.fieldnames or []
        needed = [label_column] + ([event_id_column] if event_id_column else
                                   ([line_column] + ([file_column] if file_column else [])))
        for c in needed:
            if c not in cols:
                raise LabelError(f"column {c!r} not in labels file (has {cols})")
        for row in rd:
            lab = (row[label_column] or "").strip()
            if not lab:
                continue
            if event_id_column:
                key: Any = row[event_id_column].strip()
            else:
                try:
                    ln = int(row[line_column].strip())
                except (ValueError, AttributeError):
                    raise LabelError(f"non-integer line number in labels file: {row[line_column]!r}")
                key = (row[file_column].strip(), ln) if file_column else ln
            if key in out and out[key] != lab:
                raise LabelError(f"conflicting labels for key {key!r}: {out[key]!r} vs {lab!r}")
            out[key] = lab
    return out


def label_mode(event_id_column: Optional[str], file_column: Optional[str]) -> str:
    return "event_id" if event_id_column else ("file_line" if file_column else "line")


def attach_labels(events: Sequence[LogEvent], labels: Dict[Any, str], mode: str = "line") -> Dict[str, str]:
    """Return {event_id: label}. mode: event_id | file_line | line.
    'line' joins on line number alone and therefore refuses inputs with more than one source file."""
    if mode not in ("event_id", "file_line", "line"):
        raise LabelError(f"unknown label mode {mode!r}")
    if mode == "line":
        files = {e.source_file for e in events}
        if len(files) > 1:
            raise LabelError("labels keyed by line number alone are ambiguous with multiple input files "
                             f"({sorted(files)}); add a source-file column (labels.file_column) or use event IDs")
    res = {}
    for ev in events:
        key = ev.event_id if mode == "event_id" else ((ev.source_file, ev.line_number)
                                                        if mode == "file_line" else ev.line_number)
        lab = labels.get(key)
        if lab is not None:
            res[ev.event_id] = lab
    return res


def purity(pred: Sequence, true: Sequence) -> float:
    by_cluster = defaultdict(Counter)
    for p, t in zip(pred, true):
        by_cluster[p][t] += 1
    return sum(c.most_common(1)[0][1] for c in by_cluster.values()) / len(pred)


def pair_errors(pred: Sequence, true: Sequence) -> Dict[str, Optional[float]]:
    """Pairwise false merges / false splits (counts over event pairs)."""
    from sklearn.metrics.cluster import contingency_matrix
    import numpy as np
    C = contingency_matrix(true, pred).astype(np.int64)
    comb2 = lambda x: x * (x - 1) // 2
    both = int(comb2(C).sum())
    same_pred = int(comb2(C.sum(axis=0)).sum())
    same_true = int(comb2(C.sum(axis=1)).sum())
    fm, fs = same_pred - both, same_true - both
    return {"false_merge_pairs": fm, "false_split_pairs": fs,
            "false_merge_rate": (fm / same_pred) if same_pred else None,
            "false_split_rate": (fs / same_true) if same_true else None}


def grouping_metrics(pred: Sequence, true: Sequence) -> Dict[str, Optional[float]]:
    from sklearn import metrics as m
    n = len(pred)
    if n < 2:
        return {"adjusted_rand": None, "nmi": None, "homogeneity": None, "completeness": None,
                "v_measure": None, "purity": None, "false_merge_pairs": None, "false_split_pairs": None,
                "false_merge_rate": None, "false_split_rate": None}
    pred, true = [str(x) for x in pred], [str(x) for x in true]
    h, c, v = m.homogeneity_completeness_v_measure(true, pred)
    return {"adjusted_rand": float(m.adjusted_rand_score(true, pred)),
            "nmi": float(m.normalized_mutual_info_score(true, pred)),
            "homogeneity": float(h), "completeness": float(c), "v_measure": float(v),
            "purity": float(purity(pred, true)), **pair_errors(pred, true)}


def evaluate_grouping(events: Sequence[LogEvent], event_cluster: Dict[str, int],
                      event_labels: Dict[str, str]) -> Dict[str, Any]:
    """Event-level metrics for (a) semantic clusters and (b) a template-identity baseline.

    Noise events (cluster -1) are kept and treated as ONE 'noise' group (stated policy).
    """
    ids = [e.event_id for e in events if e.event_id in event_labels]
    report: Dict[str, Any] = {
        "protocol": "full_corpus_in_sample",
        "warning": "In-sample: clustering was fitted on the same events that are scored. NOT a held-out result.",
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
