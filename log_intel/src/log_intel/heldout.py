"""Split-first (held-out) evaluation of semantic grouping.

Protocol
--------
1. Only TRAIN-split templates are used to fit the embedder vocabulary and to cluster.
2. Templates seen in train keep their train cluster. UNSEEN templates (validation/test) are assigned
   INDUCTIVELY with a rule that matches the clustering algorithm's own semantics:
     agglomerative  distance to a cluster = its linkage criterion (average: mean cosine distance to the
                    cluster's members; complete: max; single: min); assign to the nearest cluster if that
                    distance <= distance_threshold (always, when n_clusters is fixed)
     dbscan         nearest train CORE sample; assign to its cluster if cosine distance <= eps
                    (a point within eps of a core sample is a border point of that cluster)
     kmeans         nearest train centroid (always)
   Otherwise the template is 'novel' and scored as its own group (the model could not place it).
3. Optional tuning: pick clustering.distance_threshold by VALIDATION adjusted Rand index.
4. TEST metrics are computed once, with the selected configuration. Labels are never used for fitting.

The top-level `status` is derived from the TEST split result (never "ok" without usable test metrics):
  ok | tuning_skipped | no_train_events | empty_test_split | too_few_test_labels

Caveat: splits are by event groups, so a *template* can appear in several splits ("seen template");
`seen_template_event_fraction` shows how much of each split is already-seen text.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .clustering import ClusterConfig, fit_clusters
from .embeddings import EmbeddingError, make_embedder
from .evaluation import grouping_metrics
from .schema import LogEvent


class InductiveClusterer:
    """Fit clusters on train embeddings; assign unseen embeddings with an algorithm-compatible rule."""

    def __init__(self, X_train: np.ndarray, cfg: ClusterConfig):
        self.cfg = cfg
        self.X = X_train
        self.labels, self.core_idx = fit_clusters(X_train, cfg)
        self.cluster_ids = sorted(int(l) for l in set(self.labels.tolist()) if l != -1)
        if cfg.method == "kmeans" and self.cluster_ids:
            self.centroids = np.vstack([X_train[self.labels == i].mean(axis=0) for i in self.cluster_ids])

    @property
    def threshold(self) -> Optional[float]:
        c = self.cfg
        if c.method == "agglomerative" and not c.n_clusters:
            return c.distance_threshold
        if c.method == "dbscan":
            return c.eps
        return None

    def _cluster_distance(self, d_to_train: np.ndarray, cid: int) -> float:
        d = d_to_train[self.labels == cid]
        link = self.cfg.linkage
        return float(d.max() if link == "complete" else d.min() if link == "single" else d.mean())

    def assign(self, x: np.ndarray, tid: str) -> Any:
        c = self.cfg
        if c.method == "kmeans":
            if not self.cluster_ids:
                return f"novel:{tid}"
            dists = np.linalg.norm(self.centroids - x, axis=1)
            return self.cluster_ids[int(np.argmin(dists))]
        d_train = 1.0 - self.X @ x                      # cosine distance to every train template (unit vectors)
        if c.method == "dbscan":
            if self.core_idx is None or len(self.core_idx) == 0:
                return f"novel:{tid}"
            j = int(self.core_idx[int(np.argmin(d_train[self.core_idx]))])
            return int(self.labels[j]) if d_train[j] <= c.eps else f"novel:{tid}"
        if not self.cluster_ids:
            return f"novel:{tid}"
        dists = [(self._cluster_distance(d_train, cid), cid) for cid in self.cluster_ids]
        dist, cid = min(dists)
        thr = self.threshold
        return cid if (thr is None or dist <= thr) else f"novel:{tid}"


def _fit_embedder(train_rows, embedding_type, params, fallback, fallback_params, seed, warnings):
    texts = [r["template"] for r in train_rows]
    used, fb = embedding_type, False
    try:
        emb = make_embedder(embedding_type, params, seed)
        emb.fit(texts)
    except EmbeddingError as exc:
        if not fallback:
            raise
        warnings.append(f"held-out evaluation: embedding '{embedding_type}' failed ({exc}); fell back to '{fallback}'")
        used, fb = fallback, True
        emb = make_embedder(fallback, fallback_params, seed)
        emb.fit(texts)
    return emb, used, fb


def _group_map(train_rows, others, emb, X_train, cfg):
    """template_id -> (group, kind). kind: train_fit | inductive | novel."""
    model = InductiveClusterer(X_train, cfg)
    tmap: Dict[str, Tuple[Any, str]] = {r["template_id"]: (int(l), "train_fit")
                                        for r, l in zip(train_rows, model.labels)}
    for rows in others.values():
        new = [r for r in rows if r["template_id"] not in tmap]
        if new:
            Xn = emb.transform([r["template"] for r in new])
            for r, x in zip(new, Xn):
                g = model.assign(x, r["template_id"])
                tmap[r["template_id"]] = (g, "novel" if str(g).startswith("novel:") else "inductive")
    return tmap, model


def evaluate_split_first(events: Sequence[LogEvent], event_labels: Dict[str, str], split: Dict[str, Any],
                         embedding_type: str, embedding_params: Dict, fallback: Optional[str],
                         fallback_params: Dict, cluster_cfg: ClusterConfig, seed: int,
                         tune_thresholds: Sequence[float] = ()) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Returns (report, assignments). `assignments` is the per-event held-out prediction table
    (valid for test reporting; contrast with the full-corpus cluster_assignments.jsonl)."""
    warnings: List[str] = []
    assign = split["assignments"]
    by_split: Dict[str, List[LogEvent]] = {"train": [], "validation": [], "test": []}
    for e in events:
        sp = assign.get(e.event_id)
        if sp in by_split:
            by_split[sp].append(e)

    def rows_for(evs: Sequence[LogEvent]) -> List[Dict]:
        seen: Dict[str, Dict] = {}
        for e in evs:
            seen.setdefault(e.template_id, {"template_id": e.template_id, "template": e.template})
        return [seen[k] for k in sorted(seen)]

    report: Dict[str, Any] = {
        "protocol": "split_first_heldout", "fit_scope": "heldout_train_only",
        "split": {"mode": split["mode"], "key": split["key"], "seed": split["seed"], "counts": split["counts"]},
        "labels_used_for_fitting": False, "warnings": warnings,
        "tuning_status": "not_requested" if not tune_thresholds else "pending",
        "note": "Measures agreement with supplied labels only; not evidence of root-cause ability.",
    }
    if not by_split["train"]:
        report["status"] = "no_train_events"
        return report, []
    train_rows = rows_for(by_split["train"])
    others = {k: rows_for(by_split[k]) for k in ("validation", "test")}

    emb, used, fb = _fit_embedder(train_rows, embedding_type, embedding_params, fallback, fallback_params, seed, warnings)
    X_train = emb.transform([r["template"] for r in train_rows])
    report["embedding"] = {"requested": embedding_type, "used": used, "fallback_used": fb,
                           "fitted_on": "train templates only", "n_train_templates": len(train_rows)}

    cfg = cluster_cfg
    if tune_thresholds:
        cands = []
        for t in sorted(set(float(x) for x in tune_thresholds)):
            tmap, _ = _group_map(train_rows, others, emb, X_train, replace(cluster_cfg, distance_threshold=t))
            ids = [e.event_id for e in by_split["validation"] if e.event_id in event_labels]
            m = (grouping_metrics([tmap[e.template_id][0] for e in by_split["validation"] if e.event_id in event_labels],
                                  [event_labels[i] for i in ids]) if len(ids) >= 2 else {})
            cands.append({"distance_threshold": t, "validation_adjusted_rand": m.get("adjusted_rand")})
        scored = [c for c in cands if c["validation_adjusted_rand"] is not None]
        if scored:
            best = max(scored, key=lambda c: (c["validation_adjusted_rand"], -c["distance_threshold"]))
            cfg = replace(cluster_cfg, distance_threshold=best["distance_threshold"])
            report["tuning_status"] = "tuned"
            report["tuning"] = {"criterion": "validation_adjusted_rand", "candidates": cands,
                                "selected_distance_threshold": best["distance_threshold"]}
        else:
            report["tuning_status"] = "skipped_no_validation_labels"
            warnings.append("tuning skipped: validation split has fewer than 2 labelled events; "
                            "clustering.distance_threshold was used as given")
            report["tuning"] = {"criterion": "validation_adjusted_rand", "candidates": cands,
                                "selected_distance_threshold": None}

    tmap, model = _group_map(train_rows, others, emb, X_train, cfg)
    report["clustering"] = {**cfg.to_dict(), "n_train_clusters": len(model.cluster_ids),
                            "n_train_noise_templates": int((model.labels == -1).sum()),
                            "inductive_rule": {"agglomerative": f"{cfg.linkage}-linkage distance to cluster <= threshold",
                                               "dbscan": "nearest train core sample within eps",
                                               "kmeans": "nearest train centroid (Euclidean distance)"}[cfg.method]}
    train_tids = {r["template_id"] for r in train_rows}

    def score(evs: Sequence[LogEvent], in_sample: bool) -> Dict[str, Any]:
        lab = [e for e in evs if e.event_id in event_labels]
        out: Dict[str, Any] = {"n_events": len(evs), "n_events_labeled": len(lab), "in_sample": in_sample}
        if not evs:
            out["status"] = "empty_split"
            return out
        out["seen_template_event_fraction"] = sum(e.template_id in train_tids for e in evs) / len(evs)
        out["novel_template_event_fraction"] = sum(str(tmap[e.template_id][0]).startswith("novel:") for e in evs) / len(evs)
        if len(lab) < 2:
            out["status"] = "too_few_labeled_events"
            return out
        pred = [tmap[e.template_id][0] for e in lab]
        true = [event_labels[e.event_id] for e in lab]
        out["status"] = "ok"
        out["n_true_classes"] = len(set(true))
        out["n_predicted_groups"] = len(set(map(str, pred)))
        out["semantic_clusters"] = grouping_metrics(pred, true)
        tpred = [e.template_id for e in lab]
        out["template_identity_baseline"] = {"n_predicted_groups": len(set(tpred)), **grouping_metrics(tpred, true)}
        return out

    report["train_in_sample"] = score(by_split["train"], True)
    report["validation"] = score(by_split["validation"], False)
    report["test"] = score(by_split["test"], False)

    # Top-level status reflects the TEST result.
    ts = report["test"]["status"]
    if ts == "empty_split":
        report["status"] = "empty_test_split"
    elif ts == "too_few_labeled_events":
        report["status"] = "too_few_test_labels"
    elif report["tuning_status"] == "skipped_no_validation_labels":
        report["status"] = "tuning_skipped"
    else:
        report["status"] = "ok"

    rows = []
    for sp in ("train", "validation", "test"):
        for e in by_split[sp]:
            g, kind = tmap[e.template_id]
            kind = "seen_template" if (sp != "train" and e.template_id in train_tids) else kind
            rows.append({"event_id": e.event_id, "split": sp, "template_id": e.template_id,
                         "group": g, "assignment": kind, "fit_scope": "heldout_train_only"})
    for e in events:
        sp = assign.get(e.event_id)
        if sp not in by_split:
            rows.append({"event_id": e.event_id, "split": sp or "unassigned", "template_id": e.template_id,
                         "group": None, "assignment": "unassigned", "fit_scope": "heldout_train_only"})
    return report, rows
