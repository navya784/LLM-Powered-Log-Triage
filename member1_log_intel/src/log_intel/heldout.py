"""Split-first (held-out) evaluation of semantic grouping.

Protocol
--------
1. Only TRAIN-split templates are used to fit the embedder vocabulary and to cluster.
2. Templates seen in train keep their train cluster. Unseen templates (validation/test) are
   assigned INDUCTIVELY to the nearest train-cluster centroid (cosine distance); if the nearest
   centroid is farther than the clustering threshold the template is 'novel' and scored as its
   own group (i.e. the model could not place it).
3. Optional tuning: pick clustering.distance_threshold by VALIDATION adjusted Rand index.
4. TEST metrics are computed once, with the selected configuration. Labels are never used for fitting.

Caveat: splits are by event groups, so a *template* can appear in several splits ("seen template").
`seen_template_event_fraction` is reported so the reader can see how much of the test set is novel text.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .clustering import ClusterConfig, cluster_embeddings
from .embeddings import EmbeddingError, make_embedder
from .evaluation import grouping_metrics
from .schema import LogEvent


def _centroids(X: np.ndarray, labels: np.ndarray) -> Tuple[List[int], np.ndarray]:
    ids = sorted(int(l) for l in set(labels.tolist()) if l != -1)
    if not ids:
        return [], np.zeros((0, X.shape[1]))
    C = np.vstack([X[labels == i].mean(axis=0) for i in ids])
    n = np.linalg.norm(C, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return ids, C / n


def _threshold(cfg: ClusterConfig) -> Optional[float]:
    if cfg.method == "agglomerative" and not cfg.n_clusters:
        return cfg.distance_threshold
    if cfg.method == "dbscan":
        return cfg.eps
    return None          # kmeans / fixed-k: always assign to nearest centroid


def _assign_unseen(X_new: np.ndarray, cent_ids: List[int], C: np.ndarray, thr: Optional[float],
                   tids: Sequence[str]) -> List[Any]:
    out: List[Any] = []
    for x, tid in zip(X_new, tids):
        if len(cent_ids) == 0:
            out.append(f"novel:{tid}")
            continue
        d = 1.0 - C @ x
        j = int(np.argmin(d))
        out.append(cent_ids[j] if (thr is None or d[j] <= thr) else f"novel:{tid}")
    return out


def _fit_train(train_rows: List[Dict], embedding_type: str, params: Dict, fallback: Optional[str],
               fallback_params: Dict, seed: int, warnings: List[str]):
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


def _run_once(train_rows, other_rows_by_split, emb, X_train, cfg: ClusterConfig):
    labels = cluster_embeddings(X_train, cfg)
    cent_ids, C = _centroids(X_train, labels)
    thr = _threshold(cfg)
    tmap: Dict[str, Any] = {r["template_id"]: int(l) for r, l in zip(train_rows, labels)}
    for split, rows in other_rows_by_split.items():
        new = [r for r in rows if r["template_id"] not in tmap]
        if new:
            Xn = emb.transform([r["template"] for r in new])
            for r, g in zip(new, _assign_unseen(Xn, cent_ids, C, thr, [r["template_id"] for r in new])):
                tmap[r["template_id"]] = g
    return tmap, labels


def evaluate_split_first(events: Sequence[LogEvent], event_labels: Dict[str, str], split: Dict[str, Any],
                         embedding_type: str, embedding_params: Dict, fallback: Optional[str],
                         fallback_params: Dict, cluster_cfg: ClusterConfig, seed: int,
                         tune_thresholds: Sequence[float] = ()) -> Dict[str, Any]:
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
        "protocol": "split_first_heldout",
        "split": {"mode": split["mode"], "key": split["key"], "seed": split["seed"], "counts": split["counts"]},
        "labels_used_for_fitting": False, "warnings": warnings,
        "note": "Measures agreement with supplied labels only; not evidence of root-cause ability.",
    }
    if not by_split["train"]:
        report["status"] = "no_train_events"
        return report
    train_rows = rows_for(by_split["train"])
    others = {k: rows_for(by_split[k]) for k in ("validation", "test")}

    emb, used, fb = _fit_train(train_rows, embedding_type, embedding_params, fallback, fallback_params, seed, warnings)
    X_train = emb.transform([r["template"] for r in train_rows])
    report["embedding"] = {"requested": embedding_type, "used": used, "fallback_used": fb,
                           "fitted_on": "train templates only", "n_train_templates": len(train_rows)}

    cfg = cluster_cfg
    if tune_thresholds:
        cands = []
        for t in sorted(set(float(x) for x in tune_thresholds)):
            c = replace(cluster_cfg, distance_threshold=t)
            tmap, _ = _run_once(train_rows, others, emb, X_train, c)
            ids = [e.event_id for e in by_split["validation"] if e.event_id in event_labels]
            tm = {e.event_id: tmap.get(e.template_id) for e in by_split["validation"]}
            m = grouping_metrics([tm[i] for i in ids], [event_labels[i] for i in ids]) if len(ids) >= 2 else {}
            cands.append({"distance_threshold": t, "validation_adjusted_rand": m.get("adjusted_rand")})
        scored = [c for c in cands if c["validation_adjusted_rand"] is not None]
        if scored:
            best = max(scored, key=lambda c: (c["validation_adjusted_rand"], -c["distance_threshold"]))
            cfg = replace(cluster_cfg, distance_threshold=best["distance_threshold"])
            report["tuning"] = {"criterion": "validation_adjusted_rand", "candidates": cands,
                                "selected_distance_threshold": best["distance_threshold"]}
        else:
            warnings.append("tuning skipped: validation split has fewer than 2 labelled events")
            report["tuning"] = {"criterion": "validation_adjusted_rand", "candidates": cands, "selected_distance_threshold": None}

    tmap, labels = _run_once(train_rows, others, emb, X_train, cfg)
    report["clustering"] = {**cfg.to_dict(), "n_train_clusters": len({int(l) for l in labels if l != -1}),
                            "n_train_noise_templates": int((labels == -1).sum())}
    train_tids = {r["template_id"] for r in train_rows}

    def score(evs: Sequence[LogEvent], in_sample: bool) -> Dict[str, Any]:
        lab = [e for e in evs if e.event_id in event_labels]
        out: Dict[str, Any] = {"n_events": len(evs), "n_events_labeled": len(lab), "in_sample": in_sample}
        if not evs:
            out["status"] = "empty_split"
            return out
        novel = [e for e in evs if str(tmap[e.template_id]).startswith("novel:")]
        out["seen_template_event_fraction"] = sum(e.template_id in train_tids for e in evs) / len(evs)
        out["novel_template_event_fraction"] = len(novel) / len(evs)
        if len(lab) < 2:
            out["status"] = "too_few_labeled_events"
            return out
        pred = [tmap[e.template_id] for e in lab]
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
    report["status"] = "ok"
    return report
