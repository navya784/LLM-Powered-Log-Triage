"""Semantic clustering of template embeddings (deterministic given config+seed).

Cluster IDs are relabelled by first appearance in template order, so reruns
give identical IDs. ``-1`` always means *noise* (DBSCAN only).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

METHODS = ("agglomerative", "dbscan", "kmeans")


@dataclass
class ClusterConfig:
    method: str = "agglomerative"
    distance_threshold: float = 0.6     # cosine distance, agglomerative
    linkage: str = "average"
    n_clusters: Optional[int] = None    # kmeans (required) / agglomerative (alt. to threshold)
    eps: float = 0.4                    # dbscan
    min_samples: int = 2                # dbscan
    seed: int = 42

    def validate(self) -> "ClusterConfig":
        if self.method not in METHODS:
            raise ValueError(f"clustering.method must be one of {METHODS}")
        if self.method == "kmeans" and not self.n_clusters:
            raise ValueError("kmeans requires n_clusters")
        if self.method == "agglomerative" and self.n_clusters is None and not (self.distance_threshold > 0):
            raise ValueError("agglomerative requires distance_threshold > 0 or n_clusters")
        if self.linkage not in ("average", "complete", "single"):
            raise ValueError("linkage must be average|complete|single (cosine needs non-ward)")
        if self.method == "dbscan" and (self.eps <= 0 or self.min_samples < 1):
            raise ValueError("dbscan requires eps > 0 and min_samples >= 1")
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _relabel(labels: np.ndarray) -> np.ndarray:
    mapping: Dict[int, int] = {}
    out = np.empty_like(labels)
    for i, lab in enumerate(labels):
        if lab == -1:
            out[i] = -1
            continue
        if lab not in mapping:
            mapping[lab] = len(mapping)
        out[i] = mapping[lab]
    return out


def fit_clusters(X: np.ndarray, cfg: ClusterConfig):
    """Cluster X. Returns (labels, core_idx): core_idx = indices of DBSCAN core samples (else None).

    Zero-norm embeddings (no usable text signal) cannot be compared by cosine distance; they are set
    aside: each becomes its own singleton cluster (DBSCAN: noise -1) instead of crashing."""
    cfg.validate()
    n = X.shape[0]
    if n == 0:
        return np.zeros(0, dtype=int), (np.zeros(0, dtype=int) if cfg.method == "dbscan" else None)
    if not np.all(np.isfinite(X)):
        raise ValueError("embeddings contain NaN/Inf")
    usable = np.linalg.norm(X, axis=1) > 1e-12
    if usable.all():
        labels, core = _cluster_usable(X, cfg)
        return _relabel(labels), core
    out = np.full(n, -1, dtype=int)
    core = None
    if usable.any():
        lab, core_sub = _cluster_usable(X[usable], cfg)
        out[usable] = lab
        if core_sub is not None:
            core = np.where(usable)[0][core_sub]
    elif cfg.method == "dbscan":
        core = np.zeros(0, dtype=int)
    nxt = (int(out.max()) + 1) if (out >= 0).any() else 0
    if cfg.method != "dbscan":
        for i in np.where(~usable)[0]:
            out[i] = nxt
            nxt += 1
    return _relabel(out), core


def cluster_embeddings(X: np.ndarray, cfg: ClusterConfig) -> np.ndarray:
    return fit_clusters(X, cfg)[0]


def _cluster_usable(X: np.ndarray, cfg: ClusterConfig):
    n = X.shape[0]
    if n == 1 and cfg.method != "dbscan":
        return np.zeros(1, dtype=int), None
    if cfg.method == "agglomerative":
        from sklearn.cluster import AgglomerativeClustering
        kw = ({"n_clusters": min(cfg.n_clusters, n)} if cfg.n_clusters
              else {"n_clusters": None, "distance_threshold": cfg.distance_threshold})
        labels = AgglomerativeClustering(metric="cosine", linkage=cfg.linkage, **kw).fit_predict(X)
        return np.asarray(labels, dtype=int), None
    if cfg.method == "kmeans":
        from sklearn.cluster import KMeans
        labels = KMeans(n_clusters=min(cfg.n_clusters, n), n_init=10, random_state=cfg.seed).fit_predict(X)
        return np.asarray(labels, dtype=int), None
    from sklearn.cluster import DBSCAN
    db = DBSCAN(eps=cfg.eps, min_samples=cfg.min_samples, metric="cosine").fit(X)
    return np.asarray(db.labels_, dtype=int), np.asarray(db.core_sample_indices_, dtype=int)


def summarize_clusters(template_rows: Sequence[Dict], labels: np.ndarray, X: np.ndarray) -> List[Dict]:
    """One record per cluster (noise reported as cluster_id -1)."""
    groups: Dict[int, List[int]] = {}
    for i, lab in enumerate(labels):
        groups.setdefault(int(lab), []).append(i)
    out = []
    for cid in sorted(groups):
        idx = groups[cid]
        centroid = X[idx].mean(axis=0)
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm
        sims = X[idx] @ centroid
        best = max(range(len(idx)), key=lambda j: (round(float(sims[j]), 12), -j))
        rep = template_rows[idx[best]]
        out.append({
            "cluster_id": cid,
            "is_noise": cid == -1,
            "is_singleton": cid != -1 and len(idx) == 1,
            "n_templates": len(idx),
            "n_events": int(sum(template_rows[i]["count"] for i in idx)),
            "template_ids": [template_rows[i]["template_id"] for i in idx],
            "representative_template_id": rep["template_id"],
            "representative_template": rep["template"],
        })
    return out
