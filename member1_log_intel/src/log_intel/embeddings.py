"""Embedding backends. Embeddings are computed per *distinct template*.

* ``tfidf_svd``            offline, deterministic (default / CI / fallback)
* ``sentence_transformer`` semantic model (needs `pip install sentence-transformers`)
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Sequence

import numpy as np


class EmbeddingError(RuntimeError):
    pass


_TAG = re.compile(r"<[A-Z]+>")
_SPLIT = re.compile(r"[._$/\-:=,;()\[\]{}]+")


def prepare_text(template: str) -> str:
    """Drop placeholder tags and split identifiers so tokens carry meaning."""
    t = _TAG.sub(" ", template)
    t = re.sub(r"([a-z])([A-Z])", r"\1 \2", t)      # camelCase -> camel Case
    return _SPLIT.sub(" ", t).lower()


def _check(arr: np.ndarray, n: int) -> np.ndarray:
    if arr.ndim != 2 or arr.shape[0] != n:
        raise EmbeddingError(f"embedder returned shape {arr.shape}, expected ({n}, d)")
    if not np.all(np.isfinite(arr)):
        raise EmbeddingError("embeddings contain NaN or Inf")
    return arr


class Embedder(ABC):
    name: str

    @abstractmethod
    def config(self) -> Dict[str, Any]: ...

    @abstractmethod
    def fit(self, texts: Sequence[str]) -> "Embedder": ...

    @abstractmethod
    def transform(self, texts: Sequence[str]) -> np.ndarray: ...

    def fit_encode(self, texts: Sequence[str]) -> np.ndarray:
        return self.fit(texts).transform(texts)


class TfidfSvdEmbedder(Embedder):
    name = "tfidf_svd"

    def __init__(self, n_components: int = 32, ngram_max: int = 2, max_features: int = 5000, seed: int = 42):
        self.n_components, self.ngram_max = n_components, ngram_max
        self.max_features, self.seed = max_features, seed
        self._vec = None
        self._svd = None

    def config(self) -> Dict[str, Any]:
        import sklearn
        return {"name": self.name, "n_components": self.n_components, "ngram_max": self.ngram_max,
                "max_features": self.max_features, "seed": self.seed, "sklearn": sklearn.__version__}

    def fit(self, texts: Sequence[str]) -> "TfidfSvdEmbedder":
        self._vec = self._svd = None
        n = len(texts)
        if n == 0:
            return self
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        prepared = [prepare_text(t) for t in texts]
        try:
            vec = TfidfVectorizer(ngram_range=(1, self.ngram_max), max_features=self.max_features,
                                  token_pattern=r"(?u)\b[a-z]+\b", sublinear_tf=True)
            X = vec.fit_transform(prepared)
        except ValueError as exc:       # empty vocabulary
            raise EmbeddingError(f"TF-IDF failed: {exc}") from exc
        k = min(self.n_components, X.shape[1] - 1, n - 1)
        self._vec = vec
        if k >= 2:
            self._svd = TruncatedSVD(n_components=k, random_state=self.seed).fit(X)
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        n = len(texts)
        if self._vec is None:
            return np.zeros((n, 1), dtype=np.float64)
        from sklearn.preprocessing import normalize
        X = self._vec.transform([prepare_text(t) for t in texts])
        Z = self._svd.transform(X) if self._svd is not None else X.toarray()
        return _check(normalize(np.asarray(Z, dtype=np.float64)), n)


class SentenceTransformerEmbedder(Embedder):
    name = "sentence_transformer"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 batch_size: int = 64, device: str | None = None, seed: int = 42):
        self.model_name, self.batch_size, self.device, self.seed = model_name, batch_size, device, seed
        self._version = None
        self._model = None

    def config(self) -> Dict[str, Any]:
        return {"name": self.name, "model_name": self.model_name, "batch_size": self.batch_size,
                "device": self.device, "seed": self.seed, "library_version": self._version}

    def fit(self, texts: Sequence[str]) -> "SentenceTransformerEmbedder":
        """Pretrained model: nothing is fitted on the data (so no train/test leakage from this step)."""
        self._model = None
        if len(texts) == 0:
            return self
        try:
            import sentence_transformers as st
            self._version = st.__version__
            self._model = st.SentenceTransformer(self.model_name, device=self.device)
        except ImportError as exc:
            raise EmbeddingError("sentence-transformers is not installed") from exc
        except Exception as exc:         # model download/load failure
            raise EmbeddingError(f"sentence-transformer failed: {exc}") from exc
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        if len(texts) == 0:
            return np.zeros((0, 1), dtype=np.float64)
        if self._model is None:
            self.fit(texts)
        try:
            arr = self._model.encode([prepare_text(t) or t for t in texts], batch_size=self.batch_size,
                                     normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        except Exception as exc:
            raise EmbeddingError(f"sentence-transformer failed: {exc}") from exc
        return _check(np.asarray(arr, dtype=np.float64), len(texts))


def make_embedder(kind: str, params: Dict[str, Any] | None = None, seed: int = 42) -> Embedder:
    params = dict(params or {})
    if kind == "tfidf_svd":
        return TfidfSvdEmbedder(seed=seed, **params)
    if kind == "sentence_transformer":
        return SentenceTransformerEmbedder(seed=seed, **params)
    raise ValueError(f"unknown embedder {kind!r} (tfidf_svd | sentence_transformer)")
