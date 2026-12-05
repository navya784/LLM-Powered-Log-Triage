"""Local hybrid retrieval over sanitized structured log events.

The retriever combines lexical TF-IDF ranking with an optional caller-supplied
semantic encoder using weighted reciprocal-rank fusion (RRF). Retrieval scores
are relevance signals only: they are not evidence polarity, causal confidence,
or probabilities.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Protocol

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from src.evidence.event_store import EventLike, EventStore
from src.evidence.schemas import EventSnapshot


class SemanticEncoder(Protocol):
    """Minimal interface accepted from a local embedding model."""

    def encode(self, texts: Sequence[str]) -> Any: ...


@dataclass(frozen=True)
class RetrievalHit:
    """One retrieved event with source-specific scores and provenance."""

    event: EventSnapshot
    retrieval_score: float
    lexical_score: float | None
    semantic_score: float | None
    lexical_rank: int | None
    semantic_rank: int | None
    retrieval_sources: tuple[str, ...]


@dataclass(frozen=True)
class RetrievalHitGroup:
    """Display-level group of repeated, identical log messages.

    Grouping does not remove events from the index or merge their identities.
    Every member retains its original event ID and retrieval metadata. The
    representative is the highest-ranked member supplied to the grouping
    function; occurrence count never increases the relevance score.
    """

    members: tuple[RetrievalHit, ...]
    first_seen: str | None
    last_seen: str | None

    @property
    def representative(self) -> RetrievalHit:
        return self.members[0]

    @property
    def event_ids(self) -> tuple[str, ...]:
        return tuple(hit.event.event_id for hit in self.members)

    @property
    def occurrence_count(self) -> int:
        return len(self.members)


@dataclass(frozen=True)
class RetrievalStats:
    event_count: int
    lexical_index_ready: bool
    lexical_vocabulary_size: int
    semantic_index_ready: bool
    semantic_dimensions: int
    semantic_encoder_name: str | None


def group_duplicate_hits(
    hits: Sequence[RetrievalHit],
    *,
    window_seconds: float = 2.0,
) -> list[RetrievalHitGroup]:
    """Group exact repeated messages without discarding original event IDs.

    Events are grouped only when service, severity, and normalized message
    match exactly and their timestamps fall within ``window_seconds`` of the
    first event in the group. Missing or invalid timestamps remain individual
    records. The representative is the earliest-ranked member in the input
    sequence; frequency is not used as a relevance or causal signal.

    This helper is intended for retrieval-result presentation/context
    compression. It does not alter the index, source records, evidence polarity,
    retrieval scores, or any downstream causal assessment.
    """
    if isinstance(window_seconds, bool) or not isinstance(window_seconds, (int, float)):
        raise TypeError("window_seconds must be a finite non-negative number")
    if not np.isfinite(window_seconds) or window_seconds < 0:
        raise ValueError("window_seconds must be a finite non-negative number")
    if not isinstance(hits, Sequence):
        raise TypeError("hits must be a sequence of RetrievalHit values")
    if any(not isinstance(hit, RetrievalHit) for hit in hits):
        raise TypeError("hits must contain only RetrievalHit values")
    if not hits:
        return []

    # Keep the original retrieval order for representative selection and final
    # group ordering. Timestamp sorting is used only within an exact signature.
    buckets: dict[tuple[str | None, str | None, str], list[tuple[int, RetrievalHit, datetime]]] = {}
    untimed: list[tuple[int, RetrievalHit]] = []
    for index, hit in enumerate(hits):
        event = hit.event
        message = " ".join((event.message or "").split()).casefold()
        timestamp = HybridEventRetriever._parse_timestamp(event.timestamp_iso)
        if not message or timestamp is None:
            untimed.append((index, hit))
            continue
        signature = (event.service, event.severity, message)
        buckets.setdefault(signature, []).append((index, hit, timestamp))

    grouped_with_order: list[tuple[int, RetrievalHitGroup]] = []
    window = float(window_seconds)
    for records in buckets.values():
        records.sort(key=lambda item: (item[2], item[0]))
        cluster: list[tuple[int, RetrievalHit, datetime]] = []
        anchor: datetime | None = None

        def flush_cluster() -> None:
            if not cluster:
                return
            ranked_members = sorted(cluster, key=lambda item: item[0])
            member_hits = tuple(item[1] for item in ranked_members)
            chronological = [item[2] for item in cluster]
            grouped_with_order.append(
                (
                    ranked_members[0][0],
                    RetrievalHitGroup(
                        members=member_hits,
                        first_seen=min(chronological).isoformat(),
                        last_seen=max(chronological).isoformat(),
                    ),
                )
            )

        for record in records:
            event_time = record[2]
            if anchor is None or (event_time - anchor).total_seconds() <= window:
                cluster.append(record)
                if anchor is None:
                    anchor = event_time
            else:
                flush_cluster()
                cluster = [record]
                anchor = event_time
        flush_cluster()

    for index, hit in untimed:
        grouped_with_order.append(
            (index, RetrievalHitGroup(members=(hit,), first_seen=None, last_seen=None))
        )

    grouped_with_order.sort(key=lambda item: item[0])
    return [group for _, group in grouped_with_order]


class HybridEventRetriever:
    """In-memory hybrid event index with optional local semantic embeddings.

    Parameters
    ----------
    events:
        Sanitized LogEvent-like objects or mappings. Event IDs must be unique.
    semantic_encoder:
        Optional local encoder exposing ``encode(texts)`` or a callable with the
        same behavior. It is called once for the corpus at index construction
        and once per search query. No provider API is used by this class.
    rrf_k:
        Reciprocal-rank-fusion constant. Larger values reduce the contribution
        of rank differences. This is not a probability or calibrated score.
    lexical_ngram_range:
        Word n-gram range for the lexical TF-IDF index.
    min_df:
        Minimum document frequency for terms in the lexical index.
    """

    def __init__(
        self,
        events: Iterable[EventLike],
        *,
        semantic_encoder: SemanticEncoder | Callable[[Sequence[str]], Any] | None = None,
        semantic_cache_dir: str | Path | None = None,
        rrf_k: int = 60,
        lexical_ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 1,
    ) -> None:
        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 1:
            raise ValueError("rrf_k must be a positive integer")
        if (
            not isinstance(lexical_ngram_range, tuple)
            or len(lexical_ngram_range) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in lexical_ngram_range)
            or lexical_ngram_range[0] > lexical_ngram_range[1]
        ):
            raise ValueError("lexical_ngram_range must be a pair of positive integers in ascending order")
        if isinstance(min_df, bool) or not isinstance(min_df, int) or min_df < 1:
            raise ValueError("min_df must be a positive integer")

        store = EventStore(events)
        self._events = tuple(store.require(event_id) for event_id in store.ids())
        self._event_ids = tuple(event.event_id for event in self._events)
        self._event_by_id = {event.event_id: event for event in self._events}
        self._texts = tuple(self._event_text(event) for event in self._events)
        self._event_timestamps = tuple(
            self._parse_timestamp(event.timestamp_iso) for event in self._events
        )
        self._rrf_k = rrf_k
        self._semantic_encoder = semantic_encoder
        self._semantic_cache_dir = Path(semantic_cache_dir) if semantic_cache_dir is not None else None
        self.semantic_cache_status = "disabled" if self._semantic_cache_dir is None else "not_used"
        self._vectorizer: TfidfVectorizer | None = None
        self._lexical_matrix: sparse.csr_matrix | None = None
        self._semantic_matrix: np.ndarray | None = None

        if self._texts:
            vectorizer = TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                token_pattern=r"(?u)\b[\w./:-]{2,}\b",
                ngram_range=lexical_ngram_range,
                min_df=min_df,
                sublinear_tf=True,
                dtype=np.float64,
            )
            try:
                matrix = vectorizer.fit_transform(self._texts).tocsr()
            except ValueError as exc:
                if "empty vocabulary" not in str(exc).lower():
                    raise
            else:
                self._vectorizer = vectorizer
                self._lexical_matrix = matrix

            if semantic_encoder is not None:
                self._semantic_matrix = self._load_or_build_semantic_index()

    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        *,
        semantic_encoder: SemanticEncoder | Callable[[Sequence[str]], Any] | None = None,
        semantic_cache_dir: str | Path | None = None,
        rrf_k: int = 60,
        lexical_ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 1,
    ) -> "HybridEventRetriever":
        """Build an index directly from the project's canonical ``events.jsonl``."""
        store = EventStore.from_jsonl(path)
        events = [store.require(event_id) for event_id in store.ids()]
        return cls(
            events,
            semantic_encoder=semantic_encoder,
            semantic_cache_dir=semantic_cache_dir,
            rrf_k=rrf_k,
            lexical_ngram_range=lexical_ngram_range,
            min_df=min_df,
        )

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _semantic_encoder_identity(self) -> str | None:
        """Return a stable model identifier suitable for persistent cache keys."""
        encoder = self._semantic_encoder
        if encoder is None:
            return None
        identity = (
            getattr(encoder, "cache_identity", None)
            or getattr(encoder, "model_name", None)
            or getattr(encoder, "name", None)
        )
        if not isinstance(identity, str) or not identity.strip():
            return None
        return identity.strip()

    def _semantic_cache_key(self, encoder_identity: str) -> str:
        """Fingerprint ordered event IDs/text and encoder identity."""
        digest = hashlib.sha256()
        digest.update(b"hybrid-event-retriever-semantic-text-v1\0")
        digest.update(encoder_identity.encode("utf-8"))
        digest.update(b"\0")
        for event_id, text in zip(self._event_ids, self._texts):
            event_id_bytes = event_id.encode("utf-8")
            text_bytes = text.encode("utf-8")
            digest.update(len(event_id_bytes).to_bytes(8, "big"))
            digest.update(event_id_bytes)
            digest.update(len(text_bytes).to_bytes(8, "big"))
            digest.update(text_bytes)
        return digest.hexdigest()

    def _load_or_build_semantic_index(self) -> np.ndarray:
        """Load a validated semantic matrix cache or encode and persist it.

        Cache keys include the ordered event IDs, the exact text used for
        embedding, and a stable encoder identity. Corrupt or stale cache entries
        are treated as misses and rebuilt. Cache writes use atomic replacement.
        """
        encoder_identity = self._semantic_encoder_identity()
        cache_dir = self._semantic_cache_dir
        if cache_dir is None or encoder_identity is None:
            self.semantic_cache_status = "disabled" if cache_dir is None else "bypassed_unstable_encoder_id"
            semantic = self._encode(self._texts, purpose="corpus")
            if semantic.shape[0] != len(self._events):
                raise ValueError(
                    "semantic encoder returned a different number of corpus vectors "
                    f"({semantic.shape[0]} != {len(self._events)})"
                )
            return self._normalize_rows(semantic)

        cache_key = self._semantic_cache_key(encoder_identity)
        cache_dir.mkdir(parents=True, exist_ok=True)
        matrix_path = cache_dir / f"semantic-{cache_key}.npy"
        manifest_path = cache_dir / f"semantic-{cache_key}.json"
        expected = {
            "cache_schema_version": 1,
            "cache_key": cache_key,
            "encoder_identity": encoder_identity,
            "event_count": len(self._events),
            "text_schema": "service-severity-template-message-v1",
        }

        if matrix_path.is_file() and manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                matrix_sha256 = self._sha256_file(matrix_path)
                if all(manifest.get(key) == value for key, value in expected.items()) and manifest.get("matrix_sha256") == matrix_sha256:
                    cached = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
                    if (
                        cached.ndim == 2
                        and cached.shape[0] == len(self._events)
                        and cached.shape[1] >= 1
                        and manifest.get("dimensions") == int(cached.shape[1])
                        and manifest.get("dtype") == str(cached.dtype)
                        and np.isfinite(cached).all()
                    ):
                        self.semantic_cache_status = "hit"
                        return cached
            except (OSError, ValueError, TypeError, EOFError, json.JSONDecodeError):
                # A stale, partial or corrupt cache must never block retrieval.
                pass

        self.semantic_cache_status = "miss"
        semantic = self._encode(self._texts, purpose="corpus")
        if semantic.shape[0] != len(self._events):
            raise ValueError(
                "semantic encoder returned a different number of corpus vectors "
                f"({semantic.shape[0]} != {len(self._events)})"
            )
        normalized = self._normalize_rows(semantic)

        with tempfile.NamedTemporaryFile(prefix="semantic-", suffix=".npy", dir=cache_dir, delete=False) as handle:
            temporary_matrix = Path(handle.name)
        try:
            with temporary_matrix.open("wb") as handle:
                np.save(handle, normalized, allow_pickle=False)
            matrix_sha256 = self._sha256_file(temporary_matrix)
            os.replace(temporary_matrix, matrix_path)
            manifest = {
                **expected,
                "dimensions": int(normalized.shape[1]),
                "dtype": str(normalized.dtype),
                "matrix_sha256": matrix_sha256,
            }
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="\n", prefix="semantic-", suffix=".json",
                dir=cache_dir, delete=False
            ) as handle:
                temporary_manifest = Path(handle.name)
                json.dump(manifest, handle, ensure_ascii=False, sort_keys=True, indent=2)
                handle.write("\n")
            os.replace(temporary_manifest, manifest_path)
        finally:
            if temporary_matrix.exists():
                temporary_matrix.unlink(missing_ok=True)

        return normalized

    @staticmethod
    def _event_text(event: EventSnapshot) -> str:
        """Construct search text without copying raw payloads or arbitrary attributes."""
        parts = [
            f"service {event.service}" if event.service else "",
            f"severity {event.severity}" if event.severity else "",
            f"template {event.template}" if event.template else "",
            f"message {event.message}" if event.message else "",
        ]
        return " ".join(part for part in parts if part)

    @staticmethod
    def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return matrix / norms

    def _encode(self, texts: Sequence[str], *, purpose: str) -> np.ndarray:
        encoder = self._semantic_encoder
        if encoder is None:
            raise RuntimeError("semantic encoder is not configured")
        method = getattr(encoder, "encode", None)
        if callable(method):
            raw = method(list(texts))
        elif callable(encoder):
            raw = encoder(list(texts))
        else:
            raise TypeError("semantic_encoder must be callable or expose encode(texts)")
        matrix = np.asarray(raw, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError(f"semantic encoder {purpose} output must be a 2D matrix")
        if matrix.shape[1] < 1:
            raise ValueError(f"semantic encoder {purpose} output must have at least one dimension")
        if not np.isfinite(matrix).all():
            raise ValueError(f"semantic encoder {purpose} output contains non-finite values")
        return matrix

    @property
    def stats(self) -> RetrievalStats:
        return RetrievalStats(
            event_count=len(self._events),
            lexical_index_ready=self._lexical_matrix is not None,
            lexical_vocabulary_size=(
                len(self._vectorizer.vocabulary_) if self._vectorizer is not None else 0
            ),
            semantic_index_ready=self._semantic_matrix is not None,
            semantic_dimensions=(
                int(self._semantic_matrix.shape[1]) if self._semantic_matrix is not None else 0
            ),
            semantic_encoder_name=(
                getattr(self._semantic_encoder, "model_name", None)
                or getattr(self._semantic_encoder, "name", None)
                or type(self._semantic_encoder).__name__
                if self._semantic_encoder is not None
                else None
            ),
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        services: Iterable[str] | None = None,
        severities: Iterable[str] | None = None,
        lexical_weight: float = 1.0,
        semantic_weight: float = 1.0,
        start_time: str | datetime | None = None,
        end_time: str | datetime | None = None,
        top_k_per_service: int | None = None,
    ) -> list[RetrievalHit]:
        """Retrieve events by lexical and optional semantic relevance.

        ``services`` and ``severities`` are exact-match filters. Results retain
        their canonical event snapshots and IDs. Optional timezone-aware
        ``start_time`` and ``end_time`` bounds restrict the searchable time
        interval inclusively. Events without timestamps are excluded when a
        time bound is supplied. ``top_k_per_service`` applies a deterministic
        per-service result cap after relevance ranking (useful for graph-guided
        expansion) while retaining one query encoding pass. Empty/whitespace-only
        queries return no hits. Zero lexical matches do not enter the lexical ranking.
        """
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if top_k_per_service is not None and (
            isinstance(top_k_per_service, bool)
            or not isinstance(top_k_per_service, int)
            or top_k_per_service < 1
        ):
            raise ValueError("top_k_per_service must be a positive integer or None")
        for name, weight in (("lexical_weight", lexical_weight), ("semantic_weight", semantic_weight)):
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not np.isfinite(weight) or weight < 0:
                raise ValueError(f"{name} must be a finite non-negative number")
        if lexical_weight == 0 and semantic_weight == 0:
            raise ValueError("at least one retrieval weight must be positive")
        lower_bound = self._coerce_time_bound(start_time, "start_time")
        upper_bound = self._coerce_time_bound(end_time, "end_time")
        if lower_bound is not None and upper_bound is not None and lower_bound > upper_bound:
            raise ValueError("start_time must be less than or equal to end_time")

        normalized_query = " ".join(query.split())
        if not normalized_query or not self._events:
            return []

        service_filter = self._as_filter(services, "services")
        severity_filter = self._as_filter(severities, "severities")
        use_time_filter = lower_bound is not None or upper_bound is not None
        eligible = []
        for idx, event in enumerate(self._events):
            if service_filter is not None and event.service not in service_filter:
                continue
            if severity_filter is not None and event.severity not in severity_filter:
                continue
            if use_time_filter:
                event_time = self._event_timestamps[idx]
                if event_time is None:
                    continue
                if lower_bound is not None and event_time < lower_bound:
                    continue
                if upper_bound is not None and event_time > upper_bound:
                    continue
            eligible.append(idx)
        if not eligible:
            return []

        lexical_scores: np.ndarray | None = None
        semantic_scores: np.ndarray | None = None
        if lexical_weight > 0 and self._vectorizer is not None and self._lexical_matrix is not None:
            query_vector = self._vectorizer.transform([normalized_query])
            if query_vector.nnz:
                lexical_scores = np.asarray(
                    (self._lexical_matrix @ query_vector.T).toarray()
                ).reshape(-1)

        if semantic_weight > 0 and self._semantic_encoder is not None:
            query_matrix = self._encode([normalized_query], purpose="query")
            if query_matrix.shape[0] != 1:
                raise ValueError("semantic encoder query output must contain exactly one vector")
            assert self._semantic_matrix is not None
            if query_matrix.shape[1] != self._semantic_matrix.shape[1]:
                raise ValueError(
                    "semantic encoder query dimension does not match the indexed corpus "
                    f"({query_matrix.shape[1]} != {self._semantic_matrix.shape[1]})"
                )
            semantic_scores = self._semantic_matrix @ self._normalize_rows(query_matrix)[0]

        lexical_rank = self._rank_channel(eligible, lexical_scores, top_k, skip_zero=True)
        semantic_rank = self._rank_channel(eligible, semantic_scores, top_k, skip_zero=True)
        fused_scores: dict[int, float] = {}
        lexical_ranks: dict[int, int] = {}
        semantic_ranks: dict[int, int] = {}
        for rank, idx in enumerate(lexical_rank, start=1):
            lexical_ranks[idx] = rank
            fused_scores[idx] = fused_scores.get(idx, 0.0) + lexical_weight / (self._rrf_k + rank)
        for rank, idx in enumerate(semantic_rank, start=1):
            semantic_ranks[idx] = rank
            fused_scores[idx] = fused_scores.get(idx, 0.0) + semantic_weight / (self._rrf_k + rank)

        ordered_all = sorted(
            fused_scores,
            key=lambda idx: (-fused_scores[idx], self._event_ids[idx]),
        )
        if top_k_per_service is None:
            ordered = ordered_all[:top_k]
        else:
            per_service_counts: dict[str | None, int] = {}
            ordered = []
            for idx in ordered_all:
                service = self._events[idx].service
                count = per_service_counts.get(service, 0)
                if count >= top_k_per_service:
                    continue
                ordered.append(idx)
                per_service_counts[service] = count + 1
                if len(ordered) >= top_k:
                    break
        hits: list[RetrievalHit] = []
        for idx in ordered:
            sources = tuple(
                source
                for source, ranks in (("lexical", lexical_ranks), ("semantic", semantic_ranks))
                if idx in ranks
            )
            hits.append(
                RetrievalHit(
                    event=self._events[idx],
                    retrieval_score=float(fused_scores[idx]),
                    lexical_score=(float(lexical_scores[idx]) if lexical_scores is not None else None),
                    semantic_score=(float(semantic_scores[idx]) if semantic_scores is not None else None),
                    lexical_rank=lexical_ranks.get(idx),
                    semantic_rank=semantic_ranks.get(idx),
                    retrieval_sources=sources,
                )
            )
        return hits

    @staticmethod
    def _parse_timestamp(value: str | None) -> datetime | None:
        if value is None:
            return None
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except (AttributeError, TypeError, ValueError):
            return None
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
        return parsed

    @classmethod
    def _coerce_time_bound(
        cls, value: str | datetime | None, name: str
    ) -> datetime | None:
        if value is None:
            return None
        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, str):
            parsed = cls._parse_timestamp(value)
            if parsed is None:
                raise ValueError(f"{name} must be a valid timezone-aware ISO-8601 datetime")
        else:
            raise TypeError(f"{name} must be a timezone-aware datetime, ISO-8601 string, or None")
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError(f"{name} must include a timezone offset")
        return parsed

    @staticmethod
    def _as_filter(values: Iterable[str] | None, name: str) -> set[str] | None:
        if values is None:
            return None
        if isinstance(values, str):
            raise ValueError(f"{name} must be an iterable of complete values, not a string")
        result = set(values)
        if any(not isinstance(value, str) or not value.strip() for value in result):
            raise ValueError(f"{name} must contain only non-blank strings")
        return result

    @staticmethod
    def _rank_channel(
        eligible: Sequence[int],
        scores: np.ndarray | None,
        top_k: int,
        *,
        skip_zero: bool,
    ) -> list[int]:
        if scores is None:
            return []
        candidates = [idx for idx in eligible if not (skip_zero and scores[idx] <= 0.0)]
        candidates.sort(key=lambda idx: (-float(scores[idx]), idx))
        return candidates[:top_k]

    def get_event(self, event_id: str) -> EventSnapshot | None:
        """Return an indexed event by ID, or ``None`` when it is not present."""
        if not isinstance(event_id, str):
            return None
        return self._event_by_id.get(event_id)

    def event_ids(self) -> tuple[str, ...]:
        """Return indexed IDs in original input order."""
        return self._event_ids


def sentence_transformer_encoder(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    *,
    device: str = "cpu",
    batch_size: int = 64,
) -> SemanticEncoder:
    """Load a local SentenceTransformer encoder on explicit user request.

    The model is loaded lazily when this factory is called. This is not used by
    default and can download model files if they are not already cached.
    Prefer pre-caching the model for offline/reproducible experiments.
    """
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-blank string")
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be a non-blank string")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "semantic retrieval requires sentence-transformers; install the declared "
            "project dependency or use lexical-only retrieval"
        ) from exc
    model = SentenceTransformer(model_name, device=device)

    class _SentenceTransformerAdapter:
        def __init__(self) -> None:
            self.name = model_name
            self.model_name = model_name
            model_revision = None
            try:
                first_module = model._first_module()
                auto_model = getattr(first_module, "auto_model", None)
                config = getattr(auto_model, "config", None)
                model_revision = getattr(config, "_commit_hash", None)
            except Exception:
                # The public model name remains a usable fallback identity.
                model_revision = None
            self.cache_identity = f"{model_name}@{model_revision}" if model_revision else model_name

        def encode(self, texts: Sequence[str]) -> np.ndarray:
            vectors = model.encode(
                list(texts),
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return np.asarray(vectors, dtype=np.float64)

    return _SentenceTransformerAdapter()
