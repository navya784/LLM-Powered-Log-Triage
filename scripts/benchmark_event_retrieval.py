"""Offline retrieval-quality benchmark using a documented synthetic fixture.

Run from the repository root:
    python -m scripts.benchmark_event_retrieval

Optional local semantic encoder (model must be available locally or will be
resolved by sentence-transformers):
    python -m scripts.benchmark_event_retrieval --semantic-model sentence-transformers/all-MiniLM-L6-v2

No LLM provider is called. Synthetic relevance annotations are not RCAEval labels.
"""
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable

from src.retrieval import HybridEventRetriever, sentence_transformer_encoder


def synthetic_events() -> list[dict[str, object]]:
    """Small fixture designed for repeatable lexical/domain retrieval checks."""
    rows = [
        ("syn-001", "checkoutservice", "ERROR", "checkoutservice CPU saturation detected during PlaceOrder"),
        ("syn-002", "checkoutservice", "WARN", "checkoutservice database connection pool waiting"),
        ("syn-003", "redis", "ERROR", "Redis connection refused by cache server"),
        ("syn-004", "frontend", "ERROR", "frontend failed to retrieve ads from adservice"),
        ("syn-005", "currencyservice", "ERROR", "currency conversion request timed out"),
        ("syn-006", "paymentservice", "ERROR", "payment charge request timeout from provider"),
        ("syn-007", "adservice", "INFO", "received ad request for accessories"),
        ("syn-008", "checkoutservice", "INFO", "order completed successfully"),
        ("syn-009", "shippingservice", "WARN", "shipping quote response delayed"),
        ("syn-010", "cartservice", "ERROR", "cart service health check failed"),
        ("syn-011", "checkoutservice", "ERROR", "checkoutservice CPU usage reached 99 percent"),
        ("syn-012", "frontend", "INFO", "frontend serving product page"),
    ]
    return [
        {
            "event_id": event_id,
            "timestamp_iso": "2026-12-05T10:00:00+00:00",
            "service": service,
            "severity": severity,
            "message": message,
            "template": None,
            "source_file": "synthetic.log",
            "line_number": index,
        }
        for index, (event_id, service, severity, message) in enumerate(rows, start=1)
    ]


def synthetic_queries() -> list[dict[str, object]]:
    return [
        {"query": "checkoutservice CPU saturation", "relevant_event_ids": ["syn-001", "syn-011"]},
        {"query": "Redis connection refused", "relevant_event_ids": ["syn-003"]},
        {"query": "frontend failed to retrieve ads", "relevant_event_ids": ["syn-004"]},
        {"query": "currency conversion timeout", "relevant_event_ids": ["syn-005"]},
        {"query": "payment charge request timeout", "relevant_event_ids": ["syn-006"]},
        {"query": "shipping quote delayed", "relevant_event_ids": ["syn-009"]},
    ]


def _dcg(relevances: Iterable[int]) -> float:
    return sum(rel / math.log2(rank + 1) for rank, rel in enumerate(relevances, start=1))


def evaluate_retrieval(retriever: HybridEventRetriever, *, top_k: int) -> dict[str, float | int]:
    queries = synthetic_queries()
    recalls: list[float] = []
    precisions: list[float] = []
    reciprocal_ranks: list[float] = []
    ndcgs: list[float] = []
    for case in queries:
        relevant = set(case["relevant_event_ids"])
        hits = retriever.search(str(case["query"]), top_k=top_k)
        ranked_ids = [hit.event.event_id for hit in hits]
        found = set(ranked_ids) & relevant
        recalls.append(len(found) / len(relevant))
        precisions.append(len(found) / top_k)
        first_rank = next((i for i, event_id in enumerate(ranked_ids, start=1) if event_id in relevant), None)
        reciprocal_ranks.append(1.0 / first_rank if first_rank else 0.0)
        dcg = _dcg([1 if event_id in relevant else 0 for event_id in ranked_ids])
        ideal = _dcg([1] * min(len(relevant), top_k))
        ndcgs.append(dcg / ideal if ideal else 0.0)
    n = len(queries)
    return {
        "queries": n,
        f"recall_at_{top_k}": round(sum(recalls) / n, 6),
        f"precision_at_{top_k}": round(sum(precisions) / n, 6),
        "mrr": round(sum(reciprocal_ranks) / n, 6),
        f"ndcg_at_{top_k}": round(sum(ndcgs) / n, 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--semantic-model", help="Optional local SentenceTransformer model ID/path")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    encoder = (
        sentence_transformer_encoder(args.semantic_model, device=args.device)
        if args.semantic_model
        else None
    )
    retriever = HybridEventRetriever(synthetic_events(), semantic_encoder=encoder)
    report = {
        "benchmark": "synthetic_hybrid_event_retrieval",
        "synthetic_only": True,
        "provider_calls": 0,
        "ground_truth_dataset_labels_used": False,
        "reference_relevance_annotations": "hand-authored synthetic fixture only",
        "retrieval_mode": "hybrid_rrf" if encoder else "lexical_tfidf_only",
        "top_k": args.top_k,
        "index": retriever.stats.__dict__,
        "metrics": evaluate_retrieval(retriever, top_k=args.top_k),
        "interpretation": (
            "Synthetic retrieval smoke benchmark only; these metrics do not estimate "
            "RCAEval performance or causal accuracy."
        ),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
