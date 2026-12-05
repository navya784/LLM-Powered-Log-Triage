"""Search a canonical ingestion ``events.jsonl`` artifact using local retrieval.

Example:
    python -m scripts.search_events --events artifacts/my-run/events.jsonl --query "checkoutservice CPU saturation"

No LLM provider is called. An optional SentenceTransformer model is local
inference, but may be downloaded by sentence-transformers if it is not cached.
Graph-expanded results can be capped, duplicate-collapsed, or filtered to
heuristic error indicators without changing primary retrieval scores.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import time
from pathlib import Path

from src.retrieval import (
    HybridEventRetriever,
    ServiceDependencyIndex,
    dependency_expansion_to_dict,
    group_duplicate_hits,
    retrieve_dependency_context,
    sentence_transformer_encoder,
)


def _timezone_aware_iso8601(value: str) -> str:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a valid ISO-8601 datetime") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError("must include a timezone offset, e.g. Z or +00:00")
    return value




def _service_alias(value: str) -> tuple[str, str]:
    """Parse an explicit LOG_SERVICE=GRAPH_SERVICE alias."""
    if "=" not in value:
        raise argparse.ArgumentTypeError("must use LOG_SERVICE=GRAPH_SERVICE")
    alias, canonical = value.split("=", 1)
    if not alias.strip() or not canonical.strip() or alias != alias.strip() or canonical != canonical.strip():
        raise argparse.ArgumentTypeError("service alias names must be non-blank and have no surrounding whitespace")
    if alias == canonical:
        raise argparse.ArgumentTypeError("service alias cannot map a name to itself")
    return alias, canonical


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True, type=Path, help="canonical events.jsonl path")
    parser.add_argument("--query", required=True, help="incident symptom or retrieval query")
    parser.add_argument("--top-k", type=int, default=10, help="number of events or duplicate groups to return")
    parser.add_argument(
        "--collapse-duplicates",
        action="store_true",
        help="group exact repeated messages for display while retaining every original event ID",
    )
    parser.add_argument(
        "--duplicate-window-seconds",
        type=float,
        default=2.0,
        help="maximum distance from the first event in an exact-message group (default: 2 seconds)",
    )
    parser.add_argument(
        "--candidate-pool-size",
        type=int,
        help="event retrieval pool used before grouping (default: max(50, top-k * 10)); only with --collapse-duplicates",
    )
    parser.add_argument("--service", action="append", dest="services", help="exact service filter; repeatable")
    parser.add_argument("--severity", action="append", dest="severities", help="exact severity filter; repeatable")
    parser.add_argument(
        "--start-time",
        type=_timezone_aware_iso8601,
        help="inclusive timezone-aware ISO-8601 lower bound, e.g. 2024-02-21T00:31:50Z",
    )
    parser.add_argument(
        "--end-time",
        type=_timezone_aware_iso8601,
        help="inclusive timezone-aware ISO-8601 upper bound, e.g. 2024-02-21T00:32:10Z",
    )
    parser.add_argument("--semantic-model", help="optional local SentenceTransformer model ID/path")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cache/retrieval"),
        help="persistent semantic embedding cache directory (default: .cache/retrieval)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="recompute semantic corpus embeddings instead of using the persistent cache",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--dependency-graph",
        type=Path,
        help="optional dependency_graph.json or RCAEval service_dependencies.json; graph-expanded hits are reported separately",
    )
    parser.add_argument(
        "--service-alias",
        action="append",
        type=_service_alias,
        default=[],
        metavar="LOG_SERVICE=GRAPH_SERVICE",
        help="explicitly map a seed log service name to a dependency-graph service name; repeatable",
    )
    parser.add_argument(
        "--graph-direction",
        choices=("providers", "consumers", "both"),
        default="providers",
        help="traverse consumer->provider dependencies (default), reverse to consumers, or both",
    )
    parser.add_argument("--graph-max-hops", type=int, default=1, help="maximum dependency hops (default: 1)")
    parser.add_argument("--graph-seed-top-k", type=int, default=5, help="top base hits used to identify seed services")
    parser.add_argument("--graph-top-k-per-service", type=int, default=3, help="maximum graph-expanded hits per related service")
    parser.add_argument("--graph-min-confidence", type=float, default=0.0, help="minimum configured edge confidence in [0, 1]")
    parser.add_argument("--graph-max-services", type=int, default=20, help="maximum related services expanded")
    parser.add_argument(
        "--graph-top-k",
        type=int,
        default=10,
        help="maximum graph-expanded result rows after optional filtering/grouping (default: 10)",
    )
    parser.add_argument(
        "--graph-error-only",
        action="store_true",
        help="keep only graph hits with an error-like severity or conservative error keyword; heuristic only",
    )
    parser.add_argument(
        "--collapse-graph-duplicates",
        action="store_true",
        help="collapse exact repeated graph messages while retaining all member event IDs and dependency paths",
    )
    parser.add_argument(
        "--graph-duplicate-window-seconds",
        type=float,
        default=2.0,
        help="maximum time distance from the first graph duplicate in a group (default: 2 seconds)",
    )
    args = parser.parse_args()

    if not args.events.is_file():
        parser.error(f"events file does not exist: {args.events}")
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if not math.isfinite(args.duplicate_window_seconds) or args.duplicate_window_seconds < 0:
        parser.error("--duplicate-window-seconds must be a finite non-negative number")
    if args.candidate_pool_size is not None and not args.collapse_duplicates:
        parser.error("--candidate-pool-size requires --collapse-duplicates")
    if args.candidate_pool_size is not None and args.candidate_pool_size < 1:
        parser.error("--candidate-pool-size must be positive")
    if args.collapse_duplicates and args.candidate_pool_size is not None and args.candidate_pool_size < args.top_k:
        parser.error("--candidate-pool-size must be greater than or equal to --top-k when grouping")
    if args.dependency_graph is not None and not args.dependency_graph.is_file():
        parser.error(f"dependency graph file does not exist: {args.dependency_graph}")
    alias_map = {}
    for alias, canonical in args.service_alias:
        if alias in alias_map and alias_map[alias] != canonical:
            parser.error(f"conflicting --service-alias values for {alias!r}")
        alias_map[alias] = canonical
    if args.graph_max_hops < 1:
        parser.error("--graph-max-hops must be positive")
    if args.graph_seed_top_k < 1:
        parser.error("--graph-seed-top-k must be positive")
    if args.graph_top_k_per_service < 1:
        parser.error("--graph-top-k-per-service must be positive")
    if not math.isfinite(args.graph_min_confidence) or not 0.0 <= args.graph_min_confidence <= 1.0:
        parser.error("--graph-min-confidence must be between 0 and 1")
    if args.graph_max_services < 1:
        parser.error("--graph-max-services must be positive")
    if args.graph_top_k < 1:
        parser.error("--graph-top-k must be positive")
    if not math.isfinite(args.graph_duplicate_window_seconds) or args.graph_duplicate_window_seconds < 0:
        parser.error("--graph-duplicate-window-seconds must be a finite non-negative number")
    if (args.graph_error_only or args.collapse_graph_duplicates) and args.dependency_graph is None:
        parser.error("--graph-error-only and --collapse-graph-duplicates require --dependency-graph")
    if args.start_time and args.end_time:
        start = datetime.fromisoformat(args.start_time.replace("Z", "+00:00"))
        end = datetime.fromisoformat(args.end_time.replace("Z", "+00:00"))
        if start > end:
            parser.error("--start-time must be less than or equal to --end-time")

    encoder = (
        sentence_transformer_encoder(args.semantic_model, device=args.device)
        if args.semantic_model
        else None
    )
    build_started = time.perf_counter()
    retriever = HybridEventRetriever.from_jsonl(
        args.events,
        semantic_encoder=encoder,
        semantic_cache_dir=(args.cache_dir if encoder is not None and not args.no_cache else None),
    )
    build_ms = (time.perf_counter() - build_started) * 1000.0

    search_started = time.perf_counter()
    retrieval_pool_size = args.top_k
    if args.collapse_duplicates:
        retrieval_pool_size = args.candidate_pool_size or max(50, args.top_k * 10)
    base_search_size = max(retrieval_pool_size, args.graph_seed_top_k) if args.dependency_graph else retrieval_pool_size

    hits = retriever.search(
        args.query,
        top_k=base_search_size,
        services=args.services,
        severities=args.severities,
        start_time=args.start_time,
        end_time=args.end_time,
    )
    search_ms = (time.perf_counter() - search_started) * 1000.0

    graph_search_ms = 0.0
    graph_payload = {"enabled": False}
    if args.dependency_graph is not None:
        graph_index = ServiceDependencyIndex.from_json(args.dependency_graph)
        graph_started = time.perf_counter()
        expansion = retrieve_dependency_context(
            retriever,
            args.query,
            hits[:args.graph_seed_top_k],
            graph_index,
            direction=args.graph_direction,
            max_hops=args.graph_max_hops,
            top_k_per_service=args.graph_top_k_per_service,
            min_edge_confidence=args.graph_min_confidence,
            max_services=args.graph_max_services,
            severities=args.severities,
            start_time=args.start_time,
            end_time=args.end_time,
            service_aliases=alias_map,
        )
        graph_search_ms = (time.perf_counter() - graph_started) * 1000.0
        graph_payload = dependency_expansion_to_dict(
            expansion,
            max_hits=args.graph_top_k,
            error_only=args.graph_error_only,
            collapse_duplicates=args.collapse_graph_duplicates,
            duplicate_window_seconds=args.graph_duplicate_window_seconds,
        )

    if args.dependency_graph is not None:
        hits = hits[:retrieval_pool_size]

    groups = (
        group_duplicate_hits(hits, window_seconds=args.duplicate_window_seconds)
        if args.collapse_duplicates
        else []
    )

    def hit_payload(hit):
        return {
            "event_id": hit.event.event_id,
            "service": hit.event.service,
            "severity": hit.event.severity,
            "timestamp_iso": hit.event.timestamp_iso,
            "source_file": hit.event.source_file,
            "line_number": hit.event.line_number,
            "message": hit.event.message,
            "retrieval_score": hit.retrieval_score,
            "lexical_score": hit.lexical_score,
            "semantic_score": hit.semantic_score,
            "lexical_rank": hit.lexical_rank,
            "semantic_rank": hit.semantic_rank,
            "retrieval_sources": list(hit.retrieval_sources),
        }

    if args.collapse_duplicates:
        displayed_hits = []
        for group in groups[:args.top_k]:
            representative = hit_payload(group.representative)
            representative.update(
                {
                    "occurrence_count": group.occurrence_count,
                    "member_event_ids": list(group.event_ids),
                    "first_seen": group.first_seen,
                    "last_seen": group.last_seen,
                    "members": [hit_payload(member) for member in group.members],
                    "group_score_policy": "representative_member_only; occurrence_count does not boost relevance",
                }
            )
            displayed_hits.append(representative)
    else:
        displayed_hits = [hit_payload(hit) for hit in hits]

    payload = {
        "query": args.query,
        "index": retriever.stats.__dict__,
        "index_build_ms": round(build_ms, 3),
        "search_ms": round(search_ms, 3),
        "graph_search_ms": round(graph_search_ms, 3) if args.dependency_graph is not None else None,
        "semantic_cache_status": retriever.semantic_cache_status,
        "semantic_cache_dir": (
            str(args.cache_dir) if encoder is not None and not args.no_cache else None
        ),
        "top_k": args.top_k,
        "retrieved_event_count": len(hits),
        "duplicate_grouping": (
            {
                "enabled": True,
                "window_seconds": args.duplicate_window_seconds,
                "candidate_pool_size": retrieval_pool_size,
                "group_count_before_top_k": len(groups),
                "returned_group_count": len(displayed_hits),
                "returned_member_event_count": sum(group.occurrence_count for group in groups[:args.top_k]),
                "omitted_group_count": max(0, len(groups) - args.top_k),
                "omitted_event_count_from_lower_ranked_groups": sum(
                    group.occurrence_count for group in groups[args.top_k:]
                ),
                "policy": "Exact normalized message + service + severity within the configured time window. All member event IDs are retained within returned groups. Group frequency does not increase relevance or causal confidence.",
            }
            if args.collapse_duplicates
            else {"enabled": False}
        ),
        "filters": {
            "services": args.services,
            "severities": args.severities,
            "start_time": args.start_time,
            "end_time": args.end_time,
        },
        "provider_calls": 0,
        "hits": displayed_hits,
        "graph_expansion": graph_payload,
        "warning": (
            "Retrieval scores are relevance-ranking signals, not evidence polarity, "
            "causal confidence, or proof of root cause."
        ),
        "temporal_filter_note": (
            "Time bounds are inclusive search constraints. Events outside the interval "
            "or without timestamps are excluded from results; this is not evidence that "
            "they did not occur."
            if args.start_time is not None or args.end_time is not None
            else None
        ),
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
