"""Graph-guided expansion of event retrieval through service dependencies.

Dependency edges are context links, not request traces or causal proof. The
module deliberately keeps dependency paths separate from lexical/semantic
relevance scores and never changes evidence polarity.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Literal

from .event_retriever import HybridEventRetriever, RetrievalHit, group_duplicate_hits

GraphDirection = Literal["providers", "consumers", "both"]


@dataclass(frozen=True)
class DependencyEdge:
    """One directed consumer-to-provider service dependency."""

    consumer: str
    provider: str
    provenance_source: str
    confidence: float | None
    observation_count: int
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class DependencyPathStep:
    """One traversal of a configured consumer-to-provider dependency."""

    consumer: str
    provider: str
    traversal: Literal["consumer_to_provider", "provider_to_consumer"]
    provenance_source: str
    confidence: float | None
    observation_count: int
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class DependencyPath:
    seed_service: str
    service_path: tuple[str, ...]
    edges: tuple[DependencyPathStep, ...]

    @property
    def target_service(self) -> str:
        return self.service_path[-1]


@dataclass(frozen=True)
class ExpandedService:
    service: str
    paths: tuple[DependencyPath, ...]


@dataclass(frozen=True)
class GraphExpandedHit:
    hit: RetrievalHit
    paths: tuple[DependencyPath, ...]


@dataclass(frozen=True)
class DependencyExpansionResult:
    direction: GraphDirection
    max_hops: int
    seed_services: tuple[str, ...]
    matched_seed_services: tuple[str, ...]
    unmatched_seed_services: tuple[str, ...]
    expanded_services: tuple[ExpandedService, ...]
    omitted_expanded_service_count: int
    hits: tuple[GraphExpandedHit, ...]
    seed_aliases_applied: Mapping[str, str] = field(default_factory=dict)
    graph_provenance_sources: tuple[str, ...] = ()


class ServiceDependencyIndex:
    """Validated reader for the project's serialized service dependency graph.

    Supports the graph payload emitted by ``incident_runner._graph_payload``.
    That payload includes canonical ``consumer`` and ``provider`` attributes;
    these are preferred because the serializer's generic ``source`` field can
    also carry edge provenance (for example, ``configured_dependency_map``).
    """

    def __init__(self, nodes: Iterable[str], edges: Iterable[DependencyEdge]) -> None:
        normalized_nodes: set[str] = set()
        for node in nodes:
            if not isinstance(node, str) or not node.strip():
                raise ValueError("dependency graph node IDs must be non-blank service names")
            normalized_nodes.add(node.strip())

        edge_rows = tuple(edges)
        seen: set[tuple[str, str]] = set()
        for edge in edge_rows:
            key = (edge.consumer, edge.provider)
            if key in seen:
                raise ValueError(f"duplicate dependency edge: {key!r}")
            seen.add(key)
            normalized_nodes.update(key)

        self.nodes = frozenset(normalized_nodes)
        self.edges = edge_rows
        self.provenance_sources = tuple(sorted({edge.provenance_source for edge in edge_rows}))
        providers: dict[str, list[DependencyEdge]] = {node: [] for node in self.nodes}
        consumers: dict[str, list[DependencyEdge]] = {node: [] for node in self.nodes}
        for edge in edge_rows:
            providers[edge.consumer].append(edge)
            consumers[edge.provider].append(edge)
        self._providers = {
            node: tuple(sorted(items, key=lambda edge: (edge.provider, edge.provenance_source)))
            for node, items in providers.items()
        }
        self._consumers = {
            node: tuple(sorted(items, key=lambda edge: (edge.consumer, edge.provenance_source)))
            for node, items in consumers.items()
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "ServiceDependencyIndex":
        """Load either a pipeline graph or the RCAEval adapter dependency artifact.

        RCAEval's adapter format is intentionally preserved as observed trace
        provenance: its ``call_count`` becomes ``observation_count`` and no
        confidence value is fabricated when the source does not provide one.
        """
        if not isinstance(payload, Mapping):
            raise ValueError("dependency graph payload must be a JSON object")

        # Native RCAEval adapter schema: no explicit nodes array; nodes are
        # inferred from consumer_service/dependency_service edge endpoints.
        if "direction_convention" in payload:
            convention = payload.get("direction_convention")
            if convention != "consumer_service -> dependency_service":
                raise ValueError(
                    "unsupported RCAEval dependency direction_convention: "
                    f"{convention!r}"
                )
            raw_edges = payload.get("edges")
            if not isinstance(raw_edges, list):
                raise ValueError("RCAEval dependency artifact must contain an edges list")
            provenance = payload.get("source", "unknown")
            if not isinstance(provenance, str) or not provenance.strip():
                provenance = "unknown"

            nodes: set[str] = set()
            edges: list[DependencyEdge] = []
            for index, item in enumerate(raw_edges):
                if not isinstance(item, Mapping):
                    raise ValueError(f"RCAEval dependency edge {index} must be an object")
                consumer = item.get("consumer_service")
                provider = item.get("dependency_service")
                if not isinstance(consumer, str) or not consumer.strip():
                    raise ValueError(f"RCAEval dependency edge {index} has an invalid consumer_service")
                if not isinstance(provider, str) or not provider.strip():
                    raise ValueError(f"RCAEval dependency edge {index} has an invalid dependency_service")
                consumer, provider = consumer.strip(), provider.strip()
                if consumer == provider:
                    raise ValueError(f"RCAEval dependency edge {index} cannot be a self-dependency")

                direction = item.get("direction", "caller_depends_on_callee")
                if direction != "caller_depends_on_callee":
                    raise ValueError(
                        f"RCAEval dependency edge {index} has unsupported direction {direction!r}"
                    )
                call_count = item.get("call_count", 0)
                if isinstance(call_count, bool) or not isinstance(call_count, int) or call_count < 0:
                    raise ValueError(f"RCAEval dependency edge {index} call_count must be non-negative")

                # Retain adapter-specific fields, including example trace/span IDs,
                # without interpreting them as causal evidence.
                metadata = dict(item)
                metadata.pop("consumer_service", None)
                metadata.pop("dependency_service", None)
                nodes.update((consumer, provider))
                edges.append(
                    DependencyEdge(
                        consumer=consumer,
                        provider=provider,
                        provenance_source=provenance,
                        confidence=None,
                        observation_count=call_count,
                        metadata=metadata,
                    )
                )
            return cls(sorted(nodes), edges)

        # Serialized graph emitted by incident_runner._graph_payload.
        if payload.get("directed", True) is not True:
            raise ValueError("service dependency graph must be directed")
        raw_nodes = payload.get("nodes", [])
        raw_edges = payload.get("edges")
        if not isinstance(raw_nodes, list) or not isinstance(raw_edges, list):
            raise ValueError("dependency graph must contain nodes and edges arrays")

        nodes: list[str] = []
        for index, item in enumerate(raw_nodes):
            if not isinstance(item, Mapping):
                raise ValueError(f"dependency graph node {index} must be an object")
            node_id = item.get("id")
            if not isinstance(node_id, str) or not node_id.strip():
                raise ValueError(f"dependency graph node {index} has an invalid id")
            nodes.append(node_id.strip())

        edges: list[DependencyEdge] = []
        for index, item in enumerate(raw_edges):
            if not isinstance(item, Mapping):
                raise ValueError(f"dependency graph edge {index} must be an object")

            # Prefer canonical fields because `source` may contain provenance.
            consumer = item.get("consumer")
            provider = item.get("provider")
            if consumer is None or provider is None:
                consumer = item.get("source_node", item.get("source"))
                provider = item.get("target_node", item.get("target"))
            if not isinstance(consumer, str) or not consumer.strip():
                raise ValueError(f"dependency graph edge {index} has an invalid consumer")
            if not isinstance(provider, str) or not provider.strip():
                raise ValueError(f"dependency graph edge {index} has an invalid provider")
            consumer, provider = consumer.strip(), provider.strip()
            if consumer == provider:
                raise ValueError(f"dependency graph edge {index} cannot be a self-dependency")

            declared_direction = item.get("dependency_direction", "consumer_to_provider")
            if declared_direction != "consumer_to_provider":
                raise ValueError(
                    f"dependency graph edge {index} has unsupported direction {declared_direction!r}"
                )

            confidence = item.get("confidence", 1.0)
            if confidence is not None:
                if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
                    raise ValueError(f"dependency graph edge {index} confidence must be numeric or null")
                confidence = float(confidence)
                if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                    raise ValueError(f"dependency graph edge {index} confidence must be between 0 and 1")

            observations = item.get("observation_count", 0)
            if isinstance(observations, bool) or not isinstance(observations, int) or observations < 0:
                raise ValueError(f"dependency graph edge {index} observation_count must be non-negative")

            provenance = item.get("source") if "consumer" in item and "provider" in item else None
            if provenance is None:
                provenance = item.get("provenance_source", "unknown")
            if not isinstance(provenance, str) or not provenance.strip():
                provenance = "unknown"

            metadata = item.get("metadata", {})
            if not isinstance(metadata, Mapping):
                raise ValueError(f"dependency graph edge {index} metadata must be an object")

            edges.append(
                DependencyEdge(
                    consumer=consumer,
                    provider=provider,
                    provenance_source=provenance,
                    confidence=confidence,
                    observation_count=observations,
                    metadata=dict(metadata),
                )
            )
        return cls(nodes, edges)

    @classmethod
    def from_json(cls, path: str | Path) -> "ServiceDependencyIndex":
        source = Path(path)
        try:
            with source.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid dependency graph JSON at {source}: {exc.msg}") from exc
        except OSError as exc:
            raise ValueError(f"cannot read dependency graph {source}: {exc}") from exc
        return cls.from_payload(payload)

    def expand(
        self,
        seed_services: Sequence[str],
        *,
        direction: GraphDirection = "providers",
        max_hops: int = 1,
        min_edge_confidence: float = 0.0,
        max_services: int = 20,
    ) -> tuple[
        tuple[str, ...],
        tuple[str, ...],
        tuple[str, ...],
        tuple[ExpandedService, ...],
        int,
    ]:
        """Return matched/unmatched seeds and deterministic shortest paths."""
        if direction not in {"providers", "consumers", "both"}:
            raise ValueError("direction must be providers, consumers, or both")
        if isinstance(max_hops, bool) or not isinstance(max_hops, int) or max_hops < 1:
            raise ValueError("max_hops must be a positive integer")
        if isinstance(max_services, bool) or not isinstance(max_services, int) or max_services < 1:
            raise ValueError("max_services must be a positive integer")
        if (
            isinstance(min_edge_confidence, bool)
            or not isinstance(min_edge_confidence, (int, float))
            or not math.isfinite(min_edge_confidence)
            or not 0.0 <= min_edge_confidence <= 1.0
        ):
            raise ValueError("min_edge_confidence must be a finite number between 0 and 1")
        if isinstance(seed_services, str):
            raise TypeError("seed_services must be a sequence of service names, not a string")

        seeds: list[str] = []
        seen_seeds: set[str] = set()
        for service in seed_services:
            if not isinstance(service, str) or not service.strip():
                continue
            service = service.strip()
            if service not in seen_seeds:
                seen_seeds.add(service)
                seeds.append(service)

        matched = tuple(service for service in seeds if service in self.nodes)
        unmatched = tuple(service for service in seeds if service not in self.nodes)
        paths_by_service: dict[str, list[DependencyPath]] = {}

        for seed in matched:
            queue: deque[tuple[str, tuple[str, ...], tuple[DependencyPathStep, ...]]] = deque(
                [(seed, (seed,), ())]
            )
            visited = {seed}
            while queue:
                current, service_path, step_path = queue.popleft()
                if len(step_path) >= max_hops:
                    continue
                transitions: list[tuple[str, DependencyEdge, Literal["consumer_to_provider", "provider_to_consumer"]]] = []
                if direction in {"providers", "both"}:
                    transitions.extend(
                        (edge.provider, edge, "consumer_to_provider")
                        for edge in self._providers.get(current, ())
                    )
                if direction in {"consumers", "both"}:
                    transitions.extend(
                        (edge.consumer, edge, "provider_to_consumer")
                        for edge in self._consumers.get(current, ())
                    )
                transitions.sort(key=lambda row: (row[0], row[2], row[1].provenance_source))
                for neighbor, edge, traversal in transitions:
                    if (edge.confidence is not None and edge.confidence < float(min_edge_confidence)) or neighbor in visited:
                        continue
                    visited.add(neighbor)
                    step = DependencyPathStep(
                        consumer=edge.consumer,
                        provider=edge.provider,
                        traversal=traversal,
                        provenance_source=edge.provenance_source,
                        confidence=edge.confidence,
                        observation_count=edge.observation_count,
                        metadata=edge.metadata,
                    )
                    next_services = (*service_path, neighbor)
                    next_edges = (*step_path, step)
                    path = DependencyPath(seed, next_services, next_edges)
                    paths_by_service.setdefault(neighbor, []).append(path)
                    queue.append((neighbor, next_services, next_edges))

        ordered_services = sorted(
            paths_by_service,
            key=lambda service: (
                min(len(path.edges) for path in paths_by_service[service]),
                service,
            ),
        )
        omitted = max(0, len(ordered_services) - max_services)
        ordered_services = ordered_services[:max_services]
        expanded = tuple(
            ExpandedService(
                service=service,
                paths=tuple(
                    sorted(
                        paths_by_service[service],
                        key=lambda path: (len(path.edges), path.seed_service, path.service_path),
                    )
                ),
            )
            for service in ordered_services
        )
        return tuple(seeds), matched, unmatched, expanded, omitted


def retrieve_dependency_context(
    retriever: HybridEventRetriever,
    query: str,
    seed_hits: Sequence[RetrievalHit],
    dependency_index: ServiceDependencyIndex,
    *,
    direction: GraphDirection = "providers",
    max_hops: int = 1,
    top_k_per_service: int = 3,
    min_edge_confidence: float = 0.0,
    max_services: int = 20,
    severities: Iterable[str] | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    service_aliases: Mapping[str, str] | None = None,
) -> DependencyExpansionResult:
    """Retrieve same-query events from services related to initial seed hits.

    Dependency expansion is returned separately from the primary ranking. It
    does not alter the base hit scores, assign evidence polarity, or claim a
    dependency path proves causality. Service names are matched exactly unless
    the caller supplies an explicit alias mapping for seed services.
    """
    if not isinstance(retriever, HybridEventRetriever):
        raise TypeError("retriever must be a HybridEventRetriever")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-blank string")
    if isinstance(top_k_per_service, bool) or not isinstance(top_k_per_service, int) or top_k_per_service < 1:
        raise ValueError("top_k_per_service must be a positive integer")
    if not isinstance(seed_hits, Sequence) or any(not isinstance(hit, RetrievalHit) for hit in seed_hits):
        raise TypeError("seed_hits must be a sequence of RetrievalHit values")

    seed_services = tuple(
        dict.fromkeys(
            hit.event.service.strip()
            for hit in seed_hits
            if isinstance(hit.event.service, str) and hit.event.service.strip()
        )
    )
    aliases: dict[str, str] = {}
    if service_aliases is not None:
        if not isinstance(service_aliases, Mapping):
            raise TypeError("service_aliases must be a mapping of log service names to graph service names")
        for alias, canonical in service_aliases.items():
            if (
                not isinstance(alias, str) or not alias.strip()
                or not isinstance(canonical, str) or not canonical.strip()
                or alias != alias.strip() or canonical != canonical.strip()
            ):
                raise ValueError("service aliases must contain non-blank, trimmed string names")
            if alias == canonical:
                raise ValueError(f"service alias {alias!r} cannot map to itself")
            if canonical not in dependency_index.nodes:
                raise ValueError(
                    f"service alias target {canonical!r} is not present in the dependency graph"
                )
            aliases[alias] = canonical
        chained = sorted(alias for alias, canonical in aliases.items() if canonical in aliases)
        if chained:
            raise ValueError(f"service alias chains are not supported: {chained}")

    resolved_by_original = {service: aliases.get(service, service) for service in seed_services}
    resolved_seeds = tuple(dict.fromkeys(resolved_by_original.values()))
    _, matched_resolved, unmatched_resolved, expanded_services, omitted = dependency_index.expand(
        resolved_seeds,
        direction=direction,
        max_hops=max_hops,
        min_edge_confidence=min_edge_confidence,
        max_services=max_services,
    )
    matched_resolved_set = set(matched_resolved)
    matched = tuple(
        original for original in seed_services
        if resolved_by_original[original] in matched_resolved_set
    )
    unmatched = tuple(
        original for original in seed_services
        if resolved_by_original[original] in set(unmatched_resolved)
    )
    aliases_applied = {
        original: resolved_by_original[original]
        for original in seed_services
        if original in aliases and resolved_by_original[original] in matched_resolved_set
    }

    service_names = [item.service for item in expanded_services]
    if service_names:
        # One call encodes the query once and applies an exact per-service cap.
        raw_hits = retriever.search(
            query,
            top_k=top_k_per_service * len(service_names),
            top_k_per_service=top_k_per_service,
            services=service_names,
            severities=severities,
            start_time=start_time,
            end_time=end_time,
        )
    else:
        raw_hits = []

    paths_by_service = {item.service: item.paths for item in expanded_services}
    graph_hits = tuple(
        GraphExpandedHit(hit=hit, paths=paths_by_service.get(hit.event.service or "", ()))
        for hit in raw_hits
    )
    return DependencyExpansionResult(
        direction=direction,
        max_hops=max_hops,
        seed_services=seed_services,
        matched_seed_services=matched,
        unmatched_seed_services=unmatched,
        expanded_services=expanded_services,
        omitted_expanded_service_count=omitted,
        hits=graph_hits,
        seed_aliases_applied=aliases_applied,
        graph_provenance_sources=dependency_index.provenance_sources,
    )


_ERROR_SEVERITY_LABELS = frozenset({"error", "err", "critical", "fatal", "alert", "emergency"})
_ERROR_MESSAGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("error", re.compile(r"\berrors?\b", re.IGNORECASE)),
    ("failed", re.compile(r"\bfail(?:ed|ure|ures)?\b", re.IGNORECASE)),
    ("exception", re.compile(r"\bexceptions?\b", re.IGNORECASE)),
    ("timeout", re.compile(r"\btime(?:d)?\s*out\b|\btimeouts?\b", re.IGNORECASE)),
    ("unavailable", re.compile(r"\bunavailable\b", re.IGNORECASE)),
    ("refused", re.compile(r"\brefused\b", re.IGNORECASE)),
    ("fatal", re.compile(r"\bfatal\b", re.IGNORECASE)),
    ("panic", re.compile(r"\bpanic(?:ked)?\b", re.IGNORECASE)),
    ("crash", re.compile(r"\bcrash(?:ed|es)?\b", re.IGNORECASE)),
    ("connection_reset", re.compile(r"\bconnection reset\b", re.IGNORECASE)),
    ("deadline_exceeded", re.compile(r"\bdeadline exceeded\b", re.IGNORECASE)),
)


def _error_indicator(event: Any) -> dict[str, Any]:
    """Return transparent heuristic error markers without changing retrieval scores."""
    severity = event.severity if isinstance(event.severity, str) else None
    normalized_severity = severity.strip().casefold() if severity else ""
    severity_match = normalized_severity in _ERROR_SEVERITY_LABELS
    message = event.message if isinstance(event.message, str) else ""
    message_matches = [label for label, pattern in _ERROR_MESSAGE_PATTERNS if pattern.search(message)]
    indicators = []
    if severity_match:
        indicators.append(f"severity:{normalized_severity}")
    indicators.extend(f"message:{label}" for label in message_matches)
    return {
        "matched": bool(indicators),
        "indicators": indicators,
        "classification": "error_indicator" if indicators else "context_only",
        "note": "Heuristic surface indicator only; not a verified failure or causal finding.",
    }


def dependency_expansion_to_dict(
    result: DependencyExpansionResult,
    *,
    max_hits: int | None = None,
    error_only: bool = False,
    collapse_duplicates: bool = False,
    duplicate_window_seconds: float = 2.0,
) -> dict[str, Any]:
    """Serialize graph context with optional filtering and display compression.

    These controls affect only the graph-expanded display payload. They do not
    modify the primary retrieval ranking, underlying event index, dependency
    graph, or event evidence. Error-only matching is deliberately heuristic.
    """
    if max_hits is not None and (
        isinstance(max_hits, bool) or not isinstance(max_hits, int) or max_hits < 1
    ):
        raise ValueError("max_hits must be a positive integer or None")
    if not isinstance(error_only, bool):
        raise TypeError("error_only must be a boolean")
    if not isinstance(collapse_duplicates, bool):
        raise TypeError("collapse_duplicates must be a boolean")
    if (
        isinstance(duplicate_window_seconds, bool)
        or not isinstance(duplicate_window_seconds, (int, float))
        or not math.isfinite(duplicate_window_seconds)
        or duplicate_window_seconds < 0
    ):
        raise ValueError("duplicate_window_seconds must be a finite non-negative number")

    def path_payload(path: DependencyPath) -> dict[str, Any]:
        return {
            "seed_service": path.seed_service,
            "service_path": list(path.service_path),
            "edges": [
                {
                    "consumer": step.consumer,
                    "provider": step.provider,
                    "traversal": step.traversal,
                    "provenance_source": step.provenance_source,
                    "confidence": step.confidence,
                    "observation_count": step.observation_count,
                    "metadata": dict(step.metadata),
                }
                for step in path.edges
            ],
        }

    def hit_payload(item: GraphExpandedHit) -> dict[str, Any]:
        event = item.hit.event
        return {
            "event_id": event.event_id,
            "service": event.service,
            "severity": event.severity,
            "timestamp_iso": event.timestamp_iso,
            "source_file": event.source_file,
            "line_number": event.line_number,
            "message": event.message,
            "retrieval_score": item.hit.retrieval_score,
            "lexical_score": item.hit.lexical_score,
            "semantic_score": item.hit.semantic_score,
            "lexical_rank": item.hit.lexical_rank,
            "semantic_rank": item.hit.semantic_rank,
            "retrieval_sources": list(item.hit.retrieval_sources),
            "error_indicator": _error_indicator(event),
            "dependency_paths": [path_payload(path) for path in item.paths],
        }

    raw_items = list(result.hits)
    error_items = [item for item in raw_items if _error_indicator(item.hit.event)["matched"]]
    eligible_items = error_items if error_only else raw_items

    # Group by the same conservative signature used by base-hit duplicate
    # grouping. Merge paths at group level so no provenance is discarded.
    display_rows: list[dict[str, Any]]
    duplicate_group_count = 0
    if collapse_duplicates:
        groups = group_duplicate_hits(
            [item.hit for item in eligible_items],
            window_seconds=float(duplicate_window_seconds),
        )
        item_by_id = {item.hit.event.event_id: item for item in eligible_items}
        display_rows = []
        duplicate_group_count = len(groups)
        for group in groups:
            members = [item_by_id[hit.event.event_id] for hit in group.members]
            member_payloads = [hit_payload(item) for item in members]
            representative = dict(member_payloads[0])
            merged_paths: list[dict[str, Any]] = []
            seen_paths: set[str] = set()
            for member_payload in member_payloads:
                for path in member_payload["dependency_paths"]:
                    key = json.dumps(path, sort_keys=True, ensure_ascii=False)
                    if key not in seen_paths:
                        seen_paths.add(key)
                        merged_paths.append(path)
            representative.update(
                {
                    "occurrence_count": group.occurrence_count,
                    "member_event_ids": list(group.event_ids),
                    "first_seen": group.first_seen,
                    "last_seen": group.last_seen,
                    "members": member_payloads,
                    "dependency_paths": merged_paths,
                    "group_score_policy": "representative_member_only; occurrence_count does not boost relevance",
                }
            )
            display_rows.append(representative)
    else:
        display_rows = [hit_payload(item) for item in eligible_items]

    uncapped_count = len(display_rows)
    omitted_by_cap = max(0, uncapped_count - max_hits) if max_hits is not None else 0
    if max_hits is not None:
        display_rows = display_rows[:max_hits]

    return {
        "enabled": True,
        "direction": result.direction,
        "max_hops": result.max_hops,
        "seed_services": list(result.seed_services),
        "matched_seed_services": list(result.matched_seed_services),
        "unmatched_seed_services": list(result.unmatched_seed_services),
        "expanded_services": [
            {"service": item.service, "paths": [path_payload(path) for path in item.paths]}
            for item in result.expanded_services
        ],
        "omitted_expanded_service_count": result.omitted_expanded_service_count,
        "expanded_hit_count": len(raw_items),
        "error_indicator_hit_count": len(error_items),
        "filtered_out_hit_count": len(raw_items) - len(eligible_items),
        "displayed_hit_count": len(display_rows),
        "omitted_display_row_count_by_cap": omitted_by_cap,
        "result_controls": {
            "error_only": error_only,
            "max_hits": max_hits,
            "collapse_duplicates": collapse_duplicates,
            "duplicate_window_seconds": float(duplicate_window_seconds),
            "duplicate_group_count_before_cap": duplicate_group_count if collapse_duplicates else None,
            "policy": (
                "Error-only mode retains events with an error-like severity or a conservative message keyword. "
                "This is a heuristic filter, not a verified failure classification."
                if error_only
                else "All retrieved graph context is retained; error indicators are annotated but not used to rerank."
            ),
        },
        "hits": display_rows,
        "seed_aliases_applied": dict(result.seed_aliases_applied),
        "graph_provenance_sources": list(result.graph_provenance_sources),
        "interpretation_note": (
            "Dependency paths describe service relationships from the selected graph source; "
            "even trace parent-child relationships establish service-call structure, not root cause or proof of causality. "
            "Only explicitly supplied seed aliases are applied. Graph-expanded hits remain separate from the primary ranking. "
            "Error indicators are heuristic annotations; dependency call counts do not alter relevance scores."
        ),
    }

