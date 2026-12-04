"""Evaluation metrics with explicit denominators and input validation.

These utilities measure clustering agreement, evidence-package/reference
integrity, RCA ranking (when ranked predictions and root-cause labels exist),
and latency. They do not infer causality and do not generate model predictions.

Clustering scores require semantic ground-truth labels. RCA ranking scores require
incident-level root-cause labels. Passing tests or validating evidence structures
is not a substitute for either form of ground truth.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from statistics import mean, median
from typing import Any

from sklearn.metrics import (
    adjusted_rand_score,
    homogeneity_completeness_v_measure,
    normalized_mutual_info_score,
)


def _string_sequence(values: Sequence[str], name: str, *, allow_empty: bool = True) -> list[str]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of strings, not a single string")
    result = list(values)
    if not allow_empty and not result:
        raise ValueError(f"{name} must not be empty")
    for index, value in enumerate(result):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name}[{index}] must be a non-blank string")
        if value != value.strip():
            raise ValueError(f"{name}[{index}] must not have surrounding whitespace")
    return result


def _purity(clusters: Sequence[str], labels: Sequence[str]) -> float:
    by_cluster: dict[str, Counter[str]] = {}
    for cluster_id, label in zip(clusters, labels):
        by_cluster.setdefault(cluster_id, Counter())[label] += 1
    return sum(max(counts.values()) for counts in by_cluster.values()) / len(labels)


def clustering_quality(
    ground_truth_labels: Sequence[str],
    predicted_cluster_ids: Sequence[str],
    *,
    noise_label: str | None = "noise",
) -> dict[str, Any]:
    """Score predicted clusters against available ground-truth grouping labels.

    ``noise_label`` points are treated as singleton clusters for ARI/NMI and the
    purity score, matching the project's existing ``score_partition`` convention.
    ``noise_coverage`` and ``purity_excluding_noise`` are reported separately so
    a method cannot hide a large noise fraction behind a high conditional score.
    Missing labels must be filtered by the caller and their coverage reported.
    """
    truth = _string_sequence(ground_truth_labels, "ground_truth_labels")
    predicted = _string_sequence(predicted_cluster_ids, "predicted_cluster_ids")
    if len(truth) != len(predicted):
        raise ValueError("ground_truth_labels and predicted_cluster_ids must have equal length")
    if noise_label is not None and (not isinstance(noise_label, str) or not noise_label.strip()):
        raise ValueError("noise_label must be a non-blank string or None")
    n = len(truth)
    if n == 0:
        return {
            "n_events": 0,
            "n_labels": 0,
            "n_clusters": 0,
            "adjusted_rand_index": None,
            "normalized_mutual_info": None,
            "homogeneity": None,
            "completeness": None,
            "v_measure": None,
            "purity": None,
            "noise_coverage": None,
            "purity_excluding_noise": None,
        }

    # Choose a private string namespace that cannot collide with caller labels.
    # This matters when noise points are scored as singleton clusters.
    private_prefix = "__evaluation_noise_singleton__"
    while any(cluster.startswith(private_prefix) for cluster in predicted):
        private_prefix = "_" + private_prefix
    evaluated_clusters = [
        f"{private_prefix}{index}"
        if noise_label is not None and cluster == noise_label
        else cluster
        for index, cluster in enumerate(predicted)
    ]
    homogeneity, completeness, v_measure = homogeneity_completeness_v_measure(
        truth, evaluated_clusters
    )
    non_noise_pairs = [
        (cluster, label)
        for cluster, label in zip(predicted, truth)
        if noise_label is None or cluster != noise_label
    ]
    n_non_noise = len(non_noise_pairs)
    non_noise_purity = (
        _purity(
            [cluster for cluster, _ in non_noise_pairs],
            [label for _, label in non_noise_pairs],
        )
        if n_non_noise
        else None
    )
    return {
        "n_events": n,
        "n_labels": len(set(truth)),
        "n_clusters": len(set(evaluated_clusters)),
        "adjusted_rand_index": float(adjusted_rand_score(truth, evaluated_clusters)),
        "normalized_mutual_info": float(normalized_mutual_info_score(truth, evaluated_clusters)),
        "homogeneity": float(homogeneity),
        "completeness": float(completeness),
        "v_measure": float(v_measure),
        "purity": float(_purity(evaluated_clusters, truth)),
        "noise_coverage": n_non_noise / n if noise_label is not None else 1.0,
        "purity_excluding_noise": float(non_noise_purity) if non_noise_purity is not None else None,
    }


def event_reference_integrity(
    referenced_event_ids: Iterable[str], known_event_ids: Iterable[str]
) -> dict[str, Any]:
    """Measure whether referenced event IDs resolve against a canonical event set.

    Duplicate references are counted as individual references: the denominator is
    the number of reference occurrences, not the number of unique IDs.
    """
    if isinstance(referenced_event_ids, (str, bytes)):
        raise TypeError("referenced_event_ids must be an iterable of IDs, not a single string")
    if isinstance(known_event_ids, (str, bytes)):
        raise TypeError("known_event_ids must be an iterable of IDs, not a single string")
    references = list(referenced_event_ids)
    known = set(_string_sequence(list(known_event_ids), "known_event_ids"))
    unknown: list[str] = []
    valid_count = 0
    for index, value in enumerate(references):
        if isinstance(value, str) and value.strip() and value == value.strip() and value in known:
            valid_count += 1
        else:
            if isinstance(value, str):
                unknown.append(value)
            else:
                unknown.append(f"<invalid-type:{type(value).__name__}>@{index}")
    total = len(references)
    missing_count = total - valid_count
    return {
        "n_references": total,
        "n_valid_references": valid_count,
        "n_invalid_references": missing_count,
        "valid_event_reference_rate": valid_count / total if total else None,
        "missing_reference_rate": missing_count / total if total else None,
        "unknown_or_invalid_event_ids": sorted(set(unknown)),
    }


def package_validity_summary(valid_flags: Sequence[bool]) -> dict[str, Any]:
    """Summarize package-level validation outcomes with visible denominators."""
    flags = list(valid_flags)
    for index, flag in enumerate(flags):
        if type(flag) is not bool:
            raise TypeError(f"valid_flags[{index}] must be bool")
    valid_count = sum(flags)
    total = len(flags)
    return {
        "n_packages_evaluated": total,
        "n_valid_packages": valid_count,
        "n_invalid_packages": total - valid_count,
        "valid_package_rate": valid_count / total if total else None,
    }


def evidence_package_integrity(
    packages: Iterable[Any], known_event_ids: Iterable[str]
) -> dict[str, Any]:
    """Validate evidence packages and measure ID references against the event store.

    ``packages`` may contain ``EvidencePackage`` instances or their JSON-compatible
    mappings. Pydantic schema/cross-field validation is applied to mappings. Event
    existence is checked separately because an otherwise schema-valid package can
    still refer to an ID absent from the canonical event store.

    Validation errors are summarized by exception class only so this report does
    not accidentally persist log contents or sensitive validator values.
    """
    from pydantic import ValidationError
    from src.evidence.schemas import EvidencePackage

    if isinstance(packages, (str, bytes)):
        raise TypeError("packages must be an iterable of packages, not a single string")
    if isinstance(known_event_ids, (str, bytes)):
        raise TypeError("known_event_ids must be an iterable of IDs, not a single string")
    package_values = list(packages)
    known = set(_string_sequence(list(known_event_ids), "known_event_ids"))
    valid_packages = 0
    schema_valid_package_refs: list[str] = []
    relationships: list[tuple[str, str, str, str, str, str]] = []
    error_types: Counter[str] = Counter()
    package_reference_status: list[bool] = []
    unknown_ids: set[str] = set()

    for item in package_values:
        try:
            package = item if isinstance(item, EvidencePackage) else EvidencePackage.model_validate(item)
        except (ValidationError, TypeError, ValueError):
            error_types["schema_or_type_validation_error"] += 1
            package_reference_status.append(False)
            continue

        valid_packages += 1
        refs_for_package: list[str] = []
        for candidate in package.candidates:
            refs_for_package.extend([candidate.candidate_event_id, candidate.candidate.event_id])
            refs_for_package.extend(candidate.supporting_events)
            refs_for_package.extend(candidate.contradicting_events)
            for evidence in candidate.evidence_items:
                refs_for_package.extend([
                    evidence.source_event_id,
                    evidence.target_event_id,
                    evidence.candidate_event_id,
                    evidence.event_id,
                ])
                relationships.append((
                    evidence.candidate_event_id,
                    evidence.source_event_id,
                    evidence.target_event_id,
                    evidence.evidence_type.value,
                    evidence.polarity,
                    evidence.relation,
                ))
        schema_valid_package_refs.extend(refs_for_package)
        missing = {ref for ref in refs_for_package if ref not in known}
        unknown_ids.update(missing)
        package_reference_status.append(not missing)

    package_count = len(package_values)
    # Duplicate signatures preserve direction, candidate scope, type, polarity and
    # relation text. An intentional opposing-polarity item is not a duplicate.
    relationship_counts = Counter(relationships)
    duplicate_occurrences = sum(count - 1 for count in relationship_counts.values() if count > 1)
    reference_metrics = event_reference_integrity(schema_valid_package_refs, known)
    valid_store_packages = sum(package_reference_status)
    return {
        "n_packages_evaluated": package_count,
        "n_schema_valid_packages": valid_packages,
        "n_schema_invalid_packages": package_count - valid_packages,
        "schema_valid_package_rate": valid_packages / package_count if package_count else None,
        "n_packages_with_all_event_ids_in_store": valid_store_packages,
        "package_store_reference_rate": valid_store_packages / package_count if package_count else None,
        "event_references": reference_metrics,
        "n_relationship_records": len(relationships),
        "n_duplicate_relationship_occurrences": duplicate_occurrences,
        "duplicate_relationship_rate": (
            duplicate_occurrences / len(relationships) if relationships else None
        ),
        "unknown_event_ids": sorted(unknown_ids),
        "validation_error_types": dict(sorted(error_types.items())),
    }


def _normalise_truth_causes(value: str | Sequence[str], incident_index: int) -> set[str]:
    if isinstance(value, str):
        causes = [value]
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        causes = list(value)
    else:
        raise TypeError(f"ground_truth_causes[{incident_index}] must be a string or sequence of strings")
    if not causes:
        raise ValueError(f"ground_truth_causes[{incident_index}] must not be empty")
    validated = _string_sequence(causes, f"ground_truth_causes[{incident_index}]", allow_empty=False)
    if len(set(validated)) != len(validated):
        raise ValueError(f"ground_truth_causes[{incident_index}] contains duplicates")
    return set(validated)


def ranked_root_cause_metrics(
    ranked_predictions: Sequence[Sequence[str]],
    ground_truth_causes: Sequence[str | Sequence[str]],
    *,
    ks: Sequence[int] = (1, 3),
) -> dict[str, Any]:
    """Measure ranking quality against incident-level root-cause labels.

    Top-k accuracy is 1 when at least one labelled true cause occurs in the first
    k unique ranked candidates. Recall@k is the fraction of the incident's labelled
    true-cause set retrieved in the top k. For a single-label benchmark they match.
    Empty rankings contribute zero instead of being silently dropped.
    """
    if isinstance(ranked_predictions, (str, bytes)):
        raise TypeError("ranked_predictions must be a sequence of ranked candidate sequences")
    if isinstance(ground_truth_causes, (str, bytes)):
        raise TypeError("ground_truth_causes must be a sequence with one entry per incident")
    predictions = list(ranked_predictions)
    truth_values = list(ground_truth_causes)
    if len(predictions) != len(truth_values):
        raise ValueError("ranked_predictions and ground_truth_causes must have equal length")
    validated_ks: list[int] = []
    for index, k in enumerate(ks):
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"ks[{index}] must be a positive integer")
        if k not in validated_ks:
            validated_ks.append(k)
    if not validated_ks:
        raise ValueError("ks must contain at least one positive integer")

    total = len(predictions)
    hits_by_k = {k: 0 for k in validated_ks}
    recalls_by_k = {k: [] for k in validated_ks}
    reciprocal_ranks: list[float] = []
    exact_top1 = 0
    for index, (ranking_value, truth_value) in enumerate(zip(predictions, truth_values)):
        if isinstance(ranking_value, (str, bytes)):
            raise TypeError(f"ranked_predictions[{index}] must be a sequence, not a string")
        ranking = _string_sequence(list(ranking_value), f"ranked_predictions[{index}]")
        if len(set(ranking)) != len(ranking):
            raise ValueError(f"ranked_predictions[{index}] contains duplicate candidates")
        truths = _normalise_truth_causes(truth_value, index)
        first_rank = next((rank for rank, candidate in enumerate(ranking, start=1) if candidate in truths), None)
        reciprocal_ranks.append(1.0 / first_rank if first_rank is not None else 0.0)
        if ranking and ranking[0] in truths:
            exact_top1 += 1
        for k in validated_ks:
            found = set(ranking[:k]) & truths
            if found:
                hits_by_k[k] += 1
            recalls_by_k[k].append(len(found) / len(truths))

    def rate(numerator: int) -> float | None:
        return numerator / total if total else None

    return {
        "n_incidents": total,
        "top_1_accuracy": rate(exact_top1),
        "mean_reciprocal_rank": mean(reciprocal_ranks) if reciprocal_ranks else None,
        "top_k_accuracy": {str(k): rate(hits_by_k[k]) for k in validated_ks},
        "recall_at_k": {
            str(k): mean(recalls_by_k[k]) if recalls_by_k[k] else None for k in validated_ks
        },
        "evaluated_k": validated_ks,
    }


def latency_summary_ms(samples_ms: Sequence[float]) -> dict[str, Any]:
    """Return mean/median/p95 latency; empty inputs report nulls, not zero latency."""
    samples = list(samples_ms)
    numeric: list[float] = []
    for index, value in enumerate(samples):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"samples_ms[{index}] must be numeric")
        try:
            number = float(value)
        except (OverflowError, ValueError) as exc:
            raise ValueError(f"samples_ms[{index}] must be finite and non-negative") from exc
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"samples_ms[{index}] must be finite and non-negative")
        numeric.append(number)
    if not numeric:
        return {"n_samples": 0, "mean_ms": None, "median_ms": None, "p95_ms": None, "min_ms": None, "max_ms": None}
    sorted_values = sorted(numeric)
    # Nearest-rank p95: transparent and well-defined for small samples.
    p95_index = max(0, math.ceil(0.95 * len(sorted_values)) - 1)
    return {
        "n_samples": len(numeric),
        "mean_ms": mean(numeric),
        "median_ms": median(numeric),
        "p95_ms": sorted_values[p95_index],
        "min_ms": sorted_values[0],
        "max_ms": sorted_values[-1],
    }


def classification_metrics(
    ground_truth_labels: Sequence[str],
    predicted_labels: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute multiclass classification metrics with explicit None zero-division policy.

    Zero-division policy:
    - If a class has 0 predictions (``tp + fp == 0``), its precision is ``None``.
    - If a class has 0 ground-truth support (``tp + fn == 0``), its recall is ``None``.
    - If precision or recall is ``None``, its F1 is ``None``; if both are ``0.0``, F1 is ``0.0``.
    - Macro averages and balanced accuracy average only over classes with defined values
      and report ``n_classes_undefined`` so undefined classes are never hidden.
    """
    truth = _string_sequence(ground_truth_labels, "ground_truth_labels")
    predicted = _string_sequence(predicted_labels, "predicted_labels")
    if len(truth) != len(predicted):
        raise ValueError("ground_truth_labels and predicted_labels must have equal length")

    n = len(truth)
    if labels is not None:
        label_order = _string_sequence(labels, "labels", allow_empty=False)
        if len(set(label_order)) != len(label_order):
            raise ValueError("labels must not contain duplicates")
    else:
        label_order = sorted(set(truth) | set(predicted))

    if n == 0:
        return {
            "n_samples": 0,
            "labels": label_order,
            "accuracy": None,
            "balanced_accuracy": None,
            "macro_precision": None,
            "macro_recall": None,
            "macro_f1": None,
            "weighted_f1": None,
            "n_classes_undefined_f1": len(label_order),
            "per_class": {},
            "confusion_matrix": [[0 for _ in label_order] for _ in label_order],
        }

    index_by_label = {lbl: idx for idx, lbl in enumerate(label_order)}
    matrix = [[0 for _ in label_order] for _ in label_order]
    for t_lbl, p_lbl in zip(truth, predicted):
        if t_lbl in index_by_label and p_lbl in index_by_label:
            matrix[index_by_label[t_lbl]][index_by_label[p_lbl]] += 1

    correct = sum(1 for t_lbl, p_lbl in zip(truth, predicted) if t_lbl == p_lbl)
    accuracy = correct / n

    per_class: dict[str, dict[str, Any]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    weighted_f1_num = 0.0
    weighted_support = 0
    undefined_f1_count = 0

    for lbl in label_order:
        tp = sum(1 for t_lbl, p_lbl in zip(truth, predicted) if t_lbl == lbl and p_lbl == lbl)
        fp = sum(1 for t_lbl, p_lbl in zip(truth, predicted) if t_lbl != lbl and p_lbl == lbl)
        fn = sum(1 for t_lbl, p_lbl in zip(truth, predicted) if t_lbl == lbl and p_lbl != lbl)
        support = tp + fn
        pred_count = tp + fp

        prec: float | None = (tp / pred_count) if pred_count > 0 else None
        rec: float | None = (tp / support) if support > 0 else None
        if prec is None or rec is None:
            f1: float | None = None
            undefined_f1_count += 1
        elif (prec + rec) == 0.0:
            f1 = 0.0
        else:
            f1 = (2.0 * prec * rec) / (prec + rec)

        if prec is not None:
            precisions.append(prec)
        if rec is not None:
            recalls.append(rec)
        if f1 is not None:
            f1s.append(f1)
            if support > 0:
                weighted_f1_num += f1 * support
                weighted_support += support

        per_class[lbl] = {
            "support": support,
            "predicted_count": pred_count,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }

    return {
        "n_samples": n,
        "labels": label_order,
        "accuracy": accuracy,
        "balanced_accuracy": mean(recalls) if recalls else None,
        "macro_precision": mean(precisions) if precisions else None,
        "macro_recall": mean(recalls) if recalls else None,
        "macro_f1": mean(f1s) if f1s else None,
        "weighted_f1": (weighted_f1_num / weighted_support) if weighted_support > 0 else None,
        "n_classes_undefined_f1": undefined_f1_count,
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def rca_evaluation_metrics(
    predictions: Sequence[Any],
    cases: Sequence[Any],
    *,
    ks: Sequence[int] = (1, 3),
    known_event_ids_by_case: Mapping[str, Iterable[str]] | None = None,
) -> dict[str, Any]:
    """Evaluate IncidentPrediction objects aligned to IncidentCase ground truth.

    Failed, invalid_output, timeout, error, and missing predictions are NEVER
    dropped from the denominator: they contribute 0.0 to Top-k/MRR and are
    tracked separately from wrong (``status == "ok"``) predictions.
    """
    case_list = list(cases)
    pred_list = list(predictions)

    case_ids = [c.case_id for c in case_list]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("cases contains duplicate case_id values")

    pred_by_id: dict[str, Any] = {}
    for pred in pred_list:
        if pred.case_id in pred_by_id:
            raise ValueError(f"predictions contains duplicate case_id: {pred.case_id}")
        pred_by_id[pred.case_id] = pred

    extra_preds = sorted(set(pred_by_id) - set(case_ids))
    if extra_preds:
        raise ValueError(f"predictions contain unknown case_ids: {extra_preds}")

    n_incidents = len(case_list)
    if n_incidents == 0:
        return {
            "n_incidents": 0,
            "n_succeeded": 0,
            "n_wrong_top1": 0,
            "n_failed": 0,
            "n_invalid_output": 0,
            "n_timeout": 0,
            "n_error": 0,
            "n_missing": 0,
            "failed_prediction_rate": None,
            "invalid_prediction_rate": None,
            "schema_failure_rate": None,
            "top_1_accuracy": None,
            "top_k_accuracy": {str(k): None for k in ks},
            "recall_at_k": {str(k): None for k in ks},
            "mean_reciprocal_rank": None,
            "invalid_citation_rate": None,
            "n_citations_total": 0,
            "n_invalid_citations": 0,
        }

    ranked_lists: list[list[str]] = []
    truths: list[str] = []
    n_succeeded = 0
    n_wrong_top1 = 0
    n_invalid_output = 0
    n_timeout = 0
    n_error = 0
    n_missing = 0
    n_citations_total = 0
    n_invalid_citations = 0

    for case in case_list:
        truths.append(case.root_cause_service)
        pred = pred_by_id.get(case.case_id)
        if pred is None:
            n_missing += 1
            ranked_lists.append([])
            continue

        if pred.status == "ok":
            n_succeeded += 1
            ranking = list(pred.ranked_services)
            ranked_lists.append(ranking)
            if not ranking or ranking[0] != case.root_cause_service:
                n_wrong_top1 += 1
        elif pred.status == "invalid_output":
            n_invalid_output += 1
            ranked_lists.append([])
        elif pred.status == "timeout":
            n_timeout += 1
            ranked_lists.append([])
        else:
            n_error += 1
            ranked_lists.append([])

        if known_event_ids_by_case is not None and case.case_id in known_event_ids_by_case:
            known = set(known_event_ids_by_case[case.case_id])
            for cited_id in pred.cited_event_ids:
                n_citations_total += 1
                if cited_id not in known:
                    n_invalid_citations += 1

    ranking_scores = ranked_root_cause_metrics(ranked_lists, truths, ks=ks)
    n_failed = n_incidents - n_succeeded
    invalid_citation_rate = (
        (n_invalid_citations / n_citations_total)
        if (known_event_ids_by_case is not None and n_citations_total > 0)
        else None
    )

    return {
        "n_incidents": n_incidents,
        "n_succeeded": n_succeeded,
        "n_wrong_top1": n_wrong_top1,
        "n_failed": n_failed,
        "n_invalid_output": n_invalid_output,
        "n_timeout": n_timeout,
        "n_error": n_error,
        "n_missing": n_missing,
        "failed_prediction_rate": n_failed / n_incidents,
        "invalid_prediction_rate": n_invalid_output / n_incidents,
        "schema_failure_rate": n_invalid_output / n_incidents,
        "top_1_accuracy": ranking_scores["top_1_accuracy"],
        "top_k_accuracy": ranking_scores["top_k_accuracy"],
        "recall_at_k": ranking_scores["recall_at_k"],
        "mean_reciprocal_rank": ranking_scores["mean_reciprocal_rank"],
        "invalid_citation_rate": invalid_citation_rate,
        "n_citations_total": n_citations_total,
        "n_invalid_citations": n_invalid_citations,
    }


def efficiency_summary(
    predictions: Sequence[Any],
    *,
    stage_latencies_ms: Mapping[str, Sequence[float]] | None = None,
    n_llm_calls: int | None = None,
    retry_count: int | None = None,
    error_count: int | None = None,
) -> dict[str, Any]:
    """Summarize runtime, token usage, and cost without fabricating unavailable telemetry."""
    pred_list = list(predictions)
    latencies = [float(p.latency_ms) for p in pred_list]

    token_records = [p.token_usage for p in pred_list if p.token_usage is not None]
    n_measured_tokens = sum(1 for r in token_records if not r.is_estimated)
    n_estimated_tokens = sum(1 for r in token_records if r.is_estimated)

    input_vals = [r.input_tokens for r in token_records if r.input_tokens is not None]
    output_vals = [r.output_tokens for r in token_records if r.output_tokens is not None]
    total_vals = [r.total_tokens for r in token_records if r.total_tokens is not None]
    cost_vals = [r.estimated_cost_usd for r in token_records if r.estimated_cost_usd is not None]
    pricing_sources = sorted({r.pricing_source for r in token_records if r.pricing_source})

    stages: dict[str, Any] = {}
    if stage_latencies_ms is not None:
        for stage_name, samples in sorted(stage_latencies_ms.items()):
            stages[stage_name] = latency_summary_ms(list(samples))

    return {
        "n_predictions": len(pred_list),
        "end_to_end_latency_ms": latency_summary_ms(latencies),
        "stage_latencies_ms": stages,
        "n_llm_calls": n_llm_calls,
        "retry_count": retry_count,
        "error_count": error_count,
        "n_predictions_with_token_usage": len(token_records),
        "n_measured_token_records": n_measured_tokens,
        "n_estimated_token_records": n_estimated_tokens,
        "input_tokens_total": sum(input_vals) if input_vals else None,
        "output_tokens_total": sum(output_vals) if output_vals else None,
        "total_tokens_total": sum(total_vals) if total_vals else None,
        "n_predictions_with_cost": len(cost_vals),
        "estimated_cost_usd_total": sum(cost_vals) if cost_vals else None,
        "pricing_sources": pricing_sources,
    }
