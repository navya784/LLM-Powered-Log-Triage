"""Dataset and ground-truth label loader/auditor for RCA evaluation fixtures."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluation.schemas import IncidentCase, RCADatasetFixture, SplitName


@dataclass(frozen=True)
class LabelAuditReport:
    """Summary of ground-truth label quality, class balance, and split counts."""

    dataset_name: str
    dataset_version: str
    is_synthetic: bool
    dataset_sha256: str
    n_cases: int
    split_counts: dict[str, int]
    root_cause_service_counts: dict[str, int]
    fault_type_counts: dict[str, int]
    n_cases_with_event_id_label: int


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_rca_fixture(
    path: str | Path,
    *,
    split: SplitName | None = None,
) -> tuple[RCADatasetFixture, LabelAuditReport]:
    """Load and validate an RCA dataset fixture and return its label audit report."""
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"RCA fixture file does not exist: {source}")
    try:
        raw: Any = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in RCA fixture {source}: {exc.msg}") from exc

    fixture = RCADatasetFixture.model_validate(raw)
    if split is not None:
        filtered = [case for case in fixture.cases if case.split == split]
        if not filtered:
            raise ValueError(f"no cases found for split={split!r} in {source}")
        fixture = fixture.model_copy(update={"cases": filtered})

    audit = audit_rca_labels(fixture, dataset_sha256=_sha256_file(source))
    return fixture, audit


def audit_rca_labels(
    fixture: RCADatasetFixture,
    *,
    dataset_sha256: str = "",
) -> LabelAuditReport:
    """Compute label distribution, split counts, and coverage for a validated fixture."""
    split_counts = dict(sorted(Counter(case.split for case in fixture.cases).items()))
    service_counts = dict(
        sorted(Counter(case.root_cause_service for case in fixture.cases).items())
    )
    fault_counts = dict(
        sorted(
            Counter(
                case.fault_type if case.fault_type is not None else "unspecified"
                for case in fixture.cases
            ).items()
        )
    )
    n_with_event_id = sum(
        1 for case in fixture.cases if case.root_cause_event_id is not None
    )
    return LabelAuditReport(
        dataset_name=fixture.dataset_name,
        dataset_version=fixture.dataset_version,
        is_synthetic=fixture.is_synthetic,
        dataset_sha256=dataset_sha256,
        n_cases=len(fixture.cases),
        split_counts=split_counts,
        root_cause_service_counts=service_counts,
        fault_type_counts=fault_counts,
        n_cases_with_event_id_label=n_with_event_id,
    )
