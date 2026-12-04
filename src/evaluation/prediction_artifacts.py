"""I/O and integrity helpers shared by prediction and scoring stages."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_json(path: Path, description: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {description}: {type(exc).__name__}") from exc


def verify_prediction_bundle(predictions_path: str | Path) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Verify a frozen prediction file against its sibling manifest hashes."""
    prediction_file = Path(predictions_path).resolve()
    bundle_dir = prediction_file.parent
    manifest_path = bundle_dir / "prediction_manifest.json"
    payload = read_json(prediction_file, "frozen predictions")
    manifest = read_json(manifest_path, "prediction manifest")
    if not isinstance(payload, dict) or payload.get("prediction_mode") != "ground_truth_blind":
        raise ValueError("prediction file is not a ground-truth-blind prediction bundle")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("artifact_sha256"), dict):
        raise ValueError("prediction manifest has no artifact_sha256 mapping")
    expected = manifest["artifact_sha256"]
    relative_prediction = prediction_file.relative_to(bundle_dir).as_posix()
    if relative_prediction not in expected:
        raise ValueError("frozen predictions are not covered by prediction manifest hashes")
    for relative_path, expected_hash in expected.items():
        artifact = (bundle_dir / relative_path).resolve()
        if bundle_dir not in artifact.parents or not artifact.is_file():
            raise ValueError(f"prediction artifact is missing or escapes bundle: {relative_path}")
        if sha256_file(artifact) != expected_hash:
            raise ValueError(f"prediction artifact hash mismatch: {relative_path}")
    return payload, manifest, sha256_file(manifest_path)
