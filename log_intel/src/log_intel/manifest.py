"""Run manifest: provenance, hashes, versions + verification."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

MANIFEST_VERSION = "1.0"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git_sha(start_dir: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=start_dir, capture_output=True,
                             text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        return None


def software_versions() -> Dict[str, Optional[str]]:
    v: Dict[str, Optional[str]] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "sklearn", "yaml", "sentence_transformers"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            v[mod] = None
    return v


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def hash_artifacts(out_dir: str, names: List[str]) -> Dict[str, str]:
    return {n: sha256_file(os.path.join(out_dir, n)) for n in sorted(names)}


def _safe_inside(base: str, rel: str) -> Optional[str]:
    if os.path.isabs(rel):
        return None
    full = os.path.realpath(os.path.join(base, rel))
    base_real = os.path.realpath(base)
    return full if full == base_real or full.startswith(base_real + os.sep) else None


def verify_manifest(manifest_path: str) -> Dict[str, Any]:
    """Check artifact hashes; reject path escapes and malformed manifests cleanly."""
    result: Dict[str, Any] = {"ok": False, "errors": [], "checked": 0}
    try:
        with open(manifest_path, encoding="utf-8") as fh:
            man = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        result["errors"].append(f"cannot read manifest: {exc}")
        return result
    arts = man.get("artifacts") if isinstance(man, dict) else None
    if not isinstance(arts, dict):
        result["errors"].append("manifest has no 'artifacts' mapping")
        return result
    base = os.path.dirname(os.path.abspath(manifest_path))
    for rel, digest in arts.items():
        full = _safe_inside(base, rel) if isinstance(rel, str) else None
        if full is None:
            result["errors"].append(f"artifact path escapes run directory: {rel!r}")
            continue
        if not os.path.isfile(full):
            result["errors"].append(f"missing artifact: {rel}")
            continue
        result["checked"] += 1
        if sha256_file(full) != digest:
            result["errors"].append(f"hash mismatch: {rel}")
    result["ok"] = not result["errors"]
    return result
