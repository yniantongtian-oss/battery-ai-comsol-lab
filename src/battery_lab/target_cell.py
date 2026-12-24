from __future__ import annotations

import hashlib
import re
import stat
from pathlib import Path
from typing import Any

from .numbers import finite_float, strict_int
from .schema import load_yaml

_REQUIRED_EVIDENCE = (
    "datasheet",
    "capacity_reference",
    "ocv_soc",
    "hppc",
    "thermal",
)
_ALLOWED_STATUS = {"required", "available", "validated"}


def _validate_evidence(name: str, item: Any, base: Path | None) -> list[str]:
    if not isinstance(item, dict):
        return [f"missing evidence entry: {name}"]
    field = f"evidence.{name}"
    status = item.get("status")
    if not isinstance(status, str) or status not in _ALLOWED_STATUS:
        return [f"{field}.status must be one of {sorted(_ALLOWED_STATUS)}"]
    if status == "required":
        return []

    errors = []
    path = item.get("path")
    digest = item.get("sha256")
    if not isinstance(path, (str, Path)) or not str(path).strip() or "\x00" in str(path):
        errors.append(f"{field}.path required when status={status} (use a valid non-empty path)")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        errors.append(f"{field}.sha256 must be a 64-character hexadecimal digest")
    if errors or base is None:
        return errors

    data_path = base / path
    try:
        if not stat.S_ISREG(data_path.stat().st_mode):
            return [f"{field}.path must be a regular file: {path}"]
        with data_path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
    except FileNotFoundError:
        return [f"{field}.path does not exist: {path}"]
    except (OSError, ValueError) as exc:
        return [f"{field}.path cannot be read: {path} ({exc})"]
    if actual != digest.lower():
        return [f"{field}.sha256 mismatch: {path}"]
    return []


def validate_target_cell_spec(spec: dict[str, Any], *, root: str | Path | None = None) -> list[str]:
    """Validate a Phase-B target-cell definition without inventing missing evidence."""
    errors: list[str] = []
    for key in (
        "target_id",
        "cell_revision",
        "chemistry",
        "form_factor",
        "parameter_set",
        "reference_simulation",
    ):
        if not spec.get(key):
            errors.append(f"missing required field: {key}")

    base = Path(root) if root is not None else None
    reference = spec.get("reference_simulation")
    if reference and base is not None:
        ref_path = Path(str(reference))
        if not ref_path.is_absolute():
            ref_path = base / ref_path
        if not ref_path.exists():
            errors.append(f"reference_simulation does not exist: {reference}")

    evidence = spec.get("evidence")
    if not isinstance(evidence, dict):
        errors.append("evidence must be a mapping")
        evidence = {}

    for name in _REQUIRED_EVIDENCE:
        errors.extend(_validate_evidence(name, evidence.get(name), base))

    protocols = spec.get("protocols")
    if not isinstance(protocols, dict):
        errors.append("protocols must be a mapping")
    else:
        for name in _REQUIRED_EVIDENCE[1:]:
            if not protocols.get(name):
                errors.append(f"missing protocol id: {name}")

    replicates = spec.get("replicates", {})
    try:
        minimum = strict_int(replicates.get("minimum_per_condition", 0))
        if minimum < 1:
            errors.append("replicates.minimum_per_condition must be >= 1")
    except (AttributeError, TypeError, ValueError):
        errors.append("replicates.minimum_per_condition must be an integer >= 1")

    thresholds = spec.get("acceptance_thresholds", {})
    if not isinstance(thresholds, dict):
        errors.append("acceptance_thresholds must be a mapping")
    else:
        for name, value in thresholds.items():
            if value is None:
                continue
            try:
                number = finite_float(value)
                if number <= 0:
                    errors.append(f"acceptance_thresholds.{name} must be > 0 or null")
            except (TypeError, ValueError):
                errors.append(f"acceptance_thresholds.{name} must be numeric or null")

    return errors


def load_target_cell_spec(path: str | Path) -> dict[str, Any]:
    return load_yaml(Path(path))


def evidence_readiness(spec: dict[str, Any]) -> dict[str, str]:
    evidence = spec.get("evidence")
    readiness = {}
    for name in _REQUIRED_EVIDENCE:
        item = evidence.get(name) if isinstance(evidence, dict) else None
        status = item.get("status", "missing") if isinstance(item, dict) else "missing"
        readiness[name] = status if isinstance(status, str) else "invalid"
    return readiness
