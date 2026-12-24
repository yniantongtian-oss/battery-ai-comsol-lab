import hashlib
from pathlib import Path

import pytest

from battery_lab.target_cell import (
    evidence_readiness,
    load_target_cell_spec,
    validate_target_cell_spec,
)

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = b"\xff\x00\r\nraw evidence\r\n"


@pytest.fixture
def spec(tmp_path):
    target = load_target_cell_spec(ROOT / "configs" / "target_cell_lgm50_reference.yaml")
    target["reference_simulation"] = str(ROOT / target["reference_simulation"])
    (tmp_path / "evidence.bin").write_bytes(PAYLOAD)
    target["evidence"]["datasheet"] = {
        "status": "available",
        "path": "evidence.bin",
        "sha256": hashlib.sha256(PAYLOAD).hexdigest(),
    }
    return target


@pytest.mark.parametrize("status", ["available", "validated"])
def test_checks_exact_bytes_and_detects_later_changes(spec, tmp_path, status):
    item = spec["evidence"]["datasheet"]
    item["status"] = status
    path = tmp_path / item["path"]
    if status == "validated":
        item["path"] = str(path)
        item["sha256"] = item["sha256"].upper()
    assert validate_target_cell_spec(spec, root=tmp_path) == []

    path.write_bytes(PAYLOAD + b"!")
    errors = validate_target_cell_spec(spec, root=tmp_path)
    assert any("evidence.datasheet.sha256 mismatch" in error for error in errors)


@pytest.mark.parametrize("digest", [None, 42, "a" * 63, "g" * 64, "a" * 63 + " "])
def test_digest_must_be_hex_even_without_a_root(spec, digest):
    spec["evidence"]["datasheet"]["sha256"] = digest
    assert any("evidence.datasheet.sha256" in error for error in validate_target_cell_spec(spec))


@pytest.mark.parametrize("path", [None, "  ", ["file"], "bad\x00path", 7])
def test_invalid_evidence_paths_return_errors(spec, tmp_path, path):
    spec["evidence"]["datasheet"]["path"] = path
    errors = validate_target_cell_spec(spec, root=tmp_path)
    assert any("evidence.datasheet.path" in error for error in errors)


@pytest.mark.parametrize("path, reason", [(".", "regular file"), ("missing.bin", "does not exist")])
def test_only_check_files_when_root_is_supplied(spec, tmp_path, path, reason):
    spec["evidence"]["datasheet"]["path"] = str(tmp_path / path)
    assert validate_target_cell_spec(spec) == []
    errors = validate_target_cell_spec(spec, root=tmp_path)
    assert any("evidence.datasheet.path" in error and reason in error for error in errors)


def test_unreadable_evidence_returns_validation_error(spec, tmp_path, monkeypatch):
    def denied(*args, **kwargs):
        raise PermissionError("access denied")

    monkeypatch.setattr(Path, "open", denied)
    errors = validate_target_cell_spec(spec, root=tmp_path)
    assert any("evidence.datasheet.path cannot be read" in error for error in errors)


@pytest.mark.parametrize("evidence", [None, {"datasheet": []}, {"datasheet": {"status": []}}])
def test_malformed_evidence_is_reported_without_crashing_readiness(spec, evidence):
    spec["evidence"] = evidence
    assert validate_target_cell_spec(spec)
    assert evidence_readiness(spec)["datasheet"] in {"missing", "invalid"}
