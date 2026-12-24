import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from battery_lab.cli import build_parser
from battery_lab.cross_validation import compare_result_tables


def test_finite_coverage_is_signal_specific():
    ref = pd.DataFrame(
        {"time_s": [0, 1, 2, 3], "voltage_V": [4, 3, 2, 1], "temperature_K": [295] * 4}
    )
    cand = ref.copy()
    cand["voltage_V"] = [np.nan, 3, 2, np.inf]
    report = compare_result_tables(ref, cand)
    assert report["reference_samples"] == 4
    voltage = report["signals"]["voltage_V"]
    assert voltage["scored_time_s"] == [1.0, 2.0]
    assert voltage["samples"] == 2
    assert voltage["rmse"] == 0
    assert report["signals"]["temperature_K"]["samples"] == 4


@pytest.mark.parametrize("values", [[None, None, 2, 3], [None, 1, None, None], [None] * 4])
def test_never_score_one_or_zero_usable_matches(values):
    ref = pd.DataFrame({"time_s": [0, 1, 2, 3], "voltage_V": [0, 1, 2, None]})
    cand = ref.assign(voltage_V=values)
    result = compare_result_tables(ref, cand)["signals"]["voltage_V"]
    assert result["status"] == "insufficient_finite_data"
    assert result["samples"] < 2
    assert "rmse" not in result


def test_numeric_strings_and_invalid_cells_are_handled_before_averaging():
    ref = pd.DataFrame({"seconds": [0, 1, 2], "heat_W": [1, 2, 3]})
    cand = pd.DataFrame(
        {
            "seconds": ["2", "0", "0", "0", None],
            "heat_W": ["3", "0", "2", "invalid", "9"],
            "comment": ["x"] * 5,
        }
    )
    report = compare_result_tables(ref, cand, time_column="seconds", signals=iter(["heat_W"]))
    assert report["candidate_samples"] == 2
    assert report["signals"]["heat_W"]["rmse"] == 0
    assert report["signals"]["heat_W"]["interpolated_samples"] == 1


def test_gap_limit_keeps_endpoints_and_brackets_at_limit():
    ref = pd.DataFrame({"time_s": range(6), "voltage_V": [0, 1, 2, 30, 40, 5]})
    cand = ref.assign(voltage_V=[0, None, 2, np.nan, np.nan, 5])
    unrestricted = compare_result_tables(ref, cand)["signals"]["voltage_V"]
    assert unrestricted["samples"] == 6
    assert unrestricted["rmse"] > 0
    limited = compare_result_tables(ref, cand, max_gap_s=2)["signals"]["voltage_V"]
    assert limited["samples"] == 4
    assert limited["scored_time_s"] == [0, 5]
    assert limited["interpolated_samples"] == 1
    assert limited["rmse"] == 0


@pytest.mark.parametrize("limit", [True, 0, -1, np.inf, np.nan])
def test_gap_limit_requires_a_positive_finite_value(limit):
    frame = pd.DataFrame({"time_s": [0, 1]})
    with pytest.raises(ValueError):
        compare_result_tables(frame, frame, max_gap_s=limit)


def _compare(ref, cand, *extra):
    args = build_parser().parse_args(
        ["compare", "--reference", str(ref), "--candidate", str(cand), *extra]
    )
    return args.func(args)


def test_cli_prints_json_and_can_require_complete_reports(tmp_path, capsys):
    ref = tmp_path / "ref.csv"
    ref.write_text("time_s,voltage_V\n0,4\n1,3\n2,2\n", encoding="utf-8")
    cand = tmp_path / "cand.csv"
    cand.write_text("time_s,voltage_V\n0,4\n2,2\n", encoding="utf-8")
    assert _compare(ref, cand) == 0
    partial = json.loads(capsys.readouterr().out)
    assert partial["signals"]["temperature_K"]["status"] == "missing"
    assert _compare(ref, cand, "--signals", "voltage_V", "--require-all") == 0
    report = json.loads(capsys.readouterr().out)
    assert report["signals"]["voltage_V"]["samples"] == 3
    output = tmp_path / "results" / "report.json"
    assert _compare(ref, cand, "--max-gap-s", "1", "--out", str(output), "--require-all") == 1
    assert "temperature_K: missing" in capsys.readouterr().err
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["max_gap_s"] == 1
    assert report["signals"]["voltage_V"]["samples"] == 2
    assert report["signals"]["temperature_K"]["status"] == "missing"

    script = Path(__file__).resolve().parents[1] / "scripts" / "cross_validate_pybamm_comsol.py"
    legacy = tmp_path / "legacy.json"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--reference",
            str(ref),
            "--candidate",
            str(cand),
            "--out",
            str(legacy),
            "--max-gap-s",
            "1",
        ],
        check=True,
    )
    assert json.loads(legacy.read_text(encoding="utf-8")) == report


def test_cli_rejects_bad_input_without_overwriting_files(tmp_path, capsys):
    ref = tmp_path / "ref.csv"
    data = "time_s,voltage_V\n0,4\n1,3\n"
    ref.write_text(data, encoding="utf-8")
    assert _compare(ref, ref, "--out", str(ref)) == 1
    assert "must differ" in capsys.readouterr().err
    assert ref.read_text(encoding="utf-8") == data
    assert _compare(ref, tmp_path / "absent.csv") == 1
    assert "absent.csv" in capsys.readouterr().err
    assert _compare(ref, ref, "--signals", "time_s") == 1
    assert "time column" in capsys.readouterr().err
