from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict

import numpy as np
import pandas as pd

from .numbers import finite_float
from .validation import compare_series

DEFAULT_SIGNALS = ("voltage_V", "temperature_K")


def _prepare(frame: pd.DataFrame, time_column: str, signals: tuple[str, ...]) -> pd.DataFrame:
    if time_column not in frame:
        raise ValueError(f"missing time column: {time_column}")
    # Convert before averaging duplicates so numeric strings survive mixed CSV columns.
    columns = [time_column, *(name for name in signals if name in frame)]
    out = frame[columns].apply(pd.to_numeric, errors="coerce").astype(float)
    out = out.where(np.isfinite(out)).dropna(subset=[time_column])
    if out.empty:
        raise ValueError("no finite time samples")
    if out[time_column].duplicated().any():
        return out.groupby(time_column, as_index=False).mean()
    return out.sort_values(time_column)


def _score_signal(
    t_ref: np.ndarray,
    y_ref: np.ndarray,
    t_cand: np.ndarray,
    y_cand: np.ndarray,
    max_gap_s: float | None,
) -> dict[str, object]:
    finite = np.isfinite(y_cand)
    times = t_cand[finite]
    if times.size == 0:
        return {"status": "insufficient_finite_data", "samples": 0}

    # The table overlap can be wider than the finite span of this signal.
    valid = np.isfinite(y_ref) & (t_ref >= times[0]) & (t_ref <= times[-1])
    t, y = t_ref[valid], y_ref[valid]
    right = np.searchsorted(times, t)
    exact = times[right] == t
    if max_gap_s is not None:
        # Exact matches remain usable even when adjacent samples are far apart.
        left = np.maximum(right - 1, 0)
        keep = exact | (times[right] - times[left] <= max_gap_s)
        t, y, exact = t[keep], y[keep], exact[keep]
    if len(t) < 2:
        return {"status": "insufficient_finite_data", "samples": len(t)}

    interp = np.interp(t, times, y_cand[finite])
    return {
        "status": "ok",
        **asdict(compare_series(y, interp)),
        "samples": len(t),
        "interpolated_samples": int((~exact).sum()),
        "scored_time_s": [float(t[0]), float(t[-1])],
    }


def compare_result_tables(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    *,
    signals: Iterable[str] = DEFAULT_SIGNALS,
    time_column: str = "time_s",
    max_gap_s: float | None = None,
) -> dict[str, object]:
    """Score on finite reference samples within each candidate signal's time span.

    Optionally limit the interval between adjacent finite candidate observations
    used for interpolation. Exact time matches are independent of the gap limit.
    """
    if max_gap_s is not None:
        max_gap_s = finite_float(max_gap_s)
        if max_gap_s <= 0:
            raise ValueError("max_gap_s must be positive")
    names = tuple(dict.fromkeys(signals))
    if not names or time_column in names:
        raise ValueError("request at least one signal distinct from the time column")
    ref = _prepare(reference, time_column, names)
    cand = _prepare(candidate, time_column, names)

    start = max(float(ref[time_column].min()), float(cand[time_column].min()))
    stop = min(float(ref[time_column].max()), float(cand[time_column].max()))
    if stop <= start:
        raise ValueError("reference and candidate time ranges do not overlap")

    ref_overlap = ref.loc[ref[time_column].between(start, stop)]
    if len(ref_overlap) < 2:
        raise ValueError("fewer than two reference samples in the overlap window")

    t_ref = ref_overlap[time_column].to_numpy()
    t_cand = cand[time_column].to_numpy()
    signal_reports: dict[str, dict[str, object]] = {}
    for signal in names:
        if signal not in ref_overlap or signal not in cand:
            signal_reports[signal] = {"status": "missing"}
            continue
        signal_reports[signal] = _score_signal(
            t_ref, ref_overlap[signal].to_numpy(), t_cand, cand[signal].to_numpy(), max_gap_s
        )

    return {
        "time_overlap_s": [start, stop],
        "reference_samples": len(ref_overlap),
        "candidate_samples": len(cand),
        "max_gap_s": max_gap_s,
        "signals": signal_reports,
    }
