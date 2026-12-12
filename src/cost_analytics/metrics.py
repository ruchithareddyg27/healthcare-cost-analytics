"""Small, tested analytics helpers used by the notebooks."""

from __future__ import annotations

import numpy as np
import pandas as pd


def lorenz(values) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative share of members (x) against cumulative share of cost (y), sorted from cheapest to costliest."""
    v = np.sort(np.asarray(values, dtype=float))
    cum = np.cumsum(v)
    x = np.arange(0, v.size + 1) / v.size
    y = np.concatenate([[0.0], cum / cum[-1]])
    return x, y


def gini(values) -> float:
    """Gini coefficient from the Lorenz curve: 0 = everyone costs the same, 1 = one member has all the cost."""
    x, y = lorenz(values)
    return float(1 - 2 * np.trapezoid(y, x))


def top_share(values, top_fraction: float) -> float:
    """Share of total cost carried by the costliest ``top_fraction`` of members."""
    v = np.sort(np.asarray(values, dtype=float))[::-1]
    k = max(1, int(round(v.size * top_fraction)))
    return float(v[:k].sum() / v.sum())


def flag_readmissions(admissions: pd.DataFrame, window_days: int = 30) -> pd.DataFrame:
    """CMS-style index/readmission flags.

    Each admission is an *index* stay unless it began within ``window_days`` of the member's previous discharge,
    in which case it is a readmission and the previous stay gets ``readmitted_30d = True``. Stays that end in
    the last ``window_days`` of the data can't be judged and are marked ``eligible_index = False``.
    """
    df = admissions.sort_values(["member_id", "admit_date"]).copy()
    next_admit = df.groupby("member_id")["admit_date"].shift(-1)
    prev_discharge = df.groupby("member_id")["discharge_date"].shift(1)
    gap_to_next = (next_admit - df["discharge_date"]).dt.days
    gap_from_prev = (df["admit_date"] - prev_discharge).dt.days
    df["is_readmission"] = gap_from_prev.between(0, window_days)
    df["readmitted_30d"] = gap_to_next.between(0, window_days)
    data_end = df["discharge_date"].max()
    df["eligible_index"] = ~df["is_readmission"] & (df["discharge_date"] <= data_end - pd.Timedelta(days=window_days))
    return df


def robust_z(values: pd.Series) -> pd.Series:
    """Modified z-score (Iglewicz & Hoaglin): 0.6745 × (x − median) / MAD. |z| > 3.5 is the usual outlier cut."""
    median = values.median()
    mad = (values - median).abs().median()
    if mad == 0:
        return pd.Series(0.0, index=values.index)
    return 0.6745 * (values - median) / mad
