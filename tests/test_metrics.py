import numpy as np
import pandas as pd
import pytest

from cost_analytics.metrics import flag_readmissions, gini, lorenz, robust_z, top_share


def test_gini_is_zero_when_everyone_costs_the_same():
    assert gini([100] * 50) == pytest.approx(0, abs=1e-12)


def test_gini_approaches_one_when_one_member_has_all_the_cost():
    values = [0] * 999 + [1000]
    assert gini(values) == pytest.approx(1 - 1 / 1000)


def test_lorenz_starts_at_origin_and_ends_at_one():
    x, y = lorenz([5, 1, 3])
    assert (x[0], y[0], x[-1], y[-1]) == (0, 0, 1, 1)
    assert np.all(np.diff(y) >= 0)
    assert y[1] == pytest.approx(1 / 9)  # cheapest member first


def test_top_share():
    values = list(range(1, 101))  # 1..100, total 5050
    assert top_share(values, 0.01) == pytest.approx(100 / 5050)
    assert top_share(values, 0.10) == pytest.approx(sum(range(91, 101)) / 5050)


def _adm(rows):
    df = pd.DataFrame(rows, columns=["member_id", "admit_date", "discharge_date"])
    df["admit_date"] = pd.to_datetime(df.admit_date)
    df["discharge_date"] = pd.to_datetime(df.discharge_date)
    return df


def test_readmission_flags_follow_cms_style_rules():
    flags = flag_readmissions(
        _adm(
            [
                ("M1", "2026-01-01", "2026-01-05"),
                ("M1", "2026-01-20", "2026-01-24"),  # 15 days later -> readmission
                ("M1", "2026-04-01", "2026-04-03"),  # 67 days later -> new index stay
                ("M2", "2026-02-01", "2026-02-04"),
                ("M2", "2026-03-06", "2026-03-08"),  # 30 days later -> still counts
                ("M3", "2026-12-20", "2026-12-24"),  # sets the end of the data
            ]
        )
    ).set_index(["member_id", "admit_date"])

    def row(m, d):
        return flags.loc[(m, pd.Timestamp(d))]

    assert row("M1", "2026-01-01").readmitted_30d and row("M1", "2026-01-01").eligible_index
    assert row("M1", "2026-01-20").is_readmission and not row("M1", "2026-01-20").eligible_index
    assert not row("M1", "2026-01-20").readmitted_30d
    assert row("M1", "2026-04-01").eligible_index and not row("M1", "2026-04-01").readmitted_30d
    assert row("M2", "2026-02-01").readmitted_30d
    assert not row("M3", "2026-12-20").eligible_index  # too close to the end to judge


def test_robust_z_ignores_the_outlier_it_is_looking_for():
    s = pd.Series([0.10, 0.11, 0.12, 0.11, 0.10, 0.12, 0.11, 0.50])
    z = robust_z(s)
    assert z.iloc[-1] > 3.5
    assert (z.iloc[:-1].abs() < 3.5).all()


def test_robust_z_handles_zero_spread():
    assert (robust_z(pd.Series([0.2, 0.2, 0.2])) == 0).all()
