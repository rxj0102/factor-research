import numpy as np
import pandas as pd
import pytest
from scipy import stats

from analytics.power_costs import POWER_Z, costs, detectable, holm, quintile_turnover


def test_holm_matches_a_hand_worked_example():
    p = pd.Series({"a": 0.01, "b": 0.04, "c": 0.03})
    # sorted 0.01, 0.03, 0.04 times 3, 2, 1 = 0.03, 0.06, 0.04, then made monotone
    assert holm(p).to_dict() == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_minimum_detectable_premium_has_80_percent_power():
    rng = np.random.default_rng(0)
    n, sd = 113, 0.03
    true = POWER_Z * sd / np.sqrt(n)
    x = rng.normal(true, sd, size=(20_000, n))
    t = x.mean(1) / (x.std(1, ddof=1) / np.sqrt(n))
    assert (np.abs(t) > stats.t.ppf(0.975, n - 1)).mean() == pytest.approx(0.80, abs=0.015)


def test_detectable_is_consistent_with_itself():
    s = pd.Series(np.random.default_rng(1).normal(0.004, 0.03, 120))
    d = detectable(s, premium=0.04)
    # at a premium equal to the minimum detectable one, the sample needed is the sample there is
    assert detectable(s, premium=d["min_detectable"])["years_for_premium"] == pytest.approx(10.0)
    assert d["ci_low"] < 12 * s.mean() < d["ci_high"]


def _prices(n_dates: int, names: list) -> pd.DataFrame:
    idx = pd.date_range("2020-01-31", periods=n_dates, freq="ME")
    return pd.DataFrame(100.0, index=idx, columns=names)


def test_turnover_is_zero_for_a_fixed_signal_and_four_for_a_flipped_one():
    names = [f"s{i:02d}" for i in range(50)]
    px = _prices(4, names)
    fixed = pd.DataFrame([range(50)] * 4, index=px.index, columns=names, dtype=float)
    assert (quintile_turnover(fixed, px) == 0).all()
    flipped = fixed.copy()
    flipped.iloc[1] = -flipped.iloc[1]
    assert quintile_turnover(flipped, px).tolist() == pytest.approx([4.0, 4.0])


def test_break_even_cost_uses_up_the_gross_spread():
    spread, traded = pd.Series([0.004, 0.006]), pd.Series([1.0, 3.0])
    be = costs(spread, traded)["break_even_bps"]
    assert be == pytest.approx(25.0)
    assert costs(spread, traded, bps=be)["net_ann"] == pytest.approx(0.0)
    assert np.isnan(costs(-spread, traded)["break_even_bps"])
