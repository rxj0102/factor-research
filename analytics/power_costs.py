"""What a long-short factor test could have detected, and what trading it would cost.

A t-statistic below 2 says the test did not find a premium. It does not say how large a
premium could have been there unseen, or whether one that is there survives costs. These
functions answer both from the monthly spread series and the quintile memberships.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# Two-sided 5 percent test with 80 percent power: z(0.975) + z(0.80).
POWER_Z = float(stats.norm.ppf(0.975) + stats.norm.ppf(0.80))


def holm(p: pd.Series) -> pd.Series:
    """Holm step-down adjusted p-values."""
    order = p.sort_values()
    m = len(order)
    adj = (order * (m - np.arange(m))).cummax().clip(upper=1.0)
    return adj.reindex(p.index)


def detectable(spread: pd.Series, premium: float = 0.04) -> dict:
    """Interval, minimum detectable premium and the sample a given premium would need.

    premium is annual. Months are treated as independent, as in the t-statistics.
    """
    n, mean, sd = len(spread), spread.mean(), spread.std(ddof=1)
    se = sd / np.sqrt(n)
    half = stats.t.ppf(0.975, n - 1) * se
    return {
        "p": float(2 * stats.t.sf(abs(mean / se), n - 1)),
        "ci_low": 12 * (mean - half), "ci_high": 12 * (mean + half),
        "min_detectable": 12 * POWER_Z * se,
        "years_for_premium": float((POWER_Z * sd / (premium / 12)) ** 2 / 12),
    }


def quintile_turnover(signal: pd.DataFrame, me_prices: pd.DataFrame) -> pd.Series:
    """Value traded at each rebalance per dollar held long and dollar held short.

    Both legs are equal weighted, using the quintiles of quintile_spread(). Weight drift within
    the month is ignored. Replacing both legs completely trades 4: two sales and two purchases.
    """
    nxt = me_prices.shift(-1) / me_prices - 1
    sig = signal.reindex(me_prices.index)
    prev, out = None, {}
    for d in me_prices.index[:-1]:
        x, y = sig.loc[d], nxt.loc[d]
        ok = x.notna() & y.notna()
        if ok.sum() < 50:
            continue
        q = pd.qcut(x[ok].rank(method="first"), 5, labels=False)
        w = pd.Series(0.0, index=signal.columns)
        w[q.index[q == 4]] = 1.0 / (q == 4).sum()
        w[q.index[q == 0]] = -1.0 / (q == 0).sum()
        if prev is not None:
            out[d] = float((w - prev).abs().sum())
        prev = w
    return pd.Series(out)


def costs(spread: pd.Series, turnover: pd.Series, bps: float = 5.0) -> dict:
    """Net annual spread at a one-way cost, and the one-way cost that uses up the gross spread."""
    traded = turnover.mean()
    gross = spread.mean()
    return {
        "traded_per_month": traded,
        "net_ann": 12 * (gross - traded * bps / 1e4),
        "break_even_bps": 1e4 * gross / traded if gross > 0 else float("nan"),
    }
