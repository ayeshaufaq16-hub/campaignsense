"""Anomaly detection on daily ad-set metrics.

Two methods, compared in eval/ (see docs/decisions/0001-anomaly-method.md):

* ``robust_z``: for each ad set and metric, compare today's value with the median
  of the previous 14 days, scaled by the median absolute deviation (MAD). Medians
  ignore past outliers, so one bad day does not hide the next one.
* ``isolation_forest``: an unsupervised tree ensemble on the multivariate daily
  vector (spend, CTR, CVR, CPA, ROAS) per ad set, standardised within the ad set.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .ingest import safe_div

METRICS = ["spend", "ctr", "cpa", "roas"]
Method = Literal["robust_z", "isolation_forest"]
MIN_HISTORY = 10
WINDOW = 28


def daily_by_ad_set(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse placement/other breakdowns into one row per ad set per day."""
    g = (
        df.groupby(["campaign", "ad_set", "date"], as_index=False)[
            ["spend", "impressions", "clicks", "conversions", "revenue"]
        ]
        .sum()
        .sort_values(["ad_set", "date"])
    )
    g["ctr"] = safe_div(g["clicks"], g["impressions"])
    g["cvr"] = safe_div(g["conversions"], g["clicks"])
    g["cpa"] = safe_div(g["spend"], g["conversions"])
    g["roas"] = safe_div(g["revenue"], g["spend"])
    return g.reset_index(drop=True)


def _robust_z(series: pd.Series, window: int = WINDOW) -> tuple[pd.Series, pd.Series]:
    """Return (baseline, z) using only past values (no peeking at the future).

    Work in log space: ratio metrics like CPA have multiplicative, right-skewed
    noise (a day with 3 conversions instead of 6 doubles CPA). In log space a
    doubling and a halving are the same distance from normal.
    """
    logs = np.log(series.where(series > 0))
    past = logs.shift(1)
    centre = past.rolling(window, min_periods=MIN_HISTORY).median()
    mad = (past - centre).abs().rolling(window, min_periods=MIN_HISTORY).median()
    # Floor the scale (~5% change) so near-constant series don't explode.
    scale = np.maximum(1.4826 * mad, 0.05)
    z = (logs - centre) / scale
    return np.exp(centre), z


def detect_robust_z(daily: pd.DataFrame, threshold: float = 4.5) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for ad_set, grp in daily.groupby("ad_set"):
        grp = grp.sort_values("date")
        for metric in METRICS:
            baseline, z = _robust_z(grp[metric])
            mask = z.abs() > threshold
            for idx in grp.index[mask.fillna(False).to_numpy()]:
                found.append(
                    _record(grp.loc[idx], str(ad_set), metric, baseline[idx], z[idx], "robust_z")
                )
    return _dedupe(found)


def detect_isolation_forest(
    daily: pd.DataFrame, contamination: float = 0.03, seed: int = 0
) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for ad_set, grp in daily.groupby("ad_set"):
        grp = grp.sort_values("date")
        x = grp[METRICS].replace([np.inf, -np.inf], np.nan)
        x = x.fillna(x.median())
        if len(x) < 2 * MIN_HISTORY:
            continue
        med = x.median()
        mad = (x - med).abs().median().replace(0, np.nan)
        zs = ((x - med) / (1.4826 * mad)).fillna(0.0)
        model = IsolationForest(contamination=contamination, random_state=seed)
        labels = model.fit_predict(zs.to_numpy())
        for pos in np.where(labels == -1)[0]:
            idx = grp.index[pos]
            # Attribute the anomaly to the metric that is furthest from normal.
            metric = str(zs.iloc[pos].abs().idxmax())
            found.append(
                _record(grp.loc[idx], str(ad_set), metric, med[metric], zs.iloc[pos][metric],
                        "isolation_forest")
            )
    return found


def detect(df: pd.DataFrame, method: Method = "robust_z") -> list[dict[str, Any]]:
    daily = daily_by_ad_set(df)
    if method == "robust_z":
        return detect_robust_z(daily)
    return detect_isolation_forest(daily)


def _record(row: pd.Series, ad_set: str, metric: str, expected: float, z: float,
            method: str) -> dict[str, Any]:
    value = float(row[metric])
    exp = float(expected)
    change = (value - exp) / exp if exp else float("nan")
    return {
        "date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
        "campaign": str(row["campaign"]),
        "ad_set": ad_set,
        "metric": metric,
        "value": round(value, 4),
        "expected": round(exp, 4),
        "pct_change": round(change * 100, 1) if np.isfinite(change) else None,
        "direction": "spike" if value > exp else "drop",
        "score": round(float(abs(z)), 2),
        "method": method,
    }


def _dedupe(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the strongest metric per ad set and day; list the others as related."""
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for r in sorted(records, key=lambda r: -r["score"]):
        key = (r["ad_set"], r["date"])
        if key in best:
            best[key].setdefault("related_metrics", []).append(r["metric"])
        else:
            best[key] = dict(r)
    return sorted(best.values(), key=lambda r: (r["date"], r["ad_set"]))
