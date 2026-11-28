"""Driver analysis: which factors explain conversion rate?

A gradient-boosted tree model predicts row-level conversion rate from audience,
placement, creative type, day of week and budget. SHAP values then say how much
each factor moves the prediction. One-hot columns are summed back into their
original factor so the answer reads "creative type matters", not "is_video=1".
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

from .ingest import DIMENSIONS

MIN_ROWS = 200


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str]]:
    data = df[df["clicks"] > 0].copy()
    data["day_of_week"] = pd.to_datetime(data["date"]).dt.strftime("%a")
    # Budget = the ad set's average daily spend (a property of the ad set, not the day).
    daily = data.groupby(["ad_set", "date"])["spend"].sum().groupby("ad_set").mean()
    data["budget"] = data["ad_set"].map(daily)
    cats = [d for d in DIMENSIONS if d in data.columns] + ["day_of_week"]
    x = pd.get_dummies(data[cats], prefix_sep="=", dtype=float)
    x["budget"] = data["budget"].astype(float)
    y = (data["conversions"] / data["clicks"]).astype(float)
    weights = data["clicks"].astype(float)
    return x, y, weights, cats + ["budget"]


def explain(df: pd.DataFrame, seed: int = 0) -> dict[str, Any]:
    x, y, w, factors = build_features(df)
    if len(x) < MIN_ROWS:
        return {
            "status": "insufficient_data",
            "message": f"Need at least {MIN_ROWS} rows with clicks; got {len(x)}.",
        }

    x_tr, x_te, y_tr, y_te, w_tr, w_te = train_test_split(
        x, y, w, test_size=0.25, random_state=seed
    )
    model = GradientBoostingRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed
    )
    model.fit(x_tr, y_tr, sample_weight=w_tr)
    r2 = float(model.score(x_te, y_te, sample_weight=w_te))

    import shap  # imported lazily: it is heavy and only needed here

    sample = x_te.sample(min(len(x_te), 800), random_state=seed)
    shap_values = shap.TreeExplainer(model).shap_values(sample)
    mean_abs = np.abs(shap_values).mean(axis=0)
    by_column = dict(zip(sample.columns, mean_abs, strict=True))

    importance: dict[str, float] = {}
    for f in factors:
        cols = [c for c in by_column if c == f or c.startswith(f + "=")]
        importance[f] = float(sum(by_column[c] for c in cols))
    total = sum(importance.values()) or 1.0
    ranked = sorted(importance.items(), key=lambda kv: -kv[1])

    # Direction per level: mean SHAP of rows that have that level.
    levels: list[dict[str, Any]] = []
    for col_i, col in enumerate(sample.columns):
        if "=" not in col:
            continue
        mask = sample[col].to_numpy() == 1.0
        if mask.sum() < 10:
            continue
        factor, level = col.split("=", 1)
        levels.append(
            {
                "factor": factor,
                "level": level,
                "mean_shap_cvr_pts": round(float(shap_values[mask, col_i].mean()) * 100, 3),
                "rows": int(mask.sum()),
            }
        )
    levels.sort(key=lambda r: -abs(r["mean_shap_cvr_pts"]))

    return {
        "status": "ok",
        "target": "conversion rate (conversions / clicks)",
        "model": "GradientBoostingRegressor",
        "holdout_r2": round(r2, 3),
        "base_cvr_pct": round(float(np.average(y, weights=w)) * 100, 3),
        "factors": [
            {"factor": f, "importance": round(v, 6), "share_pct": round(100 * v / total, 1)}
            for f, v in ranked
        ],
        "levels": levels[:12],
        "confidence": "high" if r2 >= 0.5 else "medium" if r2 >= 0.2 else "low",
    }
