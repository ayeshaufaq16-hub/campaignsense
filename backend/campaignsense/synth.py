"""Synthetic campaign data with KNOWN ground truth.

Real client data is never used. Instead we simulate an ad account where we decide
in advance (a) which factors truly drive conversion rate and by how much, and
(b) exactly which ad sets and days get an anomaly. That makes it possible to
measure whether the detectors and the driver model recover the truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

# True multiplicative effects on conversion rate (CVR). Budget has NO effect on
# purpose: it is a distractor that a good driver model should rank last.
CVR_EFFECTS: dict[str, dict[str, float]] = {
    "audience": {"retargeting": 1.8, "lookalike": 1.3, "interest": 1.0, "broad": 0.75},
    "creative_type": {"video": 1.45, "carousel": 1.15, "image": 1.0},
    "placement": {"feed": 1.15, "reels": 1.0, "stories": 0.88},
    "day_of_week": {"Mon": 1.0, "Tue": 1.0, "Wed": 1.0, "Thu": 1.0, "Fri": 0.97,
                    "Sat": 0.94, "Sun": 0.94},
}
CTR_EFFECTS = {
    "placement": {"feed": 1.0, "reels": 1.25, "stories": 0.8},
    "creative_type": {"video": 1.2, "carousel": 1.1, "image": 1.0},
}
CPM = {"feed": 9.0, "reels": 7.0, "stories": 6.0}
BASE_CTR = 0.012
BASE_CVR = 0.03
AOV = 62.0

ANOMALY_TYPES = {
    # name: (metric multiplied, factor)
    "spend_spike": ("spend", 2.8),
    "ctr_drop": ("ctr", 0.45),
    "cvr_drop": ("cvr", 0.3),  # e.g. broken pixel: CPA up, ROAS down
    "cvr_spike": ("cvr", 2.2),
}


@dataclass
class GroundTruth:
    anomalies: list[dict[str, Any]] = field(default_factory=list)
    driver_importance: dict[str, float] = field(default_factory=dict)

    def anomalous_days(self) -> set[tuple[str, str]]:
        days: set[tuple[str, str]] = set()
        for a in self.anomalies:
            for d in pd.date_range(a["start"], a["end"]):
                days.add((a["ad_set"], d.strftime("%Y-%m-%d")))
        return days


def true_driver_importance() -> dict[str, float]:
    """Std-dev of log(multiplier) under a uniform mix of levels. Budget = 0 by design."""
    imp = {k: float(np.std(np.log(list(v.values())))) for k, v in CVR_EFFECTS.items()}
    imp["budget"] = 0.0
    return dict(sorted(imp.items(), key=lambda kv: -kv[1]))


def generate(
    seed: int = 7,
    n_days: int = 90,
    n_ad_sets: int = 16,
    n_anomalies: int = 10,
    start: str = "2026-08-01",
) -> tuple[pd.DataFrame, GroundTruth]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_days, freq="D")
    placements = list(CPM)
    audiences = list(CVR_EFFECTS["audience"])
    creatives = list(CVR_EFFECTS["creative_type"])

    ad_sets: list[dict[str, Any]] = []
    for i in range(n_ad_sets):
        ad_sets.append(
            {
                "campaign": f"Campaign {chr(65 + i // 4)}",
                "ad_set": f"AS{i + 1:02d}",
                "audience": audiences[i % len(audiences)],
                "creative_type": creatives[int(rng.integers(len(creatives)))],
                "budget": float(rng.uniform(150, 700)),
            }
        )

    # Choose anomaly windows (never in the first 21 days, so detectors have history).
    truth = GroundTruth(driver_importance=true_driver_importance())
    used: set[tuple[str, int]] = set()
    kinds = list(ANOMALY_TYPES)
    while len(truth.anomalies) < n_anomalies:
        a = ad_sets[int(rng.integers(n_ad_sets))]
        day0 = int(rng.integers(21, n_days - 3))
        length = int(rng.integers(1, 4))
        span = {(a["ad_set"], d) for d in range(day0 - 3, day0 + length + 3)}
        if span & used:
            continue
        used |= span
        kind = kinds[len(truth.anomalies) % len(kinds)]
        truth.anomalies.append(
            {
                "ad_set": a["ad_set"],
                "type": kind,
                "metric": ANOMALY_TYPES[kind][0],
                "start": dates[day0].strftime("%Y-%m-%d"),
                "end": dates[day0 + length - 1].strftime("%Y-%m-%d"),
            }
        )
    anomaly_lookup: dict[tuple[str, str], str] = {}
    for an in truth.anomalies:
        for d in pd.date_range(an["start"], an["end"]):
            anomaly_lookup[(an["ad_set"], d.strftime("%Y-%m-%d"))] = an["type"]

    rows = []
    placement_share = {"feed": 0.45, "reels": 0.35, "stories": 0.20}
    for a in ad_sets:
        for d in dates:
            dkey = d.strftime("%Y-%m-%d")
            day_kind = anomaly_lookup.get((a["ad_set"], dkey))
            daily_budget = a["budget"] * rng.uniform(0.85, 1.15)
            for p in placements:
                spend = daily_budget * placement_share[p] * rng.uniform(0.9, 1.1)
                ctr = BASE_CTR * CTR_EFFECTS["placement"][p] * CTR_EFFECTS["creative_type"][
                    a["creative_type"]
                ]
                cvr = (
                    BASE_CVR
                    * CVR_EFFECTS["audience"][a["audience"]]
                    * CVR_EFFECTS["creative_type"][a["creative_type"]]
                    * CVR_EFFECTS["placement"][p]
                    * CVR_EFFECTS["day_of_week"][d.strftime("%a")]
                )
                if day_kind:
                    metric, factor = ANOMALY_TYPES[day_kind]
                    if metric == "spend":
                        spend *= factor
                    elif metric == "ctr":
                        ctr *= factor
                    else:
                        cvr = min(cvr * factor, 0.9)
                impressions = int(rng.poisson(spend / CPM[p] * 1000))
                clicks = int(rng.binomial(impressions, min(ctr, 1.0)))
                conversions = int(rng.binomial(clicks, cvr))
                revenue = float(np.sum(rng.lognormal(np.log(AOV), 0.35, conversions)))
                rows.append(
                    {
                        "date": dkey,
                        "campaign": a["campaign"],
                        "ad_set": a["ad_set"],
                        "audience": a["audience"],
                        "placement": p,
                        "creative_type": a["creative_type"],
                        "spend": round(spend, 2),
                        "impressions": impressions,
                        "clicks": clicks,
                        "conversions": conversions,
                        "revenue": round(revenue, 2),
                    }
                )
    return pd.DataFrame(rows), truth


def to_meta_export(df: pd.DataFrame) -> pd.DataFrame:
    """Rename canonical columns to Meta Ads Manager export names."""
    return df.rename(
        columns={
            "date": "Day",
            "campaign": "Campaign name",
            "ad_set": "Ad set name",
            "spend": "Amount spent (USD)",
            "impressions": "Impressions",
            "clicks": "Link clicks",
            "conversions": "Results",
            "revenue": "Purchase conversion value",
            "audience": "Audience",
            "placement": "Placement",
            "creative_type": "Creative type",
        }
    )


def to_google_export(df: pd.DataFrame) -> pd.DataFrame:
    """Rename canonical columns to Google Ads export names."""
    return df.rename(
        columns={
            "date": "Day",
            "campaign": "Campaign",
            "ad_set": "Ad group",
            "spend": "Cost",
            "impressions": "Impr.",
            "clicks": "Clicks",
            "conversions": "Conversions",
            "revenue": "Conv. value",
            "audience": "Audience segment",
            "placement": "Network",
            "creative_type": "Ad type",
        }
    )
