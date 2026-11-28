"""Tools the agent can call. Every result is logged in a ledger with an ID.

The ledger is the single source of truth: the grounding validator only accepts
numbers that appear somewhere in it.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import anomaly, drivers
from .ingest import DIMENSIONS

MIN_CONVERSIONS_FOR_CPA = 30
SEGMENT_DIMENSIONS = ["campaign", "ad_set", *DIMENSIONS]


def _totals(df: pd.DataFrame) -> dict[str, float | None]:
    s = df[["spend", "impressions", "clicks", "conversions", "revenue"]].sum()

    def ratio(a: float, b: float, scale: float = 1.0, nd: int = 2) -> float | None:
        return round(float(a) / float(b) * scale, nd) if b else None

    return {
        "spend": round(float(s["spend"]), 2),
        "impressions": int(s["impressions"]),
        "clicks": int(s["clicks"]),
        "conversions": int(s["conversions"]),
        "revenue": round(float(s["revenue"]), 2),
        "ctr_pct": ratio(s["clicks"], s["impressions"], 100, 3),
        "cvr_pct": ratio(s["conversions"], s["clicks"], 100, 3),
        "cpa": ratio(s["spend"], s["conversions"]),
        "roas": ratio(s["revenue"], s["spend"]),
    }


def _pct_change(new: float | None, old: float | None) -> float | None:
    if new is None or old is None or old == 0:
        return None
    return round((new - old) / old * 100, 1)


@dataclass
class Toolbox:
    df: pd.DataFrame
    ledger: dict[str, dict[str, Any]] = field(default_factory=dict)
    drivers_result: dict[str, Any] | None = None  # computed once, reused

    # ---- tool implementations -------------------------------------------------

    def summarize_period(self, days: int = 7) -> dict[str, Any]:
        """Totals for the last `days` days vs the `days` before that."""
        days = max(1, min(int(days), 90))
        end = self.df["date"].max()
        cur = self.df[self.df["date"] > end - pd.Timedelta(days=days)]
        prev = self.df[
            (self.df["date"] <= end - pd.Timedelta(days=days))
            & (self.df["date"] > end - pd.Timedelta(days=2 * days))
        ]
        current, previous = _totals(cur), _totals(prev) if len(prev) else None
        changes = (
            {k: _pct_change(current[k], previous[k]) for k in current} if previous else None
        )
        return {
            "period_days": days,
            "current_period": {
                "start": cur["date"].min().strftime("%Y-%m-%d"),
                "end": end.strftime("%Y-%m-%d"),
                **current,
            },
            "previous_period": previous,
            "pct_change": changes,
            "data_note": None if previous else "Not enough history for a previous period.",
        }

    def detect_anomalies(self, metric: str | None = None, limit: int = 8) -> dict[str, Any]:
        """Robust z-score anomalies per ad set (strongest first)."""
        found = anomaly.detect(self.df, "robust_z")
        if metric:
            found = [a for a in found if a["metric"] == metric]
        found.sort(key=lambda a: -a["score"])
        enough_history = self.df["date"].nunique() >= anomaly.MIN_HISTORY + 7
        return {
            "method": "robust_z (log-space, trailing 28-day median/MAD, |z| > 4.5)",
            "total_found": len(found),
            "anomalies": found[: max(1, min(int(limit), 20))],
            "data_note": None if enough_history else "Too little history; results unreliable.",
        }

    def explain_drivers(self) -> dict[str, Any]:
        """SHAP-based ranking of what drives conversion rate."""
        if self.drivers_result is None:
            self.drivers_result = drivers.explain(self.df)
        return self.drivers_result

    def compare_segments(self, dimension: str, days: int = 30) -> dict[str, Any]:
        """Compare performance across one dimension over the last `days` days."""
        if dimension not in SEGMENT_DIMENSIONS or dimension not in self.df.columns:
            available = [d for d in SEGMENT_DIMENSIONS if d in self.df.columns]
            return {"error": f"Unknown dimension '{dimension}'. Available: {available}"}
        end = self.df["date"].max()
        recent = self.df[self.df["date"] > end - pd.Timedelta(days=int(days))]
        total_spend = float(recent["spend"].sum()) or 1.0
        rows: list[dict[str, Any]] = []
        for value, grp in recent.groupby(dimension):
            t = _totals(grp)
            rows.append(
                {
                    dimension: str(value),
                    **t,
                    "spend_share_pct": round(100 * float(t["spend"] or 0) / total_spend, 1),
                    "enough_data": float(t["conversions"] or 0) >= MIN_CONVERSIONS_FOR_CPA,
                }
            )
        rows.sort(key=lambda r: -(r["roas"] or 0))
        return {"dimension": dimension, "period_days": int(days), "segments": rows}

    # ---- dispatch -------------------------------------------------------------

    def registry(self) -> dict[str, Callable[..., dict[str, Any]]]:
        return {
            "summarize_period": self.summarize_period,
            "detect_anomalies": self.detect_anomalies,
            "explain_drivers": self.explain_drivers,
            "compare_segments": self.compare_segments,
        }

    def call(self, name: str, args: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
        """Run a tool, store the result in the ledger and return (evidence_id, result)."""
        fn = self.registry().get(name)
        if fn is None:
            result: dict[str, Any] = {"error": f"Unknown tool '{name}'."}
        else:
            try:
                result = fn(**(args or {}))
            except (TypeError, ValueError, KeyError) as exc:
                result = {"error": f"{type(exc).__name__}: {exc}"}
        evidence_id = f"E{len(self.ledger) + 1}"
        self.ledger[evidence_id] = {"tool": name, "args": args or {}, "result": result}
        return evidence_id, result


def to_json(obj: Any) -> str:
    def default(o: Any) -> Any:
        if isinstance(o, np.integer | np.floating):
            return o.item()
        if isinstance(o, pd.Timestamp):
            return o.strftime("%Y-%m-%d")
        return str(o)

    return json.dumps(obj, default=default)


TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "summarize_period",
        "description": "Account totals (spend, conversions, CTR, CVR, CPA, ROAS) for the last N "
        "days compared with the N days before, including percent changes.",
        "parameters": {
            "type": "object",
            "properties": {"days": {"type": "integer", "description": "Period length, 1-90."}},
            "required": [],
        },
    },
    {
        "name": "detect_anomalies",
        "description": "Find unusual spikes or drops per ad set in spend, ctr, cpa or roas. "
        "Each anomaly has date, ad_set, metric, value, expected, pct_change, score.",
        "parameters": {
            "type": "object",
            "properties": {
                "metric": {"type": "string", "enum": ["spend", "ctr", "cpa", "roas"]},
                "limit": {"type": "integer"},
            },
            "required": [],
        },
    },
    {
        "name": "explain_drivers",
        "description": "Rank which factors (audience, placement, creative_type, day_of_week, "
        "budget) drive conversion rate, using a gradient-boosted model and SHAP values.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "compare_segments",
        "description": "Compare spend, CPA, ROAS, CTR and CVR across the values of one dimension.",
        "parameters": {
            "type": "object",
            "properties": {
                "dimension": {"type": "string", "enum": SEGMENT_DIMENSIONS},
                "days": {"type": "integer"},
            },
            "required": ["dimension"],
        },
    },
]
