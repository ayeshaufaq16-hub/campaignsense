import numpy as np
import pandas as pd

from campaignsense import anomaly


def _series_df(values: list[float]) -> pd.DataFrame:
    n = len(values)
    return pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=n),
            "campaign": "C",
            "ad_set": "AS01",
            "spend": values,
            "impressions": 100_000,
            "clicks": 1_000,
            "conversions": 50,
            "revenue": 5_000.0,
        }
    )


def test_obvious_spend_spike_is_found():
    rng = np.random.default_rng(0)
    vals = list(100 + rng.normal(0, 3, 40))
    vals[30] = 400
    found = anomaly.detect(_series_df(vals), "robust_z")
    spend = [a for a in found if a["metric"] == "spend" or "spend" in a.get("related_metrics", [])]
    assert any(a["date"] == "2026-01-31" for a in spend)
    hit = next(a for a in found if a["date"] == "2026-01-31")
    assert hit["direction"] == "spike"


def test_flat_series_has_no_anomalies():
    found = anomaly.detect(_series_df([100.0] * 40), "robust_z")
    assert found == []


def test_robust_z_finds_injected_anomalies(clean_df, generated):
    _, truth = generated
    found = anomaly.detect(clean_df, "robust_z")
    pred = {(a["ad_set"], a["date"]) for a in found}
    gold = truth.anomalous_days()
    recall = len(pred & gold) / len(gold)
    assert recall >= 0.6


def test_isolation_forest_runs_and_labels(clean_df):
    found = anomaly.detect(clean_df, "isolation_forest")
    assert found
    assert {a["method"] for a in found} == {"isolation_forest"}
    assert {a["metric"] for a in found} <= set(anomaly.METRICS)


def test_dedupe_keeps_strongest():
    recs = [
        {"ad_set": "A", "date": "d", "metric": "cpa", "score": 5.0},
        {"ad_set": "A", "date": "d", "metric": "roas", "score": 9.0},
    ]
    out = anomaly._dedupe(recs)
    assert len(out) == 1
    assert out[0]["metric"] == "roas"
    assert out[0]["related_metrics"] == ["cpa"]
