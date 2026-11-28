import pandas as pd
import pytest

from campaignsense import synth
from campaignsense.ingest import IngestError, detect_format, load_csv


def test_meta_and_google_exports_map_to_same_data(generated):
    df, _ = generated
    meta = load_csv(synth.to_meta_export(df).to_csv(index=False))
    google = load_csv(synth.to_google_export(df).to_csv(index=False))
    assert meta.source_format == "meta"
    assert google.source_format == "google"
    pd.testing.assert_frame_equal(meta.df, google.df)


def test_derived_metrics_are_correct(clean_df):
    row = clean_df.iloc[0]
    assert row["ctr"] == pytest.approx(row["clicks"] / row["impressions"])
    assert row["roas"] == pytest.approx(row["revenue"] / row["spend"])


def test_unknown_format_is_rejected():
    with pytest.raises(IngestError, match="Could not recognise"):
        load_csv("foo,bar\n1,2\n")


def test_detect_format_canonical():
    cols = ["date", "campaign", "ad_set", "spend", "impressions", "clicks", "conversions",
            "revenue"]
    assert detect_format(cols) == "canonical"


def test_clicks_above_impressions_is_an_error(generated):
    df, _ = generated
    bad = df.copy()
    bad.loc[0, "clicks"] = bad.loc[0, "impressions"] + 1
    with pytest.raises(IngestError) as exc:
        load_csv(bad.to_csv(index=False))
    assert any("more clicks than impressions" in e for e in exc.value.errors)


def test_negative_and_bad_dates_are_errors(generated):
    df, _ = generated
    bad = df.copy()
    bad.loc[0, "spend"] = -5
    bad.loc[1, "date"] = "not a date"
    with pytest.raises(IngestError) as exc:
        load_csv(bad.to_csv(index=False))
    assert len(exc.value.errors) == 2


def test_currency_strings_and_missing_dimensions_give_warnings():
    csv = (
        "Day,Campaign,Ad group,Cost,Impr.,Clicks,Conversions,Conv. value\n"
        '2026-01-01,C1,G1,"$1,200.50",1000,10,1,50\n'
        "2026-01-02,C1,G1,,1000,10,1,50\n"
    )
    res = load_csv(csv)
    assert res.df["spend"].iloc[0] == pytest.approx(1200.50)
    assert any("set to 0" in w for w in res.warnings)
    assert any("driver analysis" in w for w in res.warnings)
    assert any("Fewer than 14 days" in w for w in res.warnings)


def test_empty_and_unreadable_files():
    with pytest.raises(IngestError):
        load_csv("Day,Campaign\n")
    with pytest.raises(IngestError):
        load_csv("")
