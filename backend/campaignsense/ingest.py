"""Ingest and validate Meta-style or Google-style campaign exports.

Every export is mapped to one canonical schema so the rest of the system never
has to care where the data came from.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CANONICAL_REQUIRED = [
    "date",
    "campaign",
    "ad_set",
    "spend",
    "impressions",
    "clicks",
    "conversions",
    "revenue",
]
DIMENSIONS = ["audience", "placement", "creative_type"]
NUMERIC = ["spend", "impressions", "clicks", "conversions", "revenue"]

# Column names as they appear in the platform exports -> canonical name.
META_COLUMNS = {
    "Day": "date",
    "Reporting starts": "date",
    "Campaign name": "campaign",
    "Ad set name": "ad_set",
    "Amount spent (USD)": "spend",
    "Amount spent": "spend",
    "Impressions": "impressions",
    "Link clicks": "clicks",
    "Results": "conversions",
    "Purchases": "conversions",
    "Purchases conversion value": "revenue",
    "Purchase conversion value": "revenue",
    "Audience": "audience",
    "Placement": "placement",
    "Creative type": "creative_type",
}
GOOGLE_COLUMNS = {
    "Day": "date",
    "Campaign": "campaign",
    "Ad group": "ad_set",
    "Cost": "spend",
    "Impr.": "impressions",
    "Clicks": "clicks",
    "Conversions": "conversions",
    "Conv. value": "revenue",
    "Audience segment": "audience",
    "Network": "placement",
    "Ad type": "creative_type",
}
FORMATS = {"meta": META_COLUMNS, "google": GOOGLE_COLUMNS}


class IngestError(ValueError):
    """Raised when a file cannot be used at all. Carries every problem found."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass
class IngestResult:
    df: pd.DataFrame
    source_format: str
    warnings: list[str] = field(default_factory=list)


def detect_format(columns: list[str]) -> str:
    """Pick the format whose known column names overlap the file most."""
    cols = set(columns)
    if set(CANONICAL_REQUIRED).issubset(cols):
        return "canonical"
    scores = {name: len(cols & set(mapping)) for name, mapping in FORMATS.items()}
    best = max(scores, key=lambda k: scores[k])
    if scores[best] < 4:
        raise IngestError(
            [
                "Could not recognise this export. Expected Meta Ads Manager or Google Ads "
                "column names (e.g. 'Campaign name', 'Amount spent (USD)' or 'Campaign', 'Cost')."
            ]
        )
    return best


def _to_number(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(r"[,$€£\s]", "", regex=True)
    )
    cleaned = cleaned.mask(cleaned.isin(["", "--", "nan"]))
    return pd.to_numeric(cleaned, errors="coerce")


def load_csv(content: bytes | str, max_rows: int = 200_000) -> IngestResult:
    """Parse, map and validate a CSV export. Raises IngestError with clear messages."""
    text = content.decode("utf-8-sig") if isinstance(content, bytes) else content
    try:
        raw = pd.read_csv(io.StringIO(text))
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise IngestError([f"Not a readable CSV file: {exc}"]) from exc
    if raw.empty:
        raise IngestError(["The file has a header but no rows."])
    if len(raw) > max_rows:
        raise IngestError([f"File has {len(raw)} rows; the limit is {max_rows}."])

    raw.columns = [str(c).strip() for c in raw.columns]
    fmt = detect_format(list(raw.columns))
    df = raw if fmt == "canonical" else raw.rename(columns=FORMATS[fmt])
    df = df.loc[:, ~df.columns.duplicated()]

    errors: list[str] = []
    warnings: list[str] = []
    missing = [c for c in CANONICAL_REQUIRED if c not in df.columns]
    if missing:
        raise IngestError([f"Missing required column(s) after mapping: {', '.join(missing)}."])

    df = df[CANONICAL_REQUIRED + [d for d in DIMENSIONS if d in df.columns]].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    bad_dates = int(df["date"].isna().sum())
    if bad_dates:
        errors.append(f"{bad_dates} row(s) have an unreadable date.")

    for col in NUMERIC:
        df[col] = _to_number(df[col])
        n_bad = int(df[col].isna().sum())
        if n_bad:
            warnings.append(f"{n_bad} empty/non-numeric value(s) in '{col}' were set to 0.")
            df[col] = df[col].fillna(0.0)
        if (df[col] < 0).any():
            errors.append(f"Column '{col}' contains negative values.")

    if (df["clicks"] > df["impressions"]).any():
        n = int((df["clicks"] > df["impressions"]).sum())
        errors.append(f"{n} row(s) have more clicks than impressions.")
    if (df["conversions"] > df["clicks"]).any():
        n = int((df["conversions"] > df["clicks"]).sum())
        warnings.append(
            f"{n} row(s) have more conversions than clicks (view-through conversions?)."
        )

    for col in ["campaign", "ad_set", *[d for d in DIMENSIONS if d in df.columns]]:
        df[col] = df[col].fillna("(unknown)").astype(str).str.strip()

    absent = [d for d in DIMENSIONS if d not in df.columns]
    if absent:
        warnings.append(
            f"No {', '.join(absent)} column(s); driver analysis will use fewer factors."
        )
    if df["date"].nunique() < 14:
        warnings.append("Fewer than 14 days of data: anomaly detection will be unreliable.")

    if errors:
        raise IngestError(errors)

    df = df.sort_values(["campaign", "ad_set", "date"]).reset_index(drop=True)
    return IngestResult(df=add_metrics(df), source_format=fmt, warnings=warnings)


def safe_div(num: pd.Series | float, den: pd.Series | float) -> pd.Series | float:
    """Division that returns NaN instead of inf when the denominator is zero."""
    if isinstance(den, pd.Series):
        return num / den.replace(0, np.nan)
    return float("nan") if den == 0 else num / den


def add_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ctr"] = safe_div(out["clicks"], out["impressions"])
    out["cvr"] = safe_div(out["conversions"], out["clicks"])
    out["cpa"] = safe_div(out["spend"], out["conversions"])
    out["roas"] = safe_div(out["revenue"], out["spend"])
    return out
