import pandas as pd
import pytest

from campaignsense import synth
from campaignsense.ingest import load_csv


@pytest.fixture(scope="session")
def generated() -> tuple[pd.DataFrame, synth.GroundTruth]:
    return synth.generate(seed=3, n_days=60, n_ad_sets=8, n_anomalies=4)


@pytest.fixture(scope="session")
def clean_df(generated: tuple[pd.DataFrame, synth.GroundTruth]) -> pd.DataFrame:
    df, _ = generated
    return load_csv(df.to_csv(index=False)).df
