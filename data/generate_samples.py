"""Regenerate the synthetic sample files (seed fixed, so output is reproducible).

Run from the repo root:  python data/generate_samples.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from campaignsense import synth  # noqa: E402

df, truth = synth.generate(seed=7)
out = ROOT / "data" / "samples"
out.mkdir(parents=True, exist_ok=True)
synth.to_meta_export(df).to_csv(out / "sample_meta_export.csv", index=False)
synth.to_google_export(df).to_csv(out / "sample_google_export.csv", index=False)
(out / "sample_ground_truth.json").write_text(
    json.dumps({"anomalies": truth.anomalies, "driver_importance": truth.driver_importance},
               indent=2)
)
# The API ships its own copy for demo mode.
api_copy = ROOT / "backend" / "campaignsense" / "sample_data" / "sample_meta_export.csv"
api_copy.write_text((out / "sample_meta_export.csv").read_text())
print(f"Wrote {len(df)} rows to {out}")
