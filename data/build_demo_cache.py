"""Write the cached demo payload the frontend shows with no backend or API key.

Run from the repo root:  python data/build_demo_cache.py
Uses LLM_PROVIDER from backend/.env if set (live LLM report), else the offline writer.
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
os.chdir(ROOT / "backend")

from campaignsense import api  # noqa: E402

payload = api.analyse(api.SAMPLE.read_bytes(), use_llm=os.getenv("LLM_PROVIDER", "offline") != "offline")
out = ROOT / "frontend" / "src" / "demo.json"
out.write_text(json.dumps(payload, default=str))
print(f"Wrote {out} ({out.stat().st_size // 1024} KB), writer={payload['report']['writer']}")
