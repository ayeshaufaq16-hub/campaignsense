"""FastAPI app: health check, demo report, CSV analysis."""

from __future__ import annotations

import logging
import os
import time
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

load_dotenv()

from . import __version__, anomaly, drivers  # noqa: E402
from .agent import run_agent  # noqa: E402
from .ingest import IngestError, load_csv  # noqa: E402
from .llm import LLMError  # noqa: E402

SAMPLE = Path(__file__).resolve().parent / "sample_data" / "sample_meta_export.csv"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MIN", "10"))

app = FastAPI(title="CampaignSense API", version=__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_hits: dict[str, deque[float]] = defaultdict(deque)


def rate_limit(request: Request) -> None:
    """Sliding-window limit per client IP (in memory; fine for a single instance)."""
    ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?")
    ip = ip.split(",")[0].strip()
    now = time.monotonic()
    q = _hits[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        raise HTTPException(429, "Too many requests. Please wait a minute.")
    q.append(now)


def analyse(content: bytes, use_llm: bool) -> dict[str, Any]:
    try:
        result = load_csv(content)
    except IngestError as exc:
        raise HTTPException(422, {"errors": exc.errors}) from exc
    df = result.df
    daily = anomaly.daily_by_ad_set(df)
    account = (
        daily.groupby("date")[["spend", "clicks", "impressions", "conversions", "revenue"]]
        .sum()
        .reset_index()
    )
    account["cpa"] = (account["spend"] / account["conversions"].replace(0, float("nan"))).round(2)
    account["roas"] = (account["revenue"] / account["spend"].replace(0, float("nan"))).round(3)
    account["ctr_pct"] = (100 * account["clicks"] / account["impressions"]).round(3)
    account["date"] = account["date"].dt.strftime("%Y-%m-%d")
    driver_result = drivers.explain(df)  # computed once, shared with the agent
    try:
        report = run_agent(df, "env" if use_llm else "offline", driver_result)
    except LLMError as exc:
        report = run_agent(df, "offline", driver_result)
        report["llm_error"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - never fail the request because of the LLM
        logging.exception("LLM report failed; falling back to offline writer")
        report = run_agent(df, "offline", driver_result)
        report["llm_error"] = f"Unexpected error ({type(exc).__name__}); see server logs."
    return {
        "source_format": result.source_format,
        "warnings": result.warnings,
        "rows": len(df),
        "timeseries": account.round(2).fillna(0).to_dict(orient="records"),
        "anomalies": anomaly.detect(df, "robust_z"),
        "drivers": driver_result,
        "report": report,
    }


@lru_cache(maxsize=1)
def demo_payload() -> dict[str, Any]:
    return analyse(SAMPLE.read_bytes(), use_llm=False)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__,
            "llm_provider": os.getenv("LLM_PROVIDER", "offline")}


@app.get("/api/demo")
def demo() -> dict[str, Any]:
    return demo_payload()


@app.post("/api/analyze")
async def analyze(
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
    use_llm: bool = Query(True),
) -> dict[str, Any]:
    rate_limit(request)
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (limit 5 MB).")
    # Run in a worker thread: LLM calls can take a minute, and blocking the event loop
    # would stop /health from answering, so the host would restart the service.
    return await run_in_threadpool(analyse, content, use_llm)
