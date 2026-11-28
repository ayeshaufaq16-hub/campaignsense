"""The analyst agent: calls tools, writes a report, then the validator checks it."""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd

from .llm import LLMError, Provider, get_provider
from .tools import Toolbox
from .validator import validate_report

SYSTEM_PROMPT = """You are CampaignSense, a careful performance-marketing analyst.
You receive an ad account export and must explain what changed, why, and what to do.

Rules:
- Use the tools to get facts. Call summarize_period, detect_anomalies and explain_drivers,
  plus compare_segments for any dimension that looks important.
- Every number you write MUST be copied from a tool result (round only by dropping digits).
  Do not compute new numbers yourself. Do not invent ad sets, campaigns or dates.
- Every finding cites the evidence_id(s) of the tool results it relies on.
- If a tool reports thin data or an error, say "not enough data" rather than guessing,
  and use confidence "low".
- Confidence: "high" = strong, consistent evidence; "medium" = plausible; "low" = weak/thin.

When done, reply with ONLY a JSON object, no prose, in this shape:
{"summary": "<2 sentences>",
 "findings": [{"title": "...", "claim": "...", "evidence": ["E1"],
               "action": "...", "confidence": "high|medium|low"}]}
Write 3 to 6 findings."""

USER_PROMPT = "Analyse this ad account and write the report. The data covers {start} to {end}, " \
              "{n_ad_sets} ad sets across {n_campaigns} campaigns."


def parse_report(text: str) -> dict[str, Any]:
    """Pull the JSON object out of the model's reply (tolerates code fences)."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise LLMError("The model did not return a JSON report.")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise LLMError(f"The model returned invalid JSON: {exc}") from exc
    if not isinstance(data.get("findings"), list):
        raise LLMError("The report has no findings list.")
    return data


def known_entities(df: pd.DataFrame) -> set[str]:
    return set(df["ad_set"].astype(str)) | set(df["campaign"].astype(str))


def offline_report(box: Toolbox) -> dict[str, Any]:
    """Deterministic, template-based writer. No LLM: used for demo mode and tests.

    It calls the same tools an LLM would and only prints numbers it was given.
    """
    findings: list[dict[str, Any]] = []
    e_sum, summ = box.call("summarize_period", {"days": 7})
    ch = summ.get("pct_change") or {}
    cur = summ["current_period"]
    if ch:
        findings.append({
            "title": "Last 7 days vs previous 7 days",
            "claim": f"Spend was ${cur['spend']:,} ({ch.get('spend')}% vs previous week), "
                     f"CPA ${cur['cpa']} ({ch.get('cpa')}%), ROAS {cur['roas']} "
                     f"({ch.get('roas')}%).",
            "evidence": [e_sum],
            "action": "Use this as the baseline for the anomalies below.",
            "confidence": "high",
        })

    e_an, an = box.call("detect_anomalies", {"limit": 5})
    for a in an["anomalies"][:3]:
        verb = "jumped" if a["direction"] == "spike" else "fell"
        pct = f" ({a['pct_change']}% vs normal)" if a["pct_change"] is not None else ""
        if a["metric"] == "ctr":  # show CTR as a percentage
            val, exp = f"{round(a['value'] * 100, 2)}%", f"{round(a['expected'] * 100, 2)}%"
        else:
            val, exp = a["value"], a["expected"]
        action = {
            "spend": "Check for a budget change or pacing issue on this ad set.",
            "ctr": "Check creative fatigue or a broken ad/landing link.",
            "cpa": "Check the pixel/conversion tracking and the landing page for that day.",
            "roas": "Check tracking and order values; pause scaling until explained.",
        }[a["metric"]]
        findings.append({
            "title": f"{a['metric'].upper()} {a['direction']} on {a['ad_set']}",
            "claim": f"On {a['date']} {a['metric'].upper()} for {a['ad_set']} {verb} to "
                     f"{val} against an expected {exp}{pct}.",
            "evidence": [e_an],
            "action": action,
            "confidence": "high" if a["score"] >= 8 else "medium",
        })

    e_dr, dr = box.call("explain_drivers", {})
    if dr.get("status") == "ok":
        top = dr["factors"][:3]
        names = ", ".join(f"{f['factor']} ({f['share_pct']}%)" for f in top)
        best = next((lv for lv in dr["levels"] if lv["mean_shap_cvr_pts"] > 0), None)
        claim = f"Share of explained conversion-rate variation: {names}."
        if best:
            claim += (f" {best['factor']} = {best['level']} adds about "
                      f"{best['mean_shap_cvr_pts']} CVR points on average.")
        findings.append({
            "title": "What drives conversion rate",
            "claim": claim,
            "evidence": [e_dr],
            "action": f"Prioritise tests on {top[0]['factor']} before anything else.",
            "confidence": dr["confidence"],
        })
        top_factor = top[0]["factor"]
        if top_factor != "day_of_week" and top_factor != "budget":
            e_seg, seg = box.call("compare_segments", {"dimension": top_factor})
            ok = [s for s in seg["segments"] if s["enough_data"] and s["roas"] is not None]
            if len(ok) >= 2:
                b, w = ok[0], ok[-1]
                findings.append({
                    "title": f"Best vs worst {top_factor}",
                    "claim": f"Over the last 30 days {b[top_factor]} returned ROAS {b['roas']} "
                             f"at CPA ${b['cpa']}, while {w[top_factor]} returned ROAS "
                             f"{w['roas']} at CPA ${w['cpa']}.",
                    "evidence": [e_seg],
                    "action": f"Shift budget gradually from {w[top_factor]} toward "
                              f"{b[top_factor]} and watch CPA.",
                    "confidence": "medium",
                })
    else:
        findings.append({
            "title": "Driver analysis",
            "claim": "Not enough data to estimate drivers reliably.",
            "evidence": [e_dr],
            "action": "Collect more days or rows before drawing conclusions.",
            "confidence": "low",
        })
    return {
        "summary": f"Report for {cur['start']} to {cur['end']} generated by the offline "
                   "template writer from tool outputs only.",
        "findings": findings,
    }


def run_agent(
    df: pd.DataFrame,
    provider: Provider | None | str = "env",
    drivers_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    box = Toolbox(df, drivers_result=drivers_result)
    prov = get_provider() if provider == "env" else (
        get_provider(provider) if isinstance(provider, str) else provider
    )
    if prov is None:
        raw = offline_report(box)
        writer = "offline"
    else:
        user = USER_PROMPT.format(
            start=df["date"].min().strftime("%Y-%m-%d"),
            end=df["date"].max().strftime("%Y-%m-%d"),
            n_ad_sets=df["ad_set"].nunique(),
            n_campaigns=df["campaign"].nunique(),
        )
        text = prov.run(SYSTEM_PROMPT, user, lambda n, a: box.call(n, a))
        raw = parse_report(text)
        writer = prov.name

    checked = validate_report(raw["findings"], box.ledger, known_entities(df))
    return {
        "writer": writer,
        "summary": raw.get("summary", ""),
        "findings": checked.findings,
        "removed_findings": checked.removed,
        "grounding": {
            "numeric_and_entity_claims": checked.total_claims,
            "supported": checked.supported_claims,
            "grounding_rate_before_validator": (
                round(checked.grounding_rate, 3) if checked.grounding_rate is not None else None
            ),
            "findings_in": len(raw["findings"]),
            "findings_kept": len(checked.findings),
        },
        "evidence": box.ledger,
    }
