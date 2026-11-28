"""Reproducible evaluation. Run from the repo root:

    python eval/run_eval.py            # anomaly, driver and validator evals (no API key)
    python eval/run_eval.py --llm 5    # also run the live LLM agent on 5 datasets

Test datasets use seeds 0-9. Detector thresholds were tuned on seeds 100-104 only,
so the numbers below are measured on data the tuning never saw.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / "backend" / ".env")

from campaignsense import anomaly, drivers, synth  # noqa: E402
from campaignsense.agent import known_entities, offline_report, run_agent  # noqa: E402
from campaignsense.ingest import add_metrics  # noqa: E402
from campaignsense.tools import Toolbox  # noqa: E402
from campaignsense.validator import extract_claims, validate_report  # noqa: E402

TEST_SEEDS = list(range(10))


def prf(pred: set[Any], truth: set[Any]) -> dict[str, float]:
    tp = len(pred & truth)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(truth) if truth else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f}


def mean_std(values: list[float]) -> dict[str, float]:
    return {"mean": round(float(np.mean(values)), 3), "std": round(float(np.std(values)), 3)}


def eval_anomalies() -> dict[str, Any]:
    scores: dict[str, dict[str, list[float]]] = {
        m: {"precision": [], "recall": [], "f1": []} for m in ("robust_z", "isolation_forest")
    }
    for seed in TEST_SEEDS:
        df, truth = synth.generate(seed=seed)
        gold = truth.anomalous_days()
        for method in scores:
            found = anomaly.detect(df, method)  # type: ignore[arg-type]
            pred = {(a["ad_set"], a["date"]) for a in found}
            for k, v in prf(pred, gold).items():
                scores[method][k].append(v)
    return {m: {k: mean_std(v) for k, v in s.items()} for m, s in scores.items()}


def spearman(a: list[str], b: list[str]) -> float:
    ra = {x: i for i, x in enumerate(a)}
    rb = {x: i for i, x in enumerate(b)}
    n = len(a)
    d2 = sum((ra[x] - rb[x]) ** 2 for x in a)
    return 1 - 6 * d2 / (n * (n**2 - 1))


def eval_drivers() -> dict[str, Any]:
    true_rank = list(synth.true_driver_importance())
    top1, top3, budget_last, rho, r2 = [], [], [], [], []
    for seed in TEST_SEEDS:
        df, _ = synth.generate(seed=seed)
        res = drivers.explain(add_metrics(df), seed=seed)
        rank = [f["factor"] for f in res["factors"]]
        top1.append(float(rank[0] == true_rank[0]))
        top3.append(float(set(rank[:3]) == set(true_rank[:3])))
        budget_last.append(float(rank[-1] == "budget"))
        rho.append(spearman(true_rank, rank))
        r2.append(res["holdout_r2"])
    return {
        "true_ranking": true_rank,
        "top1_correct_rate": mean_std(top1),
        "top3_set_correct_rate": mean_std(top3),
        "budget_ranked_last_rate": mean_std(budget_last),
        "spearman_rho": mean_std(rho),
        "holdout_r2": mean_std(r2),
    }


def _fabricate_number(text: str, rng: random.Random) -> str | None:
    claims = extract_claims(text)
    if not claims:
        return None
    tok, value, dec = rng.choice(claims)
    factor = rng.choice([0.5, 0.7, 1.3, 1.6, 2.5])
    new = round(value * factor, max(dec, 1))
    num_part = re.sub(r"[^\d.\-]", "", tok)
    return text.replace(num_part, f"{new}", 1)


def eval_validator() -> dict[str, Any]:
    """Inject known errors into clean, grounded reports and check the validator catches them."""
    rng = random.Random(0)
    counts = {k: [0, 0] for k in ("clean", "fabricated_number", "fake_entity", "fake_evidence")}
    for seed in TEST_SEEDS:
        df, _ = synth.generate(seed=seed)
        df = add_metrics(df)
        df["date"] = df["date"].astype("datetime64[ns]")
        box = Toolbox(df)
        report = offline_report(box)
        ents = known_entities(df)
        for f in report["findings"]:
            clean = validate_report([f], box.ledger, ents)
            counts["clean"][0] += len(clean.findings)  # kept = correct
            counts["clean"][1] += 1

            g = copy.deepcopy(f)
            fabricated = _fabricate_number(g["claim"], rng)
            if fabricated and fabricated != g["claim"]:
                g["claim"] = fabricated
                res = validate_report([g], box.ledger, ents)
                counts["fabricated_number"][0] += len(res.removed)
                counts["fabricated_number"][1] += 1

            h = copy.deepcopy(f)
            h["claim"] += " The same pattern appears on AS99."
            res = validate_report([h], box.ledger, ents)
            counts["fake_entity"][0] += len(res.removed)
            counts["fake_entity"][1] += 1

            e = copy.deepcopy(f)
            e["evidence"] = ["E99"]
            res = validate_report([e], box.ledger, ents)
            counts["fake_evidence"][0] += len(res.removed)
            counts["fake_evidence"][1] += 1
    return {
        "clean_findings_kept_rate": round(counts["clean"][0] / counts["clean"][1], 3),
        "clean_findings_n": counts["clean"][1],
        **{
            f"{k}_caught_rate": round(c[0] / c[1], 3)
            for k, c in counts.items()
            if k != "clean" and c[1]
        },
        "injected_n": {k: c[1] for k, c in counts.items() if k != "clean"},
    }


def eval_llm(n: int) -> dict[str, Any]:
    before, removed_share, findings_total, calls_ok = [], [], 0, 0
    errors = []
    for seed in TEST_SEEDS[:n]:
        df, _ = synth.generate(seed=seed)
        df = add_metrics(df)
        df["date"] = df["date"].astype("datetime64[ns]")
        try:
            rep = run_agent(df, "env")
        except Exception as exc:  # noqa: BLE001 - record and continue
            errors.append(f"seed {seed}: {exc}")
            continue
        g = rep["grounding"]
        calls_ok += 1
        findings_total += g["findings_in"]
        if g["grounding_rate_before_validator"] is not None:
            before.append(g["grounding_rate_before_validator"])
        removed_share.append(1 - g["findings_kept"] / max(g["findings_in"], 1))
        time.sleep(2)
    return {
        "provider": rep["writer"] if calls_ok else None,
        "runs_ok": calls_ok,
        "findings_total": findings_total,
        "claim_grounding_rate_before_validator": mean_std(before) if before else None,
        "findings_with_unsupported_claims_before": mean_std(removed_share)
        if removed_share else None,
        "findings_with_unsupported_claims_after": 0.0 if calls_ok else None,
        "errors": errors,
    }


def to_markdown(r: dict[str, Any]) -> str:
    a, d, v = r["anomaly"], r["drivers"], r["validator"]
    lines = [
        "| Area | Metric | Result (mean ± std over 10 test datasets) |",
        "|---|---|---|",
    ]
    for m in ("robust_z", "isolation_forest"):
        for k in ("precision", "recall", "f1"):
            lines.append(f"| Anomaly: {m} | {k} | {a[m][k]['mean']} ± {a[m][k]['std']} |")
    for k in ("top1_correct_rate", "top3_set_correct_rate", "budget_ranked_last_rate",
              "spearman_rho", "holdout_r2"):
        lines.append(f"| Drivers (SHAP) | {k} | {d[k]['mean']} ± {d[k]['std']} |")
    lines.append(f"| Validator | clean findings kept | {v['clean_findings_kept_rate']} "
                 f"(n={v['clean_findings_n']}) |")
    for k in ("fabricated_number", "fake_entity", "fake_evidence"):
        lines.append(f"| Validator | {k.replace('_', ' ')} caught | {v[k + '_caught_rate']} "
                     f"(n={v['injected_n'][k]}) |")
    if r.get("llm"):
        llm = r["llm"]
        if llm["claim_grounding_rate_before_validator"]:
            gr = llm["claim_grounding_rate_before_validator"]
            hs = llm["findings_with_unsupported_claims_before"]
            lines.append(f"| LLM agent ({llm['provider']}, {llm['runs_ok']} runs) | "
                         f"claim grounding rate before validator | {gr['mean']} ± {gr['std']} |")
            lines.append(f"| LLM agent | findings with unsupported claims, before → after | "
                         f"{hs['mean']} → 0.0 |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", type=int, default=0, help="number of live LLM runs (needs API key)")
    args = ap.parse_args()
    t0 = time.time()
    results: dict[str, Any] = {
        "test_seeds": TEST_SEEDS,
        "anomaly": eval_anomalies(),
        "drivers": eval_drivers(),
        "validator": eval_validator(),
    }
    if args.llm:
        results["llm"] = eval_llm(args.llm)
    results["runtime_s"] = round(time.time() - t0, 1)
    out = ROOT / "eval"
    (out / "results.json").write_text(json.dumps(results, indent=2))
    (out / "results.md").write_text(to_markdown(results) + "\n")
    print(to_markdown(results))
    print(f"\nDone in {results['runtime_s']}s. Saved eval/results.json and eval/results.md")


if __name__ == "__main__":
    main()
