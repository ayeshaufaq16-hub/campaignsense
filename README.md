# CampaignSense

**An agentic AI analyst for ad campaign exports. It finds what changed, explains why, and writes a report in which every number is checked against tool outputs.**

**Live demo:** https://campaignsense.vercel.app · works without an API key (demo mode)

![CI](https://github.com/ayeshaufaq16-hub/campaignsense/actions/workflows/ci.yml/badge.svg)

---

## Why

Marketers export Meta / Google Ads data and then spend hours working out *what changed, why, and what to do*. LLMs can write that summary in seconds, but they also invent numbers. In a client report that is worse than having no report at all.

CampaignSense treats the LLM as a **writer, not a source of facts**:

1. Statistical and ML tools compute the facts (anomalies, drivers, segment comparisons).
2. An LLM agent (Gemini) calls those tools and drafts findings, each with evidence and a confidence level.
3. A **grounding validator** checks every number and entity in the draft against the tool outputs the finding cites. Anything unsupported is removed and shown separately.

## How it works

```mermaid
flowchart LR
    A[CSV export<br/>Meta or Google] --> B[Ingest & validate<br/>schema mapping, clear errors]
    B --> C[Tools]
    subgraph C [Tools: every result gets an evidence ID]
      C1[summarize_period]
      C2[detect_anomalies<br/>robust z-score]
      C3[explain_drivers<br/>gradient boosting + SHAP]
      C4[compare_segments]
    end
    C <--> D[LLM agent<br/>Gemini, tool calling]
    D --> E[Draft report<br/>findings + evidence + confidence]
    E --> F{Grounding validator}
    C -. evidence ledger .-> F
    F -->|supported| G[Verified findings]
    F -->|unsupported| H[Removed, with reason]
    G --> I[React dashboard]
    H --> I
```

| Part | What it does | Code |
|---|---|---|
| Ingest | Detects Meta vs Google column names, maps them to one schema, rejects broken files with specific errors (negative spend, clicks > impressions, bad dates) | [`ingest.py`](backend/campaignsense/ingest.py) |
| Anomaly detection | Per ad set and metric, compares each day with the median of the previous 28 days in log space, scaled by MAD. Isolation Forest kept as a baseline. | [`anomaly.py`](backend/campaignsense/anomaly.py) |
| Driver analysis | Gradient-boosted trees predict conversion rate. SHAP values are summed per factor (audience, placement, creative type, day of week, budget). | [`drivers.py`](backend/campaignsense/drivers.py) |
| Agent | Native Gemini tool-calling loop behind a small provider interface (`LLM_PROVIDER`), so other models can be added. Daily call cap. | [`llm.py`](backend/campaignsense/llm.py), [`agent.py`](backend/campaignsense/agent.py) |
| Validator | Extracts numbers and ad set / campaign names from each finding and checks them against the cited evidence (with rounding tolerance) | [`validator.py`](backend/campaignsense/validator.py) |
| Demo mode | The frontend ships a cached report, so it works with no backend and no key. The offline report writer uses the same tools with templates instead of an LLM. | [`build_demo_cache.py`](data/build_demo_cache.py) |

## Evaluation

The data is synthetic, so the ground truth is known. [`synth.py`](backend/campaignsense/synth.py) simulates an account (16 ad sets × 3 placements × 90 days) where we decide in advance:
- **the true drivers of conversion rate** (audience > creative type > placement > day of week; budget has *zero* effect and serves as a distractor), and
- **10 injected anomalies** (spend spikes, CTR drops, conversion-rate drops like a broken pixel, conversion-rate spikes) on known ad sets and days.

Thresholds were tuned on seeds 100–104 only. **All numbers below come from 10 unseen test datasets (seeds 0–9).** Reproduce them with `make eval` (about 10 s).

| Area | Metric | Result (mean ± std, 10 test datasets) |
|---|---|---|
| Anomaly detection: **robust z-score** (chosen) | precision / recall / **F1** | 0.754 / 0.900 / **0.818** ± 0.082 |
| Anomaly detection: Isolation Forest (baseline) | precision / recall / **F1** | 0.340 / 0.793 / **0.474** ± 0.035 |
| Driver recovery (SHAP) | true #1 driver ranked first | 10 / 10 datasets |
| Driver recovery (SHAP) | true top-3 drivers ranked top-3 | 10 / 10 datasets |
| Driver recovery (SHAP) | zero-effect "budget" ranked last | 9 / 10 datasets |
| Driver recovery (SHAP) | Spearman ρ vs true ranking | 0.93 ± 0.05 |
| Driver model | holdout R² (conversion rate) | 0.54 ± 0.04 |
| Validator | clean findings wrongly removed | 0 / 60 |
| Validator | injected fabricated numbers caught | 51 / 58 (87.9%) |
| Validator | injected non-existent ad sets caught | 60 / 60 |
| Validator | injected fake evidence IDs caught | 60 / 60 |

Raw output: [`eval/results.json`](eval/results.json).

**Live-LLM grounding rate (pending).** `python eval/run_eval.py --llm 5` runs the real agent on 5 datasets. It reports the share of LLM claims that were grounded *before* the validator, and the share of findings that had to be removed. This needs an API key, so those numbers are not in the table yet. They will be added only after a real run.

### What the numbers mean
- Robust z-score beats Isolation Forest by a wide margin. The anomalies are *changes relative to an ad set's own recent history*, and that is exactly what a trailing median measures. Isolation Forest looks for globally unusual points and also flags ordinary high-variance days. See [ADR 0001](docs/decisions/0001-anomaly-method.md).
- About 1 in 4 flagged days is a false alarm. Most of these are on low-volume ad sets, where CPA and ROAS swing a lot day to day.
- The validator misses about 12% of fabricated numbers. When a made-up number happens to sit within rounding distance of *some* number in the cited evidence, it passes. Each finding is checked only against the evidence it cites, which shrinks the problem (catch rate rose from 60% to 88%) but does not remove it.

## Limitations & ethics

- **Synthetic data only.** The generator is simple: effects are multiplicative and independent, with no seasonality and no audience overlap. Real accounts are messier, so treat these numbers as an upper bound on real-world performance.
- **Driver analysis is correlational.** SHAP explains the *model*, not the world. In real accounts audiences and creatives are not randomly assigned, so "video has higher CVR" may reflect where video was used. The dashboard says "drives" for readability. The recommended actions are tests, not guarantees.
- **Ad-set-level features can stand in for ad-set identity.** With few ad sets (seen with 8 in the tests), "budget" absorbed part of the creative-type effect. Fewer distinct ad sets means less trustworthy driver rankings.
- **The validator checks numbers and names, not reasoning.** A finding can cite correct numbers and still draw the wrong conclusion, or describe a fall as a rise. It catches fabrication, not every logical error.
- **The offline writer cannot hallucinate,** because it only fills templates with tool outputs. Its 100% grounding is true by construction, not a model result.
- **Privacy.** No real client data is used or stored. Uploaded files are processed in memory and never saved. Free LLM tiers may log prompts, so do not upload confidential client exports to a public deployment.
- **Cost and abuse.** Per-IP rate limit (10 requests/min) and a daily LLM call cap (default 200). Uploads limited to 5 MB.

## Run locally (3 commands)

```bash
make setup          # Python venv + npm install
make dev-backend    # API on http://localhost:8000 (in one terminal)
make dev-frontend   # UI on http://localhost:5173 (in another)
```

Optional: copy `backend/.env.example` to `backend/.env` and add a `GEMINI_API_KEY` (free at aistudio.google.com) to use the live LLM writer. Without a key everything still works with the offline writer. `make test` runs lint, type-check and tests. `make eval` reproduces the table above.

## Tech stack

**Backend:** Python 3.12, FastAPI, pandas, scikit-learn, SHAP, httpx (Gemini REST) · **Frontend:** React 19, TypeScript, Vite, Tailwind CSS, Recharts · **Quality:** pytest (30 tests, 96% coverage on core logic), ruff, mypy, GitHub Actions CI · **Hosting:** Vercel (frontend), Render free tier (API). See [ADR 0003](docs/decisions/0003-hosting.md).

Design decisions: [docs/decisions](docs/decisions) · What I learned: [docs/LEARNING_LOG.md](docs/LEARNING_LOG.md)

## Author

**Ayesha Ufaq** · BS Computer Science, University of South Asia, Lahore · Performance marketing specialist (Meta, Google, TikTok ads).

This project grew out of two experiences. In daily client reporting I saw how much time goes into explaining *why* numbers moved. In my final-year project (BeeTwin), a model that looked 97% accurate on training data scored 0.33 balanced accuracy on unseen hives. CampaignSense is built around that lesson: measure on data the system has not seen, and never trust a number you cannot trace.

MIT licence.
