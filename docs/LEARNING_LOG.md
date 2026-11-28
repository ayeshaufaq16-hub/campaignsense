# Learning log

Plain-English notes on each part, followed by interview-style questions. Answer them in your own words (out loud or in writing) before an interview. If you can't answer one, open the file it points to.

---

## 1. Ingest & validation ([`ingest.py`](../backend/campaignsense/ingest.py))
**What:** Meta and Google name the same things differently ("Amount spent (USD)" vs "Cost"). We look at the column names, guess the platform, rename everything to one internal schema, and check the data makes sense: no negative spend, no more clicks than impressions, readable dates.
**Why:** Everything later trusts this data. Bad input must fail loudly, with a message a marketer understands, not a Python stack trace.

1. How does the code decide whether a file is from Meta or Google, and what happens if it can't tell?
2. Why is "more clicks than impressions" an error, but "more conversions than clicks" only a warning?
3. Why do we compute CTR, CPA and ROAS ourselves instead of trusting the export's own columns?
4. What does `safe_div` protect against, and why does it matter for CPA?
5. A client's file has "€1.200,50" in the spend column. What would happen today, and how would you fix it?

## 2. Synthetic data with ground truth ([`synth.py`](../backend/campaignsense/synth.py))
**What:** A fake but realistic ad account where *we* decide the truth. Retargeting converts 1.8× better than baseline. Video creatives convert 1.45× better. Budget has no effect at all. We also plant anomalies on known days.
**Why:** With real data you never know the right answer, so you can't measure whether a detector is correct. With synthetic data you can. It is also safe: no client data.

1. Why did we give budget *zero* effect on purpose?
2. Why does the generator never place anomalies in the first 21 days?
3. Conversions are drawn from a binomial distribution. What does that model, and why does it make CPA noisy for small ad sets?
4. What is the main weakness of evaluating only on synthetic data?
5. How would you make the generator more realistic? Name two changes.

## 3. Anomaly detection ([`anomaly.py`](../backend/campaignsense/anomaly.py), [ADR 0001](decisions/0001-anomaly-method.md))
**What:** For each ad set and metric we ask: is today very different from the last 28 days? "Normal" is the median, "spread" is the median absolute deviation (MAD), and we flag days more than 4.5 spreads away. All of this runs on the log of the value.
**Why median/MAD:** a single crazy day barely moves a median but drags a mean a lot. **Why log:** CPA noise is lopsided. Going from 6 conversions to 3 doubles CPA. In log space, doubling and halving are the same distance.
**Result:** F1 0.82 vs 0.47 for Isolation Forest on 10 unseen datasets.

1. Explain median absolute deviation to a non-technical person.
2. Why do we use only *past* days (`shift(1)`) to build the baseline? What would go wrong otherwise?
3. We tuned thresholds on seeds 100–104 and reported results on seeds 0–9. Why does that matter? Connect it to your BeeTwin experience.
4. Why did Isolation Forest have such low precision here?
5. Most false alarms come from low-volume ad sets. How could you fix that?

## 4. Driver analysis with SHAP ([`drivers.py`](../backend/campaignsense/drivers.py))
**What:** A gradient-boosted tree model predicts conversion rate from audience, placement, creative type, day of week and budget. SHAP then splits each prediction into contributions from each factor. We add up the absolute contributions per factor to rank them.
**Result:** The true #1 driver came first in all 10 test datasets. Zero-effect budget came last in 9/10.

1. What is a SHAP value, in one or two sentences?
2. Why do we weight training rows by clicks?
3. Holdout R² is about 0.54. Is that bad? What limits it, given how the data is generated?
4. Why is SHAP importance not the same as "causes"? Give a marketing example.
5. In the small test fixture, budget ranked above creative type. Why can an ad-set-level feature "absorb" other effects?

## 5. Agent, tools and grounding validator ([`agent.py`](../backend/campaignsense/agent.py), [`validator.py`](../backend/campaignsense/validator.py), [ADR 0002](decisions/0002-agent-design.md))
**What:** The LLM never sees the CSV. It can only call four tools. Each tool result is stored with an evidence ID. The LLM writes findings that cite those IDs. The validator then pulls every number and ad set name out of each finding and checks it appears in the cited evidence. Findings that fail are removed and shown separately with the reason.
**Result:** 0/60 clean findings wrongly removed. 88% of injected fake numbers and 100% of fake ad sets / evidence IDs caught.

1. Why is "tell the LLM not to make up numbers" not enough?
2. Walk through what happens to the claim "CPA rose 35% on AS07" inside the validator.
3. Why did checking against *only the cited* evidence raise the catch rate from 60% to 88%?
4. What kinds of mistakes can the validator *not* catch?
5. Why does the offline writer's 100% grounding rate not prove anything about LLMs?

## 6. API, frontend and deployment ([`api.py`](../backend/campaignsense/api.py), [ADR 0003](decisions/0003-hosting.md))
**What:** FastAPI serves `/health`, `/api/demo` and `/api/analyze`. The React app bundles a cached demo report, so it works even when the free backend is asleep. Rate limiting and a daily LLM call cap protect the free tier.

1. Why is the demo report bundled into the frontend instead of fetched from the API?
2. How does the rate limiter work, and why would it break with two server instances?
3. Where do API keys live, and why are they never in the code or the repo?
4. What does CI check on every push?
5. If a reviewer says "the upload is slow", what is the likely cause and what would you say?
