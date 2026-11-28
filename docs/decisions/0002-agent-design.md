# ADR 0002: Agent design: the LLM writes, tools supply facts, a validator checks

**Status:** accepted · 2026-11-29

## Context
An LLM summary of campaign data is useful only if its numbers are right. LLMs produce plausible but wrong numbers, especially when asked to do arithmetic over tables.

## Decision
- **Tools compute every fact.** The agent has four tools (`summarize_period`, `detect_anomalies`, `explain_drivers`, `compare_segments`). The model never sees the raw CSV, only tool outputs.
- **Evidence ledger.** Every tool call is stored with an ID (E1, E2…). Findings must cite these IDs.
- **Post-hoc grounding validator.** Every number and every ad set / campaign name in a finding must match the evidence that finding cites, at the precision written (3.1 matches 3.14) or within 1%. Unsupported findings are removed but still shown, with the reason, so nothing is hidden.
- **Confidence is partly mechanical.** The model proposes high/medium/low. The validator lowers it to "low" when the cited tool flagged thin data.
- **Provider interface.** Gemini (free tier, REST) runs its native tool-calling loop behind a small `Provider` interface selected with `LLM_PROVIDER`, so another model can be added without touching the agent. An offline template writer uses the same tools for demo mode and tests.

## Why not alternatives
- *Ask the LLM to "only use given numbers"*: a prompt is a request, not a guarantee. We keep the prompt rule and still verify.
- *Generate the whole report from templates*: fully grounded, but rigid. We keep it as the offline fallback.
- *Check against all tool outputs, not only cited ones*: tested first, but it caught only 60% of injected fake numbers. With thousands of numbers in the ledger, fakes match by coincidence. Restricting to cited evidence raised this to 88%.

## Consequences
- The validator checks *what* is claimed, not whether the reasoning is right.
- Cost: one report is up to 8 LLM calls. A daily cap stops runaway spend.
