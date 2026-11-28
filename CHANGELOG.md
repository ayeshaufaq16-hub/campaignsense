# Changelog

All notable changes to this project are documented here. Format: [Keep a Changelog](https://keepachangelog.com/).

## [0.1.0] - 2026-11-29
### Added
- Ingest and validation for Meta- and Google-style CSV exports.
- Synthetic data generator with known drivers and injected anomalies.
- Robust z-score and Isolation Forest anomaly detection, with an evaluation comparing them.
- Gradient-boosted conversion-rate model with SHAP driver analysis.
- Agent tools, evidence ledger and grounding validator.
- Gemini and Claude tool-calling providers, offline template writer, daily call cap.
- FastAPI service with rate limiting, health check and demo endpoint.
- React + TypeScript dashboard with bundled demo mode.
- Reproducible evaluation harness, CI, ADRs.
