# ADR 0003: Vercel for the frontend, Render free tier for the API

**Status:** accepted · 2026-11-29

## Context
Everything must run on free tiers. Reviewers must always be able to see a working demo.

## Options
| Host | Pros | Cons |
|---|---|---|
| Vercel Python functions | Same platform as the frontend | 250 MB bundle limit; pandas + scikit-learn + SHAP is close to or over it; cold starts per request |
| Hugging Face Spaces (Docker) | Generous RAM, ML-friendly | Docker setup; sleeps after inactivity; less standard for an API |
| Fly.io | Fast, always-on possible | Needs a payment card on file |
| **Render (free web service)** | Deploys from GitHub with `render.yaml`; health checks; no card | Sleeps after ~15 min idle (~50 s cold start); 512 MB RAM |

## Decision
Frontend on **Vercel** (static Vite build, instant global loads). API on **Render** free tier, defined in `render.yaml`.

## Consequences
- The cold start is hidden from reviewers: **demo mode is bundled into the frontend**, so the page shows a full report instantly, even while the API is asleep. Only uploads wait for the API, and the UI explains the wait.
- 512 MB RAM should be enough: locally the API process held about 95 MB (RSS, macOS) after serving the demo and one upload. Recheck on Render after the first deploy.
