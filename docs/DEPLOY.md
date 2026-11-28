# Deploying CampaignSense (free tiers, about 10 minutes)

You need: the GitHub repo, a Render account and a Vercel account (sign in to both with GitHub).

## 1. Backend on Render
1. Go to https://dashboard.render.com and choose **New → Blueprint**.
2. Pick the `campaignsense` repo. Render reads `render.yaml` and proposes a service called `campaignsense-api` on the free plan. Click **Apply**.
3. When it asks for the secret env vars:
   - `GEMINI_API_KEY`: your free key from https://aistudio.google.com/apikey (optional; leave empty and set `LLM_PROVIDER=offline` to run without an LLM).
   - `CORS_ORIGINS`: leave empty for now (you fill it in step 3).
4. Wait for the build (3–5 min). Open `https://<your-service>.onrender.com/health`. You should see `{"status":"ok",...}`.

## 2. Frontend on Vercel
1. Go to https://vercel.com/new and import the `campaignsense` repo.
2. Set **Root Directory** to `frontend`. Vercel detects Vite automatically.
3. Add the environment variable `VITE_API_URL` = `https://<your-service>.onrender.com` (no trailing slash).
4. Click **Deploy**. You get a URL like `https://campaignsense.vercel.app`.

## 3. Connect them
1. Back in Render, open the service, go to **Environment**, and set `CORS_ORIGINS` = your Vercel URL. Save; Render redeploys.
2. Put the Vercel URL in the README's "Live demo" line.

## Checks
- The Vercel page loads instantly with the demo report, even if Render is asleep.
- "Upload CSV" with `data/samples/sample_google_export.csv` returns a report. The first upload after idle can take ~50 s while Render wakes up.
