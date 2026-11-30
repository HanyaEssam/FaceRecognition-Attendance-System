# Deploying to Google Cloud (Cloud Run)

```
 Browser (dashboard, kiosk) ──HTTPS──▶ Cloud Run: attendance-api ──▶ Supabase Postgres + Storage
                                              ▲
 Gate PC: camera_worker.py ── RTSP cameras    │ (talks to the database directly, not to the API)
          └───────────────────────────────────┘
```

| Part | Where it runs |
| --- | --- |
| Backend API (`backend/`) | **Cloud Run**, built from `backend/Dockerfile` |
| Database + visitor photos | Supabase (unchanged) |
| Frontend (`frontend/`) | Vercel (already configured), or any static host |
| Camera worker | **On-site PC** at the gate — it needs the local RTSP cameras |

> **Security:** the API has no login yet. Once deployed, anyone with the URL can
> use every endpoint, including employee deletion and visitor National IDs.
> Add authentication before sharing the URL widely.

## Files

| File | Purpose |
| --- | --- |
| `backend/Dockerfile` | API image: Python 3.13, CPU-only PyTorch, PaddleOCR models baked in, non-root user |
| `backend/.dockerignore`, `backend/.gcloudignore` | keep `.env`, `venv/` and tests out of the image / upload |
| `deploy/cloudrun-service.yaml` | Cloud Run settings: 2 vCPU, 4 GiB, 1–3 instances, startup probe, secrets |
| `deploy/setup-gcp.ps1` | one-time project setup |
| `deploy/deploy-backend.ps1` | build + deploy (run for every release) |

## 1. Prerequisites (once)

1. A Google Cloud project with **billing enabled**.
2. Install the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install), then:
   ```powershell
   gcloud auth login
   ```
3. `backend/.env` must contain the production `DATABASE_URL`, `SUPABASE_URL` and
   `SUPABASE_SERVICE_ROLE_KEY`. Keep using the Supabase **pooler** host
   (`*.pooler.supabase.com`): the direct `db.*.supabase.co` host is IPv6-only
   and Cloud Run cannot reach it.

No local Docker is needed: images are built by Cloud Build.

## 2. One-time setup

From the repository root:

```powershell
.\deploy\setup-gcp.ps1 -ProjectId YOUR_PROJECT_ID
```

This enables the Cloud Run, Cloud Build, Artifact Registry and Secret Manager
APIs, creates the `attendance` image repository and the `attendance-api`
service account, and stores the two secrets from `backend/.env` in Secret
Manager. The default region is `europe-west3` (Frankfurt, next to the
Supabase database); pass `-Region` to change it, and use the same region
for the deploy.

To rotate a secret later (e.g. a new database password), update `backend/.env`
and re-run this script, then redeploy.

## 3. Deploy the backend

```powershell
.\deploy\deploy-backend.ps1 -ProjectId YOUR_PROJECT_ID -FrontendUrl "https://YOUR-FRONTEND.vercel.app"
```

- The first build takes roughly 15–25 minutes (PyTorch, PaddlePaddle, OCR
  models). Later builds reuse cached layers only when built locally; Cloud
  Build rebuilds fully, so expect a similar time.
- Images are tagged with the git commit. Commit before deploying; the script
  warns if `backend/` has uncommitted changes.
- `-FrontendUrl` is added to the allowed CORS origins (comma-separate several).

When it finishes it prints the service URL. Check
`https://<service-url>/api/health` — it must show `"models_loaded": true`.

## 4. Point the frontend at the API

In Vercel → Project → Settings → Environment Variables, set

```
VITE_API_URL = https://<service-url>/api
```

and redeploy the frontend (Vite reads this at build time). If the frontend
URL is new, redeploy the backend with it in `-FrontendUrl`, otherwise the
browser blocks requests (CORS error in the console).

Webcam pages (Check In/Out, Kiosk, Add Employee) need HTTPS, which both
Vercel and Cloud Run provide.

## 5. Camera worker at the gate

Run it on a PC on the cameras' network (not on GCP), as in the main README:

```powershell
cd backend
pip install -r requirements.txt
pip uninstall -y opencv-python-headless opencv-contrib-python opencv-python
pip install opencv-python==4.10.0.84    # GUI build for the preview window
.\venv\Scripts\python.exe camera_worker.py
```

It uses the same `backend/.env` (database + RTSP URLs) and writes attendance
straight to the database, so the dashboard shows it immediately. Employee
changes reach the worker within `EMPLOYEE_CACHE_SECONDS` (30 s).

## Database connection budget

Every API instance opens up to `DB_POOL_MAX` (5) connections, and each camera
worker opens a few more. Keep

```
maxScale (3) × DB_POOL_MAX (5) + camera workers (~2 × 2)  <  Supabase pool size
```

Supabase → Project Settings → Database → Connection pooling shows the pool
size. Lower `maxScale` or `DB_POOL_MAX` in `cloudrun-service.yaml` if needed.

## Operating

| Task | Command |
| --- | --- |
| Logs | `gcloud run services logs read attendance-api --region europe-west3 --limit 100` |
| List releases | `gcloud run revisions list --service attendance-api --region europe-west3` |
| Roll back | `gcloud run services update-traffic attendance-api --region europe-west3 --to-revisions REVISION=100` |
| Change a setting | edit `deploy/cloudrun-service.yaml`, run the deploy script |

**Cost:** `minScale: 1` keeps one instance (2 vCPU / 4 GiB) running all the
time so the kiosk never waits for models to load. That is the main cost;
check it in the [pricing calculator](https://cloud.google.com/products/calculator).
Setting `minScale` to `"0"` saves money, but the first request after idle
waits for a cold start.

## Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| Build fails with permission denied on Artifact Registry or logs | The Cloud Build service account lacks roles. Grant it **Artifact Registry Writer** and **Logs Writer** (IAM page), then retry. |
| Deploy fails: "Permission denied on secret" | Re-run `setup-gcp.ps1` (it grants the service account access to the secrets). |
| Revision never becomes ready | Read the logs. `Could not load face models` → model files missing from the image; database errors → check the `DATABASE_URL` secret and that it uses the pooler host. |
| Browser shows CORS errors | Add the frontend origin with `-FrontendUrl` and redeploy. |
| `No database connection became free` in logs | Requests are waiting on the DB pool; raise `DB_POOL_MAX` within the connection budget above. |
