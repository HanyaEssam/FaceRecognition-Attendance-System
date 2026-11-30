# Face Recognition Attendance — FastAPI + React

Two separate apps that talk over HTTP:

```
backend/    FastAPI — face recognition, attendance, visitors, ID OCR, license plates
frontend/   React (Vite) — the dashboard UI, calls the backend's REST API
```

Faces are detected with YuNet and recognized with SFace (OpenCV). Visitor
National IDs are read with PaddleOCR, and vehicle plates with a YOLO plate
detector plus a YOLO character reader (PaddleOCR as fallback).

---

## Backend setup

```powershell
cd backend
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create `backend/.env` with at least the database connection:

```dotenv
DATABASE_URL=postgresql://user:password@host:5432/attendance
# Optional: visitor and National ID photos (Supabase Storage, bucket "visitor-photos")
SUPABASE_URL=https://<project>.supabase.co
SUPABASE_SERVICE_ROLE_KEY=...
```

Tables are created and migrated automatically when the API starts.

Run the API:
```powershell
uvicorn main:app --reload --port 8000
```

Check it's alive: open `http://localhost:8000/api/health` — it should show
`"models_loaded": true`. If it is `false`, the terminal logs which face model
could not be loaded. Interactive API docs are at `http://localhost:8000/docs`.

### Models

All model files live in `backend/models/`:

| File | Used for | How to get it |
| --- | --- | --- |
| `face_detection_yunet.onnx` | face detection | `python download_models.py` |
| `face_recognition_sface.onnx` | face recognition | `python download_models.py` |
| `plate_detector.pt` | license-plate detection | trained YOLO model (in the repo) |
| `plate_character_reader.pt` | reading plate characters (optional; PaddleOCR is used without it) | trained YOLO model (in the repo) |

PaddleOCR downloads its own models on first start.

### Dual RTSP camera worker

Configure both streams in `backend/.env`:

```dotenv
CAMERAIN_RTSP_URL=rtsp://...
CAMERAOUT_RTSP_URL=rtsp://...
```

Then start both cameras from the backend directory:

```powershell
.\venv\Scripts\python.exe camera_worker.py
```

The launcher runs the entrance as `main gate in` / `in` and the exit as
`main gate out` / `out` in separate processes, so both streams run
independently. The preview window needs OpenCV with GUI support (see the
note in `requirements.txt`); without it the workers keep running headless.

### Optional settings (`backend/.env`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `APP_TIMEZONE` | `Africa/Cairo` | Timezone for every attendance/visitor date and time, independent of the server's clock |
| `FRONTEND_URL` | — | Extra allowed CORS origins, comma-separated |
| `LOG_LEVEL` | `INFO` | `DEBUG` also logs per-step recognition timings |
| `CAMERA_PREVIEW` | `true` | `false` runs camera workers without a preview window |
| `CAMERA_PROCESS_INTERVAL` | `0.5` | Seconds between recognized frames in the camera worker |
| `DB_POOL_MIN` / `DB_POOL_MAX` | `1` / `10` | Database connection pool size |
| `KIOSK_COOLDOWN_SECONDS` | `10` | Ignore the same person on the same camera for this long |
| `MIN_MINUTES_BEFORE_CHECKOUT` | `60` | `auto` direction only: minimum time between check-in and check-out |
| `MIN_FACE_SHARPNESS` | `20` | Faces blurrier than this are skipped |
| `VISITOR_REMATCH_THRESHOLD` | `0.30` | Similarity needed to recognize a returning visitor |
| `EMPLOYEE_CACHE_SECONDS` | `30` | How long recognition caches the employee list (camera workers pick up profile changes within this time) |
| `OCR_DEBUG` | `false` | Include raw OCR candidates in National ID scan responses |

## Frontend setup

In a **second terminal**:
```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The frontend calls `http://localhost:8000/api`
by default; set `VITE_API_URL` (for example in `frontend/.env.local`) to use
another backend.

The browser pages use the computer's webcam through `getUserMedia`, so the
browser asks for camera permission on the Check In/Out, Kiosk and Add
Employee pages. Camera access needs `https://` or `localhost`.

## Deployment

The backend deploys to Google Cloud Run — see [deploy/README.md](deploy/README.md).

## What's implemented

- **Dashboard** — live presence (inside / outside / not arrived / checked out), active employees, attended and absent today (absent = scheduled today and not arrived), visitors today and all-time, on-time/late %, most-attending employees by days attended and by work hours, attended days by department
- **Check In/Out** — capture or upload a photo; the camera bar chooses the entrance (check in) or exit (check out)
- **Kiosk Mode** — continuous, motion-triggered scanning with burst capture
- **Employees** — searchable list and profile pages with editable details, schedule, notes, KPIs, charts, calendar heatmap, exports and exception flags. Blacklisted employees are recognized but not logged; terminated employees are no longer matched
- **Add Employee** — enrollment from 3 webcam photos or 1 uploaded photo; photos of different people, or a face that is already enrolled, are rejected
- **Visitors** — unrecognized faces are logged as visitors, with National ID scanning (OCR) and receptionist confirmation
- **Attendance Log** — date, name, department and status filters; CSV/XLSX downloads use the same filters; print
- **Plate Detection / Plates Logs** — upload a vehicle image, read Arabic plates, classify plate type; searchable log with exports

## Known limitations
- No login: anyone who can reach the API can use every endpoint. Keep it on a trusted network.
- Liveness detection is not enabled.
- Shifts that cross midnight are not supported: a session must be closed on the day it started.
- Historical absence uses hire/termination dates and working weekdays. Public holidays and leave are not included.
- Deleting an employee deletes their attendance history too — no undo.

## Project structure
```
backend/
├── main.py               # FastAPI app — all REST endpoints
├── db.py                 # PostgreSQL storage: employees, attendance, visitors, plates
├── kiosk_service.py      # recognition + attendance rules (shared by API and camera worker)
├── camera_worker.py      # RTSP camera workers (entrance + exit)
├── face_pipeline.py      # YuNet + SFace detection and recognition
├── ocr_service.py        # Egyptian National ID OCR (PaddleOCR)
├── plate_service.py      # license-plate detection and reading
├── clock.py              # site-timezone "now" / "today"
├── text_utils.py         # shared text helpers
├── download_models.py    # fetches YuNet + SFace
├── mock_employees.py     # inserts sample employees for testing
├── tests/                # unit tests (python -m unittest discover -s tests)
├── requirements.txt
└── models/               # model files (see "Models")

frontend/
├── src/
│   ├── api.js            # all backend API calls
│   ├── App.jsx           # routes
│   ├── components/
│   │   ├── Layout.jsx          # sidebar + camera toggle bar
│   │   └── WebcamCapture.jsx   # reusable browser webcam component
│   ├── utils/
│   │   ├── dates.js            # local-date helper
│   │   ├── duration.js         # duration formatting
│   │   └── scanResults.js      # scan result -> message (Kiosk, Check In/Out)
│   └── pages/
│       ├── Dashboard.jsx, CheckInOut.jsx, kiosk.jsx
│       ├── Employees.jsx, EmployeeProfile.jsx, AddEmployee.jsx
│       ├── Visitors.jsx, AttendanceLog.jsx
│       ├── PlateDetection.jsx, PlateLogs.jsx
│       └── Settings.jsx
└── package.json
```
