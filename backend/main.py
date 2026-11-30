"""
main.py -- FastAPI backend for the Face Recognition Attendance System.

Face recognition pipeline:
    YuNet -> face detection
    SFace -> face recognition
Liveness detection is NOT currently enabled.

Recognition/attendance rules live in kiosk_service.py and are shared with
the RTSP camera worker (camera_worker.py).

Run:
    uvicorn main:app --reload --port 8000
"""

import base64
import io
import logging
import os
from contextlib import asynccontextmanager
from datetime import date, datetime
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

# Load .env before importing modules that read configuration at import time.
load_dotenv()

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("attendance.api")

from clock import local_today  # noqa: E402
from db import (  # noqa: E402
    add_employee,
    add_plate_logs,
    delete_employee,
    get_all_employees,
    get_attendance_df,
    get_daily_hours_summary,
    get_employee,
    get_employee_attendance_df,
    get_employee_insights,
    get_live_presence,
    get_plate_log_image,
    get_plate_logs_df,
    get_today_summary,
    get_visitor,
    get_visitor_counts,
    get_visitor_national_id_photo_path,
    get_visitor_photo_path,
    get_visitor_photo_url,
    get_visitors_df,
    init_db,
    replace_visitor_national_id_photo,
    update_employee_profile,
    update_visitor_identity,
)
from face_pipeline import FacePipeline, face_quality_score  # noqa: E402
from ocr_service import (  # noqa: E402
    OCR_DEBUG,
    extract_id_data,
    is_valid_egyptian_national_id,
    normalize_digits,
)

import kiosk_service  # noqa: E402
import plate_service  # noqa: E402


# ============================================================
# App setup
# ============================================================

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize heavyweight plate models before accepting requests."""
    plate_service.initialize()
    yield


app = FastAPI(title="Face Recognition Attendance API", lifespan=lifespan)
router = APIRouter(prefix="/api")

_allow_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "https://face-recognition-attendance-system-topaz.vercel.app",
]
for origin in os.environ.get("FRONTEND_URL", "").split(","):
    origin = origin.strip().rstrip("/")
    if origin and origin not in _allow_origins:
        _allow_origins.append(origin)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()

pipeline = None
MODELS_LOADED = False
try:
    logger.info("Loading YuNet + SFace...")
    pipeline = FacePipeline()
    kiosk_service.set_pipeline(pipeline)
    MODELS_LOADED = True
    logger.info("YuNet + SFace loaded successfully.")
except Exception:
    logger.exception("Could not load face models")


# ============================================================
# Shared helpers
# ============================================================

_ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/png"}


def _require_models():
    if not MODELS_LOADED:
        raise HTTPException(status_code=503, detail="Face models are not loaded on the server.")


def _bad_request(detail):
    return HTTPException(status_code=400, detail=detail)


def _upload_content_type(file: UploadFile) -> str:
    return (file.content_type or "").split(";", 1)[0].strip().lower()


def decode_image(b64_string: str) -> np.ndarray:
    """Decode a base64 image sent by the React frontend into an OpenCV BGR image."""
    try:
        if "," in b64_string:
            b64_string = b64_string.split(",", 1)[1]
        frame = cv2.imdecode(np.frombuffer(base64.b64decode(b64_string), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("OpenCV could not decode image.")
        return frame
    except Exception as error:
        raise _bad_request(f"Could not decode image data: {error}") from error


def _records(df: pd.DataFrame):
    """DataFrame -> JSON-safe list of dicts (NaN becomes None)."""
    if df.empty:
        return []
    return df.astype(object).where(df.notnull(), None).to_dict(orient="records")


def _download(df: pd.DataFrame, file_format: str, basename: str, sheet_name: str):
    """Stream a DataFrame as CSV or XLSX."""
    if file_format == "csv":
        buffer = io.StringIO()
        df.to_csv(buffer, index=False)
        return StreamingResponse(
            iter([buffer.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{basename}.csv"'},
        )

    if file_format == "xlsx":
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name=sheet_name)
        buffer.seek(0)
        return StreamingResponse(
            buffer,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{basename}.xlsx"'},
        )

    raise _bad_request("Format must be csv or xlsx.")


def _without_embedding(employee):
    """Never expose face embeddings to the frontend."""
    return {key: value for key, value in employee.items() if key != "embedding"}


# ============================================================
# Request models
# ============================================================

class CheckInRequest(BaseModel):
    image: str
    action: str  # check_in / check_out
    camera: str = "main gate in"


class EmployeeCreate(BaseModel):
    name: str
    department: str
    shift_start: str = "09:00"
    shift_end: str = "17:00"
    images: List[str]  # enrollment photos
    national_id: Optional[str] = None
    job_title: Optional[str] = None
    gender: Optional[str] = None
    religion: Optional[str] = None
    marital_status: Optional[str] = None
    birth_date: Optional[str] = None
    address: Optional[str] = None
    hire_date: Optional[str] = None
    termination_date: Optional[str] = None
    working_days: Optional[str] = "0,1,2,3,4"
    notes: Optional[str] = None


class EmployeeProfileUpdate(BaseModel):
    name: Optional[str] = None
    department: Optional[str] = None
    shift_start: Optional[str] = None
    shift_end: Optional[str] = None
    national_id: Optional[str] = None
    job_title: Optional[str] = None
    gender: Optional[str] = None
    religion: Optional[str] = None
    marital_status: Optional[str] = None
    birth_date: Optional[str] = None
    address: Optional[str] = None
    employee_status: Optional[str] = None
    hire_date: Optional[str] = None
    termination_date: Optional[str] = None
    working_days: Optional[str] = None
    notes: Optional[str] = None


class KioskScanRequest(BaseModel):
    images: List[str]  # burst of frames from the React kiosk
    camera: str = "main gate in"
    direction: str = "auto"  # in / out / auto


class VisitorIdentityUpdate(BaseModel):
    full_name: str
    national_id: str
    address: Optional[str] = None


# ============================================================
# License plates
# ============================================================

@router.get("/plates/status")
def plate_detector_status():
    return plate_service.status()


@router.post("/plates/detect")
async def detect_license_plates(file: UploadFile = File(...)):
    content_type = _upload_content_type(file)
    if content_type not in _ALLOWED_IMAGE_TYPES:
        raise _bad_request("Plate image must be a JPEG or PNG file.")

    image_bytes = await file.read()
    if not image_bytes:
        raise _bad_request("The uploaded image is empty.")

    try:
        result = await run_in_threadpool(plate_service.detect, image_bytes)
        log_ids = await run_in_threadpool(add_plate_logs, result["plates"], image_bytes, content_type)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise _bad_request(str(error)) from error
    except Exception as error:
        logger.exception("Plate detection failed")
        raise HTTPException(status_code=500, detail="Plate detection failed.") from error

    for plate, log_id in zip(result["plates"], log_ids):
        plate["car_id"] = log_id
    return result


@router.get("/plates/logs")
def plate_logs(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    search: Optional[str] = None,
    vehicle_type: Optional[str] = None,
    plate_type: Optional[str] = None,
):
    return _records(get_plate_logs_df(start_date, end_date, search, vehicle_type, plate_type))


@router.get("/plates/logs/{car_id}/image")
def plate_log_image(car_id: int):
    stored = get_plate_log_image(car_id)
    if not stored:
        raise HTTPException(status_code=404, detail="Plate image not found.")
    image_bytes, content_type = stored
    return StreamingResponse(io.BytesIO(image_bytes), media_type=content_type)


@router.get("/plates/logs/export/{file_format}")
def export_plate_logs(
    file_format: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    search: Optional[str] = None,
    vehicle_type: Optional[str] = None,
    plate_type: Optional[str] = None,
):
    df = get_plate_logs_df(start_date, end_date, search, vehicle_type, plate_type)
    if not df.empty:
        df["view_image"] = df["car_id"].map(lambda value: f"/api/plates/logs/{value}/image")
    return _download(df, file_format, "plate_logs", "Plate Logs")


# ============================================================
# Employees
# ============================================================

def _employee_or_404(employee_id: int):
    employee = get_employee(employee_id)
    if employee is None:
        raise HTTPException(status_code=404, detail="Employee not found.")
    return employee


def _validated_period(start_date: Optional[str], end_date: Optional[str]):
    today = local_today()
    try:
        start = date.fromisoformat(start_date) if start_date else today.replace(day=1)
        end = date.fromisoformat(end_date) if end_date else today
    except ValueError as error:
        raise _bad_request("Dates must use YYYY-MM-DD format.") from error

    end = min(end, today)
    if start > end:
        raise _bad_request("start_date must be on or before end_date.")
    if (end - start).days > 1095:
        raise _bad_request("Date range cannot exceed three years.")
    return start.isoformat(), end.isoformat()


def _validate_employee_fields(fields, current=None):
    """
    Validate and normalize employee fields before they reach the DB.

    Used by BOTH create and update so a bad value (e.g. shift_start
    "9am") can never be stored -- log_check_in depends on these formats.
    Only keys present in `fields` are checked. `current` is the stored
    employee for updates, used for cross-field checks.

    Returns a normalized copy of `fields`.
    """
    fields = dict(fields)

    if "name" in fields:
        fields["name"] = (fields["name"] or "").strip()
        if not fields["name"]:
            raise _bad_request("Employee name cannot be empty.")

    if fields.get("employee_status") and fields["employee_status"] not in {"whitelist", "blacklist"}:
        raise _bad_request("employee_status must be whitelist or blacklist.")

    if "working_days" in fields:
        try:
            days = {int(day) for day in (fields["working_days"] or "").split(",") if day.strip() != ""}
        except ValueError as error:
            raise _bad_request("working_days must contain weekday numbers 0 through 6.") from error
        if not days or any(day < 0 or day > 6 for day in days):
            raise _bad_request("Select at least one valid working day.")
        fields["working_days"] = ",".join(str(day) for day in sorted(days))

    for key in ("hire_date", "termination_date", "birth_date"):
        if fields.get(key):
            try:
                fields[key] = date.fromisoformat(fields[key]).isoformat()
            except ValueError as error:
                raise _bad_request(f"{key} must use YYYY-MM-DD format.") from error
        elif key in fields:
            fields[key] = None

    # Shift times are required whenever they are provided at all.
    for key in ("shift_start", "shift_end"):
        if key in fields:
            try:
                fields[key] = datetime.strptime((fields[key] or "").strip(), "%H:%M").strftime("%H:%M")
            except ValueError as error:
                raise _bad_request(f"{key} must use HH:MM format.") from error

    current = current or {}
    hire_date = fields.get("hire_date", current.get("hire_date"))
    termination_date = fields.get("termination_date", current.get("termination_date"))
    if hire_date and termination_date and termination_date < hire_date:
        raise _bad_request("termination_date cannot be earlier than hire_date.")

    return fields


def _enrollment_embedding(images: List[str]):
    """
    Build one normalized face embedding from the enrollment photos.

    Uses the LARGEST face in each photo (the person being enrolled, not
    someone in the background) and rejects the request when the photos do
    not show the same person. Returns (embedding, captures_used).
    """
    embeddings = []
    for img_b64 in images:
        try:
            frame = decode_image(img_b64)
            faces = pipeline.detect_faces(frame)
            if faces is None or len(faces) == 0:
                continue
            largest = max(faces, key=lambda face: face[2] * face[3])
            embedding = pipeline.get_embedding(frame, largest)
            embeddings.append(embedding / (np.linalg.norm(embedding) or 1.0))
        except Exception:
            # An unreadable photo is skipped; the others may still be usable.
            logger.exception("Employee enrollment image error")

    if not embeddings:
        raise _bad_request("No face was detected in any submitted employee image.")

    reference = {"embedding": embeddings[0]}
    for embedding in embeddings[1:]:
        same_person, _ = pipeline.match(embedding, [reference])
        if same_person is None:
            raise _bad_request("The enrollment photos do not appear to show the same person. Retake them.")

    average = np.mean(embeddings, axis=0)
    return average / (np.linalg.norm(average) or 1.0), len(embeddings)


@router.get("/employees")
def list_employees():
    return [_without_embedding(employee) for employee in get_all_employees()]


@router.get("/employees/{employee_id}/attendance/export/{file_format}")
def export_employee_attendance(
    employee_id: int,
    file_format: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
):
    employee = _employee_or_404(employee_id)
    start, end = _validated_period(start_date, end_date)
    safe_name = "".join(character if character.isalnum() else "_" for character in employee["name"]).strip("_")
    return _download(
        get_employee_attendance_df(employee_id, start, end),
        file_format,
        f"{safe_name}_attendance",
        "Attendance",
    )


@router.get("/employees/{employee_id}/attendance/insights")
def employee_attendance_insights(employee_id: int, start_date: Optional[str] = None, end_date: Optional[str] = None):
    _employee_or_404(employee_id)
    start, end = _validated_period(start_date, end_date)
    return get_employee_insights(employee_id, start, end)


@router.get("/employees/{employee_id}/attendance")
def employee_attendance(employee_id: int, start_date: Optional[str] = None, end_date: Optional[str] = None):
    _employee_or_404(employee_id)
    start, end = _validated_period(start_date, end_date)
    return _records(get_employee_attendance_df(employee_id, start, end))


@router.get("/employees/{employee_id}")
def employee_detail(employee_id: int):
    return _without_embedding(_employee_or_404(employee_id))


@router.post("/employees")
def create_employee(payload: EmployeeCreate):
    _require_models()

    if not payload.images:
        raise _bad_request("At least one employee image is required.")

    profile = _validate_employee_fields(payload.model_dump(exclude={"images"}, exclude_none=True))
    embedding, captures_used = _enrollment_embedding(payload.images)

    # Refuse to enroll a face that already belongs to someone: two records
    # for one person would make recognition pick either one.
    existing, score = pipeline.match(embedding, get_all_employees())
    if existing is not None:
        raise HTTPException(
            status_code=409,
            detail=f"This face is already enrolled as {existing['name']} (employee #{existing['id']}).",
        )

    employee_id = add_employee(profile.pop("name"), profile.pop("department"), embedding, **profile)
    kiosk_service.invalidate_employee_cache()

    return {"status": "created", "id": employee_id, "captures_used": captures_used}


@router.put("/employees/{employee_id}")
def edit_employee(employee_id: int, payload: EmployeeProfileUpdate):
    current = _employee_or_404(employee_id)

    fields = {key: getattr(payload, key) for key in payload.model_fields_set}
    if not fields:
        raise _bad_request("No fields were provided to update.")

    update_employee_profile(employee_id, **_validate_employee_fields(fields, current=current))
    kiosk_service.invalidate_employee_cache()
    return {"status": "updated"}


@router.delete("/employees/{employee_id}")
def remove_employee(employee_id: int):
    _employee_or_404(employee_id)
    delete_employee(employee_id)
    kiosk_service.invalidate_employee_cache()
    return {"status": "deleted"}


# ============================================================
# Check-in / kiosk
# ============================================================
# Both the browser endpoints below and camera_worker.py go through
# kiosk_service, so they share the same recognition and attendance rules.

@router.post("/checkin")
def checkin(payload: CheckInRequest):
    _require_models()

    action = payload.action.strip().lower()
    if action not in {"check_in", "check_out"}:
        raise _bad_request('action must be "check_in" or "check_out".')

    result = kiosk_service.process_frame(
        decode_image(payload.image),
        camera=payload.camera,
        direction="in" if action == "check_in" else "out",
    )

    if result["faces_detected"] == 0:
        result["results"] = [
            {"result": "no_face", "message": "No face detected. Try again with better lighting."}
        ]
    return result


# Faces whose centers are this close in consecutive burst frames are
# treated as the same person.
_BURST_MATCH_DISTANCE_PX = 60


def _group_burst_faces(frames_faces):
    """
    Group detections of the same person across burst frames, so each
    person is processed once using their sharpest occurrence.
    """
    groups = []
    for frame, faces in frames_faces:
        if faces is None:
            continue
        for face_row in faces:
            cx = face_row[0] + face_row[2] / 2
            cy = face_row[1] + face_row[3] / 2

            best_group, best_distance = None, _BURST_MATCH_DISTANCE_PX
            for group in groups:
                gx, gy = group["center"]
                distance = ((gx - cx) ** 2 + (gy - cy) ** 2) ** 0.5
                if distance < best_distance:
                    best_group, best_distance = group, distance

            if best_group is None:
                best_group = {"items": []}
                groups.append(best_group)

            best_group["items"].append((frame, face_row, face_quality_score(frame, face_row)))
            best_group["center"] = (cx, cy)  # track the latest location
    return groups


@router.post("/kiosk/scan")
def kiosk_scan(payload: KioskScanRequest):
    requested_direction = payload.direction.strip().lower()
    if requested_direction not in {"in", "out", "auto"}:
        raise _bad_request('direction must be "in", "out", or "auto".')

    _require_models()

    if not payload.images:
        raise _bad_request("At least one image is required.")

    frames_faces = []
    for img_b64 in payload.images:
        try:
            frame = decode_image(img_b64)
            frames_faces.append((frame, pipeline.detect_faces(frame)))
        except Exception:
            logger.exception("Kiosk burst frame error")

    groups = _group_burst_faces(frames_faces)

    results = []
    for group in groups:
        frame, face_row, _ = max(group["items"], key=lambda item: item[2])
        try:
            results.append(
                kiosk_service.process_one_face(
                    frame,
                    face_row,
                    camera=payload.camera,
                    requested_direction=requested_direction,
                )
            )
        except Exception as error:
            logger.exception("Kiosk face processing error")
            results.append({"result": "processing_error", "message": str(error)})

    return {"faces_detected": len(groups), "results": results}


# ============================================================
# Attendance
# ============================================================

def _attendance_df(start_date, end_date, department, status, search):
    """
    Attendance sessions for the Attendance Log filters. Date, department
    and name are filtered in SQL. Status is applied afterwards because the
    outside-time metrics need every session of a day.
    """
    df = get_attendance_df(start_date, end_date, department=department, search=search)
    if status and not df.empty:
        df = df[df["status"] == status]
    return df


@router.get("/attendance")
def attendance(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    department: Optional[str] = None,
    status: Optional[str] = None,
    search: Optional[str] = None,
):
    return _records(_attendance_df(start_date, end_date, department, status, search))


@router.get("/attendance/summary")
def attendance_summary(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    department: Optional[str] = None,
    search: Optional[str] = None,
):
    return _records(get_daily_hours_summary(start_date, end_date, department, search))


@router.get("/attendance/export/{file_format}")
def export_attendance(
    file_format: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    department: Optional[str] = None,
    status: Optional[str] = None,
    search: Optional[str] = None,
):
    df = _attendance_df(start_date, end_date, department, status, search)
    return _download(df, file_format, "attendance_log", "Attendance")


# ============================================================
# Visitors
# ============================================================

def _masked_national_id(value):
    if not value:
        return None
    value = str(value)
    if len(value) <= 4:
        return "*" * len(value)
    return "*" * (len(value) - 4) + value[-4:]


@router.post("/visitors/national-id/scan")
async def scan_visitor_national_id(file: UploadFile = File(...), visitor_id: int = Form(...)):
    content_type = _upload_content_type(file)
    if content_type not in _ALLOWED_IMAGE_TYPES:
        raise _bad_request("National ID image must be a JPEG or PNG file.")

    image_bytes = await file.read()
    if not image_bytes:
        raise _bad_request("The uploaded image is empty.")

    if get_visitor(visitor_id) is None:
        raise HTTPException(status_code=404, detail="Visitor not found.")

    try:
        result = await run_in_threadpool(extract_id_data, image_bytes)
    except ValueError as error:
        raise _bad_request("Could not read the uploaded National ID image.") from error
    except Exception as error:
        # Privacy: log only the error type, never OCR content.
        logger.error("National ID OCR request failed: %s", type(error).__name__)
        raise HTTPException(
            status_code=500, detail="National ID scanning failed. Please try another image."
        ) from error

    response_data = dict(result)
    if not OCR_DEBUG:
        response_data.pop("debug", None)

    try:
        national_id_photo_path = await run_in_threadpool(
            replace_visitor_national_id_photo, visitor_id, image_bytes, content_type
        )
    except Exception as error:
        logger.error("National ID photo save failed: %s", type(error).__name__)
        raise HTTPException(
            status_code=500, detail="The National ID was scanned, but its photo could not be saved."
        ) from error

    if not national_id_photo_path:
        raise HTTPException(status_code=503, detail="Visitor ID photo storage is not configured.")

    return {"success": True, "data": response_data, "national_id_photo_path": national_id_photo_path}


@router.put("/visitors/{visitor_id}/identity")
def confirm_visitor_identity(visitor_id: int, payload: VisitorIdentityUpdate):
    full_name = payload.full_name.strip()
    national_id = normalize_digits(payload.national_id.strip())
    address = payload.address.strip() if payload.address else None

    if not full_name:
        raise _bad_request("Visitor name is required.")
    if not is_valid_egyptian_national_id(national_id):
        raise _bad_request("Invalid Egyptian National ID.")

    if update_visitor_identity(visitor_id, full_name, national_id, address, identity_verified=True) is None:
        raise HTTPException(status_code=404, detail="Visitor not found.")

    return {"status": "updated", "visitor_id": visitor_id, "identity_verified": True}


@router.get("/visitors")
def visitors(start_date: Optional[str] = None, end_date: Optional[str] = None):
    records = _records(get_visitors_df(start_date, end_date))
    for record in records:
        masked_national_id = _masked_national_id(record.get("national_id"))
        record["national_id"] = masked_national_id
        record["national_id_masked"] = masked_national_id

    count_today, total_all_time = get_visitor_counts()
    return {"records": records, "total_all_time": total_all_time, "count_today": count_today}


@router.get("/visitors/export/{file_format}")
def export_visitors(file_format: str, start_date: Optional[str] = None, end_date: Optional[str] = None):
    return _download(get_visitors_df(start_date, end_date), file_format, "visitor_log", "Visitors")


@router.get("/visitors/{visitor_id}")
def visitor_detail(visitor_id: int):
    visitor = get_visitor(visitor_id)
    if visitor is None:
        raise HTTPException(status_code=404, detail="Visitor not found.")
    return visitor


def _signed_photo_url(photo_path, missing_detail, storage_detail):
    if not photo_path:
        raise HTTPException(status_code=404, detail=missing_detail)
    url = get_visitor_photo_url(photo_path)
    if not url:
        raise HTTPException(status_code=503, detail=storage_detail)
    return {"url": url}


@router.get("/visitors/{visitor_id}/photo-url")
def visitor_photo_url(visitor_id: int):
    return _signed_photo_url(
        get_visitor_photo_path(visitor_id),
        "No photo is stored for this visitor.",
        "Could not generate visitor photo URL. Storage may not be configured.",
    )


@router.get("/visitors/{visitor_id}/national-id-photo-url")
def visitor_national_id_photo_url(visitor_id: int):
    return _signed_photo_url(
        get_visitor_national_id_photo_path(visitor_id),
        "No scanned National ID is stored for this visitor.",
        "Could not generate National ID image URL. Storage may not be configured.",
    )


# ============================================================
# Dashboard
# ============================================================

@router.get("/dashboard/presence")
def dashboard_presence():
    return get_live_presence()


@router.get("/dashboard/stats")
def dashboard_stats():
    total_employees, attended_today, absent_today = get_today_summary()
    visitors_today, total_visitors = get_visitor_counts()

    stats = {
        "total_employees": total_employees,
        "attended_today": attended_today,
        "absent_today": absent_today,
        "visitors_today": visitors_today,
        "total_visitors_all_time": total_visitors,
        "on_time_pct": 0,
        "late_pct": 0,
        "top_attendees": [],
        "top_by_hours": [],
        "by_department": [],
    }

    df = get_attendance_df()
    if df.empty:
        return stats

    punctuality = df[df["status"].isin(["on_time", "late"])]
    if len(punctuality):
        stats["on_time_pct"] = round((punctuality["status"] == "on_time").mean() * 100)
        stats["late_pct"] = round((punctuality["status"] == "late").mean() * 100)

    # Count attended DAYS, not sessions: three lunch-break sessions in one
    # day are one day of attendance. Group by id so two employees with the
    # same name are not merged.
    attended_days = df[df["check_in"].notna()].drop_duplicates(["employee_id", "date"])

    top_attendees = attended_days.groupby(["employee_id", "name"]).size().sort_values(ascending=False).head(10)
    stats["top_attendees"] = [
        {"name": name, "count": int(count)} for (_, name), count in top_attendees.items()
    ]

    hours = df.dropna(subset=["work_hours"])
    if not hours.empty:
        top_hours = hours.groupby(["employee_id", "name"])["work_hours"].sum().sort_values(ascending=False).head(10)
        stats["top_by_hours"] = [
            {"name": name, "hours": round(float(total), 2)} for (_, name), total in top_hours.items()
        ]

    by_department = (
        attended_days.groupby(attended_days["department"].fillna("No department"))
        .size()
        .sort_values(ascending=False)
    )
    stats["by_department"] = [
        {"department": department, "count": int(count)} for department, count in by_department.items()
    ]

    return stats


# ============================================================
# Health
# ============================================================

@router.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": MODELS_LOADED,
        "face_detector": "YuNet",
        "face_recognizer": "SFace",
        "liveness_enabled": False,
        "kiosk_endpoint": "/api/kiosk/scan",
        "supported_directions": ["in", "out", "auto"],
    }


@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "Face Recognition Attendance API is running",
        "docs": "/docs",
        "health": "/api/health",
    }


app.include_router(router)
