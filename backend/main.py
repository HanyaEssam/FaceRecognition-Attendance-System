"""
main.py
--------

FastAPI backend for the Face Recognition Attendance System.

Current face-recognition pipeline:
    YuNet  -> face detection
    SFace  -> face recognition

Liveness detection is NOT currently enabled.

The kiosk recognition/business logic is moved to:

    kiosk_service.py

The Hikvision RTSP camera will later run through:

    camera_worker.py

Run:
    uvicorn main:app --reload --port 8000
"""

# ============================================================
# Imports
# ============================================================

import base64
import io
import os

from contextlib import asynccontextmanager
from datetime import date, datetime
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd

from dotenv import load_dotenv

from fastapi import (
    APIRouter,
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool


# ============================================================
# Environment
# ============================================================

load_dotenv()


# ============================================================
# National ID OCR
# ============================================================

from ocr_service import (
    extract_id_data,
    is_valid_egyptian_national_id,
    normalize_digits,
)


# ============================================================
# Database imports
# ============================================================

from db import (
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
    get_visitor_count_today,
    get_visitor,
    get_visitors_df,
    init_db,
    get_visitor_photo_path,
    get_visitor_photo_url,
    get_visitor_national_id_photo_path,
    replace_visitor_national_id_photo,
    update_visitor_identity,
    update_employee_profile,
)


# ============================================================
# Face recognition imports
# ============================================================

from face_pipeline import (
    FacePipeline,
    face_quality_score,
)


# ============================================================
# Kiosk service
# ============================================================

import kiosk_service
import plate_service


# ============================================================
# FastAPI
# ============================================================


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize heavyweight plate models before accepting requests."""
    plate_service.initialize()
    yield


app = FastAPI(
    title="Face Recognition Attendance API",
    lifespan=lifespan,
)

router = APIRouter(
    prefix="/api"
)


# ============================================================
# CORS
# ============================================================

_frontend_urls = os.environ.get(
    "FRONTEND_URL",
    "",
)

_allow_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "https://face-recognition-attendance-system-topaz.vercel.app",
]


for origin in _frontend_urls.split(","):

    origin = origin.strip().rstrip("/")

    if (
        origin
        and origin not in _allow_origins
    ):
        _allow_origins.append(
            origin
        )


app.add_middleware(
    CORSMiddleware,
    allow_origins=_allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Initialize database
# ============================================================

init_db()


# ============================================================
# Load YuNet + SFace
# ============================================================

pipeline = None
MODELS_LOADED = False

try:

    print(
        "Loading YuNet + SFace..."
    )

    pipeline = FacePipeline()

    kiosk_service.set_pipeline(
        pipeline
    )

    MODELS_LOADED = True

    print(
        "YuNet + SFace loaded successfully."
    )

except Exception as error:

    print(
        "WARNING: Could not load face models:"
    )

    print(
        repr(error)
    )

    pipeline = None
    MODELS_LOADED = False

# ============================================================
# Image decoder
# ============================================================

def decode_image(
    b64_string: str,
) -> np.ndarray:

    """
    Decode a base64 image sent by the React frontend
    into an OpenCV BGR image.
    """

    try:

        if "," in b64_string:

            b64_string = b64_string.split(
                ",",
                1,
            )[1]

        img_bytes = base64.b64decode(
            b64_string
        )

        arr = np.frombuffer(
            img_bytes,
            dtype=np.uint8,
        )

        frame = cv2.imdecode(
            arr,
            cv2.IMREAD_COLOR,
        )

        if frame is None:

            raise ValueError(
                "OpenCV could not decode image."
            )

        return frame


    except Exception as error:

        raise HTTPException(
            status_code=400,
            detail=(
                "Could not decode image data: "
                f"{str(error)}"
            ),
        )


# ============================================================
# Request models
# ============================================================

class CheckInRequest(BaseModel):

    image: str

    # check_in / check_out
    action: str

    camera: str = "main gate in"


class EmployeeCreate(BaseModel):

    name: str
    department: str

    shift_start: str = "09:00"
    shift_end: str = "17:00"

    # Multiple enrollment images
    images: List[str]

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

    # The React kiosk sends a burst of images
    images: List[str]

    camera: str = "main gate in"

    # in
    # out
    # auto
    direction: str = "auto"


class VisitorIdentityUpdate(BaseModel):

    full_name: str
    national_id: str
    address: Optional[str] = None


# ============================================================
# License plate detection
# ============================================================

_ALLOWED_PLATE_IMAGE_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
}


@router.get("/plates/status")
def plate_detector_status():
    return plate_service.status()


@router.post("/plates/detect")
async def detect_license_plates(file: UploadFile = File(...)):
    content_type = (file.content_type or "").split(";", 1)[0].lower()
    if content_type not in _ALLOWED_PLATE_IMAGE_TYPES:
        raise HTTPException(status_code=400, detail="Plate image must be a JPEG or PNG file.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")

    try:
        result = await run_in_threadpool(plate_service.detect, image_bytes)
        log_ids = await run_in_threadpool(
            add_plate_logs, result["plates"], image_bytes, content_type
        )
        for plate, log_id in zip(result["plates"], log_ids):
            plate["car_id"] = log_id
        return result
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        print("Plate detection failed:", repr(error))
        raise HTTPException(status_code=500, detail="Plate detection failed.") from error


@router.get("/plates/logs")
def plate_logs(start_date: Optional[str] = None, end_date: Optional[str] = None, search: Optional[str] = None, vehicle_type: Optional[str] = None, plate_type: Optional[str] = None):
    df = get_plate_logs_df(start_date, end_date, search, vehicle_type, plate_type)
    return df.astype(object).where(df.notnull(), None).to_dict(orient="records")


@router.get("/plates/logs/{car_id}/image")
def plate_log_image(car_id: int):
    stored = get_plate_log_image(car_id)
    if not stored:
        raise HTTPException(status_code=404, detail="Plate image not found.")
    image_bytes, content_type = stored
    return StreamingResponse(io.BytesIO(image_bytes), media_type=content_type)


def _plate_export_df(start_date=None, end_date=None, search=None, vehicle_type=None, plate_type=None):
    df = get_plate_logs_df(start_date, end_date, search, vehicle_type, plate_type)
    if not df.empty:
        df["view_image"] = df["car_id"].map(lambda value: f"/api/plates/logs/{value}/image")
    return df


@router.get("/plates/logs/export/csv")
def export_plate_logs_csv(start_date: Optional[str] = None, end_date: Optional[str] = None, search: Optional[str] = None, vehicle_type: Optional[str] = None, plate_type: Optional[str] = None):
    buf = io.StringIO()
    _plate_export_df(start_date, end_date, search, vehicle_type, plate_type).to_csv(buf, index=False)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=plate_logs.csv"})


@router.get("/plates/logs/export/xlsx")
def export_plate_logs_xlsx(start_date: Optional[str] = None, end_date: Optional[str] = None, search: Optional[str] = None, vehicle_type: Optional[str] = None, plate_type: Optional[str] = None):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        _plate_export_df(start_date, end_date, search, vehicle_type, plate_type).to_excel(writer, index=False, sheet_name="Plate Logs")
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", headers={"Content-Disposition": "attachment; filename=plate_logs.xlsx"})


# ============================================================
# Employees
# ============================================================

@router.get("/employees")
def list_employees():

    employees = get_all_employees()

    # Do NOT expose embeddings to frontend.

    return [

        {
            key: value

            for key, value in employee.items()

            if key != "embedding"
        }

        for employee in employees
    ]


def _employee_or_404(
    employee_id: int,
):

    employee = get_employee(
        employee_id
    )

    if employee is None:

        raise HTTPException(
            status_code=404,
            detail="Employee not found.",
        )

    return employee


def _validated_period(
    start_date: Optional[str],
    end_date: Optional[str],
):

    today = date.today()
    default_start = today.replace(day=1)

    try:

        start = (
            date.fromisoformat(start_date)
            if start_date
            else default_start
        )

        end = (
            date.fromisoformat(end_date)
            if end_date
            else today
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail="Dates must use YYYY-MM-DD format.",
        ) from error

    end = min(end, today)

    if start > end:

        raise HTTPException(
            status_code=400,
            detail=(
                "start_date must be on or before "
                "end_date."
            ),
        )

    if (end - start).days > 1095:

        raise HTTPException(
            status_code=400,
            detail="Date range cannot exceed three years.",
        )

    return start.isoformat(), end.isoformat()


@router.get(
    "/employees/{employee_id}/attendance/export/{file_format}"
)
def export_employee_attendance(
    employee_id: int,
    file_format: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
):

    employee = _employee_or_404(
        employee_id
    )

    start, end = _validated_period(
        start_date,
        end_date,
    )

    df = get_employee_attendance_df(
        employee_id,
        start,
        end,
    )

    safe_name = "".join(
        character if character.isalnum() else "_"
        for character in employee["name"]
    ).strip("_")

    if file_format == "csv":

        buffer = io.StringIO()
        df.to_csv(buffer, index=False)

        return StreamingResponse(
            iter([buffer.getvalue()]),
            media_type="text/csv",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="{safe_name}_attendance.csv"'
                )
            },
        )

    if file_format == "xlsx":

        buffer = io.BytesIO()

        with pd.ExcelWriter(
            buffer,
            engine="openpyxl",
        ) as writer:

            df.to_excel(
                writer,
                index=False,
                sheet_name="Attendance",
            )

        buffer.seek(0)

        return StreamingResponse(
            buffer,
            media_type=(
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            ),
            headers={
                "Content-Disposition": (
                    f'attachment; filename="{safe_name}_attendance.xlsx"'
                )
            },
        )

    raise HTTPException(
        status_code=400,
        detail="Format must be csv or xlsx.",
    )


@router.get(
    "/employees/{employee_id}/attendance/insights"
)
def employee_attendance_insights(
    employee_id: int,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
):

    _employee_or_404(employee_id)

    start, end = _validated_period(
        start_date,
        end_date,
    )

    return get_employee_insights(
        employee_id,
        start,
        end,
    )


@router.get(
    "/employees/{employee_id}/attendance"
)
def employee_attendance(
    employee_id: int,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
):

    _employee_or_404(employee_id)

    start, end = _validated_period(
        start_date,
        end_date,
    )

    df = get_employee_attendance_df(
        employee_id,
        start,
        end,
    )

    df = df.astype(object).where(
        df.notnull(),
        None,
    )

    return df.to_dict(
        orient="records"
    )


@router.get(
    "/employees/{employee_id}"
)
def employee_detail(
    employee_id: int,
):

    employee = _employee_or_404(
        employee_id
    )

    return {
        key: value
        for key, value in employee.items()
        if key != "embedding"
    }


# ============================================================
# Add employee
# ============================================================

@router.post("/employees")
def create_employee(
    payload: EmployeeCreate,
):

    if not MODELS_LOADED:

        raise HTTPException(
            status_code=503,
            detail=(
                "Face models are not loaded "
                "on the server."
            ),
        )


    if not payload.images:

        raise HTTPException(
            status_code=400,
            detail=(
                "At least one employee image "
                "is required."
            ),
        )


    embeddings = []


    # --------------------------------------------------------
    # Process enrollment images
    # --------------------------------------------------------

    for img_b64 in payload.images:

        try:

            frame = decode_image(
                img_b64
            )

            faces = pipeline.detect_faces(
                frame
            )


            if (
                faces is None
                or len(faces) == 0
            ):

                continue


            # Enrollment images should ideally
            # contain one person.

            embedding = pipeline.get_embedding(
                frame,
                faces[0],
            )

            embeddings.append(
                embedding
            )


        except Exception as error:

            print(
                "Employee enrollment image error:",
                repr(error),
            )


    # --------------------------------------------------------
    # Ensure at least one valid face
    # --------------------------------------------------------

    if not embeddings:

        raise HTTPException(
            status_code=400,
            detail=(
                "No face was detected in any "
                "submitted employee image."
            ),
        )


    # --------------------------------------------------------
    # Average embeddings
    # --------------------------------------------------------

    avg_embedding = np.mean(
        embeddings,
        axis=0,
    )


    # --------------------------------------------------------
    # Save employee
    # --------------------------------------------------------

    add_employee(

        payload.name,

        payload.department,

        avg_embedding,

        shift_start=payload.shift_start,

        shift_end=payload.shift_end,

        national_id=payload.national_id,

        job_title=payload.job_title,

        gender=payload.gender,

        religion=payload.religion,

        marital_status=payload.marital_status,

        birth_date=payload.birth_date,

        address=payload.address,

        hire_date=payload.hire_date,

        termination_date=payload.termination_date,

        working_days=payload.working_days,

        notes=payload.notes,
    )


    return {

        "status": "created",

        "captures_used": len(
            embeddings
        ),
    }


# ============================================================
# Update employee
# ============================================================

@router.put(
    "/employees/{employee_id}"
)
def edit_employee(
    employee_id: int,
    payload: EmployeeProfileUpdate,
):

    _employee_or_404(employee_id)

    fields = {

        key: getattr(payload, key)

        for key in payload.model_fields_set
    }


    if not fields:

        raise HTTPException(
            status_code=400,
            detail=(
                "No fields were provided "
                "to update."
            ),
        )


    if (
        "name" in fields
        and not (fields["name"] or "").strip()
    ):

        raise HTTPException(
            status_code=400,
            detail="Employee name cannot be empty.",
        )


    if (
        "employee_status" in fields
        and fields["employee_status"]
        not in {"whitelist", "blacklist"}
    ):

        raise HTTPException(
            status_code=400,
            detail=(
                "employee_status must be whitelist "
                "or blacklist."
            ),
        )


    if "working_days" in fields:

        try:

            days = [
                int(day)
                for day in (
                    fields["working_days"] or ""
                ).split(",")
                if day != ""
            ]

        except ValueError as error:

            raise HTTPException(
                status_code=400,
                detail=(
                    "working_days must contain weekday "
                    "numbers 0 through 6."
                ),
            ) from error

        if (
            not days
            or any(day < 0 or day > 6 for day in days)
        ):

            raise HTTPException(
                status_code=400,
                detail="Select at least one valid working day.",
            )


    for key in (
        "hire_date",
        "termination_date",
        "birth_date",
    ):

        if fields.get(key):

            try:
                date.fromisoformat(fields[key])
            except ValueError as error:
                raise HTTPException(
                    status_code=400,
                    detail=f"{key} must use YYYY-MM-DD format.",
                ) from error


    for key in (
        "shift_start",
        "shift_end",
    ):

        if fields.get(key):

            try:
                datetime.strptime(fields[key], "%H:%M")
            except ValueError as error:
                raise HTTPException(
                    status_code=400,
                    detail=f"{key} must use HH:MM format.",
                ) from error


    current = _employee_or_404(employee_id)
    hire_date = fields.get(
        "hire_date",
        current.get("hire_date"),
    )
    termination_date = fields.get(
        "termination_date",
        current.get("termination_date"),
    )

    if (
        hire_date
        and termination_date
        and termination_date < hire_date
    ):

        raise HTTPException(
            status_code=400,
            detail=(
                "termination_date cannot be earlier "
                "than hire_date."
            ),
        )


    update_employee_profile(
        employee_id,
        **fields,
    )


    return {

        "status": "updated"

    }


# ============================================================
# Delete employee
# ============================================================

@router.delete(
    "/employees/{employee_id}"
)
def remove_employee(
    employee_id: int,
):

    _employee_or_404(employee_id)

    delete_employee(
        employee_id
    )

    return {

        "status": "deleted"

    }


# ============================================================
# Manual Check-In / Check-Out endpoint
# ============================================================
#
# This endpoint may still be used by the React frontend.
#
# It now uses the SAME kiosk_service.py logic used by
# the camera worker.
#
# Therefore:
#
# Browser camera
#       ↓
# /api/checkin
#       ↓
# kiosk_service
#
# and:
#
# Hikvision
#       ↓
# camera_worker.py
#       ↓
# kiosk_service
#
# use the same recognition/business rules.
# ============================================================

@router.post("/checkin")
def checkin(
    payload: CheckInRequest,
):

    if not MODELS_LOADED:

        raise HTTPException(
            status_code=503,
            detail=(
                "Face models are not loaded "
                "on the server."
            ),
        )


    action = (
        payload.action
        .strip()
        .lower()
    )


    if action not in {
        "check_in",
        "check_out",
    }:

        raise HTTPException(
            status_code=400,
            detail=(
                'action must be '
                '"check_in" or "check_out".'
            ),
        )


    # --------------------------------------------------------
    # Convert check-in/check-out into camera direction
    # --------------------------------------------------------

    direction = (
        "in"
        if action == "check_in"
        else "out"
    )


    result = kiosk_service.process_frame(
        decode_image(payload.image),
        camera=payload.camera,
        direction=direction,
    )

    if result["faces_detected"] == 0:
        result["results"] = [
            {
                "result": "no_face",
                "message": (
                    "No face detected. "
                    "Try again with better lighting."
                ),
            }
        ]

    return result


# ============================================================
# KIOSK MODE
# ============================================================
#
# This endpoint is used by the React kiosk.
#
# The frontend sends multiple frames as a burst.
#
# We:
#
# 1. Detect faces in all images
# 2. Group the same person across frames
# 3. Calculate face quality
# 4. Pick the best frame for each person
# 5. Send that face to kiosk_service.py
#
# ============================================================

@router.post("/kiosk/scan")
def kiosk_scan(
    payload: KioskScanRequest,
):

    # --------------------------------------------------------
    # Validate direction
    # --------------------------------------------------------

    requested_direction = (
        payload.direction
        .strip()
        .lower()
    )


    if requested_direction not in {
        "in",
        "out",
        "auto",
    }:

        raise HTTPException(
            status_code=400,
            detail=(
                'direction must be '
                '"in", "out", or "auto".'
            ),
        )


    # --------------------------------------------------------
    # Check model
    # --------------------------------------------------------

    if not MODELS_LOADED:

        raise HTTPException(
            status_code=503,
            detail=(
                "Face models are not loaded "
                "on the server."
            ),
        )


    # --------------------------------------------------------
    # Check images
    # --------------------------------------------------------

    if not payload.images:

        raise HTTPException(
            status_code=400,
            detail=(
                "At least one image "
                "is required."
            ),
        )


    # ========================================================
    # Detect faces in every burst frame
    # ========================================================

    frames_faces = []


    for img_b64 in payload.images:

        try:

            frame = decode_image(
                img_b64
            )

            faces = pipeline.detect_faces(
                frame
            )

            frames_faces.append(
                (
                    frame,
                    faces,
                )
            )


        except Exception as error:

            print(
                "Kiosk burst frame error:",
                repr(error),
            )


    # ========================================================
    # Group faces across frames
    # ========================================================
    #
    # If the same employee appears in:
    #
    # Frame 1
    # Frame 2
    # Frame 3
    #
    # we want ONE person group.
    #
    # Then choose their sharpest occurrence.
    #
    # ========================================================

    MATCH_DISTANCE_PX = 60


    groups = []


    for frame, faces in frames_faces:

        if faces is None:

            continue


        for face_row in faces:

            # ------------------------------------------------
            # Face quality
            # ------------------------------------------------

            quality = face_quality_score(
                frame,
                face_row,
            )


            # ------------------------------------------------
            # Face center
            # ------------------------------------------------

            cx = (
                face_row[0]
                + face_row[2] / 2
            )

            cy = (
                face_row[1]
                + face_row[3] / 2
            )


            best_group = None

            best_distance = (
                MATCH_DISTANCE_PX
            )


            # ------------------------------------------------
            # Find closest existing group
            # ------------------------------------------------

            for group in groups:

                gx, gy = group[
                    "center"
                ]


                distance = (

                    (
                        (gx - cx) ** 2
                        + (gy - cy) ** 2
                    )

                    ** 0.5
                )


                if distance < best_distance:

                    best_distance = (
                        distance
                    )

                    best_group = (
                        group
                    )


            # ------------------------------------------------
            # New person
            # ------------------------------------------------

            if best_group is None:

                best_group = {

                    "center": (
                        cx,
                        cy,
                    ),

                    "items": [],

                }

                groups.append(
                    best_group
                )


            # ------------------------------------------------
            # Add occurrence
            # ------------------------------------------------

            best_group[
                "items"
            ].append(

                (
                    frame,
                    face_row,
                    quality,
                )

            )


            # Track latest location

            best_group[
                "center"
            ] = (
                cx,
                cy,
            )


    # ========================================================
    # No face
    # ========================================================

    if not groups:

        return {

            "faces_detected": 0,

            "results": [],

        }


    # ========================================================
    # Process each person
    # ========================================================

    results = []


    for group in groups:

        # ----------------------------------------------------
        # Pick person's best quality frame
        # ----------------------------------------------------

        frame, face_row, _ = max(

            group["items"],

            key=lambda item: item[2],

        )


        try:

            result = (
                kiosk_service.process_one_face(

                    frame,

                    face_row,

                    camera=payload.camera,

                    requested_direction=(
                        requested_direction
                    ),
                )
            )


            results.append(
                result
            )


        except Exception as error:

            print(
                "Kiosk face processing error:",
                repr(error),
            )


            results.append({

                "result": "processing_error",

                "message": str(
                    error
                ),

            })


    # ========================================================
    # Response
    # ========================================================

    return {

        "faces_detected": int(
            len(groups)
        ),

        "results": results,

    }


# ============================================================
# Attendance Logs
# ============================================================

@router.get("/attendance")
def attendance(

    start_date: Optional[str] = None,

    end_date: Optional[str] = None,

    department: Optional[str] = None,

    status: Optional[str] = None,

    search: Optional[str] = None,
):

    df = get_attendance_df()


    if df.empty:

        return []


    if start_date:

        df = df[
            df["date"] >= start_date
        ]


    if end_date:

        df = df[
            df["date"] <= end_date
        ]


    if department:

        df = df[
            df["department"]
            == department
        ]


    if status:

        df = df[
            df["status"]
            == status
        ]


    if search:

        df = df[

            df["name"].str.contains(
                search,
                case=False,
                na=False,
            )

        ]


    # Replace NaN with None
    # for valid JSON responses.

    df = (

        df.astype(object)

        .where(
            df.notnull(),
            None,
        )
    )


    return df.to_dict(
        orient="records"
    )


# ============================================================
# Attendance Summary
# ============================================================

@router.get(
    "/attendance/summary"
)
def attendance_summary(

    start_date: Optional[str] = None,

    end_date: Optional[str] = None,

    department: Optional[str] = None,

    search: Optional[str] = None,
):

    df = get_daily_hours_summary(
        start_date,
        end_date,
    )


    if df.empty:

        return []


    if department:

        df = df[
            df["department"]
            == department
        ]


    if search:

        df = df[

            df["name"].str.contains(
                search,
                case=False,
                na=False,
            )

        ]


    df = (

        df.astype(object)

        .where(
            df.notnull(),
            None,
        )
    )


    return df.to_dict(
        orient="records"
    )


# ============================================================
# Attendance CSV Export
# ============================================================

@router.get(
    "/attendance/export/csv"
)
def export_csv():

    df = get_attendance_df()


    buf = io.StringIO()


    df.to_csv(
        buf,
        index=False,
    )


    buf.seek(0)


    return StreamingResponse(

        iter([
            buf.getvalue()
        ]),

        media_type="text/csv",

        headers={

            "Content-Disposition":
            (
                "attachment; "
                "filename=attendance_log.csv"
            )

        },
    )


# ============================================================
# Attendance Excel Export
# ============================================================

@router.get(
    "/attendance/export/xlsx"
)
def export_xlsx():

    df = get_attendance_df()


    buf = io.BytesIO()


    with pd.ExcelWriter(
        buf,
        engine="openpyxl",
    ) as writer:

        df.to_excel(
            writer,
            index=False,
            sheet_name="Attendance",
        )


    buf.seek(0)


    return StreamingResponse(

        buf,

        media_type=(
            "application/"
            "vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),

        headers={

            "Content-Disposition":
            (
                "attachment; "
                "filename=attendance_log.xlsx"
            )

        },
    )


# ============================================================
# Visitor filtering helper
# ============================================================

def _filter_visitors_by_date(

    df: pd.DataFrame,

    start_date: Optional[str] = None,

    end_date: Optional[str] = None,

) -> pd.DataFrame:


    if start_date:

        df = df[
            df["date"] >= start_date
        ]


    if end_date:

        df = df[
            df["date"] <= end_date
        ]


    return df


# ============================================================
# Visitor Logs
# ============================================================

_ALLOWED_NATIONAL_ID_IMAGE_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
}


def _ocr_debug_enabled():

    return os.environ.get(
        "OCR_DEBUG",
        "false",
    ).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _masked_national_id(value):

    if not value:
        return None

    value = str(value)

    if len(value) <= 4:
        return "*" * len(value)

    return "*" * (len(value) - 4) + value[-4:]


@router.post("/visitors/national-id/scan")
async def scan_visitor_national_id(
    file: UploadFile = File(...),
    visitor_id: int = Form(...),
):

    content_type = (
        file.content_type or ""
    ).split(";", 1)[0].strip().lower()

    if content_type not in _ALLOWED_NATIONAL_ID_IMAGE_TYPES:

        raise HTTPException(
            status_code=400,
            detail="National ID image must be a JPEG or PNG file.",
        )

    image_bytes = await file.read()

    if not image_bytes:

        raise HTTPException(
            status_code=400,
            detail="The uploaded image is empty.",
        )

    if get_visitor(visitor_id) is None:

        raise HTTPException(
            status_code=404,
            detail="Visitor not found.",
        )

    try:

        result = await run_in_threadpool(
            extract_id_data,
            image_bytes,
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail="Could not read the uploaded National ID image.",
        ) from error

    except Exception as error:

        print(
            "National ID OCR request failed:",
            type(error).__name__,
        )

        raise HTTPException(
            status_code=500,
            detail="National ID scanning failed. Please try another image.",
        ) from error

    response_data = dict(result)

    if not _ocr_debug_enabled():
        response_data.pop("debug", None)

    try:

        national_id_photo_path = await run_in_threadpool(
            replace_visitor_national_id_photo,
            visitor_id,
            image_bytes,
            content_type,
        )

    except Exception as error:

        print(
            "National ID photo save failed:",
            type(error).__name__,
        )

        raise HTTPException(
            status_code=500,
            detail="The National ID was scanned, but its photo could not be saved.",
        ) from error

    if not national_id_photo_path:

        raise HTTPException(
            status_code=503,
            detail="Visitor ID photo storage is not configured.",
        )

    return {
        "success": True,
        "data": response_data,
        "national_id_photo_path": national_id_photo_path,
    }


@router.put("/visitors/{visitor_id}/identity")
def confirm_visitor_identity(
    visitor_id: int,
    payload: VisitorIdentityUpdate,
):

    full_name = payload.full_name.strip()
    national_id = normalize_digits(
        payload.national_id.strip()
    )
    address = (
        payload.address.strip()
        if payload.address
        else None
    )

    if not full_name:

        raise HTTPException(
            status_code=400,
            detail="Visitor name is required.",
        )

    if not is_valid_egyptian_national_id(
        national_id
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid Egyptian National ID.",
        )

    updated = update_visitor_identity(
        visitor_id,
        full_name,
        national_id,
        address,
        identity_verified=True,
    )

    if updated is None:

        raise HTTPException(
            status_code=404,
            detail="Visitor not found.",
        )

    return {
        "status": "updated",
        "visitor_id": visitor_id,
        "identity_verified": True,
    }

@router.get("/visitors")
def visitors(

    start_date: Optional[str] = None,

    end_date: Optional[str] = None,
):

    all_visitors = (
        get_visitors_df()
    )


    df = _filter_visitors_by_date(

        all_visitors,

        start_date,

        end_date,
    )


    df = (

        df.astype(object)

        .where(
            df.notnull(),
            None,
        )
    )


    records = df.to_dict(
        orient="records"
    )

    for record in records:

        masked_national_id = _masked_national_id(
            record.get(
                "national_id"
            )
        )
        record["national_id"] = masked_national_id
        record["national_id_masked"] = masked_national_id

    return {

        "records": records,

        "total_all_time": len(
            all_visitors
        ),

        "count_today": (
            get_visitor_count_today()
        ),
    }


# ============================================================
# Visitor CSV Export
# ============================================================

@router.get(
    "/visitors/export/csv"
)
def export_visitors_csv(

    start_date: Optional[str] = None,

    end_date: Optional[str] = None,
):

    df = _filter_visitors_by_date(

        get_visitors_df(),

        start_date,

        end_date,
    )


    buf = io.StringIO()


    df.to_csv(
        buf,
        index=False,
    )


    buf.seek(0)


    return StreamingResponse(

        iter([
            buf.getvalue()
        ]),

        media_type="text/csv",

        headers={

            "Content-Disposition":
            (
                "attachment; "
                "filename=visitor_log.csv"
            )

        },
    )


# ============================================================
# Visitor Excel Export
# ============================================================

@router.get(
    "/visitors/export/xlsx"
)
def export_visitors_xlsx(

    start_date: Optional[str] = None,

    end_date: Optional[str] = None,
):

    df = _filter_visitors_by_date(

        get_visitors_df(),

        start_date,

        end_date,
    )


    buf = io.BytesIO()


    with pd.ExcelWriter(

        buf,

        engine="openpyxl",

    ) as writer:

        df.to_excel(

            writer,

            index=False,

            sheet_name="Visitors",
        )


    buf.seek(0)


    return StreamingResponse(

        buf,

        media_type=(
            "application/"
            "vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),

        headers={

            "Content-Disposition":
            (
                "attachment; "
                "filename=visitor_log.xlsx"
            )

        },
    )


# ============================================================
# Visitor Photo URL
# ============================================================

@router.get("/visitors/{visitor_id}")
def visitor_detail(
    visitor_id: int,
):

    visitor = get_visitor(
        visitor_id
    )

    if visitor is None:

        raise HTTPException(
            status_code=404,
            detail="Visitor not found.",
        )

    return visitor

@router.get(
    "/visitors/{visitor_id}/photo-url"
)
def visitor_photo_url(
    visitor_id: int,
):

    photo_path = (
        get_visitor_photo_path(
            visitor_id
        )
    )


    if not photo_path:

        raise HTTPException(
            status_code=404,
            detail=(
                "No photo is stored "
                "for this visitor."
            ),
        )


    url = get_visitor_photo_url(
        photo_path
    )


    if not url:

        raise HTTPException(
            status_code=503,
            detail=(
                "Could not generate visitor "
                "photo URL. Storage may not "
                "be configured."
            ),
        )


    return {

        "url": url

    }


@router.get(
    "/visitors/{visitor_id}/national-id-photo-url"
)
def visitor_national_id_photo_url(
    visitor_id: int,
):

    photo_path = get_visitor_national_id_photo_path(
        visitor_id
    )

    if not photo_path:

        raise HTTPException(
            status_code=404,
            detail="No scanned National ID is stored for this visitor.",
        )

    url = get_visitor_photo_url(
        photo_path
    )

    if not url:

        raise HTTPException(
            status_code=503,
            detail=(
                "Could not generate National ID image URL. "
                "Storage may not be configured."
            ),
        )

    return {
        "url": url
    }


# ============================================================
# Dashboard statistics
# ============================================================

@router.get("/dashboard/presence")
def dashboard_presence():

    return get_live_presence()


@router.get(
    "/dashboard/stats"
)
def dashboard_stats():

    df = get_attendance_df()


    (
        total_employees,
        attended_today,
        absent_today,

    ) = get_today_summary()


    visitors_df = (
        get_visitors_df()
    )


    stats = {

        "total_employees":
            total_employees,

        "attended_today":
            attended_today,

        "absent_today":
            absent_today,

        "visitors_today":
            get_visitor_count_today(),

        "total_visitors_all_time":
            len(visitors_df),

        "on_time_pct":
            0,

        "late_pct":
            0,

        "top_attendees":
            [],

        "top_by_hours":
            [],

        "by_department":
            [],
    }


    # ========================================================
    # Attendance statistics
    # ========================================================

    if not df.empty:

        punctuality_df = df[

            df["status"].isin(
                [
                    "on_time",
                    "late",
                ]
            )

        ]


        total_punctuality = len(
            punctuality_df
        )


        if total_punctuality > 0:

            stats[
                "on_time_pct"
            ] = round(

                (
                    (
                        punctuality_df[
                            "status"
                        ]
                        == "on_time"
                    ).sum()

                    / total_punctuality

                    * 100
                )

            )


            stats[
                "late_pct"
            ] = round(

                (
                    (
                        punctuality_df[
                            "status"
                        ]
                        == "late"
                    ).sum()

                    / total_punctuality

                    * 100
                )

            )


        # ----------------------------------------------------
        # Most attendance events
        # ----------------------------------------------------

        top_attendees = (

            df.groupby(
                "name"
            )

            .size()

            .sort_values(
                ascending=False
            )

            .head(10)

        )


        stats[
            "top_attendees"
        ] = [

            {
                "name": name,
                "count": int(count),
            }

            for name, count
            in top_attendees.items()
        ]


        # ----------------------------------------------------
        # Employees with most hours
        # ----------------------------------------------------

        hours_df = df.dropna(
            subset=["work_hours"]
        )


        if not hours_df.empty:

            top_hours = (

                hours_df.groupby(
                    "name"
                )[
                    "work_hours"
                ]

                .sum()

                .sort_values(
                    ascending=False
                )

                .head(10)

            )


            stats[
                "top_by_hours"
            ] = [

                {
                    "name": name,

                    "hours": round(
                        float(hours),
                        2,
                    ),
                }

                for name, hours
                in top_hours.items()
            ]


        # ----------------------------------------------------
        # Department attendance
        # ----------------------------------------------------

        dept_counts = (

            df.groupby(
                "department"
            )

            .size()

            .sort_values(
                ascending=False
            )

        )


        stats[
            "by_department"
        ] = [

            {
                "department":
                    department,

                "count":
                    int(count),
            }

            for department, count
            in dept_counts.items()
        ]


    return stats


# ============================================================
# Health
# ============================================================

@router.get("/health")
def health():

    return {

        "status": "ok",

        "models_loaded":
            MODELS_LOADED,

        "face_detector":
            "YuNet",

        "face_recognizer":
            "SFace",

        "liveness_enabled":
            False,

        "kiosk_endpoint":
            "/api/kiosk/scan",

        "supported_directions":
            [
                "in",
                "out",
                "auto",
            ],
    }


# ============================================================
# Root
# ============================================================

@app.get("/")
def root():

    return {

        "status":
            "ok",

        "message":
            (
                "Face Recognition Attendance "
                "API is running"
            ),

        "docs":
            "/docs",

        "health":
            "/api/health",
    }


# ============================================================
# Register router
# ============================================================

app.include_router(
    router
)
