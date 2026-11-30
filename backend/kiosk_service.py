"""
kiosk_service.py -- recognition and attendance rules shared by the
browser kiosk (/api/kiosk/scan, /api/checkin) and the RTSP camera worker.
"""
import logging
import os
import re
import threading
import time
import uuid
from datetime import date, datetime
from typing import Optional

import cv2

from clock import local_now
from db import (
    get_all_employees,
    get_open_visitor_sessions,
    get_open_session,
    is_employee_terminated,
    log_check_in,
    log_check_out,
    log_visitor_check_in,
    log_visitor_check_out,
    upload_visitor_photo,
)
from face_pipeline import face_sharpness

logger = logging.getLogger(__name__)


# ============================================================
# Configuration
# ============================================================

KIOSK_COOLDOWN_SECONDS = int(os.environ.get("KIOSK_COOLDOWN_SECONDS", "10"))

MIN_MINUTES_BEFORE_CHECKOUT = int(os.environ.get("MIN_MINUTES_BEFORE_CHECKOUT", "60"))

MIN_FACE_SHARPNESS = float(os.environ.get("MIN_FACE_SHARPNESS", "20"))

VISITOR_REMATCH_THRESHOLD = float(os.environ.get("VISITOR_REMATCH_THRESHOLD", "0.30"))

VISITOR_PHOTO_JPEG_QUALITY = max(
    1, min(100, int(os.environ.get("VISITOR_PHOTO_JPEG_QUALITY", "85")))
)

MIN_FACE_SIZE_PX = 50

_ENTRY_WORDS = {"in", "entry", "entrance"}
_EXIT_WORDS = {"out", "exit"}


# ============================================================
# Shared FacePipeline instance
# ============================================================

pipeline = None


def set_pipeline(face_pipeline):
    """
    Give kiosk_service the YuNet + SFace pipeline created
    by main.py or camera_worker.py.
    """
    global pipeline
    pipeline = face_pipeline


def _ensure_pipeline():
    if pipeline is None:
        raise RuntimeError(
            "Face pipeline has not been initialized. "
            "Call kiosk_service.set_pipeline(...) first."
        )


def _elapsed_ms(start):
    return (time.perf_counter() - start) * 1000


# ============================================================
# Cooldown
# ============================================================

_last_processed = {}


def _in_cooldown(kind: str, entity_id: int, direction: str) -> bool:
    last_time = _last_processed.get((kind, entity_id, direction))
    return last_time is not None and time.time() - last_time < KIOSK_COOLDOWN_SECONDS


def _mark_processed(kind: str, entity_id: int, direction: str):
    _last_processed[(kind, entity_id, direction)] = time.time()


# ============================================================
# Time helper
# ============================================================

def _minutes_since(time_string: Optional[str], date_string: Optional[str] = None) -> float:
    """
    Minutes elapsed since a stored HH:MM:SS time.

    date_string is the session's YYYY-MM-DD date. Without it the time is
    assumed to be today, which made a session from yesterday look like it
    started in the future (so "too soon" never cleared).
    """
    if not time_string:
        return 0.0

    now = local_now()
    stored_day = date.fromisoformat(date_string) if date_string else now.date()
    stored_datetime = datetime.combine(
        stored_day,
        datetime.strptime(time_string, "%H:%M:%S").time(),
    )
    return max((now - stored_datetime).total_seconds() / 60.0, 0.0)


# ============================================================
# Camera direction
# ============================================================

def _camera_direction(camera: str, requested_direction: str) -> str:
    direction = (requested_direction or "auto").strip().lower()

    if direction in {"in", "out"}:
        return direction

    # Match whole words: a substring test treated "main gate ..." as an
    # entrance because "main" contains "in".
    words = set(re.findall(r"[a-z]+", (camera or "").lower()))

    if words & _EXIT_WORDS:
        return "out"

    if words & _ENTRY_WORDS:
        return "in"

    return "auto"


# ============================================================
# Employee handling
# ============================================================

def _employee_check_in(match, score, box, direction, camera):
    """
    Log a check-in. The DB re-checks for an open session under a row
    lock, so a concurrent scan from another camera/request that already
    checked this employee in is reported instead of duplicated.
    """
    status = log_check_in(match["id"], match["shift_start"], camera=camera)
    _mark_processed("emp", match["id"], direction)

    if status == "already_checked_in":
        return {
            "result": "already_checked_in",
            "box": box,
            "employee_name": match["name"],
            "similarity": float(score),
        }

    return {
        "result": "check_in",
        "box": box,
        "employee_name": match["name"],
        "status": status,
        "similarity": float(score),
    }


def _employee_check_out(match, score, box, direction, camera):
    status = log_check_out(match["id"], camera=camera)

    if status == "no_check_in_found":
        return {
            "result": "no_check_in",
            "box": box,
            "employee_name": match["name"],
            "similarity": float(score),
            "message": "Employee has no active check-in session.",
        }

    _mark_processed("emp", match["id"], direction)

    return {
        "result": "check_out",
        "box": box,
        "employee_name": match["name"],
        "status": status,
        "similarity": float(score),
    }


def _process_employee(match, score, box, direction, camera):
    employee_name = match["name"]

    # Blacklisted employees are recognized but never logged.
    if (match.get("employee_status") or "").lower() == "blacklist":
        return {
            "result": "blacklisted",
            "box": box,
            "employee_name": employee_name,
            "similarity": float(score),
            "message": f"{employee_name} is blacklisted. Attendance was not recorded.",
        }

    # Rapid duplicate protection.
    if _in_cooldown("emp", match["id"], direction):
        return {"result": "cooldown", "box": box, "employee_name": employee_name}

    # Current OPEN attendance session.
    _, check_in_time = get_open_session(match["id"])

    if direction == "in":
        if check_in_time is not None:
            return {
                "result": "already_checked_in",
                "box": box,
                "employee_name": employee_name,
                "similarity": float(score),
            }
        return _employee_check_in(match, score, box, direction, camera)

    if direction == "out":
        if check_in_time is None:
            return {
                "result": "no_check_in",
                "box": box,
                "employee_name": employee_name,
                "similarity": float(score),
                "message": "Employee has no active check-in session.",
            }
        return _employee_check_out(match, score, box, direction, camera)

    # Auto mode.
    if check_in_time is None:
        return _employee_check_in(match, score, box, direction, camera)

    elapsed_minutes = _minutes_since(check_in_time)

    if elapsed_minutes < MIN_MINUTES_BEFORE_CHECKOUT:
        return {
            "result": "too_soon",
            "box": box,
            "employee_name": employee_name,
            "similarity": float(score),
            "minutes_since_check_in": round(elapsed_minutes, 1),
        }

    return _employee_check_out(match, score, box, direction, camera)


# ============================================================
# Visitor handling
# ============================================================

def _annotate_visitor_frame(frame, face_row):
    if frame is None or frame.size == 0:
        return None

    x, y, w, h = face_row[:4].astype(int).tolist()
    frame_height, frame_width = frame.shape[:2]

    # Clamp YuNet's face coordinates to the complete image so the
    # rectangle remains valid when detection touches a frame edge.
    x1 = max(0, min(x, frame_width - 1))
    y1 = max(0, min(y, frame_height - 1))
    x2 = max(0, min(x + w, frame_width - 1))
    y2 = max(0, min(y + h, frame_height - 1))

    if x2 <= x1 or y2 <= y1:
        return None

    annotated_frame = frame.copy()
    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return annotated_frame


def _save_visitor_frame(frame, face_row):
    """Upload an annotated visitor photo. Returns its path, or None."""
    annotated_frame = _annotate_visitor_frame(frame, face_row)

    if annotated_frame is None or annotated_frame.size == 0:
        return None

    encode_start = time.perf_counter()
    success, jpeg_bytes = cv2.imencode(
        ".jpg",
        annotated_frame,
        [cv2.IMWRITE_JPEG_QUALITY, VISITOR_PHOTO_JPEG_QUALITY],
    )
    logger.debug("JPEG encoding: %.1f ms", _elapsed_ms(encode_start))

    if not success:
        return None

    upload_start = time.perf_counter()
    try:
        photo_path = upload_visitor_photo(
            jpeg_bytes.tobytes(),
            session_id_hint=uuid.uuid4().hex[:8],
        )
    except Exception as error:
        # A storage outage must not stop the visit from being logged.
        logger.warning("Visitor photo upload failed: %s", type(error).__name__)
        return None
    logger.debug("Supabase upload: %.1f ms", _elapsed_ms(upload_start))

    return photo_path


def _check_in_visitor(frame, face_row, embedding, box, camera, direction, employee_similarity):
    """
    Log a new visitor session. The photo is optional: when storage is not
    configured or the upload fails, the visit is still recorded.
    """
    photo_path = _save_visitor_frame(frame, face_row)

    visitor_id = log_visitor_check_in(
        embedding,
        camera=camera,
        best_similarity=float(employee_similarity),
        photo_path=photo_path,
    )
    _mark_processed("visitor", visitor_id, direction)

    return {
        "result": "visitor_check_in",
        "box": box,
        "visitor_id": visitor_id,
        "similarity_to_employees": float(employee_similarity),
        "photo_path": photo_path,
        "photo_saved": photo_path is not None,
    }


def _check_out_visitor(visitor_id, visitor_score, box, camera, direction):
    duration = log_visitor_check_out(visitor_id, camera=camera)

    if duration is None:
        # Already closed, e.g. by a concurrent exit scan.
        return {
            "result": "visitor_no_session",
            "box": box,
            "message": "No matching open visitor session was found.",
        }

    _mark_processed("visitor", visitor_id, direction)

    return {
        "result": "visitor_check_out",
        "box": box,
        "duration_minutes": duration,
        "duration_seconds": round(duration * 60),
        "similarity": float(visitor_score),
    }


def _process_visitor(frame, face_row, embedding, box, camera, direction, employee_similarity):
    _ensure_pipeline()

    # Compare against visitors that currently have an OPEN session today.
    visitor_db_start = time.perf_counter()
    open_sessions = get_open_visitor_sessions()
    logger.debug("Get visitors DB: %.1f ms", _elapsed_ms(visitor_db_start))

    visitor_match_start = time.perf_counter()
    if open_sessions:
        visitor_match, visitor_score = pipeline.match(
            embedding,
            open_sessions,
            threshold=VISITOR_REMATCH_THRESHOLD,
        )
    else:
        visitor_match, visitor_score = None, 0.0
    logger.debug("Visitor matching: %.1f ms", _elapsed_ms(visitor_match_start))

    def check_in():
        return _check_in_visitor(
            frame, face_row, embedding, box, camera, direction, employee_similarity
        )

    if visitor_match is None:
        if direction == "out":
            return {
                "result": "visitor_no_session",
                "box": box,
                "message": "No matching open visitor session was found.",
            }
        return check_in()

    visitor_id = visitor_match["id"]

    if _in_cooldown("visitor", visitor_id, direction):
        return {"result": "cooldown", "box": box}

    if direction == "in":
        return {
            "result": "visitor_already_checked_in",
            "box": box,
            "similarity": float(visitor_score),
            "message": "Visitor already has an active session.",
        }

    if direction == "auto":
        elapsed_minutes = _minutes_since(
            visitor_match.get("check_in"),
            visitor_match.get("date"),
        )
        if elapsed_minutes < MIN_MINUTES_BEFORE_CHECKOUT:
            return {
                "result": "visitor_too_soon",
                "box": box,
                "minutes_since_check_in": round(elapsed_minutes, 1),
            }

    return _check_out_visitor(visitor_id, visitor_score, box, camera, direction)


# ============================================================
# Process one detected face
# ============================================================

# Recognition used to reload and decode every employee embedding for
# every detected face. The list is cached instead: the API invalidates it
# on create/update/delete, and the TTL bounds staleness for camera-worker
# processes, which cannot see the API's invalidation.
EMPLOYEE_CACHE_SECONDS = float(os.environ.get("EMPLOYEE_CACHE_SECONDS", "30"))

_employee_cache = {"loaded_at": 0.0, "employees": None}
_employee_cache_lock = threading.Lock()


def invalidate_employee_cache():
    with _employee_cache_lock:
        _employee_cache["employees"] = None


def _matchable_employees():
    """Employees a face may be matched to; terminated staff are excluded."""
    with _employee_cache_lock:
        cached = _employee_cache["employees"]
        if cached is not None and time.monotonic() - _employee_cache["loaded_at"] < EMPLOYEE_CACHE_SECONDS:
            return cached

    employees = [
        employee
        for employee in get_all_employees()
        if not is_employee_terminated(employee)
    ]

    with _employee_cache_lock:
        _employee_cache["employees"] = employees
        _employee_cache["loaded_at"] = time.monotonic()

    return employees


def process_one_face(frame, face_row, camera: str = "main gate in", requested_direction: str = "in"):
    _ensure_pipeline()

    box = face_row[:4].astype(int).tolist()
    _, _, w, h = box

    if w < MIN_FACE_SIZE_PX or h < MIN_FACE_SIZE_PX:
        return {
            "result": "face_too_small",
            "box": box,
            "message": "Face is too small for reliable recognition.",
        }

    sharpness = face_sharpness(frame, face_row)
    if sharpness < MIN_FACE_SHARPNESS:
        return {
            "result": "too_blurry",
            "box": box,
            "sharpness": round(sharpness, 1),
            "message": "Face is too blurry. Waiting for clearer frame.",
        }

    sface_start = time.perf_counter()
    embedding = pipeline.get_embedding(frame, face_row)
    logger.debug("SFace embedding: %.1f ms", _elapsed_ms(sface_start))

    employee_start = time.perf_counter()
    employees = _matchable_employees()
    logger.debug("Get employees DB: %.1f ms", _elapsed_ms(employee_start))

    matching_start = time.perf_counter()
    if employees:
        match, score = pipeline.match(embedding, employees)
    else:
        match, score = None, 0.0
    logger.debug("Employee matching: %.1f ms", _elapsed_ms(matching_start))

    direction = _camera_direction(camera, requested_direction)

    if match is not None:
        return _process_employee(match, score, box, direction, camera)

    return _process_visitor(frame, face_row, embedding, box, camera, direction, score)


# ============================================================
# Process complete CCTV frame
# ============================================================

def process_frame(frame, camera: str = "main gate in", direction: str = "in"):
    _ensure_pipeline()

    detection_start = time.perf_counter()
    faces = pipeline.detect_faces(frame)
    detection_ms = _elapsed_ms(detection_start)
    logger.debug("YuNet detection: %.1f ms", detection_ms)

    if faces is None or len(faces) == 0:
        return {
            "faces_detected": 0,
            "results": [],
            "yunet_ms": round(detection_ms, 1),
        }

    results = []

    for face_row in faces:
        try:
            face_start = time.perf_counter()
            result = process_one_face(
                frame,
                face_row,
                camera=camera,
                requested_direction=direction,
            )
            face_ms = _elapsed_ms(face_start)
            logger.debug("Face processing: %.1f ms", face_ms)
            result["processing_ms"] = round(face_ms, 1)
            results.append(result)

        except Exception as error:
            logger.exception("Face processing error")
            results.append({"result": "processing_error", "message": str(error)})

    return {
        "faces_detected": int(len(faces)),
        "yunet_ms": round(detection_ms, 1),
        "results": results,
    }
