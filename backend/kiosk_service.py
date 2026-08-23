import os
import time
import uuid
from datetime import datetime
from typing import Optional

import cv2

from db import (
    get_all_employees,
    get_open_visitor_sessions,
    get_today_status,
    log_check_in,
    log_check_out,
    log_visitor_check_in,
    log_visitor_check_out,
    upload_visitor_photo,
)

from face_pipeline import face_sharpness


# ============================================================
# Configuration
# ============================================================

KIOSK_COOLDOWN_SECONDS = int(
    os.environ.get("KIOSK_COOLDOWN_SECONDS", "10")
)

MIN_MINUTES_BEFORE_CHECKOUT = int(
    os.environ.get("MIN_MINUTES_BEFORE_CHECKOUT", "60")
)

MIN_FACE_SHARPNESS = float(
    os.environ.get("MIN_FACE_SHARPNESS", "20")
)

VISITOR_REMATCH_THRESHOLD = float(
    os.environ.get("VISITOR_REMATCH_THRESHOLD", "0.30")
)

VISITOR_PHOTO_JPEG_QUALITY = max(
    1,
    min(
        100,
        int(
            os.environ.get(
                "VISITOR_PHOTO_JPEG_QUALITY",
                "85",
            )
        ),
    ),
)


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


# ============================================================
# Cooldown
# ============================================================

_last_processed = {}


def _cooldown_key(
    kind: str,
    entity_id: int,
    direction: str,
) -> str:

    return f"{kind}_{entity_id}_{direction}"


def _in_cooldown(
    kind: str,
    entity_id: int,
    direction: str,
) -> bool:

    key = _cooldown_key(
        kind,
        entity_id,
        direction,
    )

    last_time = _last_processed.get(key)

    if last_time is None:
        return False

    return (
        time.time() - last_time
    ) < KIOSK_COOLDOWN_SECONDS


def _mark_processed(
    kind: str,
    entity_id: int,
    direction: str,
):

    key = _cooldown_key(
        kind,
        entity_id,
        direction,
    )

    _last_processed[key] = time.time()


# ============================================================
# Time helper
# ============================================================

def _minutes_since(
    time_string: Optional[str],
) -> float:

    if not time_string:
        return 0.0

    stored_time = datetime.strptime(
        time_string,
        "%H:%M:%S",
    )

    now = datetime.now()

    stored_datetime = datetime.combine(
        now.date(),
        stored_time.time(),
    )

    difference = (
        now - stored_datetime
    ).total_seconds()

    return max(
        difference / 60.0,
        0.0,
    )


# ============================================================
# Camera direction
# ============================================================

def _camera_direction(
    camera: str,
    requested_direction: str,
) -> str:

    direction = (
        requested_direction or "auto"
    ).strip().lower()

    if direction in {
        "in",
        "out",
    }:
        return direction

    camera_name = (
        camera or ""
    ).strip().lower()

    if "out" in camera_name:
        return "out"

    if "in" in camera_name:
        return "in"

    return "auto"


# ============================================================
# Visitor photo annotation
# ============================================================

def _annotate_visitor_frame(
    frame,
    face_row,
):

    x, y, w, h = (
        face_row[:4]
        .astype(int)
        .tolist()
    )

    if frame is None or frame.size == 0:
        return None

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

    cv2.rectangle(
        annotated_frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2,
    )

    return annotated_frame


# ============================================================
# Employee handling
# ============================================================

def _process_employee(
    match,
    score,
    box,
    direction,
):

    employee_id = match["id"]
    employee_name = match["name"]

    # --------------------------------------------------------
    # Rapid duplicate protection
    # --------------------------------------------------------

    if _in_cooldown(
        "emp",
        employee_id,
        direction,
    ):

        return {
            "result": "cooldown",
            "box": box,
            "employee_name": employee_name,
        }

    # Current OPEN attendance session.
    check_in_time, _ = get_today_status(
        employee_id
    )

    # ========================================================
    # Entrance mode
    # ========================================================

    if direction == "in":

        if check_in_time is not None:

            return {
                "result": "already_checked_in",
                "box": box,
                "employee_name": employee_name,
                "similarity": float(score),
            }

        status = log_check_in(
            employee_id,
            match["shift_start"],
        )

        _mark_processed(
            "emp",
            employee_id,
            direction,
        )

        return {
            "result": "check_in",
            "box": box,
            "employee_name": employee_name,
            "status": status,
            "similarity": float(score),
        }

    # ========================================================
    # Exit mode
    # ========================================================

    if direction == "out":

        if check_in_time is None:

            return {
                "result": "no_check_in",
                "box": box,
                "employee_name": employee_name,
                "similarity": float(score),
                "message": (
                    "Employee has no active "
                    "check-in session."
                ),
            }

        status = log_check_out(
            employee_id
        )

        _mark_processed(
            "emp",
            employee_id,
            direction,
        )

        return {
            "result": "check_out",
            "box": box,
            "employee_name": employee_name,
            "status": status,
            "similarity": float(score),
        }

    # ========================================================
    # Auto mode
    # ========================================================

    if check_in_time is None:

        status = log_check_in(
            employee_id,
            match["shift_start"],
        )

        _mark_processed(
            "emp",
            employee_id,
            direction,
        )

        return {
            "result": "check_in",
            "box": box,
            "employee_name": employee_name,
            "status": status,
            "similarity": float(score),
        }

    elapsed_minutes = _minutes_since(
        check_in_time
    )

    if (
        elapsed_minutes
        < MIN_MINUTES_BEFORE_CHECKOUT
    ):

        return {
            "result": "too_soon",
            "box": box,
            "employee_name": employee_name,
            "similarity": float(score),
            "minutes_since_check_in": round(
                elapsed_minutes,
                1,
            ),
        }

    status = log_check_out(
        employee_id
    )

    _mark_processed(
        "emp",
        employee_id,
        direction,
    )

    return {
        "result": "check_out",
        "box": box,
        "employee_name": employee_name,
        "status": status,
        "similarity": float(score),
    }


# ============================================================
# Visitor handling
# ============================================================

def _save_visitor_frame(
    frame,
    face_row,
):

    annotated_frame = _annotate_visitor_frame(
        frame,
        face_row,
    )

    if (
        annotated_frame is None
        or annotated_frame.size == 0
    ):

        return None

    encode_start = time.perf_counter()

    success, jpeg_bytes = cv2.imencode(
        ".jpg",
        annotated_frame,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            VISITOR_PHOTO_JPEG_QUALITY,
        ],
    )

    encode_ms = (
        time.perf_counter()
        - encode_start
    ) * 1000

    print(
        f"JPEG encoding: "
        f"{encode_ms:.1f} ms"
    )

    if not success:
        return None


    upload_start = time.perf_counter()

    photo_path = upload_visitor_photo(
        jpeg_bytes.tobytes(),
        session_id_hint=(
            uuid.uuid4().hex[:8]
        ),
    )

    upload_ms = (
        time.perf_counter()
        - upload_start
    ) * 1000

    print(
        f"Supabase upload: "
        f"{upload_ms:.1f} ms"
    )

    return photo_path


def _process_visitor(
    frame,
    face_row,
    embedding,
    box,
    camera,
    direction,
    employee_similarity,
):

    _ensure_pipeline()

    # --------------------------------------------------------
    # Compare against visitors that currently have
    # an OPEN visitor session.
    # --------------------------------------------------------

    visitor_db_start = time.perf_counter()

    open_sessions = (
        get_open_visitor_sessions()
    )

    visitor_db_ms = (
        time.perf_counter()
        - visitor_db_start
    ) * 1000

    print(
        f"Get visitors DB: "
        f"{visitor_db_ms:.1f} ms"
    )


    visitor_match_start = time.perf_counter()

    if open_sessions:

        visitor_match, visitor_score = (
            pipeline.match(
                embedding,
                open_sessions,
                threshold=VISITOR_REMATCH_THRESHOLD,
            )
        )

    else:

        visitor_match = None
        visitor_score = 0.0


    visitor_match_ms = (
        time.perf_counter()
        - visitor_match_start
    ) * 1000

    print(
        f"Visitor matching: "
        f"{visitor_match_ms:.1f} ms"
    )
    # ========================================================
    # Entrance mode
    # ========================================================

    if direction == "in":

        if visitor_match is not None:

            visitor_id = (
                visitor_match["id"]
            )

            if _in_cooldown(
                "visitor",
                visitor_id,
                direction,
            ):

                return {
                    "result": "cooldown",
                    "box": box,
                }

            return {
                "result":
                    "visitor_already_checked_in",

                "box": box,

                "similarity":
                    float(visitor_score),

                "message":
                    "Visitor already has "
                    "an active session.",
            }

        # ----------------------------------------------------
        # New visitor
        # ----------------------------------------------------

        photo_path = _save_visitor_frame(
            frame,
            face_row,
        )

        if photo_path is None:

            return {
                "result":
                    "visitor_photo_error",

                "box": box,
            }

        visitor_id = log_visitor_check_in(
            embedding,
            camera=camera,
            best_similarity=float(
                employee_similarity
            ),
            photo_path=photo_path,
        )

        # Some DB implementations may not return ID,
        # so only mark cooldown if ID is available.
        if visitor_id is not None:

            try:
                _mark_processed(
                    "visitor",
                    int(visitor_id),
                    direction,
                )
            except Exception:
                pass

        return {
            "result":
                "visitor_check_in",

            "box":
                box,

            "similarity_to_employees":
                float(
                    employee_similarity
                ),

            "photo_path":
                photo_path,
        }

    # ========================================================
    # Exit mode
    # ========================================================

    if direction == "out":

        if visitor_match is None:

            return {
                "result":
                    "visitor_no_session",

                "box":
                    box,

                "message":
                    "No matching open visitor "
                    "session was found.",
            }

        visitor_id = (
            visitor_match["id"]
        )

        if _in_cooldown(
            "visitor",
            visitor_id,
            direction,
        ):

            return {
                "result":
                    "cooldown",

                "box":
                    box,
            }

        duration = (
            log_visitor_check_out(
                visitor_id,
                camera=camera,
            )
        )

        _mark_processed(
            "visitor",
            visitor_id,
            direction,
        )

        return {
            "result":
                "visitor_check_out",

            "box":
                box,

            "duration_minutes":
                duration,

            "duration_seconds":
                round(duration * 60),

            "similarity":
                float(visitor_score),
        }

    # ========================================================
    # Auto mode
    # ========================================================

    if visitor_match is None:

        photo_path = _save_visitor_frame(
            frame,
            face_row,
        )

        if photo_path is None:

            return {
                "result":
                    "visitor_photo_error",

                "box":
                    box,
            }

        log_visitor_check_in(
            embedding,
            camera=camera,
            best_similarity=float(
                employee_similarity
            ),
            photo_path=photo_path,
        )

        return {
            "result":
                "visitor_check_in",

            "box":
                box,

            "similarity_to_employees":
                float(
                    employee_similarity
                ),
        }

    visitor_id = (
        visitor_match["id"]
    )

    if _in_cooldown(
        "visitor",
        visitor_id,
        direction,
    ):

        return {
            "result":
                "cooldown",

            "box":
                box,
        }

    elapsed_minutes = _minutes_since(
        visitor_match.get(
            "check_in"
        )
    )

    if (
        elapsed_minutes
        < MIN_MINUTES_BEFORE_CHECKOUT
    ):

        return {
            "result":
                "visitor_too_soon",

            "box":
                box,

            "minutes_since_check_in":
                round(
                    elapsed_minutes,
                    1,
                ),
        }

    duration = log_visitor_check_out(
        visitor_id,
        camera=camera,
    )

    _mark_processed(
        "visitor",
        visitor_id,
        direction,
    )

    return {
        "result":
            "visitor_check_out",

        "box":
            box,

        "duration_minutes":
            duration,

        "duration_seconds":
            round(duration * 60),

        "similarity":
            float(visitor_score),
    }


# ============================================================
# Process one detected face
# ============================================================

def process_one_face(
    frame,
    face_row,
    camera: str = "main gate in",
    requested_direction: str = "in",
):

    _ensure_pipeline()

    box = (
        face_row[:4]
        .astype(int)
        .tolist()
    )

    x, y, w, h = box

    # --------------------------------------------------------
    # Face-size check
    # --------------------------------------------------------

    if w < 50 or h < 50:

        return {
            "result":
                "face_too_small",

            "box":
                box,

            "message":
                "Face is too small for "
                "reliable recognition.",
        }

    # --------------------------------------------------------
    # Sharpness
    # --------------------------------------------------------

    sharpness = face_sharpness(
        frame,
        face_row,
    )

    if (
        sharpness
        < MIN_FACE_SHARPNESS
    ):

        return {
            "result":
                "too_blurry",

            "box":
                box,

            "sharpness":
                round(
                    sharpness,
                    1,
                ),

            "message":
                "Face is too blurry. "
                "Waiting for clearer frame.",
        }

    # --------------------------------------------------------
    # Generate SFace embedding
    # --------------------------------------------------------

    sface_start = time.perf_counter()

    embedding = (
        pipeline.get_embedding(
            frame,
            face_row,
        )
    )

    sface_ms = (
        time.perf_counter()
        - sface_start
    ) * 1000

    print(
        f"SFace embedding: "
        f"{sface_ms:.1f} ms"
    )

    # --------------------------------------------------------
    # Employee matching
    # --------------------------------------------------------

    employee_start = time.perf_counter()

    employees = (
        get_all_employees()
    )

    db_employee_ms = (
        time.perf_counter()
        - employee_start
    ) * 1000

    print(
        f"Get employees DB: "
        f"{db_employee_ms:.1f} ms"
    )


    matching_start = time.perf_counter()

    if employees:

        match, score = (
            pipeline.match(
                embedding,
                employees,
            )
        )

    else:

        match = None
        score = 0.0


    matching_ms = (
        time.perf_counter()
        - matching_start
    ) * 1000

    print(
        f"Employee matching: "
        f"{matching_ms:.1f} ms"
    )

    # --------------------------------------------------------
    # Resolve IN / OUT / AUTO direction
    # --------------------------------------------------------

    direction = _camera_direction(
        camera,
        requested_direction,
    )

    # --------------------------------------------------------
    # Employee
    # --------------------------------------------------------

    if match is not None:

        return _process_employee(
            match,
            score,
            box,
            direction,
        )

    # --------------------------------------------------------
    # Visitor
    # --------------------------------------------------------

    return _process_visitor(
        frame,
        face_row,
        embedding,
        box,
        camera,
        direction,
        score,
    )


# ============================================================
# Process complete CCTV frame
# ============================================================

def process_frame(
    frame,
    camera: str = "main gate in",
    direction: str = "in",
):

    _ensure_pipeline()

    # ========================================================
    # Measure YuNet detection time
    # ========================================================

    detection_start = time.perf_counter()

    faces = pipeline.detect_faces(
        frame
    )

    detection_ms = (
        time.perf_counter() - detection_start
    ) * 1000

    print(
        f"YuNet detection: "
        f"{detection_ms:.1f} ms"
    )

    # ========================================================
    # No faces
    # ========================================================

    if (
        faces is None
        or len(faces) == 0
    ):

        return {
            "faces_detected": 0,
            "results": [],
            "yunet_ms": round(
                detection_ms,
                1
            ),
        }

    # ========================================================
    # Process detected faces
    # ========================================================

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

            face_ms = (
                time.perf_counter()
                - face_start
            ) * 1000

            print(
                f"Face processing: "
                f"{face_ms:.1f} ms"
            )

            result["processing_ms"] = round(
                face_ms,
                1
            )

            results.append(
                result
            )

        except Exception as error:

            print(
                "Face processing error:",
                repr(error),
            )

            results.append({
                "result":
                    "processing_error",

                "message":
                    str(error),
            })

    return {
        "faces_detected":
            int(len(faces)),

        "yunet_ms":
            round(
                detection_ms,
                1
            ),

        "results":
            results,
    }
