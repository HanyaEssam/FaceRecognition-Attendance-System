import os
import subprocess
import sys
import time

from dotenv import load_dotenv

load_dotenv()


CHILD_WORKER_FLAG = "CAMERA_WORKER_CHILD"


def launch_dual_camera_workers(
    camera_in_url,
    camera_out_url,
):
    """Run each RTSP stream in its own independent process."""

    worker_path = os.path.abspath(__file__)
    worker_directory = os.path.dirname(worker_path)

    camera_configs = (
        (
            "main gate in",
            "in",
            camera_in_url,
        ),
        (
            "main gate out",
            "out",
            camera_out_url,
        ),
    )

    processes = []
    exit_code = 0

    print("Starting check-in and check-out cameras...")

    try:
        for camera_name, direction, rtsp_url in camera_configs:
            child_environment = os.environ.copy()
            child_environment[CHILD_WORKER_FLAG] = "1"
            child_environment["CAMERA_RTSP_URL"] = rtsp_url
            child_environment["CAMERA_NAME"] = camera_name
            child_environment["CAMERA_DIRECTION"] = direction
            child_environment["PYTHONUNBUFFERED"] = "1"

            process = subprocess.Popen(
                [sys.executable, worker_path],
                cwd=worker_directory,
                env=child_environment,
            )

            processes.append(
                (
                    camera_name,
                    process,
                )
            )

            print(
                f"Started {camera_name} "
                f"(PID {process.pid})."
            )

        while processes:
            running_processes = []

            for camera_name, process in processes:
                process_exit_code = process.poll()

                if process_exit_code is None:
                    running_processes.append(
                        (
                            camera_name,
                            process,
                        )
                    )
                    continue

                print(
                    f"{camera_name} worker stopped "
                    f"with exit code {process_exit_code}."
                )

                if process_exit_code != 0:
                    exit_code = process_exit_code

            processes = running_processes

            if processes:
                time.sleep(0.5)

    except KeyboardInterrupt:
        print("Stopping both camera workers...")

    finally:
        for _, process in processes:
            if process.poll() is None:
                process.terminate()

        for _, process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    return exit_code


if os.environ.get(CHILD_WORKER_FLAG) != "1":
    camera_in_url = os.environ.get(
        "CAMERAIN_RTSP_URL"
    )
    camera_out_url = os.environ.get(
        "CAMERAOUT_RTSP_URL"
    )

    if camera_in_url or camera_out_url:
        missing_variables = []

        if not camera_in_url:
            missing_variables.append(
                "CAMERAIN_RTSP_URL"
            )

        if not camera_out_url:
            missing_variables.append(
                "CAMERAOUT_RTSP_URL"
            )

        if missing_variables:
            raise RuntimeError(
                "Missing dual-camera configuration: "
                + ", ".join(missing_variables)
            )

        raise SystemExit(
            launch_dual_camera_workers(
                camera_in_url,
                camera_out_url,
            )
        )


import logging

import cv2

# kiosk_service/db report through logging; show it in this console.
# LOG_LEVEL=DEBUG also prints per-step timings.
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format=f"%(asctime)s %(levelname)s [{os.environ.get('CAMERA_NAME', 'camera')}] %(message)s",
)

from db import init_db

from face_pipeline import FacePipeline

import kiosk_service





RTSP_URL = os.environ.get(
    "CAMERA_RTSP_URL"
)

CAMERA_NAME = os.environ.get(
    "CAMERA_NAME",
    "main gate in",
)

CAMERA_DIRECTION = os.environ.get(
    "CAMERA_DIRECTION",
    "in",
)

PROCESS_INTERVAL = float(
    os.environ.get(
        "CAMERA_PROCESS_INTERVAL",
        "0.5",
    )
)

PREVIEW_WIDTH = int(
    os.environ.get(
        "CAMERA_PREVIEW_WIDTH",
        "640",
    )
)

PREVIEW_HEIGHT = int(
    os.environ.get(
        "CAMERA_PREVIEW_HEIGHT",
        "360",
    )
)

WINDOW_NAME = (
    f"Hikvision Attendance - {CAMERA_NAME}"
)

WINDOW_X = (
    PREVIEW_WIDTH + 20
    if CAMERA_DIRECTION == "out"
    else 0
)


# ============================================================
# Validate configuration
# ============================================================

if not RTSP_URL:

    raise RuntimeError(
        "CAMERA_RTSP_URL is missing from .env"
    )


print("=" * 60)

print(
    "HIKVISION ATTENDANCE CAMERA WORKER"
)

print("=" * 60)

print(
    "Camera:",
    CAMERA_NAME,
)

print(
    "Direction:",
    CAMERA_DIRECTION,
)

print(
    "Process interval:",
    PROCESS_INTERVAL,
)

print("=" * 60)


# ============================================================
# Database
# ============================================================

init_db()


# ============================================================
# Load YuNet + SFace
# ============================================================

print(
    "Loading YuNet + SFace..."
)

pipeline = FacePipeline()

kiosk_service.set_pipeline(
    pipeline
)

print(
    "YuNet + SFace ready."
)


# ============================================================
# Connect to RTSP
# ============================================================

def open_camera():

    print(
        "Connecting to Hikvision DVR..."
    )

    cap = cv2.VideoCapture(
        RTSP_URL,
        cv2.CAP_FFMPEG,
    )

    # Reduce buffering where supported.
    try:
        cap.set(
            cv2.CAP_PROP_BUFFERSIZE,
            1,
        )
    except Exception:
        pass

    if not cap.isOpened():

        print(
            "ERROR: Could not open RTSP stream."
        )

        return None

    print(
        "Connected to Hikvision DVR stream."
    )

    return cap


cap = open_camera()


if cap is None:

    raise RuntimeError(
        "RTSP camera connection failed."
    )


def open_preview_window():
    """
    Create the preview window. Returns False when previews are disabled
    (CAMERA_PREVIEW=false) or when this OpenCV build has no GUI support
    (e.g. opencv-python-headless) -- the worker then keeps recording
    attendance without a window instead of crashing.
    """

    if os.environ.get("CAMERA_PREVIEW", "true").strip().lower() in {"0", "false", "no", "off"}:
        print("Preview window disabled (CAMERA_PREVIEW=false).")
        return False

    try:
        # Keep the entrance and exit previews small enough to sit
        # beside one another on the same monitor.
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, PREVIEW_WIDTH, PREVIEW_HEIGHT)
        cv2.moveWindow(WINDOW_NAME, WINDOW_X, 0)
    except cv2.error as error:
        print(
            "WARNING: OpenCV has no GUI support, running without a preview "
            "window. Install opencv-python (not -headless) to see it. "
            f"Details: {error.msg if hasattr(error, 'msg') else error}"
        )
        return False

    return True


SHOW_PREVIEW = open_preview_window()


# ============================================================
# Runtime state
# ============================================================

last_process_time = 0

latest_results = []


# ============================================================
# Preview drawing
# ============================================================

def draw_results(
    frame,
    results,
):

    for item in results:

        box = item.get(
            "box"
        )

        if not box:
            continue

        x, y, w, h = box

        # Rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2,
        )

        result_type = item.get(
            "result",
            "unknown",
        )

        employee_name = item.get(
            "employee_name"
        )

        if employee_name:

            label = (
                f"{employee_name} "
                f"- {result_type}"
            )

        elif (
            result_type.startswith(
                "visitor"
            )
        ):

            label = (
                f"VISITOR - "
                f"{result_type}"
            )

        else:

            label = result_type

        cv2.putText(
            frame,
            label,
            (
                x,
                max(
                    y - 10,
                    20,
                ),
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )


# ============================================================
# Main loop
# ============================================================

print()
print(
    "Camera worker started."
)

print(
    "Press Q in the camera window to stop."
    if SHOW_PREVIEW
    else "Press Ctrl+C to stop."
)

print()


def process_sampled_frame(frame):
    """Run recognition on one frame and return the results to draw."""

    print()
    print("Processing frame:", frame.shape)

    try:
        result = kiosk_service.process_frame(
            frame,
            camera=CAMERA_NAME,
            direction=CAMERA_DIRECTION,
        )
    except Exception as error:
        print("PROCESSING ERROR:", repr(error))
        return []

    results = result.get("results", [])
    print("Faces detected:", result.get("faces_detected", 0))

    # Print every result during testing.
    for item in results:
        print("AI RESULT:", item)

    return results


def show_preview(frame, results):
    """Draw results on a copy of the frame. Returns False when Q is pressed."""

    preview = frame.copy()
    draw_results(preview, results)

    cv2.putText(
        preview,
        f"Camera: {CAMERA_NAME} | Mode: {CAMERA_DIRECTION.upper()}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )

    cv2.imshow(WINDOW_NAME, preview)

    return (cv2.waitKey(1) & 0xFF) != ord("q")


try:
    while True:

        # Reconnect while the stream is unavailable. A failed reconnect
        # leaves cap as None, so it must never be read from directly.
        if cap is None:
            cap = open_camera()
            if cap is None:
                print("Reconnect failed. Trying again...")
                time.sleep(3)
                continue

        ret, frame = cap.read()

        if not ret:
            print("Lost RTSP frame. Reconnecting...")
            cap.release()
            cap = None
            time.sleep(2)
            continue

        current_time = time.time()

        if current_time - last_process_time >= PROCESS_INTERVAL:
            last_process_time = current_time
            latest_results = process_sampled_frame(frame)

        if SHOW_PREVIEW and not show_preview(frame, latest_results):
            break

except KeyboardInterrupt:
    pass

finally:
    # ========================================================
    # Cleanup
    # ========================================================
    if cap is not None:
        cap.release()

    if SHOW_PREVIEW:
        cv2.destroyAllWindows()

    print("Camera worker stopped.")
