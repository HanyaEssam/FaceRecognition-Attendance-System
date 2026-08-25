"""License-plate detection and OCR used by the attendance API."""

import base64
import logging
import re
import time
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np

from ocr_service import get_result_payload, ocr as shared_ocr, predict_with_ocr


logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
PLATE_MODEL_PATH = MODELS_DIR / "plate_detector.pt"
MAX_IMAGE_DIMENSION = 1920

_ARABIC_RE = re.compile(r"[\u0600-\u06ff]")
_load_lock = Lock()
_detector_inference_lock = Lock()
_detector = None
_startup_error = None
_initialized = False


def initialize() -> bool:
    """Load the process-wide YOLO detector during application startup."""
    global _detector, _initialized, _startup_error

    if _initialized:
        return _detector is not None

    with _load_lock:
        if _initialized:
            return _detector is not None

        print("========== LICENSE PLATE SERVICE ==========", flush=True)
        print(f"Plate model path: {PLATE_MODEL_PATH}", flush=True)
        print(f"Plate model exists: {PLATE_MODEL_PATH.exists()}", flush=True)

        try:
            if not PLATE_MODEL_PATH.exists():
                _startup_error = "License plate detection model is not available."
                print(f"WARNING: {_startup_error}", flush=True)
                return False

            print("Loading YOLO...", flush=True)
            from ultralytics import YOLO

            _detector = YOLO(str(PLATE_MODEL_PATH))
            print("YOLO ready", flush=True)

            # ocr_service owns the one process-wide Arabic PaddleOCR instance.
            # Plate and national-ID requests share that predictor and its lock.
            print("Reusing process-wide PaddleOCR...", flush=True)
            if shared_ocr is None:
                raise RuntimeError("PaddleOCR is not available.")
            print("PaddleOCR ready", flush=True)
            _startup_error = None
            return True
        except Exception as error:
            _detector = None
            _startup_error = repr(error)
            logger.exception("Could not initialize the license plate service")
            return False
        finally:
            _initialized = True
            print("===========================================", flush=True)


def status() -> dict[str, Any]:
    return {
        "model_found": PLATE_MODEL_PATH.exists(),
        "model_path": str(PLATE_MODEL_PATH),
        "detector_loaded": _detector is not None,
        "ocr_loaded": shared_ocr is not None,
        "initialized": _initialized,
    }


def _read_text(crop: np.ndarray) -> dict[str, Any]:
    """Run shared PaddleOCR on one YOLO plate crop and parse Arabic text."""
    height, width = crop.shape[:2]
    if height < 60:
        scale = 60 / height
        crop = cv2.resize(
            crop,
            (max(1, int(width * scale)), 60),
            interpolation=cv2.INTER_CUBIC,
        )

    results = predict_with_ocr(crop)
    fragments = []
    for result in results or []:
        payload = get_result_payload(result)
        texts = payload.get("rec_texts", [])
        scores = payload.get("rec_scores", [])
        boxes = payload.get("rec_boxes", [])
        for index, text in enumerate(texts):
            text = str(text).strip()
            if not text or not _ARABIC_RE.search(text):
                continue
            score = float(scores[index]) if index < len(scores) else 0.0
            x_position = 0.0
            if index < len(boxes):
                box_values = np.asarray(boxes[index]).reshape(-1)
                if box_values.size:
                    x_position = float(box_values[0])
            fragments.append((x_position, text, score))

    fragments.sort(key=lambda item: item[0])
    if not fragments:
        return {"text": "", "ocr_confidence": 0.0}
    return {
        "text": "".join(item[1] for item in fragments),
        "ocr_confidence": round(
            sum(item[2] for item in fragments) / len(fragments),
            3,
        ),
    }


def _resize_for_detection(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Resize very large inputs for YOLO and return the applied scale."""
    height, width = image.shape[:2]
    longest_side = max(height, width)
    if longest_side <= MAX_IMAGE_DIMENSION:
        return image, 1.0

    scale = MAX_IMAGE_DIMENSION / longest_side
    resized = cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def detect(image_bytes: bytes) -> dict[str, Any]:
    """Detect plates, OCR only their original-resolution crops, and annotate."""
    total_start = time.perf_counter()
    timing_lines = ["========== PLATE DETECTION =========="]
    total_ocr_time = 0.0

    try:
        if _detector is None:
            raise FileNotFoundError(
                "License plate detection model is not available."
            )

        decode_start = time.perf_counter()
        image = cv2.imdecode(
            np.frombuffer(image_bytes, np.uint8),
            cv2.IMREAD_COLOR,
        )
        decode_time = time.perf_counter() - decode_start
        timing_lines.append(f"Image decode: {decode_time:.2f} sec")
        if image is None:
            raise ValueError("Could not decode the uploaded image.")

        height, width = image.shape[:2]
        detection_image, detection_scale = _resize_for_detection(image)
        if detection_scale < 1.0:
            timing_lines.append(
                "YOLO input resized: "
                f"{width}x{height} -> "
                f"{detection_image.shape[1]}x{detection_image.shape[0]}"
            )

        yolo_start = time.perf_counter()
        with _detector_inference_lock:
            result = _detector(detection_image, verbose=False)[0]
        yolo_time = time.perf_counter() - yolo_start
        boxes = list(result.boxes)
        timing_lines.append(f"YOLO inference: {yolo_time:.2f} sec")
        timing_lines.append(f"Detected plates: {len(boxes)}")

        annotated = image.copy()
        plates = []
        detection_height, detection_width = detection_image.shape[:2]

        for box_number, box in enumerate(boxes, start=1):
            dx1, dy1, dx2, dy2 = map(float, box.xyxy[0].tolist())
            dx1 = min(max(dx1, 0.0), float(detection_width))
            dy1 = min(max(dy1, 0.0), float(detection_height))
            dx2 = min(max(dx2, 0.0), float(detection_width))
            dy2 = min(max(dy2, 0.0), float(detection_height))

            # Map YOLO coordinates back to the original image so the API and
            # annotation remain compatible after optional input resizing.
            x1 = min(max(round(dx1 / detection_scale), 0), width)
            y1 = min(max(round(dy1 / detection_scale), 0), height)
            x2 = min(max(round(dx2 / detection_scale), 0), width)
            y2 = min(max(round(dy2 / detection_scale), 0), height)
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                timing_lines.append(f"Plate {box_number} OCR: skipped empty crop")
                continue

            ocr_start = time.perf_counter()
            try:
                ocr_result = _read_text(crop)
            except Exception:
                logger.exception("OCR failed for detected plate %d", box_number)
                ocr_result = {"text": "", "ocr_confidence": 0.0}
            plate_ocr_time = time.perf_counter() - ocr_start
            total_ocr_time += plate_ocr_time
            timing_lines.append(
                f"Plate {box_number} OCR: {plate_ocr_time:.2f} sec"
            )

            plate = {
                "bbox": [x1, y1, x2, y2],
                "det_confidence": round(float(box.conf[0]), 3),
                **ocr_result,
            }
            plates.append(plate)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (16, 185, 129), 3)
            cv2.putText(
                annotated,
                f"Plate {len(plates)}",
                (x1, max(22, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (16, 185, 129),
                2,
            )

        encoded_ok, buffer = cv2.imencode(".jpg", annotated)
        if not encoded_ok:
            raise RuntimeError("Could not encode the annotated image.")
        return {
            "plates": plates,
            "annotated_image": base64.b64encode(buffer).decode("ascii"),
        }
    finally:
        timing_lines.append(f"Total OCR: {total_ocr_time:.2f} sec")
        timing_lines.append(
            f"Total processing: {time.perf_counter() - total_start:.2f} sec"
        )
        timing_lines.append("=====================================")
        print("\n".join(timing_lines), flush=True)
