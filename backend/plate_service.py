"""License-plate detection and OCR used by the attendance API."""

import base64
import re
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
PLATE_MODEL_PATH = MODELS_DIR / "plate_detector.pt"

_ARABIC_RE = re.compile(r"[\u0600-\u06ff]")
_load_lock = Lock()
_detector = None
_ocr = None


def _get_detector():
    global _detector
    if _detector is None and PLATE_MODEL_PATH.exists():
        with _load_lock:
            if _detector is None:
                from ultralytics import YOLO

                _detector = YOLO(str(PLATE_MODEL_PATH))
    return _detector


def _get_ocr():
    global _ocr
    if _ocr is None:
        with _load_lock:
            if _ocr is None:
                from paddleocr import PaddleOCR

                _ocr = PaddleOCR(
                    lang="ar",
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=False,
                    enable_mkldnn=False,
                )
    return _ocr


def status() -> dict[str, Any]:
    return {
        "model_found": PLATE_MODEL_PATH.exists(),
        "model_path": str(PLATE_MODEL_PATH),
        "detector_loaded": _detector is not None,
        "ocr_loaded": _ocr is not None,
    }


def _read_text(crop: np.ndarray) -> dict[str, Any]:
    height, width = crop.shape[:2]
    if height < 60:
        scale = 60 / height
        crop = cv2.resize(crop, (int(width * scale), 60))

    results = _get_ocr().predict(crop)
    fragments = []
    for result in results or []:
        texts = result.get("rec_texts", [])
        scores = result.get("rec_scores", [])
        boxes = result.get("rec_boxes", [])
        for index, text in enumerate(texts):
            text = str(text).strip()
            if not text or not _ARABIC_RE.search(text):
                continue
            score = float(scores[index]) if index < len(scores) else 0.0
            x_position = float(boxes[index][0]) if index < len(boxes) else 0.0
            fragments.append((x_position, text, score))

    fragments.sort(key=lambda item: item[0])
    if not fragments:
        return {"text": "", "ocr_confidence": 0.0}
    return {
        "text": "".join(item[1] for item in fragments),
        "ocr_confidence": round(sum(item[2] for item in fragments) / len(fragments), 3),
    }


def detect(image_bytes: bytes) -> dict[str, Any]:
    model = _get_detector()
    if model is None:
        raise FileNotFoundError(
            f"Plate model not found. Place your trained weights at {PLATE_MODEL_PATH}"
        )

    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode the uploaded image.")

    height, width = image.shape[:2]
    annotated = image.copy()
    plates = []
    result = model(image, verbose=False)[0]
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        plate = {
            "bbox": [x1, y1, x2, y2],
            "det_confidence": round(float(box.conf[0]), 3),
            **_read_text(crop),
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
