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
PLATE_CHARACTER_READER_MODEL_PATH = MODELS_DIR / "plate_character_reader.pt"
MAX_IMAGE_DIMENSION = 1920
MIN_OCR_HEIGHT = 128
ROTATION_TRIAL_MIN_HEIGHT_RATIO = 0.85
HEADER_COLOR_MIN_SATURATION = 65
HEADER_COLOR_MIN_VALUE = 45
HEADER_COLOR_RATIO = 0.32
HEADER_BAND_RATIO = 0.30
MIN_PLATE_COLOR_RATIO = 0.08
MIN_PLATE_LETTERS = 2
MAX_PLATE_LETTERS = 3
MIN_PLATE_DIGITS = 3
MAX_PLATE_DIGITS = 4
# A character crop is much smaller than the full vehicle image used by the
# plate detector.  Keep this permissive, then let row ordering and confidence
# choose the final reading rather than dropping genuine small characters.
CHARACTER_READER_CONFIDENCE = 0.10

_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064a\u0671-\u06d3]")
_DIGIT_RE = re.compile(r"[0-9]")
_PLATE_CHARACTER_RE = re.compile(r"[\u0621-\u064a\u0671-\u06d30-9]")
_PLATE_COLOR_TYPES = {
    "light_blue": "ملاكي",
    "yellow": "جمرك",
    "orange": "أجرة",
    "red": "نقل",
    "grey": "أتوبيس عام",
    "dark_blue": "شرطة",
    "brown": "تجارية",
    "green": "هيئة دبلوماسية",
}
_ARABIC_DIGIT_TRANSLATION = str.maketrans(
    "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"
    "\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6\u06f7\u06f8\u06f9",
    "01234567890123456789",
)
# Class names in the character-reader training dataset are transliterated.
# Keeping this conversion here makes the rest of the plate pipeline use the
# same Arabic characters regardless of whether the reader or OCR produced it.
_CHARACTER_LABELS = {
    "7aa": "ح", "taa": "ط", "thaa": "ث", "thaa2": "ظ", "thaa'": "ظ",
    "Taa": "ط", "Thaa": "ظ", "ain": "ع", "alif": "ا", "baa": "ب",
    "daad": "ض", "daal": "د", "faa": "ف", "ghayn": "غ", "haa": "ه",
    "jeem": "ج", "kaaf": "ك", "khaa": "خ", "laam": "ل", "meem": "م",
    "noon": "ن", "qaaf": "ق", "raa": "ر", "saad": "ص", "seen": "س",
    "sheen": "ش", "waw": "و", "yaa": "ي", "zaal": "ذ", "zay": "ز",
}
_load_lock = Lock()
_detector_inference_lock = Lock()
_character_reader_inference_lock = Lock()
_detector = None
_character_reader = None
_startup_error = None
_initialized = False


def initialize() -> bool:
    """Load the process-wide plate detector and character reader at startup."""
    global _detector, _character_reader, _initialized, _startup_error

    if _initialized:
        return _detector is not None

    with _load_lock:
        if _initialized:
            return _detector is not None

        print("========== LICENSE PLATE SERVICE ==========", flush=True)
        print(f"Plate model path: {PLATE_MODEL_PATH}", flush=True)
        print(f"Plate model exists: {PLATE_MODEL_PATH.exists()}", flush=True)
        print(f"Character reader path: {PLATE_CHARACTER_READER_MODEL_PATH}", flush=True)
        print(
            f"Character reader exists: {PLATE_CHARACTER_READER_MODEL_PATH.exists()}",
            flush=True,
        )

        try:
            if not PLATE_MODEL_PATH.exists():
                _startup_error = "License plate detection model is not available."
                print(f"WARNING: {_startup_error}", flush=True)
                return False

            print("Loading YOLO...", flush=True)
            from ultralytics import YOLO

            _detector = YOLO(str(PLATE_MODEL_PATH))
            print("YOLO ready", flush=True)

            # The character reader is optional so deployments that have only
            # the detector keep working with the established OCR fallback.
            if PLATE_CHARACTER_READER_MODEL_PATH.exists():
                print("Loading plate character reader...", flush=True)
                _character_reader = YOLO(str(PLATE_CHARACTER_READER_MODEL_PATH))
                print("Plate character reader ready", flush=True)
            else:
                print("WARNING: character reader unavailable; using PaddleOCR", flush=True)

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
            _character_reader = None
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
        "character_reader_found": PLATE_CHARACTER_READER_MODEL_PATH.exists(),
        "character_reader_path": str(PLATE_CHARACTER_READER_MODEL_PATH),
        "character_reader_loaded": _character_reader is not None,
        "ocr_loaded": shared_ocr is not None,
        "initialized": _initialized,
    }


def _normalize_plate_fragment(text: str) -> str:
    """Keep Arabic plate letters and normalize Arabic/Persian digits."""
    normalized = str(text).translate(_ARABIC_DIGIT_TRANSLATION)
    return "".join(_PLATE_CHARACTER_RE.findall(normalized))


def _character_from_label(label: Any) -> str:
    """Convert a character-reader class label to an Arabic plate character."""
    value = str(label).strip()
    if value in _CHARACTER_LABELS:
        return _CHARACTER_LABELS[value]
    return _normalize_plate_fragment(value)


def _colored_background_ratio(
    image: np.ndarray,
    bounds: tuple[float, float, float, float],
) -> float:
    """Estimate whether an OCR box lies on a colored plate header."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = bounds
    left = min(max(int(np.floor(x1)), 0), width)
    top = min(max(int(np.floor(y1)), 0), height)
    right = min(max(int(np.ceil(x2)), 0), width)
    bottom = min(max(int(np.ceil(y2)), 0), height)
    region = image[top:bottom, left:right]
    if region.size == 0:
        return 0.0

    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    colored = (
        (hsv[:, :, 1] >= HEADER_COLOR_MIN_SATURATION)
        & (hsv[:, :, 2] >= HEADER_COLOR_MIN_VALUE)
    )
    return float(np.mean(colored))


def _classify_plate_header(crop: np.ndarray) -> dict[str, Any]:
    """Classify the colored plate header using rotation-independent edge bands."""
    height, width = crop.shape[:2]
    band_h = max(1, round(height * HEADER_BAND_RATIO))
    band_w = max(1, round(width * HEADER_BAND_RATIO))
    bands = (
        crop[:band_h, :], crop[height - band_h :, :],
        crop[:, :band_w], crop[:, width - band_w :],
    )
    color_scores = {color: 0.0 for color in _PLATE_COLOR_TYPES}

    def largest_region_ratio(mask: np.ndarray) -> float:
        """Ignore isolated colored text/noise and measure the largest solid region."""
        count, _, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        if count <= 1:
            return 0.0
        largest_area = int(stats[1:, cv2.CC_STAT_AREA].max())
        return largest_area / mask.size

    for band in bands:
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        hue, saturation, value = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        chromatic = (saturation >= 45) & (value >= 40)
        masks = {
            "red": chromatic & ((hue <= 5) | (hue >= 170)),
            "brown": chromatic & (hue > 5) & (hue < 22) & (value < 150),
            "orange": chromatic & (hue > 5) & (hue < 22) & (value >= 150),
            "yellow": chromatic & (hue >= 22) & (hue < 38),
            "green": chromatic & (hue >= 38) & (hue < 90),
            "light_blue": chromatic & (hue >= 90) & (hue <= 135) & (value >= 150),
            "dark_blue": chromatic & (hue >= 90) & (hue <= 135) & (value < 150),
            "grey": (saturation < 45) & (value >= 55) & (value <= 200),
        }
        for color, mask in masks.items():
            color_scores[color] = max(
                color_scores[color], largest_region_ratio(mask)
            )

    # Grey is deliberately excluded from the first decision. Shadowed white
    # registration areas have low saturation and can cover more pixels than a
    # thin colored header, but a genuine connected chromatic band must win.
    chromatic_scores = {
        color: score for color, score in color_scores.items() if color != "grey"
    }
    ranked_chromatic = sorted(
        chromatic_scores.items(), key=lambda item: item[1], reverse=True
    )
    best_color, best_ratio = ranked_chromatic[0]
    second_ratio = ranked_chromatic[1][1]

    if best_ratio < MIN_PLATE_COLOR_RATIO:
        best_color = "grey"
        best_ratio = color_scores["grey"]
        second_ratio = 0.0

    if best_ratio < MIN_PLATE_COLOR_RATIO:
        return {"plate_color": "unknown", "plate_type": "غير معروف", "plate_type_confidence": 0.0}

    evidence = min(1.0, best_ratio / 0.45)
    separation = max(0.0, (best_ratio - second_ratio) / max(best_ratio, 1e-6))
    confidence = evidence * 0.7 + separation * 0.3
    return {
        "plate_color": best_color,
        "plate_type": _PLATE_COLOR_TYPES[best_color],
        "plate_type_confidence": round(confidence, 3),
    }


def _is_arabic_letter(character: str) -> bool:
    return bool(_ARABIC_LETTER_RE.fullmatch(character))


def _plate_counts(text: str) -> tuple[int, int]:
    compact = text.replace(" ", "")
    return (
        sum(_is_arabic_letter(character) for character in compact),
        sum(character.isdigit() for character in compact),
    )


def _has_valid_plate_counts(text: str) -> bool:
    letter_count, digit_count = _plate_counts(text)
    return (
        MIN_PLATE_LETTERS <= letter_count <= MAX_PLATE_LETTERS
        and MIN_PLATE_DIGITS <= digit_count <= MAX_PLATE_DIGITS
    )


def _is_header_fragment(fragment: dict[str, Any]) -> bool:
    """Identify administrative header text without rejecting real digits."""
    text = fragment["text"].replace(" ", "")
    if text == "\u0645\u0635\u0631":
        return True
    return (
        not any(character.isdigit() for character in text)
        and fragment["colored_ratio"] >= HEADER_COLOR_RATIO
    )


def _build_text_candidate(
    fragments: list[dict[str, Any]],
    separator: str = " ",
) -> dict[str, Any] | None:
    if not fragments:
        return None

    text = separator.join(fragment["text"] for fragment in fragments)
    compact = text.replace(" ", "")
    letter_count, digit_count = _plate_counts(compact)
    confidence = sum(
        fragment["score"] * len(fragment["text"])
        for fragment in fragments
    ) / max(1, sum(len(fragment["text"]) for fragment in fragments))
    quality = (
        confidence * 0.55
        + min(len(compact), 7) / 7 * 0.15
        + (0.15 if letter_count and digit_count else 0.0)
        + (0.25 if _has_valid_plate_counts(compact) else 0.0)
    )
    return {
        "text": text,
        "fragments": fragments,
        "confidence": confidence,
        "quality": quality,
    }


def _remove_false_separator_one(text: str) -> str:
    """Remove a boundary `1` only when it repairs an impossible plate shape."""
    compact = text.replace(" ", "")
    letter_count, digit_count = _plate_counts(compact)
    if not (
        MIN_PLATE_LETTERS <= letter_count <= MAX_PLATE_LETTERS
        and digit_count == MAX_PLATE_DIGITS + 1
    ):
        return text

    candidates: list[str] = []
    for index, character in enumerate(compact):
        if character != "1":
            continue
        left = compact[index - 1] if index else ""
        right = compact[index + 1] if index + 1 < len(compact) else ""
        touches_group_boundary = (
            (_is_arabic_letter(left) and right.isdigit())
            or (left.isdigit() and _is_arabic_letter(right))
        )
        if not touches_group_boundary:
            continue
        candidate = compact[:index] + compact[index + 1 :]
        if _has_valid_plate_counts(candidate):
            candidates.append(candidate)

    return candidates[0] if len(candidates) == 1 else text


def _group_fragments_into_lines(
    fragments: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    """Group OCR boxes into visual rows, then read each row right-to-left."""
    lines: list[list[dict[str, Any]]] = []

    for fragment in sorted(fragments, key=lambda item: item["center_y"]):
        best_line = None
        best_distance = None

        for line in lines:
            average_y = sum(item["center_y"] for item in line) / len(line)
            average_height = sum(item["height"] for item in line) / len(line)
            distance = abs(fragment["center_y"] - average_y)
            tolerance = max(8.0, average_height * 0.65)

            if distance <= tolerance and (
                best_distance is None or distance < best_distance
            ):
                best_line = line
                best_distance = distance

        if best_line is None:
            lines.append([fragment])
        else:
            best_line.append(fragment)

    lines.sort(
        key=lambda line: sum(item["center_y"] for item in line) / len(line)
    )

    for line in lines:
        line.sort(key=lambda item: item["center_x"], reverse=True)

    return lines


def _order_character_line(line: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep Arabic letters RTL while reading consecutive digit boxes LTR."""
    ordered = []
    index = 0
    while index < len(line):
        end = index
        is_digit = line[index]["text"].isdigit()
        while end < len(line) and line[end]["text"].isdigit() == is_digit:
            end += 1
        group = line[index:end]
        ordered.extend(reversed(group) if is_digit else group)
        index = end
    return ordered


def _separate_plate_groups(text: str) -> str:
    """Add a visible separator between Arabic-letter and digit groups."""
    compact = text.replace(" ", "")
    if not compact:
        return ""

    parts = []
    current = [compact[0]]
    current_is_digit = compact[0].isdigit()
    for character in compact[1:]:
        is_digit = character.isdigit()
        if is_digit != current_is_digit:
            parts.append("".join(current))
            current = [character]
            current_is_digit = is_digit
        else:
            current.append(character)
    parts.append("".join(current))
    return " ".join(parts)


def _read_characters_once(crop: np.ndarray) -> dict[str, Any] | None:
    """Read a plate with the dedicated character detector.

    The model emits one bounding box per character.  Its boxes are grouped into
    visual rows and ordered right-to-left, which is the order used on Egyptian
    plates.  Returning ``None`` deliberately asks the caller to use OCR as a
    fallback when the character reader produces no usable characters at all.
    """
    if _character_reader is None:
        return None

    with _character_reader_inference_lock:
        results = _character_reader(
            crop, verbose=False, conf=CHARACTER_READER_CONFIDENCE
        )

    fragments: list[dict[str, Any]] = []
    for result in results or []:
        names = getattr(result, "names", None) or _character_reader.names
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue
        for box in boxes:
            class_index = int(float(box.cls[0]))
            label = names.get(class_index, "") if isinstance(names, dict) else names[class_index]
            text = _character_from_label(label)
            if len(text) != 1:
                continue
            x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
            fragments.append(
                {
                    "text": text,
                    "score": float(box.conf[0]),
                    "center_x": (x1 + x2) / 2,
                    "center_y": (y1 + y2) / 2,
                    "height": max(1.0, y2 - y1),
                    "width": max(1.0, x2 - x1),
                    "colored_ratio": _colored_background_ratio(
                        crop, (x1, y1, x2, y2)
                    ),
                }
            )

    if not fragments:
        return None

    lines = [
        _order_character_line(line)
        for line in _group_fragments_into_lines(fragments)
    ]
    candidates = []
    registration_fragments = []
    for line in lines:
        registration_line = [
            fragment for fragment in line if not _is_header_fragment(fragment)
        ]
        registration_fragments.extend(registration_line)
        for candidate_fragments in (registration_line, line):
            candidate = _build_text_candidate(candidate_fragments, separator="")
            if candidate is not None:
                candidates.append(candidate)

    combined_candidate = _build_text_candidate(
        registration_fragments, separator=""
    )
    if combined_candidate is not None:
        candidates.append(combined_candidate)
    if not candidates:
        return None

    selected = max(candidates, key=lambda candidate: candidate["quality"])
    text = _separate_plate_groups(_remove_false_separator_one(selected["text"]))
    # Do not require a perfect 2--3 letter / 3--4 digit pattern here.  The
    # reader is intentionally allowed to return a partial plate (for example,
    # under glare or an occlusion) rather than silently being replaced by OCR.
    # One isolated box is usually detector noise and is still better handled
    # by the OCR fallback.
    if len(text) < 2:
        return None

    selected_lines = _group_fragments_into_lines(selected["fragments"])
    letter_lines = {
        index for index, line in enumerate(selected_lines)
        if any(_ARABIC_LETTER_RE.search(item["text"]) for item in line)
    }
    digit_lines = {
        index for index, line in enumerate(selected_lines)
        if any(_DIGIT_RE.search(item["text"]) for item in line)
    }
    if not letter_lines or not digit_lines:
        vehicle_type = "unknown"
    elif letter_lines & digit_lines:
        vehicle_type = "car"
    else:
        vehicle_type = "motorcycle"
    confidence = selected["confidence"]
    has_letters = bool(_ARABIC_LETTER_RE.search(text))
    has_digits = bool(_DIGIT_RE.search(text))
    is_valid = _has_valid_plate_counts(text)
    quality_score = (
        confidence * 0.65
        + min(len(text), 7) / 7 * 0.15
        + (0.15 if has_letters and has_digits else 0.0)
        + (0.25 if is_valid else 0.0)
    )
    return {
        "text": text,
        "ocr_confidence": round(confidence, 3),
        "quality_score": quality_score,
        "vehicle_type": vehicle_type,
        "reading_source": "character_reader",
        "reader_valid_plate_shape": is_valid,
    }


def _read_text_once(crop: np.ndarray) -> dict[str, Any]:
    """Run PaddleOCR on one already-oriented crop."""
    height, width = crop.shape[:2]
    if height < MIN_OCR_HEIGHT:
        scale = MIN_OCR_HEIGHT / height
        crop = cv2.resize(
            crop,
            (max(1, round(width * scale)), MIN_OCR_HEIGHT),
            interpolation=cv2.INTER_CUBIC,
        )

    results = predict_with_ocr(crop)
    fragments: list[dict[str, Any]] = []
    for result in results or []:
        payload = get_result_payload(result)
        texts = payload.get("rec_texts", [])
        scores = payload.get("rec_scores", [])
        boxes = payload.get("rec_boxes", [])
        for index, text in enumerate(texts):
            text = _normalize_plate_fragment(text)
            if not text:
                continue

            score = float(scores[index]) if index < len(scores) else 0.0
            x1 = float(index)
            y1 = 0.0
            x2 = x1 + 1.0
            y2 = 1.0

            if index < len(boxes):
                box_values = np.asarray(boxes[index]).reshape(-1)
                if box_values.size >= 4:
                    x1, y1, x2, y2 = map(float, box_values[:4])

            bounds = (x1, y1, x2, y2)

            fragments.append(
                {
                    "text": text,
                    "score": score,
                    "center_x": (x1 + x2) / 2,
                    "center_y": (y1 + y2) / 2,
                    "height": max(1.0, y2 - y1),
                    "width": max(1.0, x2 - x1),
                    "colored_ratio": _colored_background_ratio(crop, bounds),
                }
            )

    if not fragments:
        return {
            "text": "",
            "ocr_confidence": 0.0,
            "quality_score": 0.0,
            "vehicle_type": "unknown",
            "reading_source": "ocr",
        }

    lines = _group_fragments_into_lines(fragments)
    line_candidates = []
    all_registration_fragments = []
    for line in lines:
        # Administrative text such as EGYPT / مصر is printed on a saturated
        # colored band. Evaluate each OCR box's background instead of cropping
        # a fixed top percentage of a potentially tilted plate.
        registration_fragments = [
            fragment for fragment in line if not _is_header_fragment(fragment)
        ]
        all_registration_fragments.extend(registration_fragments)

        # Keep the unfiltered row as a candidate too. Strong yellow lighting
        # can make the white registration area appear saturated; in that case
        # plate grammar, rather than color alone, decides which reading wins.
        for candidate_fragments in (registration_fragments, line):
            candidate = _build_text_candidate(candidate_fragments)
            if candidate is not None:
                line_candidates.append(candidate)

    # Motorcycle registrations are commonly split over multiple stacked rows.
    # Add a combined candidate so their letters and digits are not discarded by
    # the single-row path used for ordinary landscape car plates.
    combined_candidate = _build_text_candidate(all_registration_fragments)
    if combined_candidate is not None:
        line_candidates.append(combined_candidate)

    # If color classification was inconclusive, choose one visual row rather
    # than concatenating the header and registration text.
    if not line_candidates:
        for line in lines:
            candidate = _build_text_candidate(line)
            if candidate is not None:
                line_candidates.append(candidate)

    selected = max(line_candidates, key=lambda candidate: candidate["quality"])
    text = _remove_false_separator_one(selected["text"])
    fragments = selected["fragments"]
    compact_text = text.replace(" ", "")
    character_count = len(compact_text)
    weighted_confidence = selected["confidence"]
    has_letters = bool(_ARABIC_LETTER_RE.search(compact_text))
    has_digits = bool(_DIGIT_RE.search(compact_text))
    structure_bonus = 0.15 if has_letters and has_digits else 0.0
    valid_shape_bonus = 0.25 if _has_valid_plate_counts(compact_text) else 0.0
    length_score = min(character_count, 7) / 7
    quality_score = (
        weighted_confidence * 0.65
        + length_score * 0.15
        + structure_bonus
        + valid_shape_bonus
    )

    selected_lines = _group_fragments_into_lines(fragments)
    letter_lines = {
        index for index, line in enumerate(selected_lines)
        if any(_ARABIC_LETTER_RE.search(item["text"]) for item in line)
    }
    digit_lines = {
        index for index, line in enumerate(selected_lines)
        if any(_DIGIT_RE.search(item["text"]) for item in line)
    }
    if not letter_lines or not digit_lines:
        vehicle_type = "unknown"
    elif letter_lines & digit_lines:
        vehicle_type = "car"
    else:
        vehicle_type = "motorcycle"

    return {
        "text": text,
        "ocr_confidence": round(weighted_confidence, 3),
        "quality_score": quality_score,
        "vehicle_type": vehicle_type,
        "reading_source": "ocr",
    }


def _orientation_candidates(
    crop: np.ndarray,
) -> list[tuple[str, np.ndarray]]:
    """Return useful OCR orientations for normal and side-mounted plates."""
    height, width = crop.shape[:2]
    candidates = [("original", crop)]

    # A normal Egyptian car plate is much wider than it is tall. A portrait or
    # near-square crop may be a motorcycle plate mounted 90 degrees in either
    # direction. Try both rotations and let OCR quality choose the result.
    if height >= width * ROTATION_TRIAL_MIN_HEIGHT_RATIO:
        candidates.extend(
            [
                (
                    "counterclockwise",
                    cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE),
                ),
                ("clockwise", cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)),
            ]
        )

    return candidates


def _read_text(crop: np.ndarray) -> dict[str, Any]:
    """Read a plate in likely orientations with reader-first OCR fallback."""
    readings = []

    for orientation, oriented_crop in _orientation_candidates(crop):
        # The dedicated model was trained on plate characters, so use a valid
        # reading from it directly. PaddleOCR remains a fallback for partial,
        # low-confidence, or out-of-distribution plates.
        try:
            reading = _read_characters_once(oriented_crop)
        except Exception:
            logger.exception("Plate character reader failed; falling back to OCR")
            reading = None
        if reading is None:
            reading = _read_text_once(oriented_crop)
        reading["orientation"] = orientation
        readings.append(reading)

    best = max(readings, key=lambda reading: reading["quality_score"])
    height, width = crop.shape[:2]
    has_letters = bool(_ARABIC_LETTER_RE.search(best["text"]))
    has_digits = bool(_DIGIT_RE.search(best["text"]))

    # Classification must describe the plate in the source image, not the
    # rotated image used to make OCR readable. A motorcycle plate is commonly
    # portrait or near-square; rotating it can make its stacked registration
    # look like one horizontal OCR row and would otherwise misclassify it as a
    # car. Only apply this shape override when both registration components
    # were actually recognized.
    vehicle_type = best["vehicle_type"]
    if height >= width * ROTATION_TRIAL_MIN_HEIGHT_RATIO and has_letters and has_digits:
        vehicle_type = "motorcycle"

    return {
        "text": best["text"],
        "ocr_confidence": best["ocr_confidence"],
        "ocr_orientation": best["orientation"],
        "reading_source": best.get("reading_source", "ocr"),
        "vehicle_type": vehicle_type,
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
            plate_type_result = _classify_plate_header(crop)
            plate_ocr_time = time.perf_counter() - ocr_start
            total_ocr_time += plate_ocr_time
            timing_lines.append(
                f"Plate {box_number} OCR: {plate_ocr_time:.2f} sec"
            )
            reader_name = (
                "trained plate character model"
                if ocr_result.get("reading_source") == "character_reader"
                else "PaddleOCR"
            )
            timing_lines.append(f"Plate {box_number} reading source: {reader_name}")

            plate = {
                "bbox": [x1, y1, x2, y2],
                "det_confidence": round(float(box.conf[0]), 3),
                **ocr_result,
                **plate_type_result,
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
