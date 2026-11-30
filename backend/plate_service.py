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
MIN_OCR_HEIGHT = 128
# Larger enlargements tried, in order, when the default-size reading is weak.
# Two-row motorcycle plates measured ~90x110 px in real photos only read
# correctly at 384.
UPSCALE_RETRY_HEIGHTS = (384, 256)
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
# Detector boxes are axis-aligned and tight; a tilted plate's corner characters
# fall outside them. Pad each side by this fraction of the box size before OCR.
CROP_PADDING_RATIO = 0.12
# Straighten the crop when the estimated text tilt lies in this range (degrees).
# Larger tilts are handled by the 90-degree orientation candidates instead.
MIN_DESKEW_ANGLE = 4.0
MAX_DESKEW_ANGLE = 45.0
# The first estimate can be a few degrees off when OCR merges a whole row into
# one box. If the straightened reading is still weak and its text is still
# tilted by at least this much, refine the angle once.
MIN_REFINE_ANGLE = 1.0
# A text box must be at least this much longer than tall to contribute to the
# tilt estimate; near-square boxes (single characters) give unreliable angles.
MIN_ANGLE_BOX_ASPECT = 1.2
# Below this quality the reading is weak enough to also try the crop upside
# down. A valid plate shape read with ~0.8 OCR confidence scores about 1.07.
GOOD_READING_QUALITY = 0.95
# An upside-down reading must beat the upright one by this margin, because
# some Arabic digits (e.g. ٧/٨) turn into each other when rotated 180 degrees.
UPSIDE_DOWN_MARGIN = 0.10
# Arabic zero (٠) is a small dot; five (٥) is a large ring. OCR sometimes
# reads ٥ as ٠. A shape whose larger side is under this fraction of the
# tallest digit's height is a zero dot; anything bigger is treated as a five.
# Measured: zero dots are 0.36-0.45 of the tallest digit, fives 0.62-0.81.
ZERO_DOT_MAX_SIZE_RATIO = 0.5
# Blobs smaller than this fraction of the tallest digit are noise, not zeros.
ZERO_DOT_MIN_SIZE_RATIO = 0.2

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


def _normalize_plate_fragment(text: str) -> str:
    """Keep Arabic plate letters and normalize Arabic/Persian digits."""
    normalized = str(text).translate(_ARABIC_DIGIT_TRANSLATION)
    return "".join(_PLATE_CHARACTER_RE.findall(normalized))


def _repair_five_read_as_zero(
    image: np.ndarray,
    bounds: tuple[float, float, float, float],
    text: str,
) -> str:
    """Turn a `0` back into `5` when the glyph on the image is not a dot.

    The Arabic recogniser sometimes outputs ٠ (zero, a small dot) for ٥ (five,
    a ring as tall as half a digit). Arabic digits have no dots, so inside a
    digit region each small blob is a real zero and each large one a digit.
    """
    if "0" not in text:
        return text

    height, width = image.shape[:2]
    x1, y1, x2, y2 = bounds
    left = min(max(int(np.floor(x1)), 0), width)
    top = min(max(int(np.floor(y1)), 0), height)
    right = min(max(int(np.ceil(x2)), 0), width)
    bottom = min(max(int(np.ceil(y2)), 0), height)
    region = image[top:bottom, left:right]
    if region.size == 0:
        return text

    digit_count = sum(character.isdigit() for character in text)
    letter_count = sum(_is_arabic_letter(character) for character in text)
    if letter_count:
        # Letters (which do have dots) are on the right of an Egyptian plate
        # and digits on the left; keep only the digits' share of the box.
        share = digit_count / max(1, digit_count + letter_count)
        region = region[:, : max(1, round(region.shape[1] * share))]

    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_area = max(4, region.shape[0] * region.shape[1] * 0.002)
    shapes = [
        stat for stat in stats[1:count]
        if stat[cv2.CC_STAT_AREA] >= min_area
        # Ignore the plate frame or divider lines spanning the whole box.
        and stat[cv2.CC_STAT_WIDTH] < region.shape[1] * 0.9
    ]
    if not shapes:
        return text

    def size(stat) -> int:
        return max(stat[cv2.CC_STAT_WIDTH], stat[cv2.CC_STAT_HEIGHT])

    tallest = max(stat[cv2.CC_STAT_HEIGHT] for stat in shapes)
    digits_shapes = [s for s in shapes if size(s) >= tallest * ZERO_DOT_MAX_SIZE_RATIO]
    band_top = min(s[cv2.CC_STAT_TOP] for s in digits_shapes)
    band_bottom = max(
        s[cv2.CC_STAT_TOP] + s[cv2.CC_STAT_HEIGHT] for s in digits_shapes
    )
    band_height = band_bottom - band_top

    # A zero dot is a real blob sitting inside the digit row. Dirt, grain and
    # bolt holes on a worn or night-lit plate are smaller or sit at its edges.
    def is_zero_dot(stat) -> bool:
        center_y = stat[cv2.CC_STAT_TOP] + stat[cv2.CC_STAT_HEIGHT] / 2
        return (
            tallest * ZERO_DOT_MIN_SIZE_RATIO <= size(stat)
            < tallest * ZERO_DOT_MAX_SIZE_RATIO
            and band_top + band_height * 0.15
            <= center_y
            <= band_bottom - band_height * 0.15
        )

    kept = digits_shapes + [s for s in shapes if is_zero_dot(s)]
    is_dot = [
        size(stat) < tallest * ZERO_DOT_MAX_SIZE_RATIO
        for stat in sorted(kept, key=lambda stat: stat[cv2.CC_STAT_LEFT])
    ]

    digits_in_order = [index for index, ch in enumerate(text) if ch.isdigit()]
    characters = list(text)
    if not letter_count and len(is_dot) == digit_count:
        # One shape per digit: digits are written left to right, so match
        # them by position and fix only zeros sitting on a large shape.
        for index, dot in zip(digits_in_order, is_dot):
            if characters[index] == "0" and not dot:
                characters[index] = "5"
    elif not any(is_dot):
        # No dot anywhere, so none of the zeros can be real.
        characters = ["5" if ch == "0" else ch for ch in characters]
    return "".join(characters)


def _colored_background_ratio(
    image: np.ndarray,
    bounds: tuple[float, float, float, float],
    polygon: np.ndarray | None = None,
) -> float:
    """Estimate whether an OCR box lies on a colored plate header.

    When the OCR polygon is known, only pixels inside it are measured. On a
    tilted plate the axis-aligned box of registration text overlaps the
    colored header band and would otherwise be mistaken for header text.
    """
    height, width = image.shape[:2]
    if polygon is not None:
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 1)
        selected = mask.astype(bool)
        if selected.any():
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            colored = (
                (hsv[:, :, 1] >= HEADER_COLOR_MIN_SATURATION)
                & (hsv[:, :, 2] >= HEADER_COLOR_MIN_VALUE)
            )
            return float(np.mean(colored[selected]))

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
) -> dict[str, Any] | None:
    if not fragments:
        return None

    text = " ".join(fragment["text"] for fragment in fragments)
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


def _as_polygon(value: Any) -> np.ndarray | None:
    """Return an OCR polygon as a 4x2 float array, or None if unusable."""
    try:
        points = np.asarray(value, dtype=np.float32).reshape(-1, 2)
    except (TypeError, ValueError):
        return None
    return points if len(points) == 4 else None


def _estimate_text_angle(polygons: list[np.ndarray]) -> float:
    """Estimate text tilt in degrees from PaddleOCR text polygons.

    PaddleOCR orders polygon points top-left, top-right, bottom-right,
    bottom-left. The mean of the top and bottom edges gives the text direction;
    a length-weighted median keeps one bad box from skewing the result. A
    positive angle means the text slopes down to the right.
    """
    angles: list[float] = []
    weights: list[float] = []
    for points in polygons:
        direction = (points[1] - points[0]) + (points[2] - points[3])
        side = (points[3] - points[0]) + (points[2] - points[1])
        length = float(np.hypot(*direction)) / 2
        thickness = float(np.hypot(*side)) / 2
        if length < MIN_ANGLE_BOX_ASPECT * max(thickness, 1.0):
            continue
        angle = float(np.degrees(np.arctan2(direction[1], direction[0])))
        # A polygon traced in the opposite direction describes the same line.
        if angle > 90:
            angle -= 180
        elif angle <= -90:
            angle += 180
        angles.append(angle)
        weights.append(length)

    if not angles:
        return 0.0

    order = np.argsort(angles)
    sorted_angles = np.asarray(angles)[order]
    cumulative = np.cumsum(np.asarray(weights)[order])
    return float(sorted_angles[np.searchsorted(cumulative, cumulative[-1] / 2)])


def _rotate_keep_all(
    image: np.ndarray,
    angle: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate counter-clockwise by `angle` degrees without clipping corners.

    Rotating by the estimated text angle levels text that slopes down to the
    right. Returns the rotated image and the 2x3 affine matrix used.
    """
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width = max(1, int(round(height * sin + width * cos)))
    new_height = max(1, int(round(height * cos + width * sin)))
    matrix[0, 2] += new_width / 2 - width / 2
    matrix[1, 2] += new_height / 2 - height / 2
    rotated = cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, matrix


def _unrotated_size(
    box_width: float,
    box_height: float,
    angle: float,
) -> tuple[float, float] | None:
    """Recover a tilted plate's true size from its axis-aligned bounding box.

    A w x h rectangle rotated by a has a bounding box of
    W = w*cos + h*sin and H = w*sin + h*cos. Solving gives w and h. The
    system is ill-conditioned near 45 degrees, so None is returned beyond
    about 40.7 degrees (cos(2a) < 0.15).
    """
    radians = np.radians(abs(angle))
    cos, sin = float(np.cos(radians)), float(np.sin(radians))
    denominator = cos * cos - sin * sin
    if denominator < 0.15:
        return None
    width = (box_width * cos - box_height * sin) / denominator
    height = (box_height * cos - box_width * sin) / denominator
    if width <= 1 or height <= 1:
        return None
    return width, height


def _deskew_crop(
    padded_crop: np.ndarray,
    plate_box: tuple[float, float, float, float],
    angle: float,
    margin: float,
) -> tuple[np.ndarray, tuple[float, float] | None]:
    """Level a tilted plate and cut it back out with `margin` padding per side.

    Rotating without clipping leaves a canvas that is mostly background, and
    PaddleOCR then tends to merge the letters and digits into one garbled box.
    Cropping to the plate's recovered size keeps the OCR input like a level
    plate crop. Returns the image and the plate's true (width, height), or
    the whole rotated canvas and None when the size cannot be recovered.
    """
    x1, y1, x2, y2 = plate_box
    rotated, matrix = _rotate_keep_all(padded_crop, angle)
    size = _unrotated_size(x2 - x1, y2 - y1, angle)
    if size is None:
        return rotated, None

    # A rotated rectangle's bounding box shares its centre.
    center_x, center_y = matrix @ np.array([(x1 + x2) / 2, (y1 + y2) / 2, 1.0])
    half_width = size[0] * (0.5 + margin)
    half_height = size[1] * (0.5 + margin)
    rotated_height, rotated_width = rotated.shape[:2]
    left = max(0, int(round(center_x - half_width)))
    top = max(0, int(round(center_y - half_height)))
    right = min(rotated_width, int(round(center_x + half_width)))
    bottom = min(rotated_height, int(round(center_y + half_height)))
    straightened = rotated[top:bottom, left:right]
    if straightened.size == 0:
        return rotated, None
    return straightened, size


def _straightened_plate(
    padded_crop: np.ndarray,
    plate_box: tuple[int, int, int, int],
    angle: float,
) -> np.ndarray:
    """Return the plate region, levelled if tilted, without the padding.

    The colour classifier inspects the crop's outer bands, so it must see the
    plate itself rather than the background in a tilted plate's corners.
    """
    x1, y1, x2, y2 = plate_box
    plate = padded_crop[y1:y2, x1:x2]
    if abs(angle) < MIN_DESKEW_ANGLE:
        return plate

    straightened, size = _deskew_crop(padded_crop, plate_box, angle, margin=0.0)
    return straightened if size is not None else plate


def _read_text_once(
    crop: np.ndarray,
    min_height: int = MIN_OCR_HEIGHT,
) -> dict[str, Any]:
    """Run PaddleOCR on one already-oriented crop, enlarged to `min_height`."""
    height, width = crop.shape[:2]
    if height < min_height:
        scale = min_height / height
        crop = cv2.resize(
            crop,
            (max(1, round(width * scale)), min_height),
            interpolation=cv2.INTER_CUBIC,
        )

    results = predict_with_ocr(crop)
    raw_fragments: list[dict[str, Any]] = []
    for result in results or []:
        payload = get_result_payload(result)
        texts = payload.get("rec_texts", [])
        scores = payload.get("rec_scores", [])
        boxes = payload.get("rec_boxes", [])
        polygons = payload.get("rec_polys", [])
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

            polygon = (
                _as_polygon(polygons[index]) if index < len(polygons) else None
            )
            text = _repair_five_read_as_zero(crop, (x1, y1, x2, y2), text)
            raw_fragments.append(
                {
                    "text": text,
                    "score": score,
                    "bounds": (x1, y1, x2, y2),
                    "polygon": polygon,
                }
            )

    if not raw_fragments:
        return {
            "text": "",
            "ocr_confidence": 0.0,
            "quality_score": 0.0,
            "vehicle_type": "unknown",
            "text_angle": 0.0,
        }

    # On a tilted plate, boxes on the same row sit at different image heights,
    # so grouping by raw y splits one row in two. Measure positions along the
    # text direction (u) and across it (v) instead; for level text u, v = x, y.
    text_angle = _estimate_text_angle(
        [item["polygon"] for item in raw_fragments if item["polygon"] is not None]
    )
    theta = np.radians(text_angle)
    cos, sin = float(np.cos(theta)), float(np.sin(theta))

    fragments: list[dict[str, Any]] = []
    for item in raw_fragments:
        polygon = item["polygon"]
        x1, y1, x2, y2 = item["bounds"]
        if polygon is not None:
            center_x, center_y = map(float, polygon.mean(axis=0))
            width = float(
                np.hypot(*(polygon[1] - polygon[0]))
                + np.hypot(*(polygon[2] - polygon[3]))
            ) / 2
            height = float(
                np.hypot(*(polygon[3] - polygon[0]))
                + np.hypot(*(polygon[2] - polygon[1]))
            ) / 2
        else:
            center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
            width, height = x2 - x1, y2 - y1

        fragments.append(
            {
                "text": item["text"],
                "score": item["score"],
                "center_x": center_x * cos + center_y * sin,
                "center_y": -center_x * sin + center_y * cos,
                "height": max(1.0, height),
                "width": max(1.0, width),
                "colored_ratio": _colored_background_ratio(
                    crop, item["bounds"], polygon
                ),
            }
        )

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
        "text_angle": text_angle,
    }


def _is_portrait_like(size: tuple[float, float]) -> bool:
    width, height = size
    return height >= width * ROTATION_TRIAL_MIN_HEIGHT_RATIO


def _orientation_candidates(
    crop: np.ndarray,
    plate_size: tuple[float, float] | None = None,
) -> list[tuple[str, np.ndarray]]:
    """Return useful OCR orientations for normal and side-mounted plates.

    `plate_size` is the plate's own (width, height) when known. A padded or
    straightened crop has a different shape from the plate it contains.
    """
    height, width = crop.shape[:2]
    if plate_size is None:
        plate_size = (width, height)
    candidates = [("original", crop)]

    # A normal Egyptian car plate is much wider than it is tall. A portrait or
    # near-square crop may be a motorcycle plate mounted 90 degrees in either
    # direction. Try both rotations and let OCR quality choose the result.
    if _is_portrait_like(plate_size):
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


def _read_text(
    crop: np.ndarray,
    plate_box: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """OCR a plate in likely orientations and return the strongest reading.

    `crop` may be padded around the plate; `plate_box` is the detector box in
    crop coordinates and defaults to the whole crop.
    """
    if plate_box is None:
        plate_box = (0, 0, crop.shape[1], crop.shape[0])
    plate_size = (plate_box[2] - plate_box[0], plate_box[3] - plate_box[1])

    first = _read_text_once(crop)

    # Small plates, especially motorcycle plates with two stacked rows, have
    # text too small for OCR at the default size. If the reading is weak, try
    # larger enlargements and keep the best size for all later passes.
    ocr_height = MIN_OCR_HEIGHT
    for height in UPSCALE_RETRY_HEIGHTS:
        if first["quality_score"] >= GOOD_READING_QUALITY:
            break
        if height < crop.shape[0] * 1.2:
            continue
        enlarged = _read_text_once(crop, min_height=height)
        if enlarged["quality_score"] > first["quality_score"]:
            first, ocr_height = enlarged, height

    def read(image: np.ndarray) -> dict[str, Any]:
        return _read_text_once(image, min_height=ocr_height)

    first["orientation"] = "original"
    readings = [first]

    # The first pass's text polygons reveal the tilt. Level the crop and read
    # it again; the straightened crop is also the base for the 90-degree and
    # upside-down trials. Plain upright plates skip this extra OCR pass.
    tilt = float(first.get("text_angle", 0.0))
    if not MIN_DESKEW_ANGLE <= abs(tilt) <= MAX_DESKEW_ANGLE:
        tilt = 0.0

    base = crop
    prefix = ""
    shape_size: tuple[float, float] | None = plate_size
    if tilt:
        # shape_size is None when the tilt is too close to 45 degrees to
        # recover the plate's shape; base is then the whole rotated canvas.
        base, shape_size = _deskew_crop(
            crop, plate_box, tilt, margin=CROP_PADDING_RATIO
        )
        prefix = "deskewed+"
        straightened = read(base)

        residual = float(straightened.get("text_angle", 0.0))
        refined_tilt = tilt + residual
        if (
            straightened["quality_score"] < GOOD_READING_QUALITY
            and abs(residual) >= MIN_REFINE_ANGLE
            and abs(refined_tilt) <= MAX_DESKEW_ANGLE
        ):
            refined_base, refined_size = _deskew_crop(
                crop, plate_box, refined_tilt, margin=CROP_PADDING_RATIO
            )
            refined = read(refined_base)
            if refined["quality_score"] > straightened["quality_score"]:
                tilt, base, shape_size = refined_tilt, refined_base, refined_size
                straightened = refined

        straightened["orientation"] = "deskewed"
        readings.append(straightened)

    candidates = _orientation_candidates(base, shape_size)
    for orientation, oriented_crop in candidates[1:]:
        reading = read(oriented_crop)
        reading["orientation"] = prefix + orientation
        readings.append(reading)

    best = max(readings, key=lambda reading: reading["quality_score"])

    if best["quality_score"] < GOOD_READING_QUALITY:
        flipped = read(cv2.rotate(base, cv2.ROTATE_180))
        flipped["orientation"] = prefix + "upside_down"
        if flipped["quality_score"] > best["quality_score"] + UPSIDE_DOWN_MARGIN:
            best = flipped

    has_letters = bool(_ARABIC_LETTER_RE.search(best["text"]))
    has_digits = bool(_DIGIT_RE.search(best["text"]))

    # Classification must describe the plate in the source image, not the
    # rotated image used to make OCR readable. A motorcycle plate is commonly
    # portrait or near-square; rotating it can make its stacked registration
    # look like one horizontal OCR row and would otherwise misclassify it as a
    # car. Only apply this shape override when both registration components
    # were actually recognized.
    # The plate's true shape is used, not the tilted plate's near-square box,
    # so a strongly tilted car plate is not labelled as a motorcycle.
    vehicle_type = best["vehicle_type"]
    if (
        shape_size is not None
        and _is_portrait_like(shape_size)
        and has_letters
        and has_digits
    ):
        vehicle_type = "motorcycle"

    return {
        "text": best["text"],
        "ocr_confidence": best["ocr_confidence"],
        "ocr_orientation": best["orientation"],
        "vehicle_type": vehicle_type,
        "tilt_angle": round(tilt, 1),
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
            if x2 <= x1 or y2 <= y1:
                timing_lines.append(f"Plate {box_number} OCR: skipped empty crop")
                continue

            # Pad the tight detector box so a tilted plate's corner characters
            # stay inside the OCR crop; plate_box locates the plate within it.
            pad_x = round((x2 - x1) * CROP_PADDING_RATIO)
            pad_y = round((y2 - y1) * CROP_PADDING_RATIO)
            px1, py1 = max(x1 - pad_x, 0), max(y1 - pad_y, 0)
            px2, py2 = min(x2 + pad_x, width), min(y2 + pad_y, height)
            padded_crop = image[py1:py2, px1:px2]
            plate_box = (x1 - px1, y1 - py1, x2 - px1, y2 - py1)

            ocr_start = time.perf_counter()
            try:
                ocr_result = _read_text(padded_crop, plate_box=plate_box)
            except Exception:
                logger.exception("OCR failed for detected plate %d", box_number)
                ocr_result = {"text": "", "ocr_confidence": 0.0}
            plate_type_result = _classify_plate_header(
                _straightened_plate(
                    padded_crop, plate_box, ocr_result.get("tilt_angle", 0.0)
                )
            )
            plate_ocr_time = time.perf_counter() - ocr_start
            total_ocr_time += plate_ocr_time
            timing_lines.append(
                f"Plate {box_number} OCR: {plate_ocr_time:.2f} sec"
            )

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
